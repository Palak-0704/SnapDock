"""Post-generation deployment manager for Local (venv + Gradio) and Google Colab."""
import ast
import asyncio
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx

from . import colab_auth, config, placeholder, writer

REQUIRED_CONSENT = {
    "local": ("untrusted_code", "local_no_sandbox"),
    "colab": ("untrusted_code", "colab_provisioning", "public_share_url"),
}


class ConsentError(ValueError):
    def __init__(self, missing: list[str]):
        self.missing = missing
        super().__init__(f"Missing required consent: {', '.join(missing)}")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def extract_colab_py(notebook_json: str) -> str:
    """Extract code cells from app.ipynb with Gradio share=True for remote Colab exec."""
    nb = json.loads(notebook_json)
    cells = []
    for c in nb.get("cells", []):
        if c.get("type") == "code" or c.get("cell_type") == "code":
            src = "".join(c["source"]) if isinstance(c.get("source"), list) else str(c.get("source", ""))
            cells.append(_enable_colab_share(src))
    return "\n\n".join(cells) + "\n"


def extract_app_py(notebook_json: str) -> str:
    """Extract Python code cells from app.ipynb into a runnable local script."""
    nb = json.loads(notebook_json)
    cells = [c.get("source", "") for c in nb.get("cells", []) if c.get("type") == "code" or c.get("cell_type") == "code"]
    body = "\n\n".join("".join(s) if isinstance(s, list) else str(s) for s in cells)
    header = (
        "import os\n"
        'os.environ.setdefault("GRADIO_SERVER_NAME", "127.0.0.1")\n'
    )
    return header + "\n" + body + "\n"


def _enable_colab_share(source: str) -> str:
    """Rewrite .launch(...) in a Colab copy using AST so nested calls like theme=Soft() stay valid."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def to_idx(lineno: int, col: int) -> int:
        return offsets[lineno - 1] + col

    edits = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "launch"):
            continue
        share_kw = next((k for k in node.keywords if k.arg == "share"), None)
        if share_kw is not None:
            if isinstance(share_kw.value, ast.Constant) and share_kw.value.value is False:
                s = to_idx(share_kw.value.lineno, share_kw.value.col_offset)
                e = to_idx(share_kw.value.end_lineno, share_kw.value.end_col_offset)
                edits.append((s, e, "True"))
        else:
            end = to_idx(node.end_lineno, node.end_col_offset)
            close_paren = source.rfind(")", 0, end)
            if close_paren != -1:
                has_args = bool(node.args or node.keywords)
                edits.append((close_paren, close_paren, ", share=True" if has_args else "share=True"))

    for start, end, repl in sorted(edits, reverse=True):
        source = source[:start] + repl + source[end:]
    return source


def build_colab_notebook(notebook_json: str, requirements_txt: str, model_id: str) -> str:
    """Return a Google Colab-ready nbformat v4 notebook JSON string."""
    nb = json.loads(notebook_json)
    reqs = [r.strip() for r in requirements_txt.splitlines()
            if r.strip() and r.strip().lower() not in ("notebook", "ipykernel")]
    pip_args = " ".join(f'"{r}"' if any(c in r for c in " <>@;") else r for r in reqs)
    pip_cell = {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": f"!pip install -q {pip_args}" if reqs else "# No extra packages",
    }
    intro_cell = {
        "cell_type": "markdown",
        "metadata": {},
        "source": (f"# {model_id} — Google Colab\n\n"
                   "**Generated, not tested.** Review every cell before running.\n"
                   "This Colab copy enables `share=True` on Gradio so you get a public link."),
    }
    cells = []
    for cell in nb.get("cells", []):
        c = dict(cell)
        if c.get("cell_type") == "code":
            src = "".join(c["source"]) if isinstance(c.get("source"), list) else str(c.get("source", ""))
            c["source"] = _enable_colab_share(src)
        cells.append(c)
    nb["cells"] = [intro_cell, pip_cell, *cells]
    return json.dumps(nb, indent=1)


def _kill_tree(proc) -> None:
    if not proc:
        return
    done = proc.poll() if hasattr(proc, "poll") else getattr(proc, "returncode", None)
    if done is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                       capture_output=True)
    try:
        proc.kill()
    except OSError:
        pass


@dataclass
class Deployment:
    deployment_id: str
    analysis_id: int
    model_id: str
    mode: str
    folder: Path
    state: str = "preparing"
    stage: str = "initializing"
    progress: int = 0
    local_url: str = ""
    public_url: str = ""
    outcome: str = ""
    outcome_reason: str = ""
    error: dict | None = None
    warnings: list[str] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    port: int | None = None
    colab_session: str = ""
    gpu: str = ""
    process: subprocess.Popen | None = None
    async_proc: object | None = None
    task: asyncio.Task | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self, include_diagnostics: bool = False) -> dict:
        data = {
            "deployment_id": self.deployment_id,
            "analysis_id": self.analysis_id,
            "model_id": self.model_id,
            "mode": self.mode,
            "state": self.state,
            "stage": self.stage,
            "progress": self.progress,
            "local_url": self.local_url,
            "public_url": self.public_url,
            "colab_session": self.colab_session,
            "gpu": self.gpu,
            "outcome": self.outcome,
            "outcome_reason": self.outcome_reason,
            "error": self.error,
            "warnings": self.warnings,
            "created_at": self.created_at,
        }
        if include_diagnostics:
            lines = list(self.logs[-100:])
            log_path = self.folder / "app.log"
            if log_path.exists():
                app_lines = log_path.read_text("utf-8", errors="replace").splitlines()[-100:]
                if app_lines:
                    lines += ["--- app.log ---", *app_lines]
            data["diagnostics"] = "\n".join(lines)
        return data


class DeployManager:
    def __init__(self, root: Path | None = None, db=None):
        self.root = root or (config.BASE_DIR / "deployments")
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = db
        self.items: dict[str, Deployment] = {}
        if self.db:
            for row in self.db.list_deployments():
                state = row["state"]
                stage = row["stage"]
                if state in ("preparing", "starting", "running"):
                    state = "stopped"
                    stage = "stopped (server restarted)"
                dep = Deployment(
                    deployment_id=row["deployment_id"],
                    analysis_id=row["analysis_id"],
                    model_id=row["model_id"],
                    mode=row["mode"],
                    folder=Path(row["folder"]),
                    state=state,
                    stage=stage,
                    progress=row["progress"] or 0,
                    local_url="",
                    public_url="",
                    colab_session=row["colab_session"] or "",
                    gpu=row["gpu"] or "",
                    outcome=row["outcome"] or "",
                    outcome_reason=row["outcome_reason"] or "",
                    error=json.loads(row["error"]) if row["error"] else None,
                    warnings=json.loads(row["warnings"]) if row["warnings"] else [],
                    created_at=row["created_at"],
                )
                self.items[dep.deployment_id] = dep

    def _save(self, dep: Deployment) -> None:
        if not self.db:
            return
        self.db.save_deployment({
            "deployment_id": dep.deployment_id,
            "analysis_id": dep.analysis_id,
            "model_id": dep.model_id,
            "mode": dep.mode,
            "folder": str(dep.folder),
            "state": dep.state,
            "stage": dep.stage,
            "progress": dep.progress,
            "local_url": dep.local_url,
            "public_url": dep.public_url,
            "colab_session": dep.colab_session,
            "gpu": dep.gpu,
            "outcome": dep.outcome,
            "outcome_reason": dep.outcome_reason,
            "error": json.dumps(dep.error) if dep.error else None,
            "warnings": json.dumps(dep.warnings),
            "created_at": dep.created_at,
        })

    def list(self, mode: str | None = None) -> list[dict]:
        rows = [d for d in self.items.values() if not mode or d.mode == mode]
        rows.sort(key=lambda d: d.created_at, reverse=True)
        return [d.to_dict() for d in rows]

    def get(self, dep_id: str) -> Deployment | None:
        return self.items.get(dep_id)

    def create(self, row: dict, mode: str, consent: dict, options: dict | None = None) -> Deployment:
        if mode not in REQUIRED_CONSENT:
            raise ValueError(f"Unsupported deployment mode: {mode}")
        missing = [k for k in REQUIRED_CONSENT[mode] if not consent.get(k)]
        if missing:
            raise ConsentError(missing)
        options = options or {}
        gpu = str(options.get("gpu") or "T4")
        if mode == "colab" and gpu not in colab_auth.VALID_GPUS:
            raise ValueError(f"Unsupported GPU option: {gpu}")

        dep_id = uuid.uuid4().hex[:12]
        slug = placeholder.safe_name(row["model_id"])[:60].strip("._-") or "model"
        folder = self.root / f"{slug}-{mode}-{dep_id[:6]}"
        folder.mkdir(parents=True, exist_ok=True)

        dep = Deployment(
            deployment_id=dep_id,
            analysis_id=row["id"],
            model_id=row["model_id"],
            mode=mode,
            folder=folder,
        )
        self.items[dep_id] = dep

        (folder / "report.md").write_text(row["report_md"] or "", encoding="utf-8")
        (folder / "requirements.txt").write_text(row["requirements_txt"] or "", encoding="utf-8")
        (folder / "app.ipynb").write_text(row["notebook_json"] or "{}", encoding="utf-8")
        (folder / "run.bat").write_bytes(writer.RUN_BAT.encode("utf-8"))

        if mode == "colab":
            colab_nb = build_colab_notebook(row["notebook_json"], row["requirements_txt"], row["model_id"])
            (folder / "colab_app.ipynb").write_text(colab_nb, encoding="utf-8")
            (folder / "colab_app.py").write_text(extract_colab_py(row["notebook_json"]), encoding="utf-8")
            dep.gpu = gpu
            high_mem = bool(options.get("high_mem"))
            use_cli = options.get("use_cli", True)
            auth_st = colab_auth.status() if use_cli else {"authenticated": False}
            if use_cli and auth_st.get("authenticated"):
                dep.colab_session = f"mfs-{dep_id}"
                self._save(dep)
                dep.task = asyncio.create_task(self._run_colab(dep, gpu=gpu, high_mem=high_mem))
                return dep

            dep.state = "ready"
            dep.stage = "colab notebook ready"
            dep.progress = 100
            dep.outcome = "ready"
            dep.outcome_reason = (
                "Colab-ready notebook generated with !pip install and share=True. "
                "Sign in with Google above to launch directly via Colab CLI, or download colab_app.ipynb."
            )
            dep.logs.append("Generated colab_app.ipynb")
            if use_cli and not auth_st.get("authenticated"):
                dep.warnings.append("Not signed in to Google Colab CLI; download colab_app.ipynb or sign in above.")
            self._save(dep)
            return dep

        # Local mode: extract app.py and start async venv + Gradio launch
        (folder / "app.py").write_text(extract_app_py(row["notebook_json"]), encoding="utf-8")
        raw_to = options.get("startup_timeout")
        timeout = int(raw_to) if raw_to else None
        self._save(dep)
        dep.task = asyncio.create_task(self._run_local(dep, timeout=timeout))
        return dep

    def _model_venv(self, model_id: str) -> Path:
        """Reuse an existing .venv for this specific model_id (never shared across different models)."""
        py_rel = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        per_model = self.root / "_venvs" / placeholder.safe_name(model_id)
        if (per_model / py_rel).is_file():
            return per_model
        for dep in sorted(self.items.values(), key=lambda d: d.created_at, reverse=True):
            if dep.model_id == model_id and dep.mode == "local" and (dep.folder / ".venv" / py_rel).is_file():
                return dep.folder / ".venv"
        return per_model

    async def _run_local(self, dep: Deployment, timeout: int | None = None, skip_install: bool = False) -> None:
        venv_dir = self._model_venv(dep.model_id)
        py_bin = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        try:
            if not py_bin.is_file():
                dep.state = "preparing"
                dep.stage = "creating model virtual environment"
                dep.progress = 15
                dep.logs.append(f"Creating {venv_dir}...")
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, "-m", "venv", str(venv_dir),
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
                dep.async_proc = proc
                out, _ = await proc.communicate()
                dep.async_proc = None
                if out:
                    dep.logs.extend(out.decode("utf-8", errors="replace").splitlines())
                if proc.returncode != 0:
                    raise RuntimeError(f"venv creation failed (exit {proc.returncode})")
            else:
                dep.logs.append(f"Reusing existing venv: {venv_dir}")

            if not skip_install:
                reqs = [r.strip() for r in (dep.folder / "requirements.txt").read_text("utf-8").splitlines()
                        if r.strip() and r.strip().lower() not in ("notebook", "ipykernel")]
                if reqs:
                    dep.state = "preparing"
                    dep.stage = "installing requirements (reusing cached packages)"
                    dep.progress = 40
                    dep.logs.append(f"Checking/installing: {', '.join(reqs)}")
                    proc = await asyncio.create_subprocess_exec(
                        str(py_bin), "-m", "pip", "install", *reqs,
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
                    dep.async_proc = proc
                    while proc.stdout:
                        line = await proc.stdout.readline()
                        if not line:
                            break
                        text = line.decode("utf-8", errors="replace").rstrip()
                        if text:
                            dep.logs.append(text)
                    await proc.wait()
                    dep.async_proc = None
                    if proc.returncode != 0:
                        raise RuntimeError(f"pip install failed (exit {proc.returncode})")

            port = _free_port()
            dep.port = port
            dep.state = "starting"
            dep.stage = f"starting app on 127.0.0.1:{port}"
            dep.progress = 75
            env = dict(os.environ)
            env["GRADIO_SERVER_NAME"] = "127.0.0.1"
            env["GRADIO_SERVER_PORT"] = str(port)
            env["PYTHONUNBUFFERED"] = "1"
            log_path = dep.folder / "app.log"
            with open(log_path, "wb") as sink:
                dep.process = subprocess.Popen(
                    [str(py_bin), str(dep.folder / "app.py")],
                    cwd=str(dep.folder), env=env,
                    stdout=sink, stderr=subprocess.STDOUT,
                )
            dep.logs.append(f"Started app.py (PID {dep.process.pid}) on port {port}")

            url = f"http://127.0.0.1:{port}"
            deadline = (asyncio.get_running_loop().time() + timeout) if timeout and timeout > 0 else None
            async with httpx.AsyncClient(timeout=2.0) as client:
                while deadline is None or asyncio.get_running_loop().time() < deadline:
                    if dep.process.poll() is not None:
                        raise RuntimeError(f"App exited early with code {dep.process.returncode}")
                    try:
                        r = await client.get(url)
                        if r.status_code < 500:
                            dep.state = "running"
                            dep.stage = "serving"
                            dep.progress = 100
                            dep.local_url = url
                            dep.outcome = "running"
                            dep.outcome_reason = f"Local Gradio app is live at {url}"
                            self._save(dep)
                            return
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(1.0)
            raise RuntimeError(f"App did not start listening on {url} within {timeout}s")
        except asyncio.CancelledError:
            _kill_tree(dep.process)
            dep.state = "stopped"
            dep.stage = "stopped"
            self._save(dep)
            raise
        except Exception as exc:
            _kill_tree(dep.process)
            dep.state = "failed"
            dep.stage = "failed"
            dep.outcome = "failed"
            dep.error = {"kind": type(exc).__name__, "message": str(exc)}
            dep.logs.append(f"ERROR: {exc}")
            self._save(dep)

    async def _run_colab(self, dep: Deployment, gpu: str = "T4", high_mem: bool = False) -> None:
        exe = colab_auth.find_colab()
        if not exe:
            dep.state = "failed"
            dep.stage = "failed"
            dep.error = {"kind": "RuntimeError", "message": "Colab CLI not found"}
            return
        try:
            dep.state = "preparing"
            dep.stage = f"provisioning Colab runtime ({gpu})"
            dep.progress = 20
            cmd = [exe, "new", "--session", dep.colab_session]
            if gpu != "cpu":
                cmd += ["--gpu", gpu]
            if high_mem:
                cmd.append("--high-mem")
            dep.logs.append(f"Running: {' '.join(cmd)}")
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            dep.async_proc = proc
            out, _ = await proc.communicate()
            dep.async_proc = None
            if out:
                dep.logs.extend(out.decode("utf-8", errors="replace").splitlines()[-40:])
            if proc.returncode != 0:
                raise RuntimeError(f"colab new failed (exit {proc.returncode})")

            reqs = [r.strip() for r in (dep.folder / "requirements.txt").read_text("utf-8").splitlines()
                    if r.strip() and r.strip().lower() not in ("notebook", "ipykernel")]
            if reqs:
                dep.stage = "installing packages on Colab"
                dep.progress = 50
                dep.logs.append(f"Installing {len(reqs)} package(s) on {dep.colab_session}...")
                proc = await asyncio.create_subprocess_exec(
                    exe, "install", "-s", dep.colab_session, *reqs,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
                dep.async_proc = proc
                out, _ = await proc.communicate()
                dep.async_proc = None
                if out:
                    dep.logs.extend(out.decode("utf-8", errors="replace").splitlines()[-40:])
                if proc.returncode != 0:
                    raise RuntimeError(f"colab install failed (exit {proc.returncode})")

            dep.state = "starting"
            dep.stage = "launching Gradio on Colab"
            dep.progress = 75
            log_path = dep.folder / "app.log"
            with open(log_path, "wb") as sink:
                dep.process = subprocess.Popen(
                    [exe, "exec", "-s", dep.colab_session, "-f", str(dep.folder / "colab_app.py"),
                     "--env", "HF_HUB_DISABLE_IMPLICIT_TOKEN=1", "--timeout", "0"],
                    cwd=str(dep.folder), stdout=sink, stderr=subprocess.STDOUT)
            dep.logs.append(f"Started colab exec (PID {dep.process.pid}) on {dep.colab_session}")

            while True:
                if log_path.exists():
                    txt = log_path.read_text("utf-8", errors="replace")
                    m = re.search(r"https://[A-Za-z0-9.-]+\.gradio\.live/?", txt)
                    if m:
                        dep.public_url = m.group(0)
                        dep.state = "running"
                        dep.stage = f"serving on Colab ({gpu})"
                        dep.progress = 100
                        dep.outcome = "running"
                        dep.outcome_reason = f"Colab Gradio app is live at {dep.public_url}"
                        self._save(dep)
                        return
                if dep.process.poll() is not None:
                    raise RuntimeError(f"Colab exec exited early with code {dep.process.returncode}")
                await asyncio.sleep(2.0)
        except asyncio.CancelledError:
            _kill_tree(dep.process)
            dep.state = "stopped"
            dep.stage = "stopped"
            self._save(dep)
            raise
        except Exception as exc:
            _kill_tree(dep.process)
            dep.state = "failed"
            dep.stage = "failed"
            dep.outcome = "failed"
            dep.error = {"kind": type(exc).__name__, "message": str(exc)}
            dep.logs.append(f"ERROR: {exc}")
            self._save(dep)

    async def stop(self, dep_id: str) -> Deployment | None:
        dep = self.items.get(dep_id)
        if not dep:
            return None
        if dep.async_proc and getattr(dep.async_proc, "returncode", None) is None:
            _kill_tree(dep.async_proc)
            dep.async_proc = None
        if dep.task and not dep.task.done():
            dep.task.cancel()
            await asyncio.gather(dep.task, return_exceptions=True)
        _kill_tree(dep.process)
        dep.process = None
        if dep.mode == "colab" and dep.colab_session:
            exe = colab_auth.find_colab()
            if exe:
                await asyncio.to_thread(
                    subprocess.run, [exe, "stop", "-s", dep.colab_session],
                    capture_output=True, timeout=20)
        dep.state = "stopped"
        dep.stage = "stopped"
        dep.local_url = ""
        dep.public_url = ""
        dep.logs.append("Stopped by user.")
        self._save(dep)
        return dep

    async def restart(self, dep_id: str) -> Deployment | None:
        dep = self.items.get(dep_id)
        if not dep:
            return None
        await self.stop(dep_id)
        if dep.mode == "local":
            dep.error = None
            dep.outcome = ""
            dep.task = asyncio.create_task(self._run_local(dep, skip_install=True))
        elif dep.mode == "colab" and dep.colab_session:
            dep.error = None
            dep.outcome = ""
            dep.task = asyncio.create_task(self._run_colab(dep, gpu=dep.gpu or "T4"))
        return dep

    async def delete(self, dep_id: str) -> bool:
        dep = self.items.get(dep_id)
        if not dep:
            return False
        await self.stop(dep_id)
        self.items.pop(dep_id, None)
        if self.db:
            self.db.delete_deployment(dep_id)
        shutil.rmtree(dep.folder, ignore_errors=True)
        return True

    async def shutdown(self) -> None:
        for dep_id in list(self.items):
            dep = self.items[dep_id]
            if dep.task and not dep.task.done():
                dep.task.cancel()
            _kill_tree(dep.process)
