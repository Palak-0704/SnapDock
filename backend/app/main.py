"""HTTP API & frontend host. For local use only: there is no authentication."""
import asyncio
import io
import json
import os
import re
import shutil
import subprocess
import zipfile
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, SecretStr
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import colab_auth, config, writer
from .db import Database
from .deployer import ConsentError, DeployManager, build_colab_notebook
from .fetcher import parse_model_url
from .jobs import run_job
from .llm import LLMError
from .opencode_llm import OpenCodeLLM, find_opencode
from .settings import LLMSettings

FRONTEND_DIR = config.BASE_DIR.parent / "frontend"


class AnalysisRequest(BaseModel):
    model_url: str
    llm: LLMSettings
    hf_token: SecretStr = SecretStr("")


class DeployRequest(BaseModel):
    analysis_id: int
    consent: dict = {}
    options: dict = {}


class OpenAIModelsRequest(BaseModel):
    base_url: str
    api_key: SecretStr = SecretStr("")


class LLMModelsRequest(BaseModel):
    llm: OpenAIModelsRequest


class ColabCallbackRequest(BaseModel):
    state_id: str
    code: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.db = Database(config.DB_PATH)
    app.state.db.fail_unfinished()
    app.state.lock = asyncio.Lock()  # REA allows one model inspection at a time
    app.state.tasks = set()
    app.state.analysis_tasks = {}
    app.state.deployer = DeployManager(db=app.state.db)
    try:
        yield
    finally:
        for task in list(app.state.tasks):
            task.cancel()
        if app.state.tasks:
            await asyncio.gather(*app.state.tasks, return_exceptions=True)
        await app.state.deployer.shutdown()


app = FastAPI(title="Model inspection", lifespan=lifespan)
# Stops a web page from reaching this server through a rebound DNS name.
_hosts = [h.strip() for h in os.environ.get("ALLOWED_HOSTS", "127.0.0.1,localhost").split(",") if h.strip()]
app.add_middleware(TrustedHostMiddleware, allowed_hosts=_hosts or ["127.0.0.1", "localhost"])


@app.middleware("http")
async def no_cache_ui(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith(("/css/", "/js/")):
        response.headers["Cache-Control"] = "no-store"
    return response


async def _queued(analysis_id: int, request: AnalysisRequest) -> None:
    extra = {}
    if request.llm.provider == "opencode":
        extra["make_llm"] = OpenCodeLLM.from_settings
    async with app.state.lock:
        await run_job(app.state.db, analysis_id, request.model_url,
                      request.llm.base_url, request.llm.model,
                      request.llm.api_key.get_secret_value(),
                      hf_token=request.hf_token.get_secret_value(), **extra)


@app.get("/api/health")
def health():
    try:
        oc_ok = bool(find_opencode())
    except LLMError:
        oc_ok = False
    return {
        "ok": True,
        "rea_package": config.REA_PACKAGE,
        "active_jobs": len(app.state.tasks),
        "tools": {
            "rea": bool(shutil.which("npx")),
            "opencode": oc_ok,
            "colab": bool(colab_auth.find_colab()),
        },
        "defaults": {
            "provider": "opencode" if oc_ok else "openai",
            "opencode_model": "opencode/deepseek-v4.1-flash-free",
            "openai_base_url": "https://api.openai.com/v1",
        },
    }


@app.get("/api/opencode/models")
def opencode_models():
    try:
        exe = find_opencode()
        res = subprocess.run([exe, "models"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=20)
        models = [line.strip() for line in res.stdout.splitlines() if "/" in line]
        return {"available": True, "models": models}
    except (LLMError, OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "models": [], "error": str(exc)}


@app.post("/api/llm/models")
def llm_models(request: LLMModelsRequest):
    return openai_models(request.llm)


@app.post("/api/openai/models")
def openai_models(request: OpenAIModelsRequest):
    base = request.base_url.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise HTTPException(400, "base_url must start with http:// or https://")
    headers = {}
    key = request.api_key.get_secret_value().strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        with httpx.Client(timeout=15) as client:
            r = client.get(f"{base}/models", headers=headers)
            if r.status_code == 404 and not urlparse(base).path.strip("/"):
                r = client.get(f"{base}/v1/models", headers=headers)
            if r.status_code in (401, 403, 400):
                detail = ""
                try:
                    j = r.json()
                    if isinstance(j, list) and j:
                        j = j[0]
                    if isinstance(j, dict):
                        err = j.get("error")
                        if isinstance(err, dict) and err.get("message"):
                            detail = str(err["message"])
                        elif isinstance(err, str):
                            detail = err
                        elif j.get("message"):
                            detail = str(j["message"])
                        elif j.get("detail"):
                            detail = str(j["detail"])
                except Exception:
                    pass
                if not detail and "<html" not in r.text.lower():
                    detail = r.text.strip()[:200]
                detail = re.sub(r"https?://\S+", "", detail).strip(" .:-")[:200]
                body_low = (r.text + " " + detail).lower()
                if "<html" in body_low or "cloudflare" in body_low:
                    return {"available": False, "models": [], "error": f"Provider firewall blocked the server request (HTTP {r.status_code}). Enter the model name manually."}
                if r.status_code in (401, 403) or any(k in body_low for k in ("api key", "api_key", "invalid_key", "incorrect api key")):
                    msg = f"Invalid API key or authorization (HTTP {r.status_code}: {detail})." if detail else f"Invalid API key or unauthorized for this provider (HTTP {r.status_code})."
                    return {"available": False, "models": [], "error": msg}
                return {"available": False, "models": [], "error": f"Provider rejected request (HTTP 400: {detail})." if detail else "Provider rejected the model discovery request (HTTP 400). Check your Base URL."}
            if r.status_code == 404:
                return {"available": False, "models": [], "error": "Model discovery endpoint not found. Check your Base URL or enter the model name manually."}
            r.raise_for_status()
            payload = r.json()
        models = sorted({m["id"] for m in payload.get("data", []) if isinstance(m, dict) and "id" in m})
        return {"available": True, "models": models}
    except httpx.HTTPStatusError as exc:
        return {"available": False, "models": [], "error": f"Provider returned HTTP {exc.response.status_code}."}
    except httpx.HTTPError:
        return {"available": False, "models": [], "error": "Could not connect to the provider endpoint. Check the Base URL and your network."}
    except (ValueError, KeyError, TypeError):
        return {"available": False, "models": [], "error": "The Base URL did not return a valid OpenAI-compatible JSON model list."}


@app.post("/api/analyses", status_code=202)
async def create(request: AnalysisRequest):
    try:
        model_id = parse_model_url(request.model_url)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    analysis_id = app.state.db.create(model_id, request.llm.model)
    task = asyncio.create_task(_queued(analysis_id, request))
    app.state.tasks.add(task)
    app.state.analysis_tasks[analysis_id] = task
    task.add_done_callback(lambda t: (app.state.tasks.discard(t), app.state.analysis_tasks.pop(analysis_id, None)))
    return {"id": analysis_id}


@app.post("/api/analyses/{analysis_id}/cancel")
async def cancel_analysis(analysis_id: int):
    row = _row(analysis_id)
    if row["status"] not in ("queued", "running"):
        raise HTTPException(409, "Analysis is not running")
    task = app.state.analysis_tasks.get(analysis_id)
    if task and not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    app.state.db.update(analysis_id, status="failed", stage="failed",
                        stage_note="Cancelled", error="Cancelled by user")
    return {"cancelled": True}


@app.get("/api/analyses")
def list_analyses():
    return {"analyses": app.state.db.list_recent()}


def _hardware_summary(report_md: str | None) -> dict:
    md = report_md or ""
    def pick(pattern: str) -> str:
        m = re.search(pattern, md, re.MULTILINE)
        return m.group(1).strip() if m else ""
    return {
        "params": pick(r"^- Parameters:\s*(.+)$"),
        "weights": pick(r"^- Weights:\s*(.+)$"),
        "compute": pick(r"^- Compute:\s*(.+)$"),
        "ram": pick(r"^- RAM \(system\):\s*(.+)$"),
        "vram": pick(r"^- GPU VRAM:\s*(.+)$"),
        "recommended": pick(r"^- Recommended hardware:\s*(.+)$"),
    }


def _row(analysis_id: int) -> dict:
    row = app.state.db.get(analysis_id)
    if not row:
        raise HTTPException(404, "No such analysis")
    row["hardware"] = _hardware_summary(row.get("report_md"))
    return row


@app.get("/api/analyses/{analysis_id}")
def read(analysis_id: int):
    return _row(analysis_id)


@app.delete("/api/analyses/{analysis_id}")
def delete_analysis(analysis_id: int):
    row = _row(analysis_id)
    if row["status"] == "running":
        raise HTTPException(409, "Cannot delete a running analysis")
    app.state.db.delete(analysis_id)
    return {"deleted": True}


@app.get("/api/analyses/{analysis_id}/stream")
async def stream_analysis(analysis_id: int):
    _row(analysis_id)

    async def events():
        last = ""
        while True:
            row = app.state.db.get(analysis_id)
            if not row:
                break
            row["hardware"] = _hardware_summary(row.get("report_md"))
            payload = json.dumps(row)
            if payload != last:
                last = payload
                yield f"data: {payload}\n\n"
            if row["status"] in ("done", "failed"):
                break
            await asyncio.sleep(0.8)

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/api/analyses/{analysis_id}/files/{name}")
def download(analysis_id: int, name: str):
    if name not in (*writer.NAMES, "colab_app.ipynb", "package.zip"):
        raise HTTPException(404, "No such file")
    row = _row(analysis_id)
    if row["status"] != "done":
        raise HTTPException(409, "The analysis is not finished")
    if name == "package.zip":
        buf = io.BytesIO()
        colab_nb = build_colab_notebook(row["notebook_json"], row["requirements_txt"], row["model_id"])
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("report.md", row["report_md"] or "")
            zf.writestr("app.ipynb", row["notebook_json"] or "{}")
            zf.writestr("colab_app.ipynb", colab_nb)
            zf.writestr("requirements.txt", row["requirements_txt"] or "")
            zf.writestr("run.bat", writer.RUN_BAT)
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="analysis-{analysis_id}.zip"'})
    if name == "colab_app.ipynb":
        content = build_colab_notebook(row["notebook_json"], row["requirements_txt"], row["model_id"])
    else:
        content = {"report.md": row["report_md"], "app.ipynb": row["notebook_json"],
                   "requirements.txt": row["requirements_txt"],
                   "run.bat": writer.RUN_BAT}[name]
    return Response(content.encode("utf-8"), media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


# ---------- Google Colab OAuth & Runtime Routes ----------

@app.get("/api/colab/status")
def colab_status():
    return colab_auth.status()


@app.get("/api/colab/specs")
def colab_specs():
    return {"specs": colab_auth.GPU_SPECS}


@app.post("/api/colab/login")
def colab_login():
    try:
        return colab_auth.start_oauth()
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/colab/callback")
def colab_callback(request: ColabCallbackRequest):
    try:
        return colab_auth.finish_oauth(request.state_id, request.code)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception:
        raise HTTPException(400, "Invalid or expired Google authorization code. Click Sign in with Google again.")


@app.post("/api/colab/logout")
def colab_logout():
    return colab_auth.logout()


@app.get("/api/colab/sessions")
def colab_sessions():
    return {"sessions": colab_auth.list_sessions()}


@app.post("/api/colab/stop-all")
def colab_stop_all():
    return colab_auth.stop_all_sessions()


# ---------- Deployments (Local & Google Colab) ----------

@app.post("/api/deployments/{mode}", status_code=201)
async def create_deployment(mode: str, request: DeployRequest):
    if mode == "local" and os.environ.get("DISABLE_LOCAL_DEPLOY") == "1":
        raise HTTPException(403, "Local host deployment is disabled on this hosted instance; use Google Colab or download the .zip package.")
    row = _row(request.analysis_id)
    if row["status"] != "done":
        raise HTTPException(409, "The analysis is not finished")
    try:
        dep = app.state.deployer.create(row, mode, request.consent, request.options)
    except ConsentError as exc:
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc), "missing_consent": exc.missing},
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return dep.to_dict(include_diagnostics=True)


@app.get("/api/deployments")
def list_deployments(mode: str | None = None):
    return {"deployments": app.state.deployer.list(mode)}


@app.get("/api/deployments/{dep_id}")
def get_deployment(dep_id: str, diagnostics: int = 0):
    dep = app.state.deployer.get(dep_id)
    if not dep:
        raise HTTPException(404, "No such deployment")
    return dep.to_dict(include_diagnostics=bool(diagnostics))


@app.get("/api/deployments/{dep_id}/stream")
async def stream_deployment(dep_id: str):
    if not app.state.deployer.get(dep_id):
        raise HTTPException(404, "No such deployment")

    async def events():
        last = ""
        while True:
            dep = app.state.deployer.get(dep_id)
            if not dep:
                break
            payload = json.dumps(dep.to_dict(include_diagnostics=True))
            if payload != last:
                last = payload
                yield f"data: {payload}\n\n"
            if dep.state in ("stopped", "failed", "ready"):
                break
            await asyncio.sleep(1.0)

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/api/deployments/{dep_id}/stop")
async def stop_deployment(dep_id: str):
    dep = await app.state.deployer.stop(dep_id)
    if not dep:
        raise HTTPException(404, "No such deployment")
    return dep.to_dict(include_diagnostics=True)


@app.post("/api/deployments/{dep_id}/restart")
async def restart_deployment(dep_id: str):
    dep = await app.state.deployer.restart(dep_id)
    if not dep:
        raise HTTPException(404, "No such deployment")
    return dep.to_dict(include_diagnostics=True)


@app.delete("/api/deployments/{dep_id}")
async def delete_deployment(dep_id: str):
    ok = await app.state.deployer.delete(dep_id)
    if not ok:
        raise HTTPException(404, "No such deployment")
    return {"deleted": True}


@app.get("/api/deployments/{dep_id}/colab_app.ipynb")
def download_colab_deployment(dep_id: str):
    dep = app.state.deployer.get(dep_id)
    if not dep or dep.mode != "colab":
        raise HTTPException(404, "No such Colab deployment")
    path = dep.folder / "colab_app.ipynb"
    if not path.exists():
        raise HTTPException(404, "Notebook not found")
    return FileResponse(path, media_type="application/octet-stream",
                        filename="colab_app.ipynb")


if FRONTEND_DIR.is_dir():
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(FRONTEND_DIR / "index.html")

    app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")
    app.mount("/js", StaticFiles(directory=FRONTEND_DIR / "js"), name="js")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "8000")))
