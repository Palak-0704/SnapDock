"""Static checks on what the LLM wrote. This is not a sandbox."""
import ast
import re
import time
import urllib.error
import urllib.request

_VERSION = r"(==|>=|<=|~=|!=|<|>)\s*[A-Za-z0-9.*+!]+"
_REQUIREMENT = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9._-]*)(\[[A-Za-z0-9,._-]+\])?"
    rf"(\s*{_VERSION}(\s*,\s*{_VERSION})*)?")
_BANNED_CALLS = {"eval", "exec", "compile", "__import__",
                 "os.system", "os.popen"}
_PINNED = {"MODEL_ID", "REVISION"}
# "name @ git+https://github.com/owner/repo", optionally with @ref and #subdirectory=
_GITHUB = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9._-]*)(\[[A-Za-z0-9,._-]+\])?\s*@\s*"
    r"git\+https://github\.com/([A-Za-z0-9-]+)/([A-Za-z0-9._-]+?)(\.git)?"
    r"(@[A-Za-z0-9._/-]+)?(#subdirectory=[A-Za-z0-9._/-]+)?")


def linked(owner: str, repo: str, sources: str) -> bool:
    """Do the model repository's own files mention this GitHub project?"""
    pattern = (rf"github\.com/{re.escape(owner)}/{re.escape(repo)}"
               r"(?![A-Za-z0-9_-]|\.(?!git\b)[A-Za-z0-9])")
    return re.search(pattern, sources, re.IGNORECASE) is not None


def pypi_exists(name: str) -> bool:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=30):
                return True
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise RuntimeError(f"PyPI check failed for {name}: HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise RuntimeError(f"PyPI check failed for {name}: {exc.reason}") from exc


def _dotted(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def check_code(source: str, remote_code: bool = False) -> list[str]:
    if any(line.lstrip().startswith(("%", "!")) for line in source.splitlines()):
        return ["lines starting with % or ! are not allowed"]
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        return [f"syntax error: {exc}"]
    errors = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in ("trust_remote_code", "share"):
            allowed = remote_code and node.arg == "trust_remote_code"
            if not (isinstance(node.value, ast.Constant)
                    and (node.value.value is False
                         or (allowed and node.value.value is True))):
                errors.append(f"{node.arg} must not be enabled")
        elif isinstance(node, ast.Constant) and node.value == "trust_remote_code":
            errors.append("trust_remote_code must not be used")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            module = getattr(node, "module", None) or ""
            if "subprocess" in [module, *names] or (
                    module == "os" and {"system", "popen"} & set(names)):
                errors.append("shell access is not allowed")
        elif isinstance(node, ast.Call) and _dotted(node.func) in _BANNED_CALLS:
            errors.append(f"{_dotted(node.func)} is not allowed")
        elif (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
              and node.id in _PINNED):
            errors.append(f"do not reassign {node.id}")
    return errors


def check_audio(code: list[str]) -> list[str]:
    """Gradio gives numpy audio as integers; speech models expect -1 to 1."""
    if any("iinfo" in s or "32768" in s for s in code):
        return []
    for source in code:
        for node in ast.walk(ast.parse(source)):
            # only input components: a gr.Audio used as output needs no scaling
            if not (isinstance(node, ast.Call)
                    and _dotted(node.func) in ("gr.Audio", "gradio.Audio")):
                continue
            options = {k.arg: k.value for k in node.keywords}
            kind = options.get("type")
            if "sources" in options and (
                    kind is None or getattr(kind, "value", None) == "numpy"):
                return ["gr.Audio gives integer samples: divide integer audio by "
                        "np.iinfo(audio.dtype).max before converting to float32"]
    return []


def validate(cells: list, requirements: list, exists=pypi_exists,
             remote_code: bool = False, sources: str = "",
             expected_tabs: int = 1) -> list[str]:
    errors = []
    code = [c["source"] for c in cells if c["type"] == "code"]
    for number, source in enumerate(code, 1):
        errors += [f"code cell {number}: {e}" for e in check_code(source, remote_code)]
    if not errors and not any(
            isinstance(n, ast.Name) and n.id == "REVISION"
            for source in code for n in ast.walk(ast.parse(source))):
        errors.append("load the model with revision=REVISION")
    if not errors:
        errors += check_audio(code)
    if not errors and expected_tabs >= 2:
        joined = "\n".join(code)
        if not any(tok in joined for tok in ("TabbedInterface", "gr.Tabs", "gr.Tab(")):
            errors.append(
                f"model supports {expected_tabs} tasks: build a Gradio app with "
                "gr.TabbedInterface or gr.Tabs (one tab per task)")

    names = []
    for requirement in requirements:
        github = _GITHUB.fullmatch(requirement)
        if github:
            names.append(github[1].lower())
            if not linked(github[3], github[4], sources):
                errors.append("the model repository does not mention this GitHub "
                              f"project: {github[3]}/{github[4]}")
            continue
        match = _REQUIREMENT.fullmatch(requirement)
        if not match:
            errors.append(f"not a plain package requirement: {requirement!r}")
            continue
        names.append(match[1].lower())
        try:
            ok = exists(match[1])
        except RuntimeError as exc:
            errors.append(str(exc))
            continue
        if not ok:
            errors.append(f"package not found on PyPI: {match[1]}")
    if "gradio" not in names:
        errors.append("requirements must include gradio")
    return errors
