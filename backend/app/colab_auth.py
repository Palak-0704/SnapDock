"""Google Colab CLI authentication (OAuth2 via google-colab-cli keyring) and GPU specs."""
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import httpx

GPU_SPECS = [
    {"id": "T4", "label": "NVIDIA T4 GPU (recommended free/pro)"},
    {"id": "L4", "label": "NVIDIA L4 GPU"},
    {"id": "G4", "label": "NVIDIA G4 GPU"},
    {"id": "A100", "label": "NVIDIA A100 GPU"},
    {"id": "H100", "label": "NVIDIA H100 GPU"},
    {"id": "cpu", "label": "CPU (no GPU)"},
]
VALID_GPUS = {g["id"] for g in GPU_SPECS}

_PENDING_FLOWS: dict[str, object] = {}


def find_colab() -> str | None:
    """Prefer the colab executable inside the current Python venv."""
    exe_name = "colab.exe" if os.name == "nt" else "colab"
    venv_bin = Path(sys.executable).parent / exe_name
    if venv_bin.is_file():
        return str(venv_bin)
    return shutil.which("colab")


def _load_client_config() -> dict:
    from importlib import resources
    cfg_path = os.path.expanduser("~/.config/colab-cli/oauth_config.json")
    if os.path.exists(cfg_path):
        return json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    res = resources.files("colab_cli").joinpath("oauth_config.json")
    if res.is_file():
        return json.loads(res.read_text(encoding="utf-8"))
    raise RuntimeError("Colab CLI oauth_config.json not found")


def _user_email(token: str) -> str:
    try:
        r = httpx.get(
            "https://www.googleapis.com/oauth2/v2/userinfo",
            headers={"Authorization": f"Bearer {token}"},
            timeout=10,
        )
        if r.status_code == 200:
            return r.json().get("email", "")
    except httpx.HTTPError:
        pass
    return ""


def _load_token(colab_auth) -> str | None:
    try:
        raw = colab_auth._get_token_from_keyring()
        if raw:
            return raw
    except Exception:
        pass
    if os.path.exists(colab_auth.LEGACY_TOKEN_PATH):
        return Path(colab_auth.LEGACY_TOKEN_PATH).read_text(encoding="utf-8")
    return None


def _save_token(colab_auth, token_json: str) -> None:
    try:
        colab_auth._save_token_to_keyring(token_json)
        return
    except Exception:
        pass
    p = Path(colab_auth.LEGACY_TOKEN_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(token_json, encoding="utf-8")
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass


def status() -> dict:
    exe = find_colab()
    if not exe:
        return {"configured": False, "authenticated": False,
                "setup": "Install google-colab-cli in the backend environment."}
    try:
        from colab_cli import auth as colab_auth
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        raw = _load_token(colab_auth)
        if not raw:
            return {"configured": True, "authenticated": False, "problem": "Not signed in"}
        creds = Credentials.from_authorized_user_info(json.loads(raw))
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            _save_token(colab_auth, creds.to_json())
        if not creds.valid:
            return {"configured": True, "authenticated": False, "problem": "Token expired; sign in again"}
        email = _user_email(creds.token) if creds.token else ""
        return {"configured": True, "authenticated": True, "email": email}
    except Exception:
        return {"configured": True, "authenticated": False,
                "problem": "Colab sign-in expired or invalid; sign in again"}


def start_oauth() -> dict:
    from colab_cli import auth as colab_auth
    from google_auth_oauthlib.flow import InstalledAppFlow

    client_config = _load_client_config()
    flow = InstalledAppFlow.from_client_config(client_config, colab_auth.PUBLIC_SCOPES)
    flow.redirect_uri = colab_auth.REMOTE_REDIRECT_URI
    auth_url, _ = flow.authorization_url(prompt="consent", token_usage="remote")
    state_id = uuid.uuid4().hex[:16]
    _PENDING_FLOWS[state_id] = flow
    # Keep only recent flows in memory
    if len(_PENDING_FLOWS) > 20:
        _PENDING_FLOWS.pop(next(iter(_PENDING_FLOWS)))
    return {"authorization_url": auth_url, "state_id": state_id}


def finish_oauth(state_id: str, code: str) -> dict:
    from colab_cli import auth as colab_auth

    flow = _PENDING_FLOWS.pop(state_id, None)
    if flow is None:
        raise ValueError("OAuth session expired or invalid. Click Sign in with Google again.")
    code = code.strip()
    if not code:
        raise ValueError("Authorization code is required.")
    flow.oauth2session.scope = None
    token = flow.fetch_token(code=code)
    flow.oauth2session.scope = token.get("scope")
    _save_token(colab_auth, flow.credentials.to_json())
    return status()


def logout() -> dict:
    exe = find_colab()
    if exe:
        subprocess.run([exe, "logout"], capture_output=True, text=True, timeout=15)
    try:
        from colab_cli import auth as colab_auth
        colab_auth._remove_legacy_token()
    except Exception:
        pass
    return status()


def list_sessions() -> list[str]:
    exe = find_colab()
    if not exe:
        return []
    res = subprocess.run([exe, "sessions"], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=20)
    if res.returncode != 0:
        return []
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def stop_all_sessions() -> dict:
    exe = find_colab()
    if not exe:
        return {"stopped": 0}
    res = subprocess.run([exe, "stop", "--all"], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=30)
    if res.returncode != 0:
        # Fallback: stop any mfs-* sessions listed
        for line in list_sessions():
            name = line.split()[0]
            if name.startswith("mfs-"):
                subprocess.run([exe, "stop", "-s", name], capture_output=True, timeout=20)
    return {"ok": True, "sessions": list_sessions()}
