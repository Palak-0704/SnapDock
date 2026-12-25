"""Hugging Face Spaces entrypoint for SnapDock (FastAPI + custom frontend)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))

os.environ.setdefault("DISABLE_LOCAL_DEPLOY", "1")
os.environ.setdefault("ALLOWED_HOSTS", "*")
os.environ.setdefault("APP_DB", "/tmp/snapdock.db")
os.environ.setdefault("NPM_CONFIG_CACHE", "/tmp/.npm")

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "7860")),
    )
