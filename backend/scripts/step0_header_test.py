"""Phase 0: does REA accept a header-only placeholder of a real model?

Run from the backend folder:  python -m scripts.step0_header_test
"""
import asyncio
import sys
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_url

from app.placeholder import fetch_header, write_placeholder
from app.rea_client import open_rea

MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"


async def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else MODEL
    header = fetch_header(hf_hub_url(model, "model.safetensors"))
    with tempfile.TemporaryDirectory() as tmp:
        path = write_placeholder(Path(tmp) / "model.safetensors", header)
        async with open_rea() as rea:
            text, ok = await rea.inspect(str(path))
    print(text[:3000])
    print("\nRESULT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    asyncio.run(main())
