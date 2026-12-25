# Task 0: header test (Phase 0)

Date: 2026-12-25
Status: **NOT PASSED YET. It has not been run.**

## Checked
- Existing code: `config.py`, `placeholder.py`, `rea_client.py`, `scripts/step0_header_test.py`.
- The REA tool installed on this computer has `inspect_model_artifact` and accepts `path` and
  `detail`, which is what `rea_client.py` sends. Its description says it allows one inspection
  at a time and headers up to 100 MB.
- The code pins `rea-agents@6.8.0`. I did not check that this is the same version as the installed one.

## Added
- `backend/tests/fixtures/make_tiny.py`: makes a tiny safetensors file for trying REA offline.

## Why it was not run
I can read and write files on this computer but not run Python on it.

## How to run it (from `D:\project-sem7\backend`)
```bat
python -m venv .venv
.venv\Scripts\activate
pip install mcp httpx huggingface_hub
python -m scripts.step0_header_test
```
Pass: the last line is `RESULT: PASS`.
Fail: send me the whole output. The plan's fallbacks are a size-limited temporary download, or
parsing headers ourselves and marking the model "not inspected by REA".

The later phases were built before this result. A failure affects the REA step
(`rea_client.py`, `placeholder.py`), not the rest.
