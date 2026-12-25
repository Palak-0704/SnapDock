# Task 6: OpenCode as an LLM provider

Date: 2026-12-25
Status: code written. 59 tests pass, 1 skipped (API routes). **Not yet run with real OpenCode.**

## Use it
1. Check it first (from `backend`, inside the venv):
```bat
python -m scripts.check_opencode
python -m scripts.check_opencode PROVIDER/MODEL
```
The first command lists your models. The second must end with `RESULT: PASS`.

2. In `POST /api/analyses`:
```json
{"model_url": "https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english",
 "llm": {"provider": "opencode", "model": "PROVIDER/MODEL"}}
```
No `base_url` or `api_key`. Without `provider`, the API-key behaviour is unchanged.

## How it works
- `app/opencode_llm.py` runs `opencode run --format json` once per step, sending the prompt on stdin.
- The model names a tool in a JSON reply; `agent.py` handles it as before.
- Each run is in an empty temporary folder with all OpenCode tools denied (1.x and 2.x configs).
- If OpenCode reports a tool use, the job stops. This detects it after the fact; the deny rule
  is what prevents it.
- New: `app/settings.py`, `scripts/check_opencode.py`, `tests/test_opencode.py`.
- Changed: `app/main.py`, `tests/test_api.py`.

## Not verified
- That your OpenCode version reads the prompt from stdin (the check script shows this).
- That the deny rules hold on your version. Your global OpenCode plugins still load.
- If `opencode` is not on PATH, set `OPENCODE_BIN` to its full path.
