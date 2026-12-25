# Task 4: database and API (Phase 4)

Date: 2026-12-25
Status: code written. Job and database tests pass. **The API routes have not been run**
(FastAPI was not available where I tested, so `test_api.py` was skipped).

## Done
- `app/db.py`: SQLite table `analyses`. API keys are never stored.
- `app/jobs.py`: runs one analysis; removes the key from error messages; deletes temp files.
- `app/main.py`: the three routes from the plan; one job at a time; accepts only the
  `127.0.0.1` and `localhost` host names. No authentication, so local use only.
- `requirements.txt`, `tests/test_jobs.py`, `tests/test_api.py`.

## Changes from the plan
- Added `jobs.py` so the job logic can be tested without FastAPI.

## Install, test and start (from `backend`)
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest
python -m app.main
```
Then open http://127.0.0.1:8000/docs, use `POST /api/analyses` with:
```json
{"model_url": "https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english",
 "llm": {"base_url": "http://localhost:11434/v1", "model": "YOUR_TOOL_CALLING_MODEL", "api_key": ""}}
```
That example uses Ollama. For a hosted API, use its base URL, model name and your key.
