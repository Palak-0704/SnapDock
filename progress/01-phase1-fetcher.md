# Task 1: fetcher and placeholders (Phase 1)

Date: 2026-12-25
Status: code written. 17 tests pass with fake Hub data. Not yet run against the real Hub.

## Done
- `app/fetcher.py` (new): accepts only huggingface.co links or `org/name`, pins the commit hash,
  reads README, config.json and `.py` files with size limits, reads the Hub scan status, flags
  custom code (`auto_map`) and pickle files, rejects private and gated models.
  It never uses a saved Hugging Face token.
- `app/placeholder.py` (extended): checks the untrusted header, caps the declared size,
  makes one placeholder per shard with a safe local file name.
- `app/config.py`: added `MAX_CODE_FILES` and `MAX_DATA`.
- `tests/test_fetch.py`, `pytest.ini` (new).

## Changes from the plan
- Links need the `org/name` form. Old one-word links such as `huggingface.co/gpt2` are rejected.

## Run the tests (from `backend`)
```bat
pip install pytest httpx
pytest
```
