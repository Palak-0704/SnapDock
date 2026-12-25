# Task 3: writer and validator (Phase 3)

Date: 2026-12-25
Status: code written, tests pass. No generated notebook has been run.

## Done
- `app/validator.py` (new): every code cell must parse; rejects `%`/`!` lines,
  `trust_remote_code`, and requirements that are URLs, pip options or not on PyPI;
  requires `gradio` and use of `REVISION`.
- `app/writer.py` (new): `report.md`, `app.ipynb`, `requirements.txt`, fixed `run.bat`.
  Parameter count, size and risk level are computed by code, not by the LLM.
- `tests/test_output.py` (new).

## Changes from the plan
- The notebook is built with `json`, not `nbformat` (one dependency fewer).
- Extra checks: rejects `share=True`, `subprocess`, `os.system`, `eval`, `exec`,
  and reassigning `MODEL_ID` or `REVISION`.

## Limit
The validator is a filter, not a sandbox. Code can get around it, so read the notebook before
running it.

## To check against the real Hub
The risk level expects the scan data to have `scansDone` and `filesWithIssues`. If the real
format differs, every model is marked "needs review".
