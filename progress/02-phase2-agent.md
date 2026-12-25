# Task 2: LLM client and agent loop (Phase 2)

Date: 2026-12-25
Status: code written. Tests pass with a fake LLM and fake REA. Not yet run with a real LLM or REA.

## Done
- `app/llm.py` (new): any OpenAI-compatible endpoint with tool calling.
- `app/agent.py` (new): three tools (`read_file`, `inspect_model`, `submit_result`);
  `submit_result` is rejected until REA has run; repository text is marked as untrusted;
  limits of 15 steps and 3 fixes; a clear error for an LLM without tool calling.
- `tests/test_agent.py`, `tests/fakes.py` (new).
- `app/rea_client.py`: unchanged.

## Note
"REA has run" counts a failed inspection too. The failure is stored and the report will say so,
so a model is never shown as checked when it was not.
