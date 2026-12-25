# Backend plan: model inspection platform

Status: **proposed, not implemented.** Phase 0 decides whether the design holds.

## 1. Goal

Input: a Hugging Face model link and an LLM (user's API key, or a local/free endpoint).
Output: `report.md`, `app.ipynb` (loads the model, opens a Gradio test app), `requirements.txt`, `run.bat`.
The server never downloads model weights and never runs generated code.

## 2. Scope

- In: public models with `.safetensors` files, on Windows.
- Later: GGUF, gated models, frontend.
- Not possible here: judging weight values, training data, hidden backdoors. PyTorch pickle files are not inspected. Every report says so.

## 3. Stack

Python 3.11+, FastAPI, Uvicorn, SQLite (`sqlite3`), `mcp` (REA client), `openai` (any OpenAI-compatible endpoint), `huggingface_hub`, `httpx`, `nbformat`, `pytest`. Node.js for REA (check the version REA's install guide requires).

## 4. Architecture

```
POST /api/analyses
  -> fetcher      Hub info, commit hash, card, config, code files, safetensors headers
  -> placeholders sparse files containing only the real header
  -> agent loop   LLM chooses tools; REA inspection is forced by code
  -> writer       report.md, app.ipynb, requirements.txt, run.bat
  -> validator    syntax, packages, unsafe options
  -> SQLite
GET /api/analyses/{id}
```

## 5. Folder layout

```
D:\project-sem7\
  backend\
    app\
      main.py         FastAPI routes
      config.py       limits and paths
      db.py           SQLite
      fetcher.py      Hub access
      placeholder.py  header download, sparse file
      rea_client.py   MCP session
      llm.py          OpenAI-compatible client
      agent.py        tool loop
      writer.py       output files
      validator.py    output checks
    scripts\step0_header_test.py
    tests\
    requirements.txt
  plans\backend-plan.md
```

## 6. Phases

### Phase 0: header test (do this first)

Question: does REA accept a header-only placeholder of a real model?

Setup, in `D:\project-sem7\backend`:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install mcp httpx huggingface_hub
```

`scripts\step0_header_test.py`:

```python
import asyncio, json, shutil, struct, subprocess, tempfile
from pathlib import Path
import httpx
from huggingface_hub import hf_hub_url
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

def get_range(url, start, end):
    headers = {"Range": f"bytes={start}-{end}"}
    with httpx.stream("GET", url, headers=headers,
                      follow_redirects=True, timeout=60) as r:
        if r.status_code != 206:  # never pull the whole file by accident
            raise RuntimeError(f"Range not honoured: {r.status_code}")
        return r.read()

def make_placeholder():
    url = hf_hub_url(MODEL, "model.safetensors")
    n = struct.unpack("<Q", get_range(url, 0, 7))[0]
    if n > 25_000_000:
        raise RuntimeError("Header too large")
    header = get_range(url, 8, 7 + n)
    tensors = json.loads(header)
    end = max(v["data_offsets"][1] for k, v in tensors.items()
              if k != "__metadata__")
    path = Path(tempfile.mkdtemp()) / "model.safetensors"
    path.write_bytes(struct.pack("<Q", n) + header)
    # NTFS: mark sparse so the empty weight area uses no disk space
    subprocess.run(["fsutil", "sparse", "setflag", str(path)], check=True)
    with path.open("r+b") as f:
        f.truncate(8 + n + end)
    return path

async def main():
    path = make_placeholder()
    server = StdioServerParameters(
        command=shutil.which("npx"),
        args=["-y", "rea-agents@6.8.0", "mcp"])
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as s:
            await s.initialize()
            names = [t.name for t in (await s.list_tools()).tools]
            print("has tool:", "inspect_model_artifact" in names)
            r = await s.call_tool("inspect_model_artifact",
                                  {"path": str(path), "detail": "summary"})
            print("error:", r.isError)
            for c in r.content:
                if c.type == "text":
                    print(c.text[:3000])

asyncio.run(main())
```

Run: `python scripts\step0_header_test.py`

Pass: `has tool: True`, `error: False`, tensor counts in the output.
Fail: record the error. Fallback order: (1) download models under a size limit, temporarily; (2) parse headers ourselves and mark "not inspected by REA".

### Phase 1: fetcher (`fetcher.py`, `placeholder.py`)

- Parse the link into `org/name`; accept only `huggingface.co`.
- Resolve the commit hash and use it for every later request.
- Read card, `config.json`, file list, `.py` files, and Hub scan status (`model_info(..., securityStatus=True)`).
- One placeholder per safetensors shard. Sanitize filenames. Cap text sizes. Delete temp files after each job.

Done when: tests pass for a single-file model, a sharded model, a model without safetensors and a bad link.

### Phase 2: REA client and agent (`rea_client.py`, `llm.py`, `agent.py`)

Tools given to the LLM:

| Tool | Does |
|---|---|
| `read_file(name)` | Returns a fetched text file, truncated |
| `inspect_model(file)` | Calls REA `inspect_model_artifact` on the placeholder |
| `submit_result(report, notebook_cells, requirements)` | Ends the loop |

- The model decides what to read and inspect. No other REA tool is exposed.
- `submit_result` is rejected until REA has run.
- Raw REA output is stored and shown beside the LLM's conclusions.
- Repository text is passed as untrusted data, never as instructions.
- Maximum 15 steps. An LLM without tool calling fails with a clear message.

Done when: a test with a fake LLM covers the normal path, early submit, unknown tool and step limit.

### Phase 3: writer and validator (`writer.py`, `validator.py`)

Report sections: model, task, license, commit; architecture and parameter count; estimated RAM/GPU; REA findings; code and Hub scan warnings; risk level (**needs review** or **no known issues found**); not checked; "generated, not tested".

- Notebook: built with `nbformat`, pins the commit hash, one sample input, then Gradio.
- `run.bat`: written by the backend, identical for every model. Creates a venv, shows the requirements, asks before installing, opens the notebook. The LLM never writes it.
- Validator: every code cell parses (`ast`, skipping `%` and `!` lines, which are then rejected); no `trust_remote_code=True`; every requirement is a plain package name that exists on PyPI, with no URLs or pip options. Errors go back to the agent, at most 3 times.
- A package existing on PyPI does not make it safe. The report lists all requirements.

Done when: tests reject a bad cell, a URL requirement and `trust_remote_code=True`.

### Phase 4: database and API (`db.py`, `main.py`)

Table `analyses`: id, model_id, commit_sha, llm_model, status, error, report_md, notebook_json, requirements_txt, rea_raw, created_at.

| Route | Purpose |
|---|---|
| `POST /api/analyses` | `{model_url, llm:{base_url, model, api_key}}` -> 202 `{id}` |
| `GET /api/analyses/{id}` | Status and report |
| `GET /api/analyses/{id}/files/{name}` | Download one of the four files |

- Run jobs in the background, one at a time (REA allows one model inspection at a time).
- Never store or log API keys.
- Bind to `127.0.0.1`. Before any public deployment add authentication, rate limits and a block on private-network `base_url` values.

Done when: an API test runs a full job with fake LLM and REA.

### Phase 5: end-to-end check

Run 10 small models (text, image, audio). For each record: report produced, REA succeeded, notebook ran on your computer, problem found. Read each notebook and `requirements.txt` before running it.

Done when: the results table is in this folder. It is your evidence for the project report.

## 7. Decisions to confirm

| Decision | Proposed | Why |
|---|---|---|
| Language | Python + FastAPI | Good MCP and Hugging Face libraries |
| `run.bat` | Fixed, not LLM-written | A malicious model card could otherwise inject commands |
| First LLM | Any API with tool calling, or Ollama | OpenCode free models reportedly reject outside apps |
| First format | safetensors | REA reads it; pickle is unsupported |

## 8. Main risks

- REA rejects placeholders, or its tool differs in your installed version: Phase 0 finds out.
- Weak free LLMs skip tools or write broken code: step limit, validation, honest failure status.
- Generated notebooks fail: they are labelled untested.
- Prompt injection from model cards can bias the report: raw findings stay visible.
