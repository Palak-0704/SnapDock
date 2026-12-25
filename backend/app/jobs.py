"""One analysis from link to stored result."""
import asyncio
import json
import logging
import tempfile
from functools import partial
from pathlib import Path

from . import agent, fetcher, placeholder, validator, writer
from .llm import LLM
from .rea_client import open_rea

log = logging.getLogger(__name__)


def _causes(exc: BaseException) -> list:
    """The real errors inside an ExceptionGroup (the MCP session wraps them in one)."""
    inner = getattr(exc, "exceptions", None)
    if not inner:
        return [exc]
    return [cause for item in inner for cause in _causes(item)]


async def run_job(db, analysis_id: int, model_url: str, base_url: str, model: str,
                  api_key: str, *, hf_token: str = "", fetch=fetcher.fetch_model,
                  make_llm=LLM, rea=open_rea,
                  make_placeholders=placeholder.make_placeholders,
                  validate=validator.validate) -> None:
    def set_stage(stage: str, note: str) -> None:
        db.update(analysis_id, stage=stage, stage_note=note)

    try:
        db.update(analysis_id, status="running", stage="fetch",
                  stage_note="Fetching Hugging Face metadata & files")
        data = await asyncio.to_thread(fetch, model_url, token=hf_token) if hf_token else await asyncio.to_thread(fetch, model_url)
        db.update(analysis_id, commit_sha=data.sha)
        if not data.weight_files or not data.has_details:
            raise ValueError("This repository lacks the details needed to load a model "
                             "(weights plus a README or config), so it is out of scope")
        check = validate
        if data.remote_code_allowed:
            check = partial(check, remote_code=True)
        sources = "\n".join(data.texts.values())
        if "github.com/" in sources.lower():  # GitHub-only packages it may require
            check = partial(check, sources=sources)
        if len(getattr(data, "tasks", [])) >= 2:
            check = partial(check, expected_tabs=len(data.tasks))
        llm = make_llm(base_url, model, api_key)
        with tempfile.TemporaryDirectory() as tmp:  # removed after every job
            set_stage("placeholder", "Building Range 206 sparse/pickle placeholders")
            if hf_token:
                made = await asyncio.to_thread(
                    make_placeholders, data, Path(tmp), fetcher.file_url, token=hf_token)
            else:
                made = await asyncio.to_thread(
                    make_placeholders, data, Path(tmp), fetcher.file_url)
            try:
                async with rea() as session:
                    result = await agent.run_agent(
                        llm, data, made, session.inspect, check, on_stage=set_stage)
            except Exception as rea_exc:
                err_msg = "; ".join(f"{type(e).__name__}: {e}" for e in _causes(rea_exc))
                log.warning("REA session unavailable (%s); continuing without REA", err_msg)
                async def _no_rea(_path: str) -> tuple[str, bool]:
                    return f"REA unavailable ({err_msg})", False
                result = await agent.run_agent(
                    llm, data, made, _no_rea, check, on_stage=set_stage)
        out = writer.build_outputs(data, result,
                                   {name: h for name, (_, h) in made.items() if h is not None})
        db.update(analysis_id, status="done", stage="done", stage_note="Completed",
                  report_md=out["report.md"],
                  notebook_json=out["app.ipynb"],
                  requirements_txt=out["requirements.txt"],
                  rea_raw=json.dumps(result.rea_runs))
    except Exception as exc:
        message = "; ".join(f"{type(e).__name__}: {e}" for e in _causes(exc))
        if api_key:
            message = message.replace(api_key, "***")
        if hf_token:
            message = message.replace(hf_token, "***")
        log.warning("Analysis %s failed: %s", analysis_id, message)
        if not api_key and not hf_token:  # a traceback could show the key/token
            log.warning("Traceback", exc_info=exc)
        db.update(analysis_id, status="failed", error=message[:2000])
