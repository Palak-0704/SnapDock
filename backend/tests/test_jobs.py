import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS

from app.db import Database
from app.jobs import run_job
from fakes import GOOD, PLACEHOLDERS, FakeLLM, call, inspect_ok, model_data

HEADER = b'{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}'


@asynccontextmanager
async def fake_rea():
    yield NS(inspect=inspect_ok)


def run(tmp_path, data, make_llm):
    db = Database(tmp_path / "t.db")
    job = db.create("org/name", "m")
    made = {name: (path, HEADER) for name, (path, _) in PLACEHOLDERS.items()}
    asyncio.run(run_job(
        db, job, "org/name", "http://x", "m", "sk-secret",
        fetch=lambda url: data, make_llm=make_llm, rea=fake_rea,
        make_placeholders=lambda *a: made, validate=lambda c, r: []))
    return db, job


def llm(*args):
    return FakeLLM(call("inspect_model", {"file": "model.safetensors"}),
                   call("submit_result", GOOD))


def test_full_job(tmp_path):
    db, job = run(tmp_path, model_data(), llm)
    row = db.get(job)
    assert row["status"] == "done", row["error"]
    assert row["report_md"] and row["notebook_json"] and row["commit_sha"] == "abc123"
    assert "sk-secret" not in str(row)


def test_key_is_scrubbed(tmp_path):
    def broken(*a):
        raise RuntimeError("bad key sk-secret")
    db, job = run(tmp_path, model_data(), broken)
    assert db.get(job)["status"] == "failed"
    assert "sk-secret" not in db.get(job)["error"]


def test_out_of_scope_and_restart(tmp_path):
    data = model_data()
    data.safetensors, data.files = [], ["README.md"]
    db, job = run(tmp_path, data, llm)
    assert "out of scope" in db.get(job)["error"]
    other = db.create("a/b", "m")
    db.fail_unfinished()
    assert db.get(other)["status"] == "failed"


def test_model_without_safetensors(tmp_path):
    data = model_data()
    data.safetensors, data.files = [], ["README.md", "model.gguf"]
    db = Database(tmp_path / "t.db")
    job = db.create("org/name", "m")
    asyncio.run(run_job(
        db, job, "org/name", "http://x", "m", "",
        fetch=lambda url: data, rea=fake_rea, make_placeholders=lambda *a: {},
        make_llm=lambda *a: FakeLLM(call("submit_result", GOOD)),
        validate=lambda c, r: []))
    row = db.get(job)
    assert row["status"] == "done", row["error"]
    assert "Unknown" in row["report_md"] and "not inspected" in row["report_md"]
