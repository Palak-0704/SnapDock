import asyncio
from types import SimpleNamespace as NS

import pytest

from app import config
from app.agent import AgentError, run_agent
from app.llm import LLM, LLMError
from fakes import GOOD, PLACEHOLDERS, FakeLLM, call, inspect_ok, model_data


def run(llm, inspect=inspect_ok, validate=lambda c, r: []):
    return asyncio.run(run_agent(llm, model_data(), PLACEHOLDERS, inspect, validate))


INSPECT = call("inspect_model", {"file": "model.safetensors"})


def test_normal_path():
    llm = FakeLLM(call("read_file", {"name": "README.md"}), INSPECT,
                  call("submit_result", GOOD))
    result = run(llm)
    assert result.rea_runs[0]["ok"] and result.requirements == GOOD["requirements"]
    assert llm.seen[1].startswith("UNTRUSTED FILE CONTENT")


def test_early_submit_is_rejected():
    llm = FakeLLM(call("submit_result", GOOD), INSPECT, call("submit_result", GOOD))
    assert run(llm).rea_runs
    assert "inspect_model first" in llm.seen[1]


def test_bad_tool_input_is_reported_back():
    llm = FakeLLM(call("delete_all"), call("read_file", "not json"),
                  call("read_file", {"name": "../../secret"}), INSPECT,
                  call("submit_result", {"report": 1}), call("submit_result", GOOD))
    run(llm)
    assert "unknown tool" in llm.seen[1] and "JSON" in llm.seen[2]
    assert "no such readable" in llm.seen[3] and "report must" in llm.seen[5]


def test_rea_crash_is_recorded():
    async def boom(path):
        raise RuntimeError("down")
    assert run(FakeLLM(INSPECT, call("submit_result", GOOD)), boom).rea_runs[0]["ok"] is False


def test_rea_output_truncated_for_llm_only(monkeypatch):
    monkeypatch.setattr(config, "MAX_REA_LLM_CHARS", 20)
    async def big(path):
        return "A" * 100, True
    llm = FakeLLM(INSPECT, call("submit_result", GOOD))
    result = run(llm, big)
    assert len(result.rea_runs[0]["output"]) == 100
    assert "truncated for LLM" in llm.seen[1]


def test_normalises_cell_type_and_list_source():
    quirky = {
        "report": "Looks good.",
        "notebook_cells": [{"cell_type": "code", "source": ["print(MODEL_ID, ", "REVISION)"]}],
        "requirements": [" gradio ", ""],
    }
    result = run(FakeLLM(INSPECT, call("submit_result", quirky)))
    assert result.cells == [{"type": "code", "source": "print(MODEL_ID, REVISION)"}]
    assert result.requirements == ["gradio"]


def test_step_limit():
    llm = FakeLLM(call("read_file", {"name": "README.md"}))
    with pytest.raises(AgentError, match="steps"):
        run(llm)
    assert len(llm.seen) == config.MAX_STEPS


def test_fix_limit():
    llm = FakeLLM(INSPECT, call("submit_result", GOOD))
    with pytest.raises(AgentError, match="still invalid"):
        run(llm, validate=lambda c, r: ["bad cell"])
    assert len(llm.seen) == 1 + config.MAX_FIXES + 1


def test_llm_without_tools():
    with pytest.raises(LLMError, match="tool calling"):
        run(FakeLLM({"content": "hello", "tool_calls": []}))


def test_llm_client_normalises_reply():
    tool = NS(id="1", function=NS(name="read_file", arguments=None))
    reply = NS(choices=[NS(message=NS(content=None, tool_calls=[tool]))])
    client = NS(chat=NS(completions=NS(create=lambda **k: reply)))
    out = LLM("u", "m", "k", client=client).chat([], [])
    assert out == {"content": "", "tool_calls": [
        {"id": "1", "name": "read_file", "arguments": "{}"}]}


def test_preserves_raw_message_for_thought_signature():
    raw = {"role": "assistant", "tool_calls": [{
        "id": "1", "type": "function",
        "function": {"name": "inspect_model", "arguments": '{"file":"model.safetensors"}'},
        "extra_content": {"google": {"thought_signature": "sig123"}},
    }]}
    seen_msgs = []
    class SigLLM:
        def __init__(self):
            self.n = 0
        def chat(self, messages, tools):
            seen_msgs.append(list(messages))
            self.n += 1
            if self.n == 1:
                return {"content": "", "tool_calls": [{"id": "1", "name": "inspect_model",
                        "arguments": '{"file":"model.safetensors"}'}], "raw_message": raw}
            return call("submit_result", GOOD)
    run(SigLLM())
    assert seen_msgs[1][2] == raw
