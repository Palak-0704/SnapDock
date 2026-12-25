import asyncio
import json
import os
import sys

import pytest
from pydantic import ValidationError

from app.agent import TOOLS, run_agent
from app.llm import LLMError
from app.opencode_llm import OpenCodeLLM, config_for, find_call, split_prompt
from app.settings import LLMSettings
from fakes import GOOD, PLACEHOLDERS, inspect_ok, model_data


def event(kind, text=""):
    return json.dumps({"type": kind, "part": {"text": text}})


def reply(tool, args):
    return event("text", "```json\n" + json.dumps({"tool": tool, "arguments": args}) + "\n```")


class Runner:
    def __init__(self, *outputs, version="1.4.2"):
        self.outputs, self.version, self.calls = list(outputs), version, []

    def __call__(self, command, cwd, text, env):
        if command[1] == "--version":
            return 0, self.version, ""
        files = {n: open(os.path.join(cwd, n), encoding="utf-8").read()
                 for n in sorted(os.listdir(cwd))}
        # 1.x gets the prompt in request files, 2.x on stdin
        prompt = "\n".join(v for n, v in files.items() if n.endswith("request.md"))
        self.calls.append((command, files, prompt or text, env))
        return 0, self.outputs.pop(0), ""


def make(*outputs, **kw):
    runner = Runner(*outputs, **kw)
    return OpenCodeLLM("opencode/some-free", "opencode", runner), runner


def test_full_agent_run():
    llm, runner = make(reply("inspect_model", {"file": "model.safetensors"}),
                       reply("submit_result", GOOD))
    result = asyncio.run(run_agent(llm, model_data(), PLACEHOLDERS, inspect_ok,
                                   lambda c, r: []))
    assert result.rea_runs[0]["ok"]
    assert "tensors: 2" in runner.calls[1][2]


def test_v1_uses_default_agent_and_can_only_read_the_request():
    llm, runner = make(reply("read_file", {"name": "a"}))
    llm.chat([{"role": "user", "content": "go"}], TOOLS)
    command, files, prompt, env = runner.calls[0]
    assert "--agent" not in command and command[-2] == "--file"
    assert "01-request.md" in files and "opencode.json" in files and "go" in prompt
    assert json.loads(env["OPENCODE_PERMISSION"]) == {
        "*": "deny", "read": {"*": "deny", "*request.md": "allow"}}


def test_v2_denies_all_tools():
    llm, runner = make(reply("read_file", {"name": "a"}), version="opencode v2.6.3")
    llm.chat([{"role": "user", "content": "go"}], TOOLS)
    command, files, _, _ = runner.calls[0]
    assert "deny" in files["opencode.jsonc"] and "--standalone" in command


def test_long_prompt_is_split():
    prompt = "\n".join(["x" * 5000, ""] + ["y" * 1000] * 100)
    parts = split_prompt(prompt)
    assert len(parts) > 1
    assert all(len(p.encode()) <= 45_000 for p in parts)
    assert all(len(line) <= 1800 for p in parts for line in p.split("\n"))
    assert "".join(parts).replace("\n", "") == prompt.replace("\n", "")


def test_tool_use_stops_the_job():
    llm, _ = make(event("tool_use") + "\n" + reply("read_file", {}))
    with pytest.raises(LLMError, match="own tools"):
        llm.chat([], TOOLS)


def test_prose_gets_one_retry():
    llm, runner = make(event("text", "Sure!"), reply("read_file", {"name": "a"}))
    assert llm.chat([], TOOLS)["tool_calls"][0]["name"] == "read_file"
    llm, _ = make(event("text", "no"), event("text", "still no"))
    assert llm.chat([], TOOLS) == {"content": "still no", "tool_calls": []}


def test_errors_and_names():
    llm, _ = make(json.dumps({"type": "error", "error": "quota"}))
    with pytest.raises(LLMError, match="quota"):
        llm.chat([], TOOLS)
    with pytest.raises(LLMError):
        OpenCodeLLM("a/b & del x", "opencode", Runner())
    assert find_call('x {"a": 1} {"tool": "t", "arguments": {}}') == ("t", {})
    assert config_for(3)[0] == "opencode.jsonc"


def test_settings():
    assert LLMSettings(provider="opencode", model="opencode/x").base_url == ""
    assert LLMSettings(base_url="http://x", model="m").provider == "openai"
    for bad in ({"model": "m"}, {"provider": "opencode", "model": "nomodel"}):
        with pytest.raises(ValidationError):
            LLMSettings(**bad)


@pytest.mark.skipif(os.name == "nt", reason="uses a shell script as a stand-in")
def test_real_subprocess(tmp_path):
    fake = tmp_path / "opencode"
    line = reply("read_file", {"name": "a"})
    fake.write_text(f"#!{sys.executable}\nimport sys\n"
                    "if '--version' in sys.argv: print('1.0.0'); sys.exit()\n"
                    "assert 'héllo' in open(sys.argv[-1], encoding='utf-8').read()\n"
                    f"print({line!r})\n",
                    encoding="utf-8")
    fake.chmod(0o755)
    llm = OpenCodeLLM("opencode/x", str(fake))
    out = llm.chat([{"role": "user", "content": "héllo"}], TOOLS)
    assert out["tool_calls"][0]["name"] == "read_file"
