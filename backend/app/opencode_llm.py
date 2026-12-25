"""Use the OpenCode installed on this computer as the LLM.

Each turn runs `opencode run` in an empty temporary folder. OpenCode may only read
the request files there (1.x) or use no tool at all (2.x). It has no OpenAI-style
tool calling on the command line, so the model is asked to answer with one JSON
object naming the tool.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .llm import LLMError

AGENT = "model-inspector"
TIMEOUT = 300
# OpenCode 1.x gets the prompt as attached files, with everything denied except reading them
MESSAGE = ("The request files are attached to this message. Follow the instructions "
           "in them, in order, without calling any tool.")
PERMISSIONS = {"*": "deny", "read": {"*": "deny", "*request.md": "allow"}}
# Kept small so that OpenCode does not cut an attached file short
MAX_LINE = 1_800
MAX_PART_LINES = 1_800
MAX_PART_BYTES = 45_000
# Refusals that waiting will not fix. OpenCode can keep running after them.
REFUSALS = re.compile(r"usage limit reached|balance is empty|free tier can only", re.I)
# The model name reaches a command line (a .cmd file on Windows), so keep it strict.
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._:-]*)+")

PROTOCOL = """You are the language model inside another program. You have no tools of your
own here: do not try to read files, run commands or browse.
The program offers the tools listed below. To use one, reply with exactly one JSON
object and nothing else:
{"tool": "<name>", "arguments": {...}}
The program runs it and shows you the result in the next turn."""


def config_for(major: int) -> tuple[str, dict]:
    """(file name, config) that denies every tool, for this OpenCode major version."""
    if major >= 2:
        deny = [{"action": "*", "resource": "*", "effect": "deny"}]
        return "opencode.jsonc", {"permissions": deny, "agents": {AGENT: {
            "mode": "primary", "permissions": deny}}}
    deny = {"*": "deny"}
    return "opencode.json", {"permission": deny, "agent": {AGENT: {
        "mode": "primary", "permission": deny}}}


def find_opencode() -> str:
    path = os.environ.get("OPENCODE_BIN") or shutil.which("opencode")
    if not path:
        raise LLMError("opencode command not found. Install the OpenCode CLI "
                       "or set OPENCODE_BIN to its path.")
    return path


def find_refusal(log: str) -> str | None:
    """The log line where the chosen model was refused, if there is one."""
    for line in log.splitlines():
        # small=true is OpenCode naming the session with another model: harmless
        if "level=ERROR" in line and "small=true" not in line and REFUSALS.search(line):
            return line.partition("error.error=")[2] or line
    return None


def stop(process: subprocess.Popen) -> None:
    if os.name == "nt":  # the .cmd wrapper has child processes
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)],
                       capture_output=True)
    process.kill()


def run_process(command: list, cwd: str, text: str, env: dict) -> tuple[int, str, str]:
    # stderr goes to a file so the log can be read while OpenCode is still running
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        log = Path(folder) / "stderr.log"
        with open(log, "wb") as sink:
            process = subprocess.Popen(
                command, cwd=cwd, env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=sink, text=True,
                encoding="utf-8", errors="replace")
            outputs = []
            # communicate() runs in a thread so this one can watch the log
            talk = threading.Thread(
                target=lambda: outputs.append(process.communicate(text)[0]),
                daemon=True)
            talk.start()
            end = time.monotonic() + TIMEOUT
            while True:
                talk.join(1)
                if not talk.is_alive():
                    break
                refusal = find_refusal(log.read_text("utf-8", errors="replace"))
                if refusal:
                    stop(process)
                    talk.join(10)
                    raise LLMError(f"OpenCode refused the request: {refusal[:500]}")
                if time.monotonic() > end:
                    stop(process)
                    talk.join(10)
                    raise LLMError(f"OpenCode did not answer within {TIMEOUT} seconds")
        err = log.read_text("utf-8", errors="replace")
    return process.returncode, "".join(outputs), err


def harmless(part: dict) -> bool:
    """A tool event where nothing ran, or only our own request file was read."""
    tool, state = part.get("tool"), part.get("state") or {}
    if tool == "invalid" or state.get("status") == "error":  # unknown or denied
        return True
    path = str((state.get("input") or {}).get("filePath", ""))
    return tool == "read" and path.endswith("-request.md")


def read_events(output: str) -> str:
    """Join the answer text from `--format json`. Refuse any other tool use."""
    texts = []
    for line in output.splitlines():
        try:
            event = json.loads(line)
            kind = event["type"]
        except (ValueError, KeyError, TypeError):
            continue
        if kind == "tool_use":
            part = event.get("part") or {}
            if not harmless(part):
                raise LLMError("OpenCode tried to use one of its own tools "
                               f"({part.get('tool')}), so the job was stopped")
        if kind == "error":
            raise LLMError(f"OpenCode error: {json.dumps(event.get('error', event))[:500]}")
        if kind == "text":
            texts.append(str(event.get("part", {}).get("text", "")))
    return "\n".join(texts).strip()


def find_call(text: str) -> tuple[str, dict] | None:
    """First JSON object in the reply that has a tool name and arguments."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if not isinstance(value, dict):
            continue
        name = value.get("tool") or value.get("name")
        args = value.get("arguments") if "arguments" in value else value.get("args")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        if isinstance(name, str) and isinstance(args, dict):
            return name, args
    return None


def split_prompt(prompt: str) -> list[str]:
    """Cut the prompt into parts with short lines, each small enough to attach."""
    parts, lines, size = [], [], 0
    for line in prompt.split("\n"):
        for start in range(0, max(len(line), 1), MAX_LINE):
            piece = line[start:start + MAX_LINE]
            length = len(piece.encode("utf-8")) + 1
            if lines and (len(lines) >= MAX_PART_LINES or size + length > MAX_PART_BYTES):
                parts.append("\n".join(lines))
                lines, size = [], 0
            lines.append(piece)
            size += length
    parts.append("\n".join(lines))
    return parts


def build_prompt(messages: list, tools: list) -> str:
    parts = [PROTOCOL, "## Tools",
             json.dumps([t["function"] for t in tools])]
    for message in messages:
        body = message.get("content") or ""
        for call in message.get("tool_calls", []):
            body += f"\ncalled {call['function']['name']} {call['function']['arguments']}"
        label = {"system": "Instructions", "user": "Task", "assistant": "You",
                 "tool": "Tool result"}[message["role"]]
        parts.append(f"## {label}\n{body.strip()}")
    parts.append("## Your reply\nOne JSON object only.")
    return "\n\n".join(parts)


class OpenCodeLLM:
    def __init__(self, model: str, executable: str | None = None, run=run_process):
        if not MODEL_NAME.fullmatch(model):
            raise LLMError("Model must look like provider/model, "
                           "as printed by `opencode models`")
        self.model = model
        self.executable = executable or find_opencode()
        self.run = run
        self.turns = 0
        self.major = self._version()

    @classmethod
    def from_settings(cls, base_url: str, model: str, api_key: str):
        """Same signature as llm.LLM. OpenCode keeps its own address and login."""
        return cls(model)

    def _version(self) -> int:
        code, out, err = self.run([self.executable, "--version"], None, "", None)
        match = re.search(r"(\d+)\.\d+\.\d+", out)
        if code or not match:
            raise LLMError(f"Could not read the OpenCode version: {(err or out)[:300]}")
        return int(match[1])

    def _ask(self, prompt: str) -> str:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            env = dict(os.environ)
            command = [self.executable, "run"]
            if self.major >= 2:
                name, settings = config_for(self.major)
                (Path(folder) / name).write_text(json.dumps(settings), encoding="utf-8")
                # --standalone: a private server that reads our config
                command += ["--model", self.model, "--agent", AGENT,
                            "--format", "json", "--standalone"]
                stdin = prompt
            else:
                env["OPENCODE_PERMISSION"] = json.dumps(PERMISSIONS)
                # Isolate from global MCP servers/plugins so each turn starts fast.
                cfg_path = Path(folder) / "opencode.json"
                cfg_path.write_text(json.dumps({"permission": PERMISSIONS, "mcp": {}}),
                                    encoding="utf-8")
                env["OPENCODE_CONFIG"] = str(cfg_path)
                env["OPENCODE_DISABLE_LSP_DOWNLOAD"] = "true"
                # --print-logs: refusals only show up in the log
                command += [MESSAGE, "--model", self.model, "--format", "json",
                            "--pure", "--print-logs"]
                for number, part in enumerate(split_prompt(prompt), 1):
                    path = Path(folder) / f"{number:02}-request.md"
                    path.write_text(part, encoding="utf-8")
                    command += ["--file", str(path)]
                stdin = ""
            code, out, err = self.run(command, folder, stdin, env)
        text = read_events(out)
        if code or not text:
            raise LLMError(f"OpenCode returned no answer (exit {code}): {err.strip()[-500:]}")
        return text

    def chat(self, messages: list, tools: list) -> dict:
        prompt = build_prompt(messages, tools)
        text = self._ask(prompt)
        found = find_call(text)
        if not found:  # free models often add prose on the first try
            text = self._ask(prompt + "\nYour last answer had no valid JSON object. "
                                      "Reply with the JSON object only.")
            found = find_call(text)
        if not found:
            return {"content": text, "tool_calls": []}
        self.turns += 1
        return {"content": "", "tool_calls": [{
            "id": f"call-{self.turns}", "name": found[0],
            "arguments": json.dumps(found[1])}]}
