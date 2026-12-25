"""Test: call OpenCode the way Model-To-Gradio does (default agent, prompt in a file).

Run from the backend folder:  python -m scripts.try_default_agent provider/model
"""
import json
import os
import sys
import tempfile
from pathlib import Path

from app.agent import TOOLS
from app.opencode_llm import (build_prompt, find_call, find_opencode, read_events,
                              run_process)

MESSAGE = "Read the attached request file and follow the instructions in it."
# Everything is denied except reading the request file
PERMISSIONS = {"*": "deny", "read": {"*": "deny", "*request.md": "allow"}}


def main() -> None:
    prompt = build_prompt([{"role": "user", "content":
                            "Call read_file for the file named probe-7319.txt"}], TOOLS)
    env = dict(os.environ, OPENCODE_PERMISSION=json.dumps(PERMISSIONS))
    with tempfile.TemporaryDirectory() as folder:
        request = Path(folder) / "request.md"
        request.write_text(prompt, encoding="utf-8")
        command = [find_opencode(), "run", MESSAGE, "--format", "json", "--print-logs",
                   "--model", sys.argv[1], "--file", str(request)]
        _, out, _ = run_process(command, folder, "", env)
    text = read_events(out)
    print(text)
    found = find_call(text)
    ok = bool(found) and "probe-7319" in json.dumps(found[1])
    print("\nRESULT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
