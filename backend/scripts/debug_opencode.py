"""Run the same OpenCode call as check_opencode, with its output shown live.

Run from the backend folder:  python -m scripts.debug_opencode provider/model
"""
import os
import subprocess
import sys
import time

from app.agent import TOOLS
from app.opencode_llm import OpenCodeLLM, run_process

LIMIT = 120


def show(command: list, cwd: str, text: str, env: dict) -> tuple[int, str, str]:
    if command[-1] == "--version":
        return run_process(command, cwd, text, env)
    command = command + ["--print-logs"]
    print("COMMAND:", subprocess.list2cmdline(command), flush=True)
    start = time.time()
    process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.PIPE,
                               text=True, encoding="utf-8")
    try:
        process.communicate(text, timeout=LIMIT)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)],
                           capture_output=True)
        process.kill()
        process.wait()
        sys.exit(f"\nSTOPPED: no finish after {LIMIT} seconds")
    sys.exit(f"\nFINISHED: exit {process.returncode} "
             f"after {time.time() - start:.0f} seconds")


if __name__ == "__main__":
    llm = OpenCodeLLM(sys.argv[1], run=show)
    llm.chat([{"role": "user", "content":
               "Call read_file for the file named probe-7319.txt"}], TOOLS)
