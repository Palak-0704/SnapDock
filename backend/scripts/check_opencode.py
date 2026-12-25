"""Does your OpenCode work as the LLM?

Run from the backend folder:  python -m scripts.check_opencode provider/model
"""
import subprocess
import sys

from app.agent import TOOLS
from app.opencode_llm import OpenCodeLLM, find_opencode


def main() -> None:
    if len(sys.argv) < 2:
        subprocess.run([find_opencode(), "models"])
        print("\nRun again with one of these model names.")
        return
    llm = OpenCodeLLM(sys.argv[1])
    print("OpenCode major version:", llm.major)
    reply = llm.chat([{"role": "user", "content":
                       "Call read_file for the file named probe-7319.txt"}], TOOLS)
    calls = reply["tool_calls"]
    ok = bool(calls) and "probe-7319" in calls[0]["arguments"]
    print(reply)
    print("\nRESULT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
