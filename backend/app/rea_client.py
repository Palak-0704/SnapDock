"""REA over MCP. Only inspect_model_artifact (and inspect_analysis_view) are called."""
import json
import os
import shutil
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from . import config

TOOL = "inspect_model_artifact"
VIEW_TOOL = "inspect_analysis_view"
_VIEW_LIMIT = 200


def _evidence_id(text: str) -> str | None:
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    norm = parsed.get("normalized_result") or {}
    return norm.get("parent_evidence_id") or parsed.get("evidence_id")


class Rea:
    def __init__(self, session: ClientSession, tools: set[str] | None = None):
        self.session = session
        self.tools = tools or set()

    async def inspect(self, path: str) -> tuple[str, bool]:
        """Return (text, ok): the summary, then metadata, types and a bounded tensor view."""
        text, ok = await self._call(TOOL, {"path": path, "detail": "summary", "hash": "header"})
        if not ok:
            return text, ok
        parts = [text]
        ev_id = _evidence_id(text)
        use_view = VIEW_TOOL in self.tools and ev_id is not None
        for collection in ("metadata", "types", "tensors"):
            if use_view:
                page, _ = await self._call(VIEW_TOOL, {
                    "source": {"kind": "retained-evidence", "evidence_id": ev_id},
                    "view": {"kind": "model-artifact", "collection": collection,
                             "offset": 0, "limit": _VIEW_LIMIT},
                })
            else:
                page, _ = await self._call(TOOL, {
                    "path": path, "detail": "summary", "hash": "header",
                    "view": {"collection": collection, "offset": 0, "limit": _VIEW_LIMIT},
                })
            parts.append(f"## {collection}\n{page}")
        return "\n\n".join(parts), True

    async def _call(self, name: str, arguments: dict) -> tuple[str, bool]:
        result = await self.session.call_tool(name, arguments)
        text = "\n".join(c.text for c in result.content if c.type == "text")
        # mcp 2.x calls this is_error, 1.x calls it isError
        failed = getattr(result, "is_error", None)
        if failed is None:
            failed = result.isError
        return text, not failed


@asynccontextmanager
async def open_rea():
    direct = shutil.which("rea-agents")
    if direct:
        cmd, args = direct, ["mcp"]
    else:
        npx = shutil.which("npx")
        if not npx:
            raise RuntimeError("npx not found. Install Node.js first.")
        cmd, args = npx, ["-y", config.REA_PACKAGE, "mcp"]
    env = dict(os.environ)
    env.setdefault("NODE_OPTIONS", "--max-old-space-size=256")
    server = StdioServerParameters(command=cmd, args=args, env=env)
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            names = {t.name for t in (await session.list_tools()).tools}
            if TOOL not in names:
                raise RuntimeError(f"{config.REA_PACKAGE} has no {TOOL} tool")
            yield Rea(session, names)
