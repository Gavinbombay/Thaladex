"""Ready/stub adapter for OmniMem (richarvey/OmniMem).

Surface:
  - Single Rust binary backed by SQLite + local ONNX Runtime (all-MiniLM-L6-v2)
  - Background server: `omnimem serve`
  - MCP streamable HTTP endpoint: http://127.0.0.1:8765/mcp
  - Core MCP tools: `remember`, `remember_document`, `recall`
"""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import re
from typing import Any
import urllib.parse

from .base import MemoryAdapter, MemoryTurn, RetrievalHit


_TID_RE = re.compile(r"\[TID:([^\]]+)\]")
_SID_RE = re.compile(r"\[SID:([^\]]+)\]")


class OmniMemAdapter(MemoryAdapter):
    """Thin MCP-over-HTTP adapter for OmniMem (0 write LLM calls by default)."""

    name = "omnimem"
    local_first = True

    def __init__(self, mcp_url: str = "http://127.0.0.1:8765/mcp") -> None:
        self._mcp_url = mcp_url
        self._project = "thaladex_bench"
        self._namespace = "episodic"
        self._rpc_id = 0
        self._timeout = 60.0

    def setup(self, workdir: Path, config: dict[str, Any] | None = None) -> None:
        workdir.mkdir(parents=True, exist_ok=True)
        cfg = config or {}
        if "mcp_url" in cfg:
            self._mcp_url = str(cfg["mcp_url"])
        self._project = str(cfg.get("project", f"bench_{workdir.name}"))
        self._namespace = str(cfg.get("namespace", "episodic"))
        self._timeout = float(cfg.get("timeout_secs", 60.0))

    def _mcp_call(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self._rpc_id += 1
        parsed = urllib.parse.urlparse(self._mcp_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8765
        path = parsed.path or "/mcp"
        payload = {
            "jsonrpc": "2.0",
            "id": self._rpc_id,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
        conn = http.client.HTTPConnection(host, port, timeout=self._timeout)
        try:
            conn.request(
                "POST",
                path,
                body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(
                    f"OmniMem MCP call {tool_name} failed: HTTP {resp.status}: {raw[:300]}"
                )
            return json.loads(raw) if raw else {}
        finally:
            conn.close()

    def ingest(self, turns: list[MemoryTurn]) -> dict[str, Any]:
        for turn in turns:
            content = f"[TID:{turn.turn_id}] [SID:{turn.session_id}] {turn.speaker}: {turn.text}"
            self._mcp_call(
                "remember",
                {
                    "content": content,
                    "project": self._project,
                    "namespace": self._namespace,
                    "tags": [turn.session_id, turn.speaker],
                },
            )
        return {"ingested_turns": len(turns), "write_llm_calls": 0}

    def query(self, question: str, top_k: int = 10) -> list[RetrievalHit]:
        res = self._mcp_call(
            "recall",
            {
                "query": question,
                "top_k": top_k,
                "namespaces": [self._namespace],
                "expand_queries": False,
            },
        )
        items = res.get("result", {}).get("content", [])
        hits: list[RetrievalHit] = []
        for idx, item in enumerate(items[:top_k]):
            text = str(item.get("text", item)) if isinstance(item, dict) else str(item)
            tid_m = _TID_RE.search(text)
            sid_m = _SID_RE.search(text)
            hits.append(
                RetrievalHit(
                    turn_id=tid_m.group(1) if tid_m else f"omnimem_{idx}",
                    session_id=sid_m.group(1) if sid_m else "",
                    text=text,
                    score=float(item.get("score", 0.0)) if isinstance(item, dict) else 0.0,
                )
            )
        return hits
