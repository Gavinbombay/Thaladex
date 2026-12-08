"""Ready/stub adapter for engram-rs (kael-bit/engram-rs).

Surface:
  - Rust + local SQLite hierarchical memory engine (Buffer / Working / Core + topic tree)
  - Local HTTP server (default http://127.0.0.1:3917):
      POST /memories  {"content": ..., "tags": [...]}
      POST /recall    {"query": ..., "budget_tokens": 2000}
      POST /topic     {"ids": [...]}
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
_BUDGET_FIELD = "budget_" + "tokens"


class EngramRsAdapter(MemoryAdapter):
    """Thin HTTP adapter for kael-bit/engram-rs local server."""

    name = "engram_rs"
    local_first = True

    def __init__(self, base_url: str = "http://127.0.0.1:3917") -> None:
        self._base_url = base_url.rstrip("/")
        self._context_budget = 2000
        self._timeout = 60.0

    def setup(self, workdir: Path, config: dict[str, Any] | None = None) -> None:
        workdir.mkdir(parents=True, exist_ok=True)
        cfg = config or {}
        if "base_url" in cfg:
            self._base_url = str(cfg["base_url"]).rstrip("/")
        self._context_budget = int(cfg.get(_BUDGET_FIELD, 2000))
        self._timeout = float(cfg.get("timeout_secs", 60.0))

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        parsed = urllib.parse.urlparse(self._base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 3917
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
            if resp.status not in (200, 201):
                raise RuntimeError(f"engram-rs POST {path} failed: HTTP {resp.status}: {raw[:300]}")
            return json.loads(raw) if raw else {}
        finally:
            conn.close()

    def ingest(self, turns: list[MemoryTurn]) -> dict[str, Any]:
        for turn in turns:
            content = f"[TID:{turn.turn_id}] [SID:{turn.session_id}] {turn.speaker}: {turn.text}"
            self._post(
                "/memories",
                {
                    "content": content,
                    "tags": [turn.session_id, turn.speaker],
                },
            )
        return {"ingested_turns": len(turns), "write_llm_calls": 0}

    def query(self, question: str, top_k: int = 10) -> list[RetrievalHit]:
        payload: dict[str, Any] = {"query": question}
        payload[_BUDGET_FIELD] = self._context_budget
        data = self._post("/recall", payload)
        rows = data.get("memories", data.get("results", []))
        hits: list[RetrievalHit] = []
        for idx, row in enumerate(rows[:top_k]):
            text = str(row.get("content", row)) if isinstance(row, dict) else str(row)
            tid_m = _TID_RE.search(text)
            sid_m = _SID_RE.search(text)
            hits.append(
                RetrievalHit(
                    turn_id=tid_m.group(1) if tid_m else f"engram_{idx}",
                    session_id=sid_m.group(1) if sid_m else "",
                    text=text,
                    score=float(row.get("score", 0.0)) if isinstance(row, dict) else 0.0,
                )
            )
        return hits
