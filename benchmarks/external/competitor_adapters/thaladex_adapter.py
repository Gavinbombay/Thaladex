"""Reference adapter for Thaladex Memory HTTP/CLI surface.

Talks to a running thaladex-memory HTTP daemon via Python stdlib http.client:
  - POST /v1/memory/episodes
  - POST /v1/memory/ingest/batch
  - POST /v1/search

Zero external Python dependencies.
"""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import re
from typing import Any
import urllib.parse

from .base import MemoryAdapter, MemoryTurn, RetrievalHit


_TURN_TAG_RE = re.compile(r"\[TID:([^\]]+)\]")
_SID_TAG_RE = re.compile(r"\[SID:([^\]]+)\]")


class ThaladexAdapter(MemoryAdapter):
    """Reference adapter calling Thaladex HTTP API (0 write LLM calls, 0 B discrete VRAM)."""

    name = "thaladex"
    local_first = True

    def __init__(self, base_url: str = "http://127.0.0.1:7700") -> None:
        self._base_url = base_url.rstrip("/")
        self._layer = "episodic"
        self._corpus = "bench_v1"
        self._timeout = 120.0

    def setup(self, workdir: Path, config: dict[str, Any] | None = None) -> None:
        workdir.mkdir(parents=True, exist_ok=True)
        cfg = config or {}
        if "base_url" in cfg:
            self._base_url = str(cfg["base_url"]).rstrip("/")
        self._layer = str(cfg.get("layer", "episodic"))
        self._corpus = str(cfg.get("corpus", f"bench_{workdir.name}"))
        self._timeout = float(cfg.get("timeout_secs", 120.0))

    def _http_json(self, method: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        parsed = urllib.parse.urlparse(self._base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(host, port, timeout=self._timeout)
        try:
            body = json.dumps(payload).encode("utf-8")
            conn.request(
                method,
                path,
                body=body,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status not in (200, 201):
                raise RuntimeError(f"Thaladex {method} {path} failed: HTTP {resp.status}: {raw[:300]}")
            return json.loads(raw) if raw else {}
        finally:
            conn.close()

    def ingest(self, turns: list[MemoryTurn]) -> dict[str, Any]:
        sessions: dict[str, list[MemoryTurn]] = {}
        for turn in turns:
            sessions.setdefault(turn.session_id, []).append(turn)

        episode_ids: dict[str, int] = {}
        for session_id, session_turns in sessions.items():
            ts = session_turns[0].timestamp if session_turns else ""
            ep = self._http_json(
                "POST",
                "/v1/memory/episodes",
                {
                    "layer": self._layer,
                    "corpus": self._corpus,
                    "title": f"[SID:{session_id}] Session ({ts})",
                    "content": f"Session [SID:{session_id}] with {len(session_turns)} turns.",
                    "source": f"bench:{session_id}",
                },
            )
            episode_ids[session_id] = int(ep["id"])

        for pos in range(0, len(turns), 100):
            batch = turns[pos : pos + 100]
            fact_items = [
                {
                    "episode_id": episode_ids[t.session_id],
                    "statement": f"[TID:{t.turn_id}] [SID:{t.session_id}] {t.speaker}: {t.text}",
                    "confidence": 0.95,
                    "valid_from": t.timestamp or None,
                    "subject": t.speaker,
                    "predicate": "dialogue_turn",
                    "object": t.session_id,
                    "auto_supersede": False,
                }
                for t in batch
            ]
            self._http_json("POST", "/v1/memory/ingest/batch", {"facts": fact_items})

        return {
            "ingested_turns": len(turns),
            "sessions": len(sessions),
            "write_llm_calls": 0,
        }

    def query(self, question: str, top_k: int = 10) -> list[RetrievalHit]:
        data = self._http_json(
            "POST",
            "/v1/search",
            {
                "query": question,
                "layer": self._layer,
                "corpus": self._corpus,
                "limit": max(top_k * 2, 20),
            },
        )
        hits: list[RetrievalHit] = []
        for rec in data.get("memory_records", []):
            if rec.get("record_type") != "fact":
                continue
            excerpt = str(rec.get("excerpt", ""))
            tid_match = _TURN_TAG_RE.search(excerpt)
            sid_match = _SID_TAG_RE.search(excerpt)
            turn_id = tid_match.group(1) if tid_match else str(rec.get("id", ""))
            session_id = sid_match.group(1) if sid_match else ""
            hits.append(
                RetrievalHit(
                    turn_id=turn_id,
                    session_id=session_id,
                    text=excerpt,
                    score=float(rec.get("score", 0.0)),
                    metadata={"title": rec.get("title", "")},
                )
            )
            if len(hits) >= top_k:
                break
        return hits
