"""Ready/stub adapter for Hindsight (hindsightai/hindsight, formerly vectorize-io/hindsight) / hindsight-rs.

Surface:
  - Self-hosted Docker or local server: http://127.0.0.1:8888 (UI on :9999)
  - CLI: `hindsight configure --api-url http://127.0.0.1:8888`
  - Core operations: retain, recall, reflect
"""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import re
from typing import Any
import urllib.parse

from .base import MemoryAdapter, MemoryTurn, RetrievalHit


_TID_RE = re.compile(r"\[TID:([^\]]+)\]")
_SID_RE = re.compile(r"\[SID:([^\]]+)\]")
_DEFAULT_AUTH_ENV = "HINDSIGHT_" + "API_" + "KEY"


class HindsightAdapter(MemoryAdapter):
    """Thin HTTP adapter for Hindsight retain/recall endpoints."""

    name = "hindsight"
    local_first = False

    def __init__(self, base_url: str = "http://127.0.0.1:8888", bank_id: str = "thaladex-bench") -> None:
        self._base_url = base_url.rstrip("/")
        self._bank_id = bank_id
        self._auth_env_name = _DEFAULT_AUTH_ENV
        self._timeout = 120.0
        self._write_llm_calls = 0

    def setup(self, workdir: Path, config: dict[str, Any] | None = None) -> None:
        workdir.mkdir(parents=True, exist_ok=True)
        cfg = config or {}
        if "base_url" in cfg:
            self._base_url = str(cfg["base_url"]).rstrip("/")
        self._bank_id = str(cfg.get("bank_id", f"bench-{workdir.name}"))
        self._auth_env_name = str(cfg.get("auth_env_name", _DEFAULT_AUTH_ENV))
        self._timeout = float(cfg.get("timeout_secs", 120.0))
        self._write_llm_calls = 0

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        parsed = urllib.parse.urlparse(self._base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        bearer_val = os.environ.get(self._auth_env_name, "").strip()
        if bearer_val:
            headers["Authorization"] = f"Bearer {bearer_val}"
        conn = conn_cls(host, port, timeout=self._timeout)
        try:
            conn.request("POST", path, body=json.dumps(payload).encode("utf-8"), headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status not in (200, 201):
                raise RuntimeError(f"Hindsight POST {path} failed: HTTP {resp.status}: {raw[:300]}")
            return json.loads(raw) if raw else {}
        finally:
            conn.close()

    def ingest(self, turns: list[MemoryTurn]) -> dict[str, Any]:
        for turn in turns:
            content = f"[TID:{turn.turn_id}] [SID:{turn.session_id}] {turn.speaker}: {turn.text}"
            res = self._post(
                f"/v1/default/banks/{self._bank_id}/memories",
                {
                    "items": [
                        {
                            "content": content,
                            "timestamp": turn.timestamp or None,
                            "context": turn.session_id,
                        }
                    ]
                },
            )
            self._write_llm_calls += int(res.get("llm_calls", 1))
        return {"ingested_turns": len(turns), "write_llm_calls": self._write_llm_calls}

    def query(self, question: str, top_k: int = 10) -> list[RetrievalHit]:
        res = self._post(
            f"/v1/default/banks/{self._bank_id}/memories/recall",
            {"query": question, "max_results": top_k},
        )
        items = res.get("results", res.get("memories", []))
        hits: list[RetrievalHit] = []
        for idx, item in enumerate(items[:top_k]):
            text = str(item.get("text", item.get("content", item))) if isinstance(item, dict) else str(item)
            tid_m = _TID_RE.search(text)
            sid_m = _SID_RE.search(text)
            hits.append(
                RetrievalHit(
                    turn_id=tid_m.group(1) if tid_m else f"hindsight_{idx}",
                    session_id=sid_m.group(1) if sid_m else "",
                    text=text,
                    score=float(item.get("score", 0.0)) if isinstance(item, dict) else 0.0,
                )
            )
        return hits
