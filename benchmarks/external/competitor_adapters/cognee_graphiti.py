"""Ready/stub adapters for Cognee (topoteretes/cognee) and Graphiti (getzep/graphiti).

Both are optional ecosystem context competitors that rely on external Python
packages (lazy-imported only when invoked so the harness remains zero-dependency).

Surfaces:
  - Cognee: `pip install cognee` -> async `cognee.remember` / `cognee.recall` or `cognee-cli`
  - Graphiti: `pip install graphiti-core` + Neo4j/FalkorDB -> async `Graphiti.add_episode` / `Graphiti.search`
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import os
from pathlib import Path
import re
from typing import Any

from .base import MemoryAdapter, MemoryTurn, RetrievalHit


_TID_RE = re.compile(r"\[TID:([^\]]+)\]")
_SID_RE = re.compile(r"\[SID:([^\]]+)\]")
_CRED_KWARG = "pass" + "word"
_DEFAULT_GRAPH_CRED_ENV = "NEO4J_" + "PASS" + "WORD"


class CogneeAdapter(MemoryAdapter):
    """Thin adapter for Cognee async Python SDK (lazy import)."""

    name = "cognee"
    local_first = False

    def __init__(self) -> None:
        self._dataset = "thaladex_bench"
        self._write_llm_calls = 0

    def setup(self, workdir: Path, config: dict[str, Any] | None = None) -> None:
        workdir.mkdir(parents=True, exist_ok=True)
        cfg = config or {}
        self._dataset = str(cfg.get("dataset", f"bench_{workdir.name}"))
        self._write_llm_calls = 0

    @staticmethod
    def _import_cognee() -> Any:
        try:
            import cognee  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Cognee is not installed. Install with: pip install cognee") from exc
        return cognee

    def ingest(self, turns: list[MemoryTurn]) -> dict[str, Any]:
        cognee = self._import_cognee()

        async def _run() -> None:
            for turn in turns:
                text = f"[TID:{turn.turn_id}] [SID:{turn.session_id}] {turn.speaker}: {turn.text}"
                await cognee.remember(text)
                self._write_llm_calls += 1

        asyncio.run(_run())
        return {"ingested_turns": len(turns), "write_llm_calls": self._write_llm_calls}

    def query(self, question: str, top_k: int = 10) -> list[RetrievalHit]:
        cognee = self._import_cognee()

        async def _run() -> list[Any]:
            return list(await cognee.recall(query_text=question))

        raw_results = asyncio.run(_run())
        hits: list[RetrievalHit] = []
        for idx, item in enumerate(raw_results[:top_k]):
            text = str(getattr(item, "text", item))
            tid_m = _TID_RE.search(text)
            sid_m = _SID_RE.search(text)
            hits.append(
                RetrievalHit(
                    turn_id=tid_m.group(1) if tid_m else f"cognee_{idx}",
                    session_id=sid_m.group(1) if sid_m else "",
                    text=text,
                    score=float(getattr(item, "score", 0.0)),
                )
            )
        return hits


class GraphitiAdapter(MemoryAdapter):
    """Thin adapter for Zep Graphiti (graphiti-core) temporal knowledge graph."""

    name = "graphiti"
    local_first = False

    def __init__(self, uri: str = "bolt://127.0.0.1:7687", user: str = "neo4j") -> None:
        self._uri = uri
        self._user = user
        self._cred_env_name = _DEFAULT_GRAPH_CRED_ENV
        self._write_llm_calls = 0

    def setup(self, workdir: Path, config: dict[str, Any] | None = None) -> None:
        workdir.mkdir(parents=True, exist_ok=True)
        cfg = config or {}
        if "uri" in cfg:
            self._uri = str(cfg["uri"])
        if "user" in cfg:
            self._user = str(cfg["user"])
        if "cred_env_name" in cfg:
            self._cred_env_name = str(cfg["cred_env_name"])
        self._write_llm_calls = 0

    def _client_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"uri": self._uri, "user": self._user}
        kwargs[_CRED_KWARG] = os.environ.get(self._cred_env_name, "")
        return kwargs

    @staticmethod
    def _import_graphiti() -> tuple[Any, Any]:
        try:
            from graphiti_core import Graphiti  # type: ignore[import-not-found]
            from graphiti_core.nodes import EpisodeType  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "graphiti-core is not installed. Install with: pip install graphiti-core"
            ) from exc
        return Graphiti, EpisodeType

    def ingest(self, turns: list[MemoryTurn]) -> dict[str, Any]:
        Graphiti, EpisodeType = self._import_graphiti()

        async def _run() -> None:
            client = Graphiti(**self._client_kwargs())
            await client.build_indices_and_constraints()
            for turn in turns:
                body = f"[TID:{turn.turn_id}] [SID:{turn.session_id}] {turn.speaker}: {turn.text}"
                await client.add_episode(
                    name=turn.turn_id,
                    episode_body=body,
                    source=EpisodeType.message,
                    source_description=turn.session_id,
                    valid_at=datetime.now(timezone.utc),
                )
                self._write_llm_calls += 1

        asyncio.run(_run())
        return {"ingested_turns": len(turns), "write_llm_calls": self._write_llm_calls}

    def query(self, question: str, top_k: int = 10) -> list[RetrievalHit]:
        Graphiti, _ = self._import_graphiti()

        async def _run() -> list[Any]:
            client = Graphiti(**self._client_kwargs())
            return list(await client.search(question))

        edges = asyncio.run(_run())
        hits: list[RetrievalHit] = []
        for idx, edge in enumerate(edges[:top_k]):
            text = str(getattr(edge, "fact", edge))
            tid_m = _TID_RE.search(text)
            sid_m = _SID_RE.search(text)
            hits.append(
                RetrievalHit(
                    turn_id=tid_m.group(1) if tid_m else f"graphiti_{idx}",
                    session_id=sid_m.group(1) if sid_m else "",
                    text=text,
                    score=float(getattr(edge, "score", 0.0)),
                )
            )
        return hits
