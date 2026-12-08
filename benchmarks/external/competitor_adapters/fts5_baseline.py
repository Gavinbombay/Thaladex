"""Working SQLite FTS5 BM25 baseline adapter (zero external dependencies)."""

from __future__ import annotations

from pathlib import Path
import re
import sqlite3
from typing import Any

from .base import MemoryAdapter, MemoryTurn, RetrievalHit


_TOKEN_RE = re.compile(r"[0-9A-Za-z_]+")


def _to_fts_query(question: str) -> str:
    tokens = [tok for tok in _TOKEN_RE.findall(question.lower()) if len(tok) >= 2]
    if not tokens:
        return ""
    deduped = list(dict.fromkeys(tokens))[:32]
    return " OR ".join(f'"{tok}"' for tok in deduped)


class FTS5BaselineAdapter(MemoryAdapter):
    """Deterministic SQLite FTS5 BM25 lexical baseline with 0 write LLM calls."""

    name = "fts5_baseline"
    local_first = True

    def __init__(self) -> None:
        self._conn: sqlite3.Connection | None = None
        self._db_path: Path | None = None

    def setup(self, workdir: Path, config: dict[str, Any] | None = None) -> None:
        workdir.mkdir(parents=True, exist_ok=True)
        self._db_path = workdir / "fts5_baseline.sqlite3"
        if self._db_path.exists():
            self._db_path.unlink()
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE turns (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                turn_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                speaker TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                text TEXT NOT NULL
            );
            """
        )
        self._conn.execute(
            """
            CREATE VIRTUAL TABLE turns_fts USING fts5(
                turn_id UNINDEXED,
                session_id UNINDEXED,
                speaker,
                timestamp UNINDEXED,
                text,
                content='turns',
                content_rowid='rowid',
                tokenize='porter unicode61'
            );
            """
        )
        self._conn.commit()

    def ingest(self, turns: list[MemoryTurn]) -> dict[str, Any]:
        if self._conn is None:
            raise RuntimeError("FTS5BaselineAdapter.setup() must be called before ingest()")
        rows = [
            (t.turn_id, t.session_id, t.speaker, t.timestamp, t.text)
            for t in turns
        ]
        with self._conn:
            self._conn.executemany(
                "INSERT INTO turns (turn_id, session_id, speaker, timestamp, text) VALUES (?, ?, ?, ?, ?);",
                rows,
            )
            self._conn.execute(
                """
                INSERT INTO turns_fts (rowid, turn_id, session_id, speaker, timestamp, text)
                SELECT rowid, turn_id, session_id, speaker, timestamp, text FROM turns;
                """
            )
        return {
            "ingested_turns": len(turns),
            "write_llm_calls": 0,
        }

    def query(self, question: str, top_k: int = 10) -> list[RetrievalHit]:
        if self._conn is None:
            raise RuntimeError("FTS5BaselineAdapter.setup() must be called before query()")
        fts_query = _to_fts_query(question)
        if not fts_query:
            return []
        cur = self._conn.execute(
            """
            SELECT t.turn_id, t.session_id, t.speaker, t.timestamp, t.text, bm25(turns_fts) AS rank
            FROM turns_fts
            JOIN turns t ON t.rowid = turns_fts.rowid
            WHERE turns_fts MATCH ?
            ORDER BY rank ASC
            LIMIT ?;
            """,
            (fts_query, top_k),
        )
        hits: list[RetrievalHit] = []
        for turn_id, session_id, speaker, timestamp, text, rank in cur.fetchall():
            score = -float(rank)
            hits.append(
                RetrievalHit(
                    turn_id=str(turn_id),
                    session_id=str(session_id),
                    text=str(text),
                    score=score,
                    metadata={"speaker": speaker, "timestamp": timestamp},
                )
            )
        return hits

    def reset(self) -> None:
        if self._conn is not None:
            with self._conn:
                self._conn.execute("DELETE FROM turns;")
                self._conn.execute("DELETE FROM turns_fts;")

    def teardown(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
