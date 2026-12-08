"""Ready/stub adapter for Talamus core (ampres-ai/talamus).

Surface:
  - Install: `pipx install "talamus[mcp]"` or `uvx talamus`
  - Local cited Markdown + bitemporal history inside workspace
  - CLI: `talamus setup`, `talamus ingest <dir>`, `talamus ask "<query>"`
  - MCP: stdio server for agent clients
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from .base import MemoryAdapter, MemoryTurn, RetrievalHit


_TID_RE = re.compile(r"\[TID:([^\]]+)\]")
_SID_RE = re.compile(r"\[SID:([^\]]+)\]")


class TalamusAdapter(MemoryAdapter):
    """Thin CLI adapter for ampres-ai/talamus local workspace engine."""

    name = "talamus"
    local_first = True

    def __init__(self, binary: str = "talamus") -> None:
        self._binary = binary
        self._workdir: Path | None = None
        self._notes_dir: Path | None = None

    def setup(self, workdir: Path, config: dict[str, Any] | None = None) -> None:
        workdir.mkdir(parents=True, exist_ok=True)
        cfg = config or {}
        if "binary" in cfg:
            self._binary = str(cfg["binary"])
        self._workdir = workdir
        self._notes_dir = workdir / "notes"
        self._notes_dir.mkdir(parents=True, exist_ok=True)

    def _ensure_binary(self) -> str:
        resolved = shutil.which(self._binary)
        if not resolved:
            raise RuntimeError(
                f"Talamus CLI ({self._binary!r}) not found in PATH. "
                'Install with: pipx install "talamus[mcp]"'
            )
        return resolved

    def ingest(self, turns: list[MemoryTurn]) -> dict[str, Any]:
        if self._workdir is None or self._notes_dir is None:
            raise RuntimeError("TalamusAdapter.setup() must be called before ingest()")
        exe = self._ensure_binary()
        by_session: dict[str, list[MemoryTurn]] = {}
        for turn in turns:
            by_session.setdefault(turn.session_id, []).append(turn)

        for session_id, session_turns in by_session.items():
            safe_name = re.sub(r"[^0-9A-Za-z_.-]+", "_", session_id)
            md_path = self._notes_dir / f"{safe_name}.md"
            lines = [f"# Session {session_id}\n"]
            for t in session_turns:
                lines.append(f"- [TID:{t.turn_id}] [SID:{t.session_id}] ({t.timestamp}) {t.speaker}: {t.text}\n")
            md_path.write_text("".join(lines), encoding="utf-8")

        subprocess.run(
            [exe, "ingest", str(self._notes_dir)],
            cwd=str(self._workdir),
            check=True,
            capture_output=True,
            text=True,
        )
        return {"ingested_turns": len(turns), "sessions": len(by_session), "write_llm_calls": 0}

    def query(self, question: str, top_k: int = 10) -> list[RetrievalHit]:
        if self._workdir is None:
            raise RuntimeError("TalamusAdapter.setup() must be called before query()")
        exe = self._ensure_binary()
        proc = subprocess.run(
            [exe, "ask", question],
            cwd=str(self._workdir),
            check=True,
            capture_output=True,
            text=True,
        )
        text = proc.stdout.strip()
        if not text:
            return []
        hits: list[RetrievalHit] = []
        for idx, block in enumerate([b.strip() for b in text.split("\n\n") if b.strip()][:top_k]):
            tid_m = _TID_RE.search(block)
            sid_m = _SID_RE.search(block)
            hits.append(
                RetrievalHit(
                    turn_id=tid_m.group(1) if tid_m else f"talamus_{idx}",
                    session_id=sid_m.group(1) if sid_m else "",
                    text=block,
                    score=max(0.0, 1.0 - (idx * 0.05)),
                )
            )
        return hits
