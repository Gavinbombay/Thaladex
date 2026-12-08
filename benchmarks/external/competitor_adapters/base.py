"""Locked v1.0 MemoryAdapter ABC, RunMetrics schema, and provenance helpers.

Python 3 standard library only (zero external pip dependencies).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
from typing import Any


PROTOCOL_VERSION = "1.0"


@dataclass(frozen=True)
class MemoryTurn:
    """Single normalized conversational turn or document chunk for ingest."""

    turn_id: str
    session_id: str
    speaker: str
    text: str
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalHit:
    """Single retrieved memory record returned by an adapter."""

    turn_id: str
    session_id: str
    text: str
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunMetrics:
    """Locked v1.0 primary and secondary metrics for every competitor run."""

    recall_at_k: dict[int, float]
    judge_acc: float
    tokens_returned: float
    sessions_used: float
    write_llm_calls: int
    memory_vram_mib: float
    peak_rss_mib: float
    ingest_secs: float
    latency_p50_ms: float
    latency_p95_ms: float
    sha256_manifest: dict[str, str] = field(default_factory=dict)
    adapter_name: str = ""
    dataset_name: str = ""
    protocol_version: str = PROTOCOL_VERSION
    query_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["recall_at_k"] = {str(k): v for k, v in self.recall_at_k.items()}
        return data


class MemoryAdapter(ABC):
    """Abstract base class for all locked v1.0 memory benchmark competitors."""

    name: str = "unnamed"
    local_first: bool = True

    @abstractmethod
    def setup(self, workdir: Path, config: dict[str, Any] | None = None) -> None:
        """Initialize fresh isolated state inside workdir."""

    @abstractmethod
    def ingest(self, turns: list[MemoryTurn]) -> dict[str, Any]:
        """Ingest normalized turns and return stats including write_llm_calls."""

    @abstractmethod
    def query(self, question: str, top_k: int = 10) -> list[RetrievalHit]:
        """Retrieve top_k memory hits for a question."""

    def reset(self) -> None:
        """Optional state reset between datasets."""

    def teardown(self) -> None:
        """Clean up sockets, subprocesses, or file handles."""

    def measure_memory_vram_mib(self) -> float:
        """Return discrete GPU VRAM MiB used by the memory path (default 0.0)."""
        return 0.0

    def measure_peak_rss_mib(self) -> float:
        """Return peak RSS in MiB for the memory subsystem (default current process)."""
        return process_peak_rss_mib()


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile helper."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(ordered[int(k)])
    return float(ordered[f] * (c - k) + ordered[c] * (k - f))


def compute_recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Judge-free Recall@k over ground-truth turn or session IDs."""
    if not relevant_ids:
        return 0.0
    top_ids = set(retrieved_ids[:k])
    return len(top_ids.intersection(relevant_ids)) / float(len(relevant_ids))


def estimate_tokens(text: str) -> int:
    """Deterministic whitespace/char token proxy (zero external tokenizer deps)."""
    if not text:
        return 0
    words = len(text.split())
    char_est = math.ceil(len(text) / 4.0)
    return max(words, char_est)


def process_peak_rss_mib() -> float:
    """Return current process peak RSS in MiB (Linux KiB, macOS bytes)."""
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru_maxrss) / (1024.0 * 1024.0)
    return float(ru_maxrss) / 1024.0


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_sha256_manifest(artifact_paths: list[Path], manifest_path: Path | None = None) -> dict[str, str]:
    """Compute SHA-256 digests for artifact files and optionally write manifest JSON."""
    manifest: dict[str, str] = {}
    for path in sorted(artifact_paths, key=lambda p: p.name):
        if path.is_file():
            manifest[path.name] = sha256_file(path)
    if manifest_path is not None:
        payload = {
            "protocol_version": PROTOCOL_VERSION,
            "files": manifest,
        }
        manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
