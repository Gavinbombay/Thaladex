"""Locked v1.0 thin adapter harness for local-first memory engine shootouts.

Zero external Python dependencies (Python 3 standard library only).
"""

from .base import (
    MemoryAdapter,
    MemoryTurn,
    RetrievalHit,
    RunMetrics,
    build_sha256_manifest,
    compute_recall_at_k,
    estimate_tokens,
    percentile,
    process_peak_rss_mib,
)
from .fts5_baseline import FTS5BaselineAdapter
from .thaladex_adapter import ThaladexAdapter

__all__ = [
    "FTS5BaselineAdapter",
    "MemoryAdapter",
    "MemoryTurn",
    "RetrievalHit",
    "RunMetrics",
    "ThaladexAdapter",
    "build_sha256_manifest",
    "compute_recall_at_k",
    "estimate_tokens",
    "percentile",
    "process_peak_rss_mib",
]
