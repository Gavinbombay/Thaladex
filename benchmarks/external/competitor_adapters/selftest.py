#!/usr/bin/env python3
"""End-to-end dry-run self-test for the locked v1.0 competitor adapter harness.

Verifies:
  1. All adapter modules import cleanly with zero external dependencies.
  2. Every adapter class subclasses MemoryAdapter and exposes required methods.
  3. FTS5BaselineAdapter ingests synthetic multi-session turns, retrieves exact
     evidence turns, captures all locked RunMetrics fields, and writes + verifies
     a tamper-evident SHA-256 manifest.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time

# Allow running directly as a script without PYTHONPATH tweaks.
_PKG_PARENT = Path(__file__).resolve().parent.parent
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))

from competitor_adapters.base import (
    MemoryAdapter,
    MemoryTurn,
    RunMetrics,
    build_sha256_manifest,
    compute_recall_at_k,
    estimate_tokens,
    percentile,
    sha256_file,
)
from competitor_adapters.cognee_graphiti import CogneeAdapter, GraphitiAdapter
from competitor_adapters.engram_rs import EngramRsAdapter
from competitor_adapters.fts5_baseline import FTS5BaselineAdapter
from competitor_adapters.hindsight import HindsightAdapter
from competitor_adapters.omnimem import OmniMemAdapter
from competitor_adapters.talamus import TalamusAdapter
from competitor_adapters.thaladex_adapter import ThaladexAdapter


SYNTHETIC_TURNS: list[MemoryTurn] = [
    MemoryTurn(
        turn_id="D1:1",
        session_id="session_1",
        speaker="Alice",
        timestamp="2026-01-10T09:00:00Z",
        text="We moved the primary database cluster to NVMe RAID1 on the NUC controller.",
    ),
    MemoryTurn(
        turn_id="D1:2",
        session_id="session_1",
        speaker="Bob",
        timestamp="2026-01-10T09:01:00Z",
        text="Great, and remember the Intel NPU hosts bge-small-en-v1.5 with zero discrete VRAM.",
    ),
    MemoryTurn(
        turn_id="D2:1",
        session_id="session_2",
        speaker="Alice",
        timestamp="2026-01-14T14:20:00Z",
        text="For Stage-2 reranking, bge-reranker-v2-m3 runs FP16 on the Arc 140T iGPU.",
    ),
    MemoryTurn(
        turn_id="D2:2",
        session_id="session_2",
        speaker="Bob",
        timestamp="2026-01-14T14:25:00Z",
        text="Our target recall benchmark uses LoCoMo-10 and LongMemEval Oracle with seed 42.",
    ),
    MemoryTurn(
        turn_id="D3:1",
        session_id="session_3",
        speaker="Alice",
        timestamp="2026-01-19T11:00:00Z",
        text="Every benchmark run must emit a raw JSONL trace and a SHA-256 manifest.",
    ),
]

SYNTHETIC_QA: list[dict[str, object]] = [
    {
        "qid": "q1",
        "question": "Which accelerator hosts bge-small-en-v1.5 embeddings?",
        "relevant_ids": {"D1:2"},
        "expected_substr": "Intel NPU",
    },
    {
        "qid": "q2",
        "question": "Where does bge-reranker-v2-m3 run for Stage-2 reranking?",
        "relevant_ids": {"D2:1"},
        "expected_substr": "Arc 140T",
    },
    {
        "qid": "q3",
        "question": "What provenance artifacts must every benchmark run emit?",
        "relevant_ids": {"D3:1"},
        "expected_substr": "SHA-256 manifest",
    },
]


def verify_adapter_contracts() -> list[str]:
    classes = [
        FTS5BaselineAdapter,
        ThaladexAdapter,
        OmniMemAdapter,
        EngramRsAdapter,
        HindsightAdapter,
        TalamusAdapter,
        CogneeAdapter,
        GraphitiAdapter,
    ]
    names: list[str] = []
    for cls in classes:
        assert issubclass(cls, MemoryAdapter), f"{cls.__name__} does not subclass MemoryAdapter"
        instance = cls()
        assert isinstance(instance.name, str) and instance.name, f"{cls.__name__} missing name"
        names.append(instance.name)
    return names


def run_fts5_selftest() -> RunMetrics:
    adapter = FTS5BaselineAdapter()
    with tempfile.TemporaryDirectory(prefix="thaladex-adapter-selftest-") as tmp:
        workdir = Path(tmp)
        adapter.setup(workdir)
        try:
            t_ing0 = time.perf_counter()
            ingest_stats = adapter.ingest(SYNTHETIC_TURNS)
            ingest_secs = time.perf_counter() - t_ing0

            latencies_ms: list[float] = []
            r5_scores: list[float] = []
            r10_scores: list[float] = []
            judge_hits: list[float] = []
            tokens_list: list[int] = []
            sessions_list: list[int] = []
            trace_rows: list[dict[str, object]] = []

            for qa in SYNTHETIC_QA:
                question = str(qa["question"])
                relevant = set(qa["relevant_ids"])  # type: ignore[arg-type]
                expected_substr = str(qa["expected_substr"]).lower()

                t0 = time.perf_counter()
                hits = adapter.query(question, top_k=10)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)

                retrieved_ids = [h.turn_id for h in hits]
                r5 = compute_recall_at_k(retrieved_ids, relevant, 5)
                r10 = compute_recall_at_k(retrieved_ids, relevant, 10)
                r5_scores.append(r5)
                r10_scores.append(r10)

                combined_text = "\n".join(h.text for h in hits)
                tok_count = estimate_tokens(combined_text)
                sess_count = len({h.session_id for h in hits if h.session_id})
                tokens_list.append(tok_count)
                sessions_list.append(sess_count)

                # Deterministic proxy judge for offline dry-run selftest.
                passed = 1.0 if expected_substr in combined_text.lower() else 0.0
                judge_hits.append(passed)

                trace_rows.append(
                    {
                        "qid": qa["qid"],
                        "question": question,
                        "retrieved_ids": retrieved_ids,
                        "recall_at_5": r5,
                        "recall_at_10": r10,
                        "proxy_judge_acc": passed,
                        "tokens_returned": tok_count,
                        "sessions_used": sess_count,
                        "latency_ms": round(dt_ms, 4),
                    }
                )

            trace_path = workdir / "trace.jsonl"
            trace_path.write_text(
                "\n".join(json.dumps(row, sort_keys=True) for row in trace_rows) + "\n",
                encoding="utf-8",
            )

            metrics = RunMetrics(
                recall_at_k={
                    5: sum(r5_scores) / len(r5_scores),
                    10: sum(r10_scores) / len(r10_scores),
                },
                judge_acc=sum(judge_hits) / len(judge_hits),
                tokens_returned=sum(tokens_list) / float(len(tokens_list)),
                sessions_used=sum(sessions_list) / float(len(sessions_list)),
                write_llm_calls=int(ingest_stats.get("write_llm_calls", 0)),
                memory_vram_mib=adapter.measure_memory_vram_mib(),
                peak_rss_mib=adapter.measure_peak_rss_mib(),
                ingest_secs=ingest_secs,
                latency_p50_ms=percentile(latencies_ms, 50.0),
                latency_p95_ms=percentile(latencies_ms, 95.0),
                adapter_name=adapter.name,
                dataset_name="synthetic_selftest",
                query_count=len(SYNTHETIC_QA),
            )

            summary_path = workdir / "summary.json"
            summary_path.write_text(
                json.dumps(metrics.to_dict(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

            manifest_path = workdir / "manifest.sha256.json"
            manifest = build_sha256_manifest([trace_path, summary_path], manifest_path=manifest_path)
            metrics.sha256_manifest = manifest

            # Re-verify manifest digests on disk.
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            assert loaded["files"]["trace.jsonl"] == sha256_file(trace_path)
            assert loaded["files"]["summary.json"] == sha256_file(summary_path)
            assert metrics.recall_at_k[5] == 1.0, f"Expected R@5=1.0, got {metrics.recall_at_k[5]}"
            assert metrics.recall_at_k[10] == 1.0, f"Expected R@10=1.0, got {metrics.recall_at_k[10]}"
            assert metrics.judge_acc == 1.0, f"Expected judge_acc=1.0, got {metrics.judge_acc}"
            assert metrics.write_llm_calls == 0
            assert metrics.memory_vram_mib == 0.0
            assert metrics.peak_rss_mib > 0.0
            assert len(metrics.sha256_manifest) == 2

            return metrics
        finally:
            adapter.teardown()


def main() -> int:
    adapter_names = verify_adapter_contracts()
    metrics = run_fts5_selftest()
    print(f"VERIFIED_ADAPTERS ({len(adapter_names)}): {chr(44).join(chr(32) + n if i else n for i, n in enumerate(adapter_names))}")
    print(json.dumps(metrics.to_dict(), indent=2, sort_keys=True))
    print("SELFTEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
