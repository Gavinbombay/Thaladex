# Thaladex Competitive Benchmark Adapters (Protocol v1.0)

Zero-external-dependency Python 3 adapter harness for apples-to-apples local-first memory engine evaluations. See `docs/COMPETITIVE-BENCHMARK-PLAN.md` for the full benchmark protocol and baseline record.

## Locked Contract (`base.py`)

Every competitor implements `MemoryAdapter`:

- `setup(workdir, config=None)`: create isolated state in `workdir`.
- `ingest(turns) -> dict`: ingest normalized `MemoryTurn` records and report `write_llm_calls`.
- `query(question, top_k=10) -> list[RetrievalHit]`: retrieve ranked `RetrievalHit` records.
- `reset()` / `teardown()`: optional cleanup hooks.
- `measure_memory_vram_mib()` / `measure_peak_rss_mib()`: resource telemetry hooks.

Every run produces `RunMetrics` with locked fields:

- `recall_at_k` (dict of `k -> float`, e.g. Recall@5, Recall@10)
- `judge_acc` (deterministic LLM-as-Judge accuracy)
- `tokens_returned` (mean tokens returned per query)
- `sessions_used` (mean distinct sessions surfaced per query)
- `write_llm_calls` (total write-time LLM calls)
- `memory_vram_mib` (discrete GPU VRAM MiB consumed by the memory path)
- `peak_rss_mib` (peak RSS in MiB)
- `ingest_secs` (wall-clock ingest seconds)
- `latency_p50_ms` and `latency_p95_ms` (query latency percentiles in ms)
- `sha256_manifest` (filename -> SHA-256 hex digest of trace and summary artifacts)

## Included Adapters

| Module | Class | Surface | Status |
| --- | --- | --- | --- |
| `fts5_baseline.py` | `FTS5BaselineAdapter` | Built-in SQLite FTS5 BM25 | Working standalone baseline |
| `thaladex_adapter.py` | `ThaladexAdapter` | Thaladex HTTP (`/v1/memory/*`, `/v1/search`) | Reference adapter |
| `omnimem.py` | `OmniMemAdapter` | `richarvey/OmniMem` MCP HTTP (`:8765/mcp`) | Ready stub |
| `engram_rs.py` | `EngramRsAdapter` | `kael-bit/engram-rs` HTTP (`:3917`) | Ready stub |
| `hindsight.py` | `HindsightAdapter` | `hindsightai/hindsight` HTTP (`:8888`) | Ready stub |
| `talamus.py` | `TalamusAdapter` | `ampres-ai/talamus` CLI (`talamus ingest` / `ask`) | Ready stub |
| `cognee_graphiti.py` | `CogneeAdapter`, `GraphitiAdapter` | Lazy-imported Python SDKs (`cognee`, `graphiti-core`) | Ready stub |

## Running the Self-Test

```bash
python3 /srv/thaladex-memory/benchmarks/external/competitor_adapters/selftest.py
```

The self-test runs an end-to-end dry run on `FTS5BaselineAdapter`, verifies all `RunMetrics` fields, writes a JSONL trace + summary JSON + `manifest.sha256.json`, re-verifies every SHA-256 digest on disk, and checks that all peer adapter modules import cleanly with zero third-party packages.
