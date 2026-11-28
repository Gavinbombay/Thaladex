# Thaladex Public External Benchmarks (LoCoMo & LongMemEval)

Zero-dependency (Python 3 stdlib-only) evaluation harnesses that download real public memory benchmarks into `/tmp/thaladex-ext-datasets/` (never inside the git repository) and run fair, apples-to-apples retrieval ablations against a live compiled `thaladex-memory` HTTP binary.

## Benchmarks Included

1. **LoCoMo-10 (`eval_locomo.py`)**
   - Source: `snap-research/locomo` (`data/locomo10.json`, 10 multi-session conversations, 1,986 QA pairs across 5 official categories: `1: Multi-Hop`, `2: Temporal`, `3: Open-Domain`, `4: Single-Hop`, `5: Adversarial`).
   - Granularity: turn-level evidence `dia_id` retrieval (`Evidence Recall@5`, `Recall@10`, `Recall@20`, `MRR`, `NDCG@10`, `p50/p95 ms`).
   - Ingests each dialogue session as an anchor episode and each turn as a dated fact (auto-detecting `POST /v1/memory/ingest/batch` with automatic fallback to `POST /v1/memory/episodes` + `POST /v1/memory/facts`).

2. **LongMemEval (`eval_longmemeval.py`)**
   - Source: `xiaowu0162/longmemeval-cleaned` (`longmemeval_oracle.json` default, or `longmemeval_s_cleaned.json` via `--split s`, 500 questions across all 6 official categories: `single-session-user`, `single-session-assistant`, `single-session-preference`, `multi-session`, `temporal-reasoning`, `knowledge-update`).
   - Granularity: session-level retrieval (`Session Recall@5`, `Session Recall@10`, `MRR`, `NDCG@10`, `p50/p95 ms`).
   - Protocol honesty:
     - `--split oracle`: because each oracle question only lists its own gold sessions, the harness pools all unique sessions across the evaluated questions into a shared corpus so every query retrieves against real distractor sessions.
     - `--split s`: isolates each question's full ~40-50 session haystack under its own corpus.

## Fair Three-Way Ablations

Both evaluators compare three pipelines over the exact same ingested turns/chunks and (when `--embedding-endpoint` is provided) the exact same embedding endpoint and model:

1. **Lexical-only (FTS5 BM25)**: pure SQLite FTS5 `bm25()` using the exact same token sanitization as Thaladex.
2. **Vector-only (Exact Cosine)**: exact dense cosine similarity over embeddings fetched directly from `--embedding-endpoint`.
3. **Thaladex Hybrid RRF + Entity-Graph PPR**: live `POST /v1/search` against an isolated `thaladex-memory` process on an ephemeral loopback port.

## Quick Start

Build the release binary first:

```bash
cargo build --release --locked --bin thaladex-memory
```

### Fast Lexical Smoke Tests

```bash
python3 benchmarks/external/eval_locomo.py \
  --binary target/release/thaladex-memory \
  --max-conversations 1 \
  --max-questions 20 \
  --out /tmp/thaladex-ext-datasets/locomo_smoke.json

python3 benchmarks/external/eval_longmemeval.py \
  --binary target/release/thaladex-memory \
  --split oracle \
  --max-questions 15 \
  --out /tmp/thaladex-ext-datasets/longmemeval_smoke.json
```

### Full Hybrid + Vector-Only Ablation Runs

Point `--embedding-endpoint` at any OpenAI-compatible `/v1/embeddings` server (local NPU/GPU or cloud; pass `--api-key-env MY_ENV_VAR` if a bearer token is required -- the value is read from the environment in memory only and never logged or written to disk):

```bash
python3 benchmarks/external/eval_locomo.py \
  --binary target/release/thaladex-memory \
  --embedding-endpoint http://127.0.0.1:18610/v1/embeddings \
  --embedding-model bge-small-en-v1.5 \
  --out /tmp/thaladex-ext-datasets/locomo_full.json

python3 benchmarks/external/eval_longmemeval.py \
  --binary target/release/thaladex-memory \
  --split s \
  --embedding-endpoint http://127.0.0.1:18610/v1/embeddings \
  --embedding-model bge-small-en-v1.5 \
  --out /tmp/thaladex-ext-datasets/longmemeval_s_full.json
```

## Licensing & Cache Hygiene

Downloaded datasets remain strictly outside the repository (default `/tmp/thaladex-ext-datasets/`). Both harnesses refuse to write downloaded datasets inside the git worktree.
