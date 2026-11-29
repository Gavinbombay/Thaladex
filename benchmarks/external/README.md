# Thaladex Public External Benchmarks (LoCoMo & LongMemEval)

This directory holds three families of harnesses:

- **Retrieval-only evaluators** (`eval_locomo.py`, `eval_longmemeval.py`): v0.2 baseline recall, MRR, and NDCG ablations (Python 3 stdlib only).
- **Zero-GPU-VRAM reranker shootout** (`bench_npu_reranker.py`): v0.3 Stage-2 cross-encoder latency and quality on Intel NPU / Arc iGPU / CPU, plus a loopback OpenVINO `/v1/rerank` server.
- **End-to-end LLM-as-Judge evaluation** (`eval_e2e_judge.py`): v0.3 five-arm answer-quality benchmark with any OpenAI-compatible reader and judge (Python 3 stdlib only).

Published results live in [`../../BENCHMARKS.md`](../../BENCHMARKS.md).

Zero-dependency (Python 3 stdlib-only) evaluation harnesses that download real public memory benchmarks into `/tmp/thaladex-ext-datasets/` (never inside the git repository) and run fair, apples-to-apples retrieval ablations against a live compiled `thaladex-memory` HTTP binary.

## Retrieval-Only Evaluators (v0.2 Baselines)

### Benchmarks Included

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

### Fair Three-Way Ablations

Both evaluators compare three pipelines over the exact same ingested turns/chunks and (when `--embedding-endpoint` is provided) the exact same embedding endpoint and model:

1. **Lexical-only (FTS5 BM25)**: pure SQLite FTS5 `bm25()` using the exact same token sanitization as Thaladex.
2. **Vector-only (Exact Cosine)**: exact dense cosine similarity over embeddings fetched directly from `--embedding-endpoint`.
3. **Thaladex Hybrid RRF + Entity-Graph PPR**: live `POST /v1/search` against an isolated `thaladex-memory` process on an ephemeral loopback port.

### Quick Start

Build the release binary first:

```bash
cargo build --release --locked --bin thaladex-memory
```

#### Fast Lexical Smoke Tests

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

#### Full Hybrid + Vector-Only Ablation Runs

Point `--embedding-endpoint` at any OpenAI-compatible `/v1/embeddings` server (local NPU/GPU or cloud; pass `--api-key-env MY_ENV_VAR` if a bearer token is required; the value is read from the environment in memory only and never logged or written to disk):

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

## Zero-GPU-VRAM Reranker Shootout (`bench_npu_reranker.py`)

Benchmarks Stage-2 cross-encoder rerankers that run entirely on Intel Core Ultra hardware (OpenVINO on the Intel NPU, Arc iGPU, or CPU, plus optional `llama-server` Vulkan on the iGPU) so **100% of discrete GPU VRAM stays free for the user's LLM**.

What it measures:

1. **Latency**: 20-document rerank p50 / p95 / mean (ms) on real LoCoMo and LongMemEval candidate pools, plus model startup/compile time.
2. **Quality lift over Stage-1**: Recall@5/10/20, MRR, and NDCG@10 after reranking the top `--candidate-limit` (default `30`) candidates returned by a live `thaladex-memory` Hybrid RRF + Entity-Graph PPR search on `--embedding-endpoint` vectors. Default slices: LoCoMo `conv-26,conv-30` (302 evidence-bearing QA) and `--lme-questions 100` stratified LongMemEval oracle questions.

Requirements: unlike the stdlib-only evaluators, the OpenVINO candidates need `openvino` and `transformers` (tokenizer only) in the Python environment, plus exported OpenVINO model directories under `--models-dir` (default `~/models/embed-bench/`, e.g. `ov-ms-marco-MiniLM-L6-v2`, `ov-bge-reranker-v2-m3`). The `llama-server` Vulkan candidates use GGUF files from the same directory and `--llama-vulkan-bin`; pass `--skip-llama` to skip them.

```bash
# Full shootout (writes the JSON summary used in BENCHMARKS.md Section 2.2)
python3 benchmarks/external/bench_npu_reranker.py \
  --binary target/release/thaladex-memory \
  --embedding-endpoint http://127.0.0.1:18610/v1/embeddings \
  --embedding-model bge-small-en-v1.5 \
  --auth-env-var NE_TOKEN \
  --skip-llama \
  --out /tmp/thaladex-ext-datasets/npu_reranker_shootout.json

# Serve the winning reranker over loopback POST /v1/rerank (Arc iGPU)
python3 benchmarks/external/bench_npu_reranker.py \
  --serve-ov-model ~/models/embed-bench/ov-bge-reranker-v2-m3 \
  --serve-device GPU \
  --serve-port 18625
```

Point Thaladex at the server with `rerank_endpoint = "http://127.0.0.1:18625/v1/rerank"`. The server binds to loopback only; `--serve-device NPU` or `CPU` work too but were roughly 14x to 16x slower than the iGPU for cross-encoders on the reference machine.

## End-to-End LLM-as-Judge Evaluation (`eval_e2e_judge.py`)

Measures whether better retrieval produces better **answers**. For each question, every arm retrieves `--top-k` (default `10`) items, a reader LLM answers from that context, and a judge LLM grades the answer against the gold answer.

Arms (select with `--arms`; the default omits the rerank arm):

| Arm | Context source |
| :--- | :--- |
| `no_memory` | none (measures the reader's prior and abstention behavior) |
| `lexical_only` | SQLite FTS5 BM25 over the identical turns/chunks |
| `vector_only` | exact cosine over identical `--embed-url` vectors |
| `thaladex_hybrid` | live `thaladex-memory` `POST /v1/search` (Hybrid RRF + Entity-Graph PPR) |
| `thaladex_hybrid_rerank` | the same with Stage-2 `--rerank-url` enabled |

Metrics: LLM-as-Judge binary accuracy, token F1, exact match, Retrieval Recall@5/@10, and retrieval / answer / judge p50 latency, overall and per category (LoCoMo also reports answerable categories 1 to 4 separately from adversarial category 5). Each run writes `summary_<dataset>.json`, a per-question `trace_<dataset>.jsonl`, and a `manifest_<dataset>.sha256.json` into `--out-dir`.

Determinism: `temperature = 0.0`, `seed = 42`, and a `/no_think` directive by default (`--allow-think` disables it); answer and judge lengths are capped by `--answer-max-tokens` (default `96`) and `--judge-max-tokens` (default `64`).

```bash
# Reference split-hardware run: NPU embeddings + iGPU reranker for memory (0 bytes discrete VRAM),
# local Qwen3-8B-Q4_K_M on a discrete GPU as reader and judge
python3 benchmarks/external/eval_e2e_judge.py \
  --dataset locomo \
  --binary target/release/thaladex-memory \
  --llm-url http://127.0.0.1:18088/v1/chat/completions --llm-model Qwen3-8B-Q4_K_M \
  --embed-url http://127.0.0.1:18610/v1/embeddings --embed-model bge-small-en-v1.5 \
  --rerank-url http://127.0.0.1:18625/v1/rerank --rerank-model bge-reranker-v2-m3 \
  --arms no_memory,lexical_only,vector_only,thaladex_hybrid,thaladex_hybrid_rerank \
  --max-questions 200 \
  --out-dir /tmp/thaladex-ext-datasets/e2e/locomo

python3 benchmarks/external/eval_e2e_judge.py \
  --dataset longmemeval --split oracle \
  --binary target/release/thaladex-memory \
  --llm-url http://127.0.0.1:18088/v1/chat/completions --llm-model Qwen3-8B-Q4_K_M \
  --rerank-url http://127.0.0.1:18625/v1/rerank --rerank-model bge-reranker-v2-m3 \
  --arms no_memory,lexical_only,vector_only,thaladex_hybrid,thaladex_hybrid_rerank \
  --max-questions 150 \
  --out-dir /tmp/thaladex-ext-datasets/e2e/longmemeval
```

### Using a stronger reader or a separate judge

The published numbers are bounded by the local 8B Q4 reader (see [`../../BENCHMARKS.md`](../../BENCHMARKS.md) Section 2.3). To reproduce with any frontier API or larger local model, point `--llm-url` at its OpenAI-compatible `/v1/chat/completions` endpoint and, optionally, use a different model as judge:

```bash
# Set READER_API_KEY in your shell first; it is read from the environment in memory only and never logged.
python3 benchmarks/external/eval_e2e_judge.py \
  --dataset locomo \
  --llm-url https://<provider-host>/v1/chat/completions --llm-model <reader-model> --llm-auth-env READER_API_KEY \
  --judge-url http://127.0.0.1:18088/v1/chat/completions --judge-model Qwen3-8B-Q4_K_M \
  --rerank-url http://127.0.0.1:18625/v1/rerank --rerank-model bge-reranker-v2-m3 \
  --arms no_memory,thaladex_hybrid,thaladex_hybrid_rerank \
  --out-dir /tmp/thaladex-ext-datasets/e2e/locomo-strong-reader
```

`--judge-auth-env` and `--embed-auth-env` work the same way for authenticated judge or embedding endpoints. `--max-questions` stratifies evenly across categories; `0` evaluates the full dataset.

## Licensing & Cache Hygiene

Downloaded datasets remain strictly outside the repository (default `/tmp/thaladex-ext-datasets/`). The harnesses refuse to write downloaded datasets inside the git worktree, and model weights stay outside the repository under `--models-dir`.
