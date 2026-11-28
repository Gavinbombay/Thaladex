# Thaladex Benchmarks

This document publishes Thaladex's reproducible retrieval-quality, scale, production-chaos, and public external benchmark measurements. Every number below was measured against the compiled `target/release/thaladex-memory` binary (`cargo build --release --workspace --locked`) on NUC using zero-dependency Python 3 runners under [`benchmarks/`](benchmarks/).

## 1. Reference Hardware & Environment

- **Host CPU**: Intel Core Ultra 9 285H (16 logical cores)
- **RAM**: 60 GiB
- **OS**: Linux 7.0.0-43-generic (`x86_64`)
- **Live Embedding Backend**: Local NUC Intel Core Ultra NPU OpenAI-compatible server (`http://127.0.0.1:18610/v1/embeddings`, model `bge-small-en-v1.5`, 384 dimensions)
- **Runners**: Python 3.14 standard library only (`benchmarks/run_benchmarks.py`, `benchmarks/prod_stress.py`, `benchmarks/external/eval_locomo.py`, `benchmarks/external/eval_longmemeval.py`)
- **Workspace Rust Tests**: `124 passed, 0 failed, 2 ignored` (`51` unit + `60` integration + `5` production chaos + `8` feature tests), `0` clippy warnings (`-D warnings`), `#![forbid(unsafe_code)]`

## 2. Public External Benchmarks (Real Datasets, Live NUC NPU)

Both external evaluators auto-download official public datasets to `/tmp/thaladex-ext-datasets/` (never committed to git) and evaluate three apples-to-apples retrieval pipelines using the exact same `bge-small-en-v1.5` NPU embeddings and zero LLM calls:

1. **Lexical-only (FTS5 BM25)**
2. **Vector-only (Exact Cosine)** over the identical `bge-small-en-v1.5` embeddings
3. **Thaladex Hybrid RRF + Entity-Graph PPR** (`POST /v1/search`)

### 2a. Real Public LoCoMo-10 (`snap-research/locomo`, 10 Conversations, 1,982 QA Pairs)

Dataset: `locomo10.json` (10 full multi-session conversations, 5,882 total dialogue turns, `1,982` QA pairs with ground-truth turn `dia_id` evidence; 4 items without evidence skipped).

| Pipeline | Evidence R@5 | Evidence R@10 | Evidence R@20 | MRR | NDCG@10 | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Lexical-only (FTS5 BM25) | `0.4821` | `0.5625` | `0.6323` | `0.4028` | `0.4246` | `0.81` | `1.29` |
| Vector-only (Exact Cosine, `bge-small-en-v1.5`) | `0.4824` | `0.5851` | `0.6769` | `0.3947` | `0.4212` | `44.61` | `57.34` |
| **Thaladex Hybrid RRF + Entity-Graph PPR** | **`0.5563`** | **`0.6549`** | **`0.7277`** | **`0.4549`** | **`0.4831`** | **`46.02`** | **`53.21`** |

Per-category breakdown across all 5 official LoCoMo categories:

| Category | Questions | Lexical R@10 | Vector R@10 | Thaladex R@5 | Thaladex R@10 | Thaladex R@20 | Thaladex MRR | Thaladex NDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1: Multi-Hop | 282 | `0.2126` | `0.4235` | `0.2697` | `0.3645` | `0.4657` | `0.3733` | `0.2929` |
| 2: Temporal | 321 | `0.6212` | `0.7051` | `0.6700` | `0.7469` | `0.8040` | `0.5670` | `0.5957` |
| 3: Open-Domain | 92 | `0.2791` | `0.3536` | `0.2790` | `0.3265` | `0.4111` | `0.2655` | `0.2486` |
| 4: Single-Hop | 841 | `0.6425` | `0.6704` | `0.6407` | `0.7388` | `0.8026` | `0.5026` | `0.5513` |
| 5: Adversarial | 446 | `0.6491` | `0.4877` | `0.5538` | `0.6816` | `0.7623` | `0.3750` | `0.4421` |

Honest reading of LoCoMo-10: Thaladex beats both Lexical-only (`+9.24 pts` R@10) and Vector-only (`+6.98 pts` R@10) overall and leads strongly on Temporal (`0.7469`), Single-Hop (`0.7388`), and Adversarial (`0.6816` vs Vector-only `0.4877`, `+19.39 pts`). In zero-LLM mode, Thaladex trails pure Vector-only slightly on Multi-Hop (`0.3645` vs `0.4235`) and Open-Domain (`0.3265` vs `0.3536`) because RRF blends a weaker lexical signal when questions paraphrase implicit world knowledge without shared surface terms. Enabling the opt-in LLM extractor (`llm_endpoint`) or a neural Stage-2 cross-encoder targets those two categories directly.

### 2b. Real Public LongMemEval (`xiaowu0162/longmemeval-cleaned`, 500 Questions, 940 Pooled Sessions)

Dataset: `longmemeval_oracle.json` (`protocol = pooled_oracle_sessions`, 940 unique sessions indexed, all `500` official questions evaluated).

| Pipeline | Session R@5 | Session R@10 | MRR | NDCG@10 | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lexical-only (FTS5 BM25) | `0.6592` | `0.7273` | `0.6507` | `0.6275` | `17.89` | `28.90` |
| Vector-only (Exact Cosine, `bge-small-en-v1.5`) | `0.6163` | `0.7364` | `0.5968` | `0.5895` | `228.84` | `269.81` |
| **Thaladex Hybrid RRF + Entity-Graph PPR** | **`0.6851`** | **`0.7939`** | **`0.6638`** | **`0.6560`** | **`86.11`** | **`97.18`** |

Per-category breakdown across all 6 official LongMemEval categories:

| Category | Questions | Lexical R@5 | Vector R@5 | Thaladex R@5 | Thaladex R@10 | Thaladex MRR | Thaladex NDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single-session-user` | 70 | `0.7714` | `0.6857` | `0.7571` | `0.8857` | `0.6026` | `0.6700` |
| `single-session-assistant` | 56 | `1.0000` | `0.9821` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `single-session-preference` | 30 | `0.2000` | `0.4000` | `0.3333` | `0.5667` | `0.2455` | `0.3185` |
| `multi-session` | 133 | `0.5189` | `0.5084` | `0.5964` | `0.7025` | `0.6270` | `0.5813` |
| `temporal-reasoning` | 133 | `0.5872` | `0.5001` | `0.5995` | `0.7219` | `0.5786` | `0.5624` |
| `knowledge-update` | 78 | `0.8526` | `0.7564` | `0.8269` | `0.9295` | `0.8460` | `0.8133` |

## 3. Pure-Rust Quantized ANN Scale Benchmark (`1K` to `250K` Records, 384d)

Thaladex v0.2 replaces full-table SQLite `f32` BLOB scans with a cached, `#![forbid(unsafe_code)]` two-stage quantized ANN engine (`src/ann.rs`: 2-bit asymmetric query magnitude bitplanes with Carry-Save Adder bit-parallel reduction + 8-way unrolled symmetric `i8` dot products + exact `f32` SQLite rescoring, invalidated strictly via `O(1)` `memory_meta.vec_gen` SQLite triggers).

| Records | Oldest-Needle R@5 | HTTP Writes/s | Lexical p50 (ms) | Lexical p95 (ms) | SQLite Lexical (MiB) | 384d Vector p50 (ms) | 384d Vector p95 (ms) | ANN R@10 vs Exact | SQLite + Vectors (MiB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1,000 | `1.000` | `1155.9` | `12.04` | `14.76` | `0.72` | `9.26` | `11.59` | `1.0000` | `2.73` |
| 10,000 | `1.000` | `1328.8` | `22.65` | `49.16` | `5.43` | `15.36` | `37.17` | `1.0000` | `24.86` |
| 50,000 | `1.000` | `1027.6` | `33.46` | `40.95` | `25.50` | `32.14` | `104.26` | `1.0000` | `123.58` |
| 100,000 | `1.000` | `1042.4` | `52.87` | `59.96` | `48.36` | `49.96` | `185.34` | `1.0000` | `247.19` |
| 250,000 | `1.000` | `1606.5` | `233.54` | `247.14` | `121.28` | `98.19` | `585.53` | `1.0000` | `618.11` |

- **Speedup vs v0.1 Linear Scan at 250K**: `351.21 ms` -> **`98.19 ms` p50** (`3.58x` faster end-to-end over HTTP, including SQLite exact `f32` rescoring + FTS5; standalone in-memory `AnnIndex` search at 250K x 384d measures `6.10 ms` average with `0.9800` Recall@10 and `118.70 MiB` RAM). Note that `p95` (`585.53 ms`) reflects the one-time cold load of 250K vectors into `AnnRegistry` on query #1 of the 20-query probe window.

## 4. Production Chaos, Concurrency & Crash-Recovery Verification (`benchmarks/prod_stress.py`)

All 4 live binary production gates passed (`1.757 s` total elapsed):

| Production Gate | Result | Measured Details |
| :--- | :---: | :--- |
| Sustained Concurrency Load (`16` threads, `1,000` reqs) | **PASS** | `2,203.02 req/s`, `p50 4.09 ms`, `p95 21.78 ms`, `p99 57.14 ms`, `0.0%` errors, peak RSS `20.89 MiB`, `PRAGMA integrity_check == ok` |
| `SIGKILL` (`kill -9`) Mid-Load Crash Recovery | **PASS** | `51/51` HTTP-201 acknowledged facts survived (`100.0%` durability), `PRAGMA integrity_check == ok`, post-recovery write `201` + search `200` |
| Dual-Backend Failover & Offline Degradation | **PASS** | Primary hybrid -> seamless secondary failover hybrid -> offline `keyword-only` + `why_empty == embedding_backend_offline` |
| Adversarial HTTP Chaos Sweep | **PASS** | Oversized `>1 MiB` `413` (`3/3`), malformed JSON `400` (`3/3`), secret redaction `422` (`7/7`, `0` echoed, `0` DB leaks), FTS5 bombs `200` (`3/3`), UI CSP/XSS headers (`200`, `nosniff`, `DENY`, zero CDN) |

## 5. Feature-Verification 4-Track Suite (`benchmarks/run_benchmarks.py`)

### Track 1: Multi-Hop Vault PPR & Conversational Memory Recall

| Mode | Overall R@5 | Overall R@10 | MRR | NDCG@10 | Vault 2-Hop R@10 | Vault 3-Hop R@10 | Mem 2-Hop R@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Lexical-only | `0.594` | `0.917` | `0.495` | `0.695` | `1.000` (4/4) | `1.000` (4/4) | `0.667` |
| Hybrid (RRF + PPR) | `0.594` | `0.917` | `0.434` | `0.659` | `1.000` (4/4) | `1.000` (4/4) | `0.667` |

### Track 2: Bi-Temporal Updates & Contradiction Consolidation

| Metric | Result |
| :--- | :---: |
| Temporal Exact-Match Accuracy (24 queries) | `1.000` (24/24) |
| Stale-Fact Suppression Rate (8 current queries) | `1.000` (8/8) |
| Explicit Supersession / `auto_supersede` / `/v1/memory/consolidate` | `1.000` / `1.000` / `1.000` |

### Track 3: Lexical-Erasure Stress Test & Unified Stage-2 Reranker

| Pipeline | Vault Exact-ID R@5 | Vault Paraphrase R@5 | Vault Overall R@5 | Vault MRR | Mem Exact-ID R@5 | Mem Paraphrase R@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lexical-only | `1.000` | `0.111` | `0.667` | `0.639` | `1.000` | `0.222` |
| Vector-only (unconstrained) | `0.867` | `0.778` | `0.833` | `0.688` | n/a | n/a |
| Vector-only (cosine >= 0.65) | `0.867` | `0.667` | `0.792` | `0.656` | n/a | n/a |
| Hybrid RRF (live NPU) | `1.000` | `0.778` | `0.917` | `0.780` | `1.000` | `0.556` |

- **Stage-2 Vault Mock `/v1/rerank`**: Baseline Top-1 = `0.000`, Reranked Top-1 = `1.000`, `wired = True`, `fail_open = True`.
- **Stage-2 Memory Mock `/v1/rerank`**: Baseline Top-1 = `0.000`, Reranked Top-1 = `1.000`, `memory_reranked = True`, `fail_open = True`.
- **Track 4a Abstention & Redaction**: `why_empty` accuracy = `10/10` (`1.000`), pre-write redaction `422 REDACTION_BLOCKED` = `True`.

## 6. Reproduction Commands

```sh
# 1. Build optimized release binary
cargo build --release --workspace --locked

# 2. Run 4-track + 1K..250K ANN scale suite (lexical or with live embeddings)
python3 benchmarks/run_benchmarks.py --binary target/release/thaladex-memory --scales 1000,10000,50000,100000,250000

# 3. Run production concurrency, SIGKILL durability, failover, and adversarial chaos suite
python3 benchmarks/prod_stress.py --binary target/release/thaladex-memory --concurrency 16 --requests 1000

# 4. Run real public LoCoMo-10 and LongMemEval retrieval benchmarks (with your embedding endpoint)
python3 benchmarks/external/eval_locomo.py --binary target/release/thaladex-memory   --embedding-endpoint http://127.0.0.1:18610/v1/embeddings --embedding-model bge-small-en-v1.5 --api-key-env NE_TOKEN
python3 benchmarks/external/eval_longmemeval.py --binary target/release/thaladex-memory --split oracle   --embedding-endpoint http://127.0.0.1:18610/v1/embeddings --embedding-model bge-small-en-v1.5 --api-key-env NE_TOKEN
```

## 7. Honest Caveats

- **Retrieval-Only External Evaluation**: The LoCoMo-10 and LongMemEval harnesses evaluate **evidence and session retrieval quality** (`Recall@K`, `MRR`, `NDCG@10`) rather than LLM-generated answer F1, isolating memory engine recall from downstream LLM variance.
- **Stage-2 Reranker Check**: Track 3 verifies Vault and Memory Stage-2 reranking wiring and fail-open behavior against a local mock `/v1/rerank` server rather than a heavyweight neural cross-encoder checkpoint.
- **Zero-LLM Default vs Opt-In LLM Extraction**: All benchmark numbers above were measured in **zero-LLM mode** (`llm_endpoint = None`). Enabling the opt-in `/v1/chat/completions` cognitive sidecar (`extract: true` and `/v1/memory/sleep`) requires an external or local LLM endpoint and trades extra write-time latency for richer coreference and semantic contradiction resolution.
