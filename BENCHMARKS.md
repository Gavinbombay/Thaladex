# Thaladex Benchmarks

This document describes Thaladex's reproducible, end-to-end retrieval-quality and scale benchmark suite under [`benchmarks/`](benchmarks/). All numbers are measured against the compiled `thaladex-memory` HTTP binary over ephemeral loopback ports using deterministic JSON datasets and a zero-dependency Python 3 runner.

## 1. Methodology & Tracks

The benchmark suite is organized into four standardized tracks inspired by LoCoMo, LongMemEval, and BEAM evaluation dimensions:

1. **Track 1: Multi-Hop Vault PPR & Conversational Memory Recall (`benchmarks/datasets/track1_multihop.json`)**
   - **Corpus**: 28 Markdown vault pages (four disjoint 4-node `seed -> hop1 -> hop2 -> hop3` wiki-link chains with disjoint hop vocabularies, a frontmatter supersession pair, and 10 distractor pages) plus 24 multi-session episodes and 36 entity-linked facts across 6 project threads.
   - **Queries**: 24 queries (12 Vault multi-hop PPR queries targeting 1-hop, 2-hop, and 3-hop pages + 12 Memory queries split between direct multi-session recall and 2-hop shared-entity recall).
   - **Metrics**: `Recall@5`, `Recall@10`, `MRR`, `NDCG@10`, plus `Vault 2-Hop R@10`, `Vault 3-Hop R@10` (with `hop_distance` / `graph_path` verification), and `Memory 2-Hop Entity R@10`.

2. **Track 2: Bi-Temporal Updates & Contradiction Consolidation (`benchmarks/datasets/track2_bitemporal.json`)**
   - **Corpus**: 24 evolving facts spanning 8 subjects across 3 time horizons (`2026-01-15`, `2026-06-15`, `2026-11-15`), covering explicit `supersedes_fact_id` chains (4 subjects), `auto_supersede: true` chains (2 subjects), and conflicting active writes resolved via `POST /v1/memory/consolidate` (2 subjects).
   - **Queries**: 24 queries (8 `as_of` T1, 8 `as_of` T2, 8 current-state T3).
   - **Metrics**: `Temporal Exact-Match Accuracy` (exact horizon value returned with zero stale-horizon leakage), `Stale-Fact Suppression Rate` (current active fact ranked #1 strictly above superseded values), and per-mode breakdown.

3. **Track 3: Lexical-Erasure Stress Test & Stage-2 Reranking (`benchmarks/datasets/track3_lexical_erasure.json`)**
   - **Corpus**: 24 Vault pages and 24 matching Memory facts mixing 15 exact identifiers (6 UUIDs, 3 git commit SHAs, 3 Linux kernel boot flags, 3 error codes) with 9 lexical-disjoint semantic paraphrases, plus 6 Stage-2 reranker disambiguation pairs (high-TF lexical distractors vs authoritative runbooks).
   - **Ablations**: Compares **Lexical-only** (`endpoints = []`), **Vector-only** (both unconstrained cosine and hard cosine floor `>= 0.65` over the same real embeddings), **Hybrid RRF** (`thaladex-memory` with live `/v1/embeddings`), and **Stage-2 Rerank** (local loopback mock `/v1/rerank` testing both active reordering with `reranked: true` and fail-open fallback with `reranked: false` when stopped).
   - **Metrics**: `Exact-ID Recall@5`, `Paraphrase Recall@5`, `Overall Recall@5`, `MRR`, `NDCG@10`, Stage-2 Top-1 lift, and fail-open verification.

4. **Track 4: Abstention `why_empty` Diagnostics, Redaction Guard & Scale (`benchmarks/datasets/track4_abstention.json`)**
   - **Track 4a (Abstention & Redaction)**: 10 deterministic test cases covering all 5 `why_empty` root causes (`empty_corpus`, `filter_mismatch`, `lexical_only_no_match`, `embedding_backend_offline`, `no_match`) plus pre-write secret redaction refusal (`422 REDACTION_BLOCKED`).
   - **Track 4b (Scale Latency, Throughput & Storage)**: Benchmarks `1,000`, `10,000`, and `50,000` memory records measuring:
     - **Oldest-Needle Recall@5**: 10 unique needle facts inserted as records #1 through #10 (proving full-corpus recall beyond the old 200-record window).
     - **Live HTTP Write Throughput**: measured on real concurrent `POST /v1/memory/facts` batches.
     - **Lexical FTS5 Query Latency**: p50 / p95 / p99 in milliseconds over live `POST /v1/search`.
     - **Brute-Force 384-Dim Vector Scan Latency**: p50 / p95 / p99 in milliseconds over live `POST /v1/search` with `N` 384-dim `f32` vectors in `memory_vectors` (honestly measuring linear scan scaling ceilings without ANN).
     - **SQLite Disk Footprint**: total `.sqlite` + WAL/SHM size in MiB (lexical-only and with 384-dim vectors).

## 2. Reference Hardware & Environment

- **Host CPU**: Intel Core Ultra 9 285H (16 logical cores)
- **RAM**: 60 GiB
- **OS**: Linux x86_64 (`thaladex-memory` compiled with `cargo build --release --locked`)
- **Live Embedding Endpoint (Post-Merge Run)**: Local NUC NPU OpenAI-compatible server (`http://127.0.0.1:18610/v1/embeddings`, model `bge-small-en-v1.5`, 384 dimensions)
- **Runner**: Python 3 standard library only (`benchmarks/run_benchmarks.py`, zero pip dependencies)

## 3. Reproduction Commands

```sh
# 1. Build optimized release binary
cargo build --release --locked --bin thaladex-memory

# 2. (Optional) Regenerate deterministic JSON fixtures from source
python3 benchmarks/datasets/generate_datasets.py

# 3. Quick lexical smoke run (~2 seconds, 1,000 scale records)
python3 benchmarks/run_benchmarks.py \
  --binary target/release/thaladex-memory \
  --quick \
  --scales 1000 \
  --out benchmarks/results-quick.json

# 4. Full benchmark run with live OpenAI-compatible embeddings + 1K / 10K / 50K scale
python3 benchmarks/run_benchmarks.py \
  --binary target/release/thaladex-memory \
  --embedding-endpoint http://127.0.0.1:18610/v1/embeddings \
  --embedding-model bge-small-en-v1.5 \
  --scales 1000,10000,50000 \
  --out benchmarks/results.json
```

## 4. Results (Post-Merge Live NPU Run)

> Status: `[PENDING POST-MERGE LIVE RUN]` The tables below will be populated immediately after merging the `retrieval-fix`, `memory-hybrid`, and `bench-docs` branches and running `benchmarks/run_benchmarks.py` live against the NUC NPU `bge-small-en-v1.5` endpoint.

- **Commit SHA**: `[PENDING POST-MERGE LIVE RUN]`
- **Run Timestamp (UTC)**: `[PENDING POST-MERGE LIVE RUN]`
- **Workspace Test Suite (`cargo test --workspace --locked`)**: `[PENDING POST-MERGE LIVE RUN]`

### Track 1: Multi-Hop Vault PPR & Conversational Memory Recall

| Mode | Overall R@5 | Overall R@10 | MRR | NDCG@10 | Vault 2-Hop R@10 | Vault 3-Hop R@10 | Mem 2-Hop Entity R@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Lexical-only | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` |
| Hybrid (RRF + PPR) | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` |

### Track 2: Bi-Temporal Updates & Contradiction Consolidation

| Metric | Result |
| :--- | :---: |
| Temporal Exact-Match Accuracy (24 queries) | `[PENDING POST-MERGE LIVE RUN]` |
| Stale-Fact Suppression Rate (8 current queries) | `[PENDING POST-MERGE LIVE RUN]` |
| Explicit Supersession Accuracy | `[PENDING POST-MERGE LIVE RUN]` |
| `auto_supersede` Accuracy | `[PENDING POST-MERGE LIVE RUN]` |
| Automated `/v1/memory/consolidate` Accuracy | `[PENDING POST-MERGE LIVE RUN]` |

### Track 3: Lexical-Erasure Stress Test & Stage-2 Reranker

| Pipeline | Vault Exact-ID R@5 | Vault Paraphrase R@5 | Vault Overall R@5 | Vault MRR | Mem Exact-ID R@5 | Mem Paraphrase R@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lexical-only | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` |
| Vector-only (unconstrained) | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | n/a | n/a |
| Vector-only (cosine >= 0.65) | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | n/a | n/a |
| Hybrid RRF (live NPU) | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` |

- **Stage-2 Cross-Encoder Mock `/v1/rerank`**: Baseline Top-1 = `[PENDING POST-MERGE LIVE RUN]`, Reranked Top-1 = `[PENDING POST-MERGE LIVE RUN]`, Wired = `[PENDING POST-MERGE LIVE RUN]`, Fail-Open Verified = `[PENDING POST-MERGE LIVE RUN]`.

### Track 4: Abstention Diagnostics & Scale Benchmark (`1K / 10K / 50K`)

- **`why_empty` Root-Cause Accuracy**: `[PENDING POST-MERGE LIVE RUN]` (10 deterministic cases across all 5 codes)
- **Pre-Write Secret Redaction Guard (`422 REDACTION_BLOCKED`)**: `[PENDING POST-MERGE LIVE RUN]`

| Records | Oldest-Needle R@5 | HTTP Writes/s | Lexical p50 (ms) | Lexical p95 (ms) | SQLite Lexical (MiB) | 384d Vector p50 (ms) | 384d Vector p95 (ms) | SQLite + Vectors (MiB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1,000 | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` |
| 10,000 | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` |
| 50,000 | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` | `[PENDING POST-MERGE LIVE RUN]` |

## 5. Honest Caveats & Methodology Notes

- **Synthetic Evaluation Datasets**: The fixtures in `benchmarks/datasets/` are compact, deterministic benchmarks modeled after LoCoMo, LongMemEval, and BEAM failure modes so anyone can reproduce them locally in under a few minutes without LLM judge costs. They do not substitute for full external leaderboard evaluations on long multi-turn human transcripts.
- **Stage-2 Reranker Check**: Track 3 verifies Stage-2 reranker wiring, top-1 reordering, and fail-open behavior using a local loopback mock `/v1/rerank` server rather than a heavyweight neural cross-encoder checkpoint, keeping the benchmark runnable on any workstation without a dedicated reranker model.
- **Vector-Scan Scale Isolation**: In Track 4b (`1K / 10K / 50K`), the brute-force vector scan latency pass populates `memory_vectors` with deterministic 384-dim `f32` unit vectors and queries a fast loopback mock embedder so the measured p50/p95 latency reflects Thaladex's Rust SQLite BLOB loading and exact cosine scan overhead rather than upstream NPU/GPU inference time.
- **Expected Scaling Ceiling**: Because Thaladex currently uses exact brute-force `f32` vector scanning rather than an ANN/HNSW index, query latency with vectors scales linearly (`O(N * D)`) with corpus size. Corpora exceeding ~50K to 100K vectorized records should expect rising vector-scan latency until an approximate nearest-neighbor index is added.
