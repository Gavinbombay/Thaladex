# Thaladex Competitive Benchmark Plan & Baseline Record (Road to v1.0)

Status: Locked Protocol v1.0 (Pre-v1 Shootout Plan)
Date: 2026-12-08
Scope: Broad, transparent, reproducible apples-to-apples competitive evaluation of local-first and open agent memory engines before Thaladex v1.0.

---

## 1. Purpose & Design Philosophy

The goal of this benchmark suite is to establish a broad, transparent, reproducible, apples-to-apples comparison across authentic local-first and zero-or-minimal-LLM-write memory engines under a single locked protocol before Thaladex v1.0 ships.

Every competitor is measured on the exact same datasets, hardware, downstream answering LLM, and deterministic judge, capturing both quality and systems-physics metrics:

- **Judge-free retrieval quality**: Recall@k (Recall@5, Recall@10) over ground-truth evidence turns or sessions.
- **End-to-end QA quality**: LLM-as-Judge binary accuracy (plus Token F1 and Exact Match) under a locked answering model and locked judge prompt.
- **Write-time LLM cost**: Total write-time LLM calls (target: 0 for pure local-first engines).
- **Discrete GPU VRAM footprint**: Discrete GPU VRAM consumed by the memory path (target: 0 B; NPU/iGPU/CPU memory path leaves 100% of discrete GPU VRAM free for the LLM).
- **Latency & resource footprint**: Query latency p50 / p95 (ms), ingest wall-clock time (s), peak RSS (MiB), tokens returned per query, and sessions used.
- **Tamper-evident provenance**: Raw JSONL traces, summary JSON, and SHA-256 manifests for every run.

---

## 2. Existing Thaladex v0.3 / v0.3.3 Baseline Record

All baseline figures below are preserved intact as the pre-v0.4 / v1.0 reference record.

### 2.1 Reference Hardware & Architecture

- **Primary Controller (NUC)**: Intel Core Ultra 9 285H, 60 GiB system RAM, NVMe SSD.
  - Embeddings: Intel NPU (`bge-small-en-v1.5`, 384d).
  - Stage-2 Reranker: Intel Arc 140T iGPU (`bge-reranker-v2-m3` FP16).
  - Memory path discrete GPU VRAM: **0 B**.
- **LLM Sidekick Node (Echo)**: NVIDIA RTX 3060 12 GB discrete GPU.
- **Engine implementation**: Pure Rust with `#![forbid(unsafe_code)]`, SQLite WAL storage, memory-mapped `.tseg` ANN segments.

### 2.2 Scale `.tseg` ANN Index Performance

| Corpus Scale (384d) | Warm p50 Latency | RAM Footprint | Recall@10 |
| --- | --- | --- | --- |
| 250K vectors x 384d | 0.98 ms | ~38 MiB | 1.0000 |
| 1M vectors x 384d | 2.34 ms | 120 MiB | 0.9967 |

### 2.3 Stage-2 Reranker Shootout (LoCoMo Stage-1 -> Stage-2)

- **Stage-1 LoCoMo baseline**: R@10 = `0.6694`.
- **`bge-reranker-v2-m3` (FP16, Intel Arc 140T iGPU)**: R@10 = `0.7439` (**+7.45 pts**), 96.9 ms p50 per 20 docs, **0 B discrete GPU VRAM**.
- **`ms-marco-MiniLM-L6-v2`**: **+3.45 pts** lift at 11.7 ms p50.

### 2.4 End-to-End Judge Slices (Qwen3-8B-Q4_K_M, temp=0, seed=42, `/no_think`)

#### LoCoMo-10 (200 QA slice)
- `no_memory`: **20.0%**
- `FTS5` (lexical only): **37.0%**
- `vector_only`: **45.5%**
- `hybrid` (Stage-1 RRF + graph): **39.0%**
- `hybrid+rerank` (Stage-1 + Stage-2 reranker): **50.5%** (Retrieval R@10 = `0.7358`)

#### LongMemEval Oracle (150 QA slice)
- `hybrid+rerank`: **40.67%** accuracy, **0.8896** Session R@10, **4x** multi-session lift (`4% -> 16%`).

### 2.5 3-Model Head-to-Head Shootout (v0.3.3, 1,796 turns / 121 sessions)

| Model | Thaladex v0.3.3 | Mem0 | Qdrant | ChromaDB | 8K Window |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | **50.4% (#1)** | 43.0% | 39.3% | 39.3% | 16.2% |
| Qwen3-30B-Instruct | **64.9% (#1)** | 61.3% | 56.1% | 55.8% | 19.7% |
| Qwen3-30B-Thinking | **43.5% (#1)** | 11.6% | 38.2% | 37.2% | 12.9% |

#### Resource & Efficiency Comparison (v0.3.3 Shootout)

| Metric | Thaladex v0.3.3 | Mem0 |
| --- | --- | --- |
| Ingest wall time | **41.7 s** | 101 min to 5.99 h |
| Write-time LLM calls | **0** | 518 |
| Peak RSS | **14.9 - 20.6 MiB** | 145 - 187 MiB |
| GPU power draw during memory ops | **35 - 56 W** | 205 - 210 W |

---

## 3. Public LoCoMo Landscape & Methodology Caveats

Published agent-memory benchmarks frequently produce non-comparable numbers. Our protocol explicitly accounts for the following known failure modes:

1. **No official LoCoMo leaderboard**: Different papers and vendors cherry-pick subsets, exclude categories (such as Adversarial / Category 5), or alter turn formatting.
2. **15+ point protocol variance**: Changing the answering model, prompt template, context token budget, or top-k cutoff routinely swings headline accuracy by 15+ percentage points even on the exact same retriever.
3. **Self-reported 90%+ scores are non-comparable**: Systems reporting 90%+ on LoCoMo typically use frontier cloud LLMs for both write-time fact extraction and read-time synthesis, unconstrained token budgets, or lenient judge prompts.
4. **LLM-as-Judge variance**: Judge model family, temperature, and prompt wording introduce systematic bias. All comparisons in this suite lock the judge model, prompt, temperature (`0`), and seed (`42`).
5. **`locomo-audit` findings**: Prior audits of LoCoMo evaluations uncovered evidence leakage, inconsistent session timestamp injection, and answer-key formatting edge cases. We preserve verbatim dialogue IDs (`D<session>:<turn>`) and raw session dates.
6. **Judge-free Recall@k stability**: Because LLM judges remain noisy across model families, judge-free Recall@5 and Recall@10 over ground-truth evidence IDs are first-class primary metrics alongside LLM-judge accuracy.

---

## 4. Locked Multi-Competitor Protocol (v1.0)

### 4.1 Primary Metrics (Mandatory for Every Run)

- `recall_at_k` (Recall@5 and Recall@10, judge-free over ground-truth evidence IDs)
- `judge_acc` (deterministic LLM-as-Judge binary accuracy)
- `write_llm_calls` (total LLM calls invoked during ingest/write)
- `memory_vram_mib` (discrete GPU VRAM MiB consumed by the memory subsystem; target 0.0)
- `latency_p50_ms` and `latency_p95_ms` (end-to-end query retrieval latency in ms)
- `ingest_secs` (total wall-clock ingest time in seconds)
- `peak_rss_mib` (peak resident set size in MiB of the memory process)

### 4.2 Secondary Metrics & Provenance

- `tokens_returned` (mean and total context tokens returned per query)
- `sessions_used` (distinct sessions surfaced in retrieved context)
- `token_f1` and `exact_match` (lexical QA diagnostics)
- `sha256_manifest` (SHA-256 digests of config, raw JSONL trace, and summary JSON)

### 4.3 Fixed Stack & Datasets

- **Answering & Judge LLM**: Locked per shootout tier (local Qwen3-8B-Q4_K_M / Qwen3-30B-Instruct, `temp=0`, `seed=42`, `/no_think` where applicable).
- **Datasets**:
  - LoCoMo-10 (standard 200 QA slice + full ~1,540 non-adversarial QA option, preserving Category 1-4 and optional Category 5 reporting separately).
  - LongMemEval Oracle (150 QA slice and full cleaned splits).
- **Mandatory Baselines**:
  - `no_memory` (lower bound)
  - `fts5_baseline` (SQLite FTS5 BM25 lexical only)
  - `hybrid_rrf_baseline` (BM25 + local embeddings RRF)
  - **Modern full-context / fixed-VRAM ceilings**: 32K, 64K, and 128K context-window baselines under the fixed-VRAM physics protocol (Section 7.1).

---

## 5. Priority Competitors & Researched Integration Surfaces

### 5.1 Highest-Priority Local-First Peers

| Competitor | Repo / Origin | Architecture | Install / Runtime | Ingest & Query Surface | Write LLM Calls |
| --- | --- | --- | --- | --- | --- |
| **OmniMem** | `richarvey/OmniMem` | Single Rust binary + SQLite + ONNX Runtime (`all-MiniLM-L6-v2`) | Binary / Docker / `omnimem serve` | MCP streamable HTTP (`http://127.0.0.1:8765/mcp`): `remember`, `remember_document`, `recall` | 0 by default (optional Anthropic key for extraction) |
| **engram-rs** | `kael-bit/engram-rs` | Rust + local SQLite; 3-layer time axis (Buffer/Working/Core) + topic tree | Cargo binary / local HTTP server (`:3917`) | HTTP JSON: `POST /memories`, `POST /recall` (`budget_tokens`), `POST /topic` | 0 for raw ingest; optional LLM promotion gates |
| **Hindsight / hindsight-rs** | `hindsightai/hindsight` (formerly `vectorize-io/hindsight`) | Retain / Recall / Reflect engine; embedded `pg0` or Docker | `curl -fsSL https://hindsight.ai/get-cli \| bash` or Docker (`:8888` API, `:9999` UI) | HTTP API (`http://localhost:8888`), CLI (`hindsight`), Python/TS/Go SDKs (`retain`, `recall`, `reflect`) | Uses LLM for Reflect / extraction unless configured otherwise |
| **Talamus core** | `ampres-ai/talamus` | Local-first cited Markdown + bitemporal history per workspace | `pipx install "talamus[mcp]"` or `uvx` | CLI (`talamus setup`, `talamus ingest`, `talamus ask`) + stdio MCP server | Configurable (plain search local; LLM backend optional via Ollama/CLI) |
| **Pure Rust+SQLite zero-LLM peers** | Logica Mind, Nexus Memory, ICM, zeromem, Mnemosyne-style engines | Single-binary Rust + SQLite, zero write-time LLM | Binary / crate | CLI or local HTTP/MCP | 0 |

*Note on `engram-rs` disambiguation*: `kael-bit/engram-rs` is the AI agent hierarchical memory engine on port `3917`; `blackfall-labs/engram-rs` is an Ed25519 `.eng` archive/VFS crate and is not a memory competitor.

### 5.2 High-Visibility Ecosystem Context Competitors

| Competitor | Repo / Package | Install / Runtime | Ingest & Query Surface | Notes |
| --- | --- | --- | --- | --- |
| **Mem0 (OSS)** | `mem0ai/mem0` | `pip install mem0ai` | Python SDK (`Memory.add`, `Memory.search`) | Already benchmarked in v0.3.3 (518 write LLM calls, 101m-5.99h ingest) |
| **Cognee** | `topoteretes/cognee` | `pip install cognee` / `uv pip install cognee` | Async Python (`cognee.remember`, `cognee.recall`, `cognee.forget`) + `cognee-cli` (`remember`, `recall`, `demo`) | Knowledge graph + vector/relational; requires `LLM_API_KEY` for graph cognify |
| **Graphiti (Zep)** | `getzep/graphiti` | `pip install graphiti-core` (or `[falkordb]`) + Neo4j/FalkorDB | Async Python (`Graphiti.add_episode`, `Graphiti.search`) + MCP server | Temporal knowledge graph; uses LLM to extract entities/edges |
| **Letta / LangMem** | `letta-ai/letta`, `langchain-ai/langmem` | Python packages / server | REST / Python SDK | Agent-managed memory editing; high write-time LLM usage |

### 5.3 Simple Baselines

- **SQLite FTS5 only** (`fts5_baseline.py` in `competitor_adapters/`): Zero external dependencies, deterministic BM25 ranking over identical chunks.
- **Hybrid BM25 + local embeddings RRF**: SQLite FTS5 + identical NPU `bge-small-en-v1.5` cosine similarity combined via Reciprocal Rank Fusion.

---

## 6. Open Harnesses Worth Adapting

1. **Thaladex `benchmarks/external/eval_e2e_judge.py`**: Primary harness (zero-dependency Python 3 stdlib, deterministic judge, JSONL traces, SHA-256 manifests). The new `competitor_adapters/` package plugs directly into this protocol.
2. **Mem0 `memory-benchmarks`**: Useful reference for LoCoMo prompt templates and competitor adapter conventions.
3. **Mnemoverse protocol**: Standardized memory evaluation interface and cross-dataset reporting.
4. **Datapace `agent-memory-benchmark`**: Clean adapter abstraction for local and hosted memory backends.
5. **Agent Memory Benchmark (AMB)**: Structured multi-category evaluation splits and failure taxonomy.
6. **Lobu harness**: Lightweight end-to-end retrieval + QA evaluation runner.

---

## 7. Road-to-v1 Additions

### 7.1 32K / 64K / 128K Context-Window & Fixed-VRAM Physics Protocol

Modern local LLMs advertise 32K, 64K, and 128K context windows, which raises a fair engineering question: why use a memory engine instead of stuffing the entire conversation into the prompt?

To answer this rigorously on real 12 GB discrete GPU hardware (RTX 3060 12 GB):

- **Fixed-VRAM budget**: Fix total discrete GPU VRAM at 12 GB (or target tier). Measure KV-cache VRAM growth, max batch/context ceiling before OOM or CPU offload, time-to-first-token (TTFT), and tokens/sec at 8K, 32K, 64K, and 128K context lengths.
- **Accuracy vs. Context-Length & Latency Frontier**: Compare full-context 32K/64K/128K baselines directly against Thaladex (`<= 2K-4K` retrieved context, 0 B memory VRAM) on LoCoMo and LongMemEval.
- **Physics takeaway**: Quantify the exact crossover point where full-context KV cache either spills off-GPU (collapsing tok/s) or suffers lost-in-the-middle degradation, while Thaladex holds constant sub-100ms retrieval and 0 B discrete VRAM overhead.

### 7.2 Seesaw Imbalance Root-Cause Study

In v0.3 E2E evaluations, `hybrid` (Stage-1 RRF + graph) scored 39.0% vs `vector_only` 45.5% before Stage-2 reranking lifted `hybrid+rerank` to 50.5%. On multi-category slices, tuning lexical/vector/graph weights often exhibits a "seesaw" where improving Single-Hop or Multi-Hop degrades Temporal or Open-Domain recall.

Before locking v1.0 defaults, the shootout includes a dedicated root-cause study:

- **Per-category Recall@k decomposition**: Separate Stage-1 lexical (BM25), dense vector, and entity-graph PPR contributions across LoCoMo categories (Multi-Hop, Temporal, Open-Domain, Single-Hop, Adversarial) and LongMemEval categories (single-session, multi-session, temporal-reasoning, knowledge-update).
- **Rank-fusion diagnostics**: Measure candidate overlap, RRF `k` sensitivity, score calibration skew, and graph-hub over-boosting.
- **Stage-2 rescue vs. Stage-1 headroom**: Quantify how many misses are Stage-1 candidate misses (unrecoverable by reranker) vs. Stage-1 ordering errors (rescued by `bge-reranker-v2-m3`).

---

## 8. Execution Checklist for Next Week Shootout

1. Verify `competitor_adapters/selftest.py` passes cleanly on NUC (`fts5_baseline` + contract checks + SHA-256 manifest verification).
2. Run `thaladex_adapter` and `fts5_baseline` on the locked LoCoMo-10 (200 QA and optional ~1,540 non-adversarial QA) and LongMemEval Oracle (150 QA) slices.
3. Bring up each priority peer (`OmniMem`, `engram-rs`, `Hindsight`, `Talamus`, `Cognee`/`Graphiti`) in isolated working directories with fresh state per dataset.
4. Capture full `RunMetrics` + raw JSONL traces + SHA-256 manifests for every arm.
5. Publish full tables, latency/RSS/VRAM plots, and SHA-256 verification bundles before tagging Thaladex v1.0.
