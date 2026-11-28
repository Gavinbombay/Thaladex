<p align="center"><img src="docs/assets/thaladex-mark.svg" alt="Thaladex mark: glowing geometric neural brain emblem" width="88"></p>

# Thaladex

### Local-first, auditable memory engine for AI agents.

[![License: Apache License 2.0](docs/badges/license.svg)](LICENSE)
[![Build: Rust forbid(unsafe_code)](docs/badges/build.svg)](#quickstart)
[![Internal audit: AI-assisted · 0 open](docs/badges/audit.svg)](AUDIT.md)

![A luminous holographic neural lattice brain indexing episodic memories and facts into a crystalline obsidian knowledge vault](docs/assets/thaladex-hero.jpg)

**Thaladex is a portable, single-binary, `#![forbid(unsafe_code)]` Rust memory engine for AI agents, currently in active development (`v0.2.x`).** It combines Markdown/code vault indexing with SQLite-backed episodic and bi-temporal factual memory, hybrid lexical/vector retrieval, multi-hop graph expansion, pre-write secret redaction, and an embedded zero-CDN web explorer.

Thaladex is hardware-agnostic by design: point it at any OpenAI-compatible `/v1/embeddings` endpoint (Diffuser, Ollama, llama.cpp, vLLM, or cloud providers), and it degrades gracefully to built-in SQLite FTS5 BM25 lexical search when embedding backends are offline or unconfigured.

[For AI agents](#for-ai-agents) · [Capabilities & limitations](#capabilities-and-current-limitations) · [Architecture](#architecture) · [Benchmarks](BENCHMARKS.md) · [Quickstart](#quickstart) · [Design](DESIGN.md) · [Security notes](docs/SECURITY.md) · [Internal audit](AUDIT.md)

## Why Thaladex exists

Thaladex targets three recurring failure modes in local agent memory setups:
1. **Silent Recall Failures**: When retrieval returns zero results, agents rarely know whether the corpus is empty, filters excluded everything, or the embedding backend went offline. Thaladex returns explicit `why_empty` root-cause codes.
2. **Temporal Overwrites & Drift**: Mutating facts in place erases historical context and hides contradictions. Thaladex tracks bi-temporal validity windows (`valid_from`, `valid_until`, `ingested_at`, `supersedes_fact_id`) with point-in-time `as_of` queries and automated contradiction consolidation.
3. **Lexical Erasure**: Pure vector pipelines with hard cosine cutoffs frequently drop exact identifiers such as UUIDs, commit SHAs, kernel flags, and error codes. Thaladex fuses SQLite FTS5 BM25 and cosine similarity via Reciprocal Rank Fusion (`k=60`) with no hard cosine floor.

## What is Implemented

- **Unified Hybrid Memory & Vault Retrieval**: Full-corpus SQLite FTS5 BM25 + vector cosine Reciprocal Rank Fusion (`k=60`) across both the Markdown/code vault and the episodic/factual `MemoryStore` (no 200-record scan cap).
- **True Multi-Hop Personalized PageRank (PPR)**: Power-iteration graph expansion across 1-hop, 2-hop, 3-hop, and deeper Vault links (`[[...]]`, Markdown links, and frontmatter `supersedes`/`superseded_by`/`conflicts_with`) with BFS `hop_distance` and `graph_path` tracking, plus entity-graph multi-hop expansion across linked episodes and facts.
- **Unified Stage-2 Cross-Encoder Reranking (Vault + Memory)**: Optional `POST /v1/rerank` stage over-fetching Stage-1 candidates across both Vault `results` (`reranked: true/false`) and `memory_records` (`memory_reranked: true/false`) with strict SSRF validation and automatic fail-open fallback.
- **Pure-Rust Quantized ANN Vector Engine (`src/ann.rs`)**: `#![forbid(unsafe_code)]` two-stage Binary CSA bitplane + symmetric `i8` dot-product index with exact `f32` SQLite rescoring and `O(1)` `memory_meta.vec_gen` trigger invalidation (`98.19 ms` p50 at `250,000` 384d records, `1.0000` Recall@10 vs exact brute force).
- **HippoRAG-2 Entity Synonymy, Opt-In LLM Sidecar & Sleep Consolidation**: Builds dense/offline entity synonym links (`entity_synonym_edges`), supports opt-in OpenAI-compatible `/v1/chat/completions` extraction (`extract: true`) and semantic reflection during `POST /v1/memory/sleep` (always failing open to deterministic zero-LLM mode).
- **Pinned Core Memory Blocks & Transactional Batch Ingest**: Letta-style versioned working memory blocks (`GET`/`PUT /v1/memory/blocks`, optimistic concurrency `expected_version` with HTTP `409`, pre-write redaction) plus atomic `POST /v1/memory/ingest/batch` (up to 500 items per transaction).
- **Bi-Temporal Fact Versioning & Contradiction Consolidation**: Tracks event time (`valid_from`, `valid_until`) alongside ingestion time (`ingested_at`), supports point-in-time `as_of` queries, and resolves conflicting active `(subject, predicate)` facts via `auto_supersede: true` or `POST /v1/memory/consolidate`.
- **Deterministic Zero-LLM Entity & Triple Extraction**: Extracts canonicalized entities, aliases, and `(subject, predicate, object)` triples deterministically on write without requiring an external LLM call.
- **Adaptive Retention Heuristic & Cognitive Layers**: Applies an exponential retention weighting curve (`exp(-t / S)`) modulated by access frequency and recency across `agent_memory`, `knowledge_base`, `episodic`, and `semantic` layers, while keeping `procedural` facts exempt from decay.
- **Contextual Breadcrumb Ingestion**: Prepends zero-LLM structural headers (`[source: ... | section: ...]`) before chunk embedding so split excerpts retain document hierarchy.
- **Pre-Write Secret Redaction Guard**: Rejects writes containing common API keys, private keys, or provider tokens with HTTP `422 REDACTION_BLOCKED` and logs a sanitized event to the append-only `folio_audit` ledger.
- **Non-Silent `why_empty` Diagnostics**: Every empty search returns a deterministic code (`empty_corpus`, `filter_mismatch`, `embedding_backend_offline`, `lexical_only_no_match`, or `no_match`).
- **Dual MCP + HTTP Surfaces & Embedded Zero-CDN UI**: Exposes MCP stdio tools (`search`, `read_page`, `backlinks`, `recent_changes`, `append_log`, `memory_add_episode`, `memory_add_fact`, `memory_consolidate`, `memory_layers`, `memory_block_get`, `memory_block_set`, `memory_sleep`, `memory_ingest_batch`) and a loopback-only Axum HTTP API with `/viewer` and `/folio`.

## Capabilities and Current Limitations

Thaladex is engineered for transparency. Before adopting it, review its current boundaries:

| Area | Current Implementation | Known Limitation |
| :--- | :--- | :--- |
| **Vector Indexing** | Cached pure-Rust two-stage quantized ANN (Binary CSA + symmetric `i8`) with exact `f32` SQLite rescoring (`src/ann.rs`) | In-memory ANN is capped at `1,000,000` vectors per DB (`MAX_ANN_VECTORS`) and `16` cached DBs (`MAX_CACHED_DBS`); benchmarked through `250,000` x 384d (`98.19 ms` p50, `1.0000` R@10 vs exact). Multi-million-record corpora will need disk-backed ANN/sharding (see [BENCHMARKS.md](BENCHMARKS.md)). |
| **Entity & Triple Extraction** | Deterministic zero-LLM pattern matching, canonicalization, and explicit triple fields | Not an LLM-driven open-IE pipeline. Free-form prose outside supported patterns links via lexical/vector similarity unless explicit `subject`/`predicate`/`object` fields are supplied. |
| **Temporal Decay** | Adaptive exponential retention heuristic (`exp(-t / S)`) with `procedural` exemption | A practical scoring heuristic for recency and reinforcement, not a clinically validated cognitive model. |
| **Deployment Topology** | Single-node local SQLite (WAL mode), loopback-only HTTP + MCP stdio | Not a distributed multi-node cluster or multi-tenant cloud service. |
| **Security Review** | AI-assisted internal security audit (`0` open findings) + automated regression tests | Not an independent third-party security firm certification (see [AUDIT.md](AUDIT.md)). |

## For AI agents

- Record session context as **Episodes** under an explicit `layer` (`agent_memory`, `knowledge_base`, `episodic`, `semantic`, or `procedural`) and `corpus`.
- Attach structured **Facts** to episodes with optional `subject`, `predicate`, `object`, `valid_from`, and `auto_supersede: true` so updates close superseded windows non-destructively.
- Pass `as_of` (RFC 3339 timestamp) to `/v1/search` or `/v1/memory/facts` when reconstructing historical state.
- Inspect `why_empty` before assuming information does not exist.
- Never write secrets or credentials; pre-write redaction rejects them with `422 REDACTION_BLOCKED`.

## Architecture

```mermaid
flowchart LR
    Agent["AI Agent / CLI / MCP Client"] -->|"HTTP /v1/* + MCP stdio"| Engine["Thaladex Engine (#![forbid(unsafe_code)])"]
    Engine -->|"Pre-write Guard"| Redact["Secret Redaction (422 Refusal)"]
    Redact -->|"Audit Log"| Folio["folio_audit Ledger (/folio)"]
    Redact -->|"Persist"| DB["SQLite WAL (Vault + Memory + Entity Graph)"]
    Engine -->|"Hybrid Retrieval"| Pipeline["Search Pipeline"]
    Pipeline -->|"Lexical BM25"| FTS["SQLite FTS5"]
    Pipeline -->|"Embeddings (Optional)"| EmbedRouter["/v1/embeddings Chain (Diffuser / Local / Cloud)"]
    Pipeline -->|"Multi-Hop Graph"| PPR["Personalized PageRank + BFS Paths"]
    Pipeline -->|"Stage-2 Rerank (Optional)"| Rerank["Cross-Encoder /v1/rerank (Fail-Open)"]
    Engine -->|"Zero-CDN UI"| UI["Embedded Loopback UI (/viewer + /folio)"]
```

See [DESIGN.md](DESIGN.md) for the full schema, retrieval pipeline, and scaling analysis.

## Benchmarks & Reproducibility

Thaladex ships a self-contained, zero-dependency Python 3 benchmark suite under [`benchmarks/`](benchmarks/) that drives the compiled `thaladex-memory` HTTP binary across four evaluation tracks (multi-hop PPR, bi-temporal updates and consolidation, lexical-erasure stress tests + Stage-2 reranking, and `why_empty` abstention + `1K / 10K / 50K` scale latency).

See [BENCHMARKS.md](BENCHMARKS.md) for full methodology, results, and caveats.

```sh
# Quick lexical smoke benchmark (1,000 scale records)
python3 benchmarks/run_benchmarks.py --binary target/release/thaladex-memory --quick --scales 1000

# Full hybrid + scale benchmark against a local OpenAI-compatible embedding endpoint
python3 benchmarks/run_benchmarks.py \
  --binary target/release/thaladex-memory \
  --embedding-endpoint http://127.0.0.1:18610/v1/embeddings \
  --embedding-model bge-small-en-v1.5 \
  --scales 1000,10000,50000 \
  --out benchmarks/results.json
```

## Quickstart

### 1. Build and Test from Source

Prerequisites: Rust 1.85+ toolchain.

```sh
git clone https://github.com/Gavinbombay/Thaladex.git
cd Thaladex

cargo build --release --locked --bin thaladex-memory
cargo test --workspace --locked
```

### 2. Configure and Serve

`thaladex-memory` takes a TOML or JSON configuration path followed by a mode (`index`, `serve` for MCP stdio, or `serve-http` for the loopback HTTP server):

```sh
mkdir -p ./vault ./state
./target/release/thaladex-memory examples/sample-settings.toml.example serve-http
```

The sample configuration binds to `127.0.0.1:15830` (`Config::default()` binds to `127.0.0.1:5890`). Non-loopback bind addresses are rejected at startup.

### 3. Ingest an Episode, Record a Bi-Temporal Fact, and Consolidate

```sh
# 1. Ingest an episode
curl -sS -X POST http://127.0.0.1:15830/v1/memory/episodes \
  -H "Content-Type: application/json" \
  -d '{
    "layer": "procedural",
    "corpus": "fleet-ops",
    "title": "Dual-GPU NVMe Drop Resolution",
    "content": "Resolved NVMe drop on Warp by setting IOMMU passthrough and disabling ASPM."
  }'

# 2. Record a bi-temporal fact linked to episode_id 1
curl -sS -X POST http://127.0.0.1:15830/v1/memory/facts \
  -H "Content-Type: application/json" \
  -d '{
    "episode_id": 1,
    "statement": "Warp host kernel_params is amd_iommu=on iommu=pt pcie_aspm=off.",
    "subject": "Warp host",
    "predicate": "kernel_params",
    "object": "amd_iommu=on iommu=pt pcie_aspm=off",
    "valid_from": "2026-11-27T12:00:00Z",
    "auto_supersede": true,
    "confidence": 0.95
  }'

# 3. Optional: inspect or apply contradiction consolidation across a corpus
curl -sS -X POST http://127.0.0.1:15830/v1/memory/consolidate \
  -H "Content-Type: application/json" \
  -d '{"corpus": "fleet-ops", "apply": true}'
```

### 4. Search with Temporal `as_of` and Explicit Diagnostics

```sh
curl -sS -X POST http://127.0.0.1:15830/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Warp kernel parameters for NVMe stability",
    "layer": "procedural",
    "corpus": "fleet-ops",
    "limit": 5,
    "as_of": "2026-11-27T18:00:00Z"
  }'
```

When a query finds no matches, `/v1/search` reports a deterministic `why_empty` reason rather than failing silently:

```json
{
  "mode": "keyword-only",
  "model": "bge-small-en-v1.5",
  "reranked": false,
  "why_empty": "filter_mismatch",
  "cite_chips": [],
  "results": [],
  "memory_records": []
}
```

### 5. Explore the Embedded Web UI

Open the loopback web interfaces in a local browser:
- **Interactive Memory Graph & Search**: `http://127.0.0.1:15830/viewer`
- **Append-Only Folio Audit Ledger**: `http://127.0.0.1:15830/folio`

## Security & Verification

Thaladex enforces `#![forbid(unsafe_code)]` across the workspace, validates upstream embedding/rerank URLs against loopback/allowlist rules, blocks cloud metadata endpoints, enforces pre-write secret redaction, and applies strict CSP/framing headers to embedded UI routes. See [AUDIT.md](AUDIT.md) for the AI-assisted internal security review report and [docs/SECURITY.md](docs/SECURITY.md) for vulnerability disclosure procedures.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.
