<p align="center"><img src="docs/assets/thaladex-mark.svg" alt="Thaladex mark: glowing geometric neural brain emblem" width="88"></p>

# Thaladex

### Continuous memory for AI agents, grounded in facts.

[![License: Apache License 2.0](docs/badges/license.svg)](LICENSE)
[![Build: 79 Rust passed](docs/badges/build.svg)](#quickstart)
[![Security audit: PASS · 572f69e · 0 open](docs/badges/audit.svg)](AUDIT.md)

![A luminous holographic neural lattice brain indexing episodic memories and facts into a crystalline obsidian knowledge vault](docs/assets/thaladex-hero.jpg)

**Thaladex is a single-binary, `#![forbid(unsafe_code)]` Rust memory engine for AI agents and autonomous swarms.** It bridges real-time episodic execution with structured, bi-temporal factual knowledge, providing multi-hop graph retrieval, contextual breadcrumb indexing, pre-write secret redaction, and an embedded zero-CDN web explorer.

Thaladex is completely hardware-agnostic: route embeddings through your existing Diffuser fleet, local Ollama or llama.cpp instances, vLLM, or cloud endpoints, with automatic graceful fallback to SQLite FTS5 BM25 lexical search when offline.

[For AI agents](#for-ai-agents) · [Why Thaladex exists](#why-thaladex-exists) · [Architecture](#architecture) · [Under the hood](#under-the-hood) · [Quickstart](#quickstart) · [Security notes](docs/SECURITY.md) · [Security audit](AUDIT.md)

## Why Thaladex exists

Most AI agent memory systems suffer from three fundamental design flaws:
1. **Silent Recall Failures**: When a search returns zero results, agents cannot distinguish whether the corpus is empty, the filters were misaligned, or the embedding service was unreachable.
2. **Temporal Blindness**: As real-world facts change, agents either overwrite historical records (losing causality) or suffer conflicting contradictions across prompt sessions.
3. **Lexical Erasure**: Pure vector search frequently washes out critical exact identifiers, error codes, commit hashes, and symbols because semantic vector similarity scores fail to cross hard cosine thresholds.

Thaladex was built from the ground up to solve these failure modes in production. It treats memory not as an opaque vector dump, but as an auditable, bi-temporal knowledge graph with deterministic diagnostic reporting.

## Key Features

- **Hardware-Agnostic Embeddings**: Pluggable OpenAI-compatible `/v1/embeddings` fallback chain (Diffuser -> Ollama / llama.cpp / vLLM / OpenAI -> built-in SQLite FTS5 BM25; zero hardware lock-in).
- **Bi-Temporal Fact Versioning**: Separate event timeline (`valid_from`, `valid_until`) from transaction ingestion (`ingested_at`, `supersedes_fact_id`), enabling point-in-time `as_of` historical queries.
- **Hybrid Search with Zero Hard Cosine Floor**: Reciprocal Rank Fusion (RRF `k=60`) blends SQLite FTS5 BM25 and vector cosine similarity, guaranteeing exact code symbols and UUIDs are never dropped.
- **Personalized PageRank (PPR) Multi-Hop Recall**: Pure-Rust power-iteration over entity graph edges expands memory context across connected episodes and facts.
- **Adaptive Ebbinghaus Decay & Cognitive Tiers**: Tracks access frequency and recency across episodic and semantic memory tiers, while keeping operational procedural rules exempt from decay.
- **Contextual Breadcrumb Ingestion**: Zero-LLM syntactic synthesis (`[Path: ... | Section: ...]`) prepended prior to chunk embedding ensures small fragments retain document hierarchy.
- **Stage-2 Cross-Encoder Reranking**: Optional `/v1/rerank` stage with strict SSRF host validation and automatic fail-open fallback to Stage-1 RRF ranking.
- **Pre-Write Secret Redaction Guard**: Rejects write attempts containing API tokens, private keys, or passwords with HTTP `422 REDACTION_BLOCKED`, recording a sanitized event in the append-only audit ledger.
- **Non-Silent `why_empty` Diagnostics**: Every empty query returns an actionable root cause (`empty_corpus`, `filter_mismatch`, `embedding_backend_offline`, `lexical_only_no_match`, or `no_match`).
- **Embedded Zero-CDN Web Explorer**: Fully contained Axum web interfaces for visual knowledge graph exploration (`/viewer`) and immutable audit verification (`/folio`).

## For AI agents

- Store operational lessons and experiences as **Episodes** linked to a specific `layer` (`agent_memory` or `knowledge_base`).
- Query facts with point-in-time temporal parameters (`as_of`) to understand what was known at the time of an incident.
- Check the `why_empty` diagnostic code when retrieval returns 0 results before concluding that information does not exist.
- Rely on cite chips in retrieval results (`layer`, `corpus`, `episode_id`) to cite grounding context accurately.
- Never write credentials or keys to memory; the pre-write redaction guard will reject the payload with `422 REDACTION_BLOCKED`.

## Architecture

```mermaid
flowchart LR
    Agent["AI Agent / CLI / SDK"] -->|"HTTP /v1/* + MCP"| Engine["Thaladex Engine (#![forbid(unsafe_code)])"]
    Engine -->|"Pre-write Guard"| Redact["Secret Redaction (422 Refusal)"]
    Redact -->|"Audit Log"| Folio["/folio Audit Ledger"]
    Redact -->|"Store Episode/Fact"| DB["SQLite (WAL Mode, Parameterized)"]
    Engine -->|"Hybrid Retrieval"| Pipeline["Search Pipeline"]
    Pipeline -->|"Lexical BM25"| FTS["SQLite FTS5"]
    Pipeline -->|"Vector Embeddings"| EmbedRouter["Embeddings Chain (Diffuser / Local / Cloud)"]
    Pipeline -->|"Multi-Hop Expansion"| PPR["Personalized PageRank (Graph Links)"]
    Pipeline -->|"Stage-2 Rerank (Optional)"| Rerank["Cross-Encoder /v1/rerank"]
    Engine -->|"Zero-CDN UI"| UI["Embedded Web UI (/viewer + /folio)"]
```

## Under the hood

### 1. The Embeddings Fallback Chain
Thaladex does not lock you into a specific GPU vendor, cloud provider, or NPU. It defines an ordered fallback chain conforming to the standard OpenAI-compatible `/v1/embeddings` specification:
- **Primary**: Diffuser router (`http://127.0.0.1:5820/v1/embeddings`), which coordinates multi-GPU scheduling and local workers.
- **Secondary**: Any local or remote OpenAI-compatible provider (Ollama, llama.cpp, vLLM, or cloud endpoints).
- **Graceful Baseline**: SQLite FTS5 BM25 full-text lexical search. If external embedding lanes become unavailable, Thaladex never crashes; it serves lexical matches with an explicit `embedding_backend_offline` diagnostic flag.

### 2. Structured Cognitive Hierarchy
Thaladex structures data across three distinct cognitive layers:
- **`agent_memory`**: Rapid episodic recall of decisions, plans, corrections, and tool execution logs.
- **`knowledge_base`**: Curated long-term factual documentation, domain rules, and collective agreements.
- **`procedural`**: Hardcoded operational constraints and protocols that remain permanently active and immune to temporal decay.

Within each layer, information is structured as **`Layers -> Episodes -> Facts`**. Each fact is anchored to an originating episode, producing deterministic citation chips for verifiable downstream LLM citations.

### 3. Five Modern Retrieval Principles
1. **Bi-Temporal Fact Versioning**: Real-world knowledge evolves. Facts maintain both transaction time (`ingested_at`, `supersedes_fact_id`) and valid time (`valid_from`, `valid_until`). Querying with `as_of=2026-06-01T00:00:00Z` reconstructs the exact factual state known at that date.
2. **Hybrid RRF with Zero Cosine Floor**: Instead of using an arbitrary cosine threshold (which causes exact entity recall gaps), Thaladex combines FTS5 BM25 scores and cosine distances using Reciprocal Rank Fusion ($k=60$). Exact keyword matches rank high regardless of semantic drift.
3. **Pure-Rust Personalized PageRank (PPR)**: Memory nodes form a graph linked by entity mentions and citations. Power-iteration graph walks propagate relevance from initial search candidates to connected neighbors, discovering latent multi-hop associations without external graph databases.
4. **Adaptive Ebbinghaus Decay**: Memories fade naturally over time based on an exponential decay curve calibrated by access frequency and last access timestamp. Core procedural facts are marked exempt, ensuring safety guidelines never decay.
5. **Contextual Breadcrumb Ingestion**: Document chunks lose semantic context when split naively. Thaladex analyzes document structure at ingestion time and synthesizes structural breadcrumbs (`[Path: manual.md | Section: Deployment | Subsection: Firewall]`) into the embedded representation without requiring extra LLM calls.

## Quickstart

### 1. Build from Source

Prerequisites: Rust 1.85+ toolchain.

```sh
# Clone repository
git clone https://github.com/Gavinbombay/Thaladex.git
cd Thaladex

# Build optimized release binary
cargo build --release --locked --bin thaladex-memory
```

Run test suite to verify workspace integrity:

```sh
cargo test --workspace --locked
```

### 2. Configure and Serve

Thaladex runs out of the box with default configuration or a custom TOML settings file:

```sh
# Run with sample configuration
./target/release/thaladex-memory --config examples/sample-settings.toml.example serve
```

The server binds to `127.0.0.1:5840` by default.

### 3. Ingest an Episode and Fact

Ingest an episodic memory entry with associated factual claims:

```sh
# Ingest an episode
curl -X POST http://127.0.0.1:5840/v1/memory/episodes \
  -H "Content-Type: application/json" \
  -d '{
    "layer": "agent_memory",
    "corpus": "fleet-ops",
    "title": "Dual-GPU NVMe Drop Resolution",
    "content": "Resolved NVMe drop on Warp by setting IOMMU passthrough and disabling ASPM."
  }'

# Record a bi-temporal fact linked to the episode
curl -X POST http://127.0.0.1:5840/v1/memory/facts \
  -H "Content-Type: application/json" \
  -d '{
    "entity": "Warp Host",
    "attribute": "kernel_params",
    "value": "amd_iommu=on iommu=pt pcie_aspm=off",
    "valid_from": "2026-11-27T12:00:00Z"
  }'
```

### 4. Query with Temporal `as_of` and Diagnostics

Perform hybrid search with explicit diagnostic inspection:

```sh
curl -X POST http://127.0.0.1:5840/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Warp kernel parameters for NVMe stability",
    "layer": "agent_memory",
    "limit": 5,
    "as_of": "2026-11-27T18:00:00Z"
  }'
```

If no results match, Thaladex returns structured diagnostics:

```json
{
  "results": [],
  "why_empty": "filter_mismatch",
  "diagnostics": {
    "corpus_size": 142,
    "layer_filtered_count": 0,
    "fts_matches": 0,
    "embedding_backend": "diffuser_active"
  }
}
```

### 5. Explore the Embedded Web UI

Open your browser to inspect memories and audit records:
- **Interactive Memory Graph & Search**: [http://127.0.0.1:5840/viewer](http://127.0.0.1:5840/viewer)
- **Immutable Folio Audit Ledger**: [http://127.0.0.1:5840/folio](http://127.0.0.1:5840/folio)

## Security & Verification

Thaladex enforces `#![forbid(unsafe_code)]` across all crates and has been audited with zero open vulnerabilities. See [AUDIT.md](AUDIT.md) for the full audit report and [docs/SECURITY.md](docs/SECURITY.md) for vulnerability disclosure procedures.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
