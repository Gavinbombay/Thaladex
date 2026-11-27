<p align="center">
  <img src="docs/assets/thaladex-mark.svg" width="88" height="88" alt="Thaladex Mark" />
</p>

# Thaladex

<p align="center">
  <img src="docs/assets/build.svg" alt="build: passing" />
  <img src="docs/assets/license.svg" alt="license: MIT" />
  <img src="docs/assets/audit.svg" alt="audit: verified" />
</p>

<p align="center">
  <img src="docs/assets/thaladex-hero.png" width="100%" alt="Thaladex Neural Memory Architecture Hero Art" />
</p>

A single-binary, `#![forbid(unsafe_code)]` Rust memory engine for autonomous AI agents and structured knowledge graphs. Thaladex combines multi-layer episodic memory, contextual breadcrumb indexing, bi-temporal fact versioning, Personalized PageRank (PPR) multi-hop retrieval, pre-write secret redaction, and an embedded zero-CDN web explorer.

Thaladex is hardware-agnostic: connect embedding lanes through any standard OpenAI-compatible `/v1/embeddings` endpoint (Diffuser, Ollama, llama.cpp, vLLM, OpenAI), or run fully offline with zero external dependencies via built-in SQLite FTS5 BM25 search.

## Key Features

- **Pluggable `/v1/embeddings` Router**: Ordered OpenAI-compatible fallback chain (Diffuser -> local Ollama/llama.cpp/vLLM/OpenAI -> zero-dependency FTS5 BM25 lexical fallback) with automatic dimension and model mismatch reindexing.
- **Bi-Temporal Fact Versioning**: Track both event time (`valid_from`, `valid_until`) and transaction time (`ingested_at`, `supersedes_fact_id`), enabling point-in-time `as_of` temporal queries across evolving knowledge graphs.
- **Graph Retrieval via Personalized PageRank (PPR)**: Pure-Rust power-iteration multi-hop expansion over entity links, blending semantic similarity, lexical rank, and graph centrality into candidate scoring.
- **Adaptive Ebbinghaus Decay and Cognitive Tiers**: Tracks access frequency and recency across episodic, semantic, and procedural tiers (procedural memory remains exempt from temporal decay).
- **Zero Hard Cosine-Floor Cutoffs**: Reciprocal Rank Fusion (RRF `k=60`) preserves exact entity, symbol, and identifier hits even when embedding vector distance is high.
- **Contextual Breadcrumb Ingestion**: Zero-LLM header synthesis (`[Path: ... | Section: ...]`) prepended prior to chunk embedding, ensuring small fragments retain full document hierarchy.
- **Stage-2 Cross-Encoder Reranking**: Optional `/v1/rerank` stage with strict SSRF host validation and automatic fail-open fallback to Stage-1 RRF ranking.
- **Pre-Write Secret Redaction Guard**: Blocks private keys, API tokens, and credentials before persistence with HTTP `422 REDACTION_BLOCKED`, recording sanitized audit logs to `/folio`.
- **Non-Silent `why_empty` Recall Diagnostics**: Empty retrieval results explicitly diagnose root causes (`empty_corpus`, `filter_mismatch`, `embedding_backend_offline`, `lexical_only_no_match`, or `no_match`).
- **Embedded Zero-CDN Web Explorer**: Fully contained Axum web interfaces for visual knowledge graph exploration (`/viewer`) and immutable audit verification (`/folio`).

## Architecture

```
                             +-------------------------------+
                             |    AI Agent / Orchestrator    |
                             +---------------+---------------+
                                             | HTTP JSON API
                                             v
                             +-------------------------------+
                             |       Thaladex Engine         |
                             |   #![forbid(unsafe_code)]     |
                             +---------------+---------------+
                                             |
            +--------------------------------+-------------------------------+
            |                                |                               |
            v                                v                               v
+-----------------------+        +-----------------------+       +-----------------------+
|  Secret Redaction     |        |  Bi-Temporal Facts    |       |  Cognitive Tiers      |
|  Pre-write Guard      |        |  valid_from / as_of   |       |  Episodic / Semantic  |
+-----------------------+        +-----------------------+       +-----------------------+
            |                                |                               |
            +--------------------------------+-------------------------------+
                                             |
                                             v
                      +--------------------------------------+
                      |      Hybrid Retrieval Pipeline       |
                      |  FTS5 BM25 + Vector Cosine + PPR     |
                      +------------------+-------------------+
                                         |
            +----------------------------+---------------------------+
            |                                                        |
            v                                                        v
+-----------------------+                                +-----------------------+
| Pluggable Embeddings  |                                | SQLite + Embedded UI  |
| Diffuser / Ollama /   |                                | /viewer (Graph UI)    |
| llama.cpp / Cloud     |                                | /folio (Audit Ledger) |
+-----------------------+                                +-----------------------+
```

## Quick Start

### Build and Test

```bash
# Build workspace
cargo build --workspace --locked --release

# Run comprehensive test suite
cargo test --workspace --locked

# Run strict clippy analysis
cargo clippy --workspace --all-targets -- -D warnings
```

### Configuration and Service Run

Copy the sample configuration file and customize your storage paths and embedding backend:

```bash
cp examples/sample-settings.toml.example settings.toml
cargo run --release -- --config settings.toml serve
```

Access the embedded web interfaces:
- Knowledge Graph Viewer: `http://127.0.0.1:5840/viewer`
- Immutable Audit Folio: `http://127.0.0.1:5840/folio`

## Documentation

- [Architecture and Design](DESIGN.md)
- [Security Model and Audit](AUDIT.md)
- [Security Policy and Disclosure](docs/SECURITY.md)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
