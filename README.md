# Thaladex Memory

A single-binary, `#![forbid(unsafe_code)]` Rust memory engine for AI agents and local knowledge bases. It combines Markdown + code hybrid search (SQLite FTS5 BM25 + vector cosine RRF `k=60`), a structured **Layers -> Episodes -> Facts** memory graph with episode citations, pre-write secret redaction (`422 REDACTION_BLOCKED`), explicit `why_empty` recall diagnostics, and an embedded zero-CDN web UI (`/viewer` and `/folio`).

## Key Features
- **Pluggable `/v1/embeddings` Contract**: Ordered OpenAI-compatible fallback chain (Diffuser -> local Ollama/llama.cpp/vLLM/OpenAI -> zero-dependency FTS5 BM25 lexical fallback) with automatic model/dimension mismatch reindexing.
- **Zero Hard Cosine-Floor Cutoff on Lexical Matches**: Reciprocal Rank Fusion (`k=60`) preserves exact entity/identifier hits even when semantic similarity is low.
- **Structured Episodic & Semantic Layers**: `agent_memory` and `knowledge_base` layers storing cited `Episodes -> Facts` with strict `layer` / `corpus` boundary filtering and `cite_chips`.
- **Non-Silent `why_empty` Diagnostics**: Empty search responses report why (`empty_corpus`, `filter_mismatch`, `embedding_backend_offline`, `lexical_only_no_match`, or `no_match`).
- **Pre-Write Secret Redaction Guard**: Blocks private keys, API keys, and bearer tokens before persistence with HTTP `422 REDACTION_BLOCKED` and logs a sanitized entry to `/folio`.
- **Embedded Loopback UI**: Zero external CDN dependencies (`/viewer` interactive memory graph + search, `/folio` append-only audit ledger).

## Quick Start
```bash
cargo test --workspace --locked
cargo clippy --workspace --all-targets -- -D warnings
cargo run -- --config examples/sample-settings.toml.example serve
```

## 2026 SOTA Retrieval & Memory Upgrades (Pure Rust)

- **Bi-Temporal Fact Versioning**: Facts store `valid_from`, `valid_until`, `ingested_at`, and `supersedes_fact_id`, with point-in-time `as_of` filtering on `GET /v1/memory/facts`.
- **Pluggable Stage-2 Cross-Encoder Reranker**: Optional `rerank_endpoint` (`POST /v1/rerank` via Diffuser or local loopback reranker) with strict SSRF host allowlisting and fail-open fallback to Stage-1 RRF.
- **Pure-Rust Personalized PageRank (PPR)**: Power-iteration multi-hop graph expansion over `Page -> Edge -> Page` links in `src/ppr.rs`.
- **Adaptive Ebbinghaus Decay + Cognitive Tiers**: Tracks `access_count` and `last_accessed_at` across `episodic`, `semantic`, and `procedural` layers (`procedural` facts are exempt from temporal decay).
- **Contextual Breadcrumb Ingestion**: Prepends zero-LLM structured `[Path: ... | Section: ...]` headers before chunk embedding in `src/chunk.rs` and `src/index.rs`.
