# Thaladex Memory Design

## Architecture
1. **Markdown & Code Vault Index (`chunk.rs`, `code.rs`, `index.rs`, `store.rs`)**: Heading-aware ATX Markdown chunking and heuristic source code chunking with deny-first secret filename filtering, stored in bundled SQLite + FTS5 + f32 vector blobs with SHA-256 incremental reuse and atomic database swaps.
2. **Pluggable Embedding Client (`embedding.rs`)**: Ordered `/v1/embeddings` chain with strict host allowlisting, response byte caps, and bounded cross-process query concurrency (`MAX_CONCURRENT_EMBEDDING_QUERIES = 2`), failing closed to FTS5 BM25 lexical recall when offline.
3. **Structured Memory Layers & Audit Ledger (`memory.rs`, `redaction.rs`)**: SQLite-backed `layers -> episodes -> facts` tables with foreign-key citations (`episode:<id>#fact:<id>`), pre-write secret redaction (`422 REDACTION_BLOCKED`), and an append-only `folio_audit` table.
4. **Hybrid Search & Diagnostics (`search.rs`)**: RRF (`k=60`) fusion with salience/recency/centrality/supersession weighting, 1-hop graph expansion, explicit `why_empty` diagnostics, and `cite_chips`.
5. **Dual Surfaces (`mcp.rs`, `http.rs`, `ui.rs`)**: MCP stdio JSON-RPC server plus bounded Axum loopback HTTP server (`127.0.0.1`) serving REST endpoints, `/viewer`, and `/folio` with zero external CDN dependencies.

## 2026 SOTA Retrieval & Memory Upgrades (Pure Rust)

- **Bi-Temporal Fact Versioning**: Facts store `valid_from`, `valid_until`, `ingested_at`, and `supersedes_fact_id`, with point-in-time `as_of` filtering on `GET /v1/memory/facts`.
- **Pluggable Stage-2 Cross-Encoder Reranker**: Optional `rerank_endpoint` (`POST /v1/rerank` via Diffuser or local loopback reranker) with strict SSRF host allowlisting and fail-open fallback to Stage-1 RRF.
- **Pure-Rust Personalized PageRank (PPR)**: Power-iteration multi-hop graph expansion over `Page -> Edge -> Page` links in `src/ppr.rs`.
- **Adaptive Ebbinghaus Decay + Cognitive Tiers**: Tracks `access_count` and `last_accessed_at` across `episodic`, `semantic`, and `procedural` layers (`procedural` facts are exempt from temporal decay).
- **Contextual Breadcrumb Ingestion**: Prepends zero-LLM structured `[Path: ... | Section: ...]` headers before chunk embedding in `src/chunk.rs` and `src/index.rs`.
