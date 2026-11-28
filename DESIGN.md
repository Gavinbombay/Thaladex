# Thaladex Memory Engine Design

## 1. Design Goals

Thaladex is a single-binary, pure-Rust (`#![forbid(unsafe_code)]`) local-first memory engine designed for AI agents. It prioritizes:
- **Auditability**: Every stored fact cites an originating episode (`episode:<id>#fact:<id>`), every mutation and refusal writes to an append-only `folio_audit` table, and every empty search emits a deterministic `why_empty` diagnostic code.
- **Zero-Infrastructure Portability**: All state lives in local Markdown/code files plus bundled SQLite (WAL mode) with FTS5. No external vector database, graph database, or cloud account is required.
- **Fail-Open Optional Acceleration**: External `/v1/embeddings` and `/v1/rerank` services improve semantic recall and precision when available, but Thaladex degrades cleanly to SQLite FTS5 BM25 lexical search when offline.

## 2. Core Subsystems

### 2.1 Markdown & Code Vault Index (`chunk.rs`, `code.rs`, `index.rs`, `store.rs`)
- **Chunking**: Heading-aware ATX Markdown chunking and heuristic source-code chunking with deny-first secret filename filtering (`.env`, private keys, credential files).
- **Contextual Breadcrumb Ingestion**: Before computing chunk embeddings, Thaladex prepends a deterministic zero-LLM structural header (`[source: <path> | section: <heading_path>]`) so small fragments preserve file and heading hierarchy.
- **Incremental Persistence**: Stored in bundled SQLite with FTS5 virtual tables and packed `f32` vector BLOBs, using SHA-256 content digests for incremental embedding reuse and atomic database replacement.

### 2.2 Pluggable Embedding Client (`embedding.rs`, `config.rs`)
- **Ordered Fallback Chain**: Queries an ordered list of OpenAI-compatible `/v1/embeddings` endpoints (e.g., Diffuser -> local Ollama / llama.cpp / vLLM -> FTS5 lexical fallback).
- **SSRF & Concurrency Containment**: Restricts endpoints to loopback by default, explicitly blocks link-local (`169.254.0.0/16`) and cloud metadata hostnames (`metadata.google.internal`), disables HTTP redirects, caps response payloads at 8 MB, and enforces a cross-process file-lock semaphore (`MAX_CONCURRENT_EMBEDDING_QUERIES = 2`).

### 2.3 Multi-Hop Vault PPR & Wired Stage-2 Reranker (`ppr.rs`, `search.rs`, `rerank.rs`)
- **Stage-1 Hybrid Fusion**: Ranks SQLite FTS5 BM25 hits and exact `f32` cosine similarities independently and merges them with Reciprocal Rank Fusion (`RRF`, `k = 60`) with zero hard cosine floor so exact identifiers (UUIDs, SHAs, kernel flags, error codes) are never dropped. Vault chunks are weighted by frontmatter salience, recency, backlink centrality, and supersession status.
- **True Multi-Hop PPR Expansion**:
  - Runs pure-Rust power-iteration Personalized PageRank (`personalized_pagerank`, damping `0.85`, `15` iterations) over the Vault graph (`[[...]]` wiki links, Markdown links, and frontmatter `supersedes`, `superseded_by`, `conflicts_with` edges), seeded by Stage-1 primary hits.
  - Runs undirected shortest-path BFS (`bfs_shortest_paths`) from ordered seeds to record `hop_distance` (`1`, `2`, `3`, ...), the incoming `linking_edge`, and `graph_path` (ordered node chain from seed to target) on every expanded result.
  - Preserves explicit priority tiers: direct `superseded_by`/`supersedes` (tier 0) and `conflicts_with` (tier 1) before PPR-ranked multi-hop neighbors (tier 2), respecting `kind`, `corpus`, and `limit.min(100)`.
- **Wired Stage-2 Cross-Encoder Reranking**:
  - `search_with_config(index, config, embedder, query, limit, opts)` is wired into `mcp.rs` (serving both MCP stdio `search` and HTTP `POST /v1/search`).
  - When `config.rerank_endpoint` is set, Stage-1 over-fetches `limit.saturating_mul(3).clamp(10, 100)` candidates and submits them to `POST /v1/rerank` (default model `bge-reranker`, validated by `validate_rerank_endpoint`).
  - On valid response, primary results are reordered, annotated with `rerank_score`, and the response sets `"reranked": true`.
  - If unconfigured, SSRF-blocked, offline, timed out, or malformed, the pipeline fails open with `"reranked": false` and preserves Stage-1 RRF order.

### 2.4 Unified Hybrid + Entity-Graph Memory Engine (`memory.rs`, `redaction.rs`)
- **Layered Schema**: `layers -> episodes -> facts` stored in `memory_layers.sqlite` (WAL mode, `foreign_keys = ON`). Default layers are `agent_memory`, `knowledge_base`, `episodic`, `semantic`, and `procedural`.
- **Full-Corpus Hybrid Search (No 200-Record Cap)**:
  - Maintains SQLite FTS5 tables (`episodes_fts`, `facts_fts`) with idempotent backfill on `MemoryStore::open()` and synchronized updates on write. Queries are tokenized into safely quoted FTS5 terms joined with `OR` so UUIDs, hyphens, dots, and flags never trigger FTS5 syntax errors.
  - Persists `f32` embeddings in `memory_vectors(record_type, record_id, model, dim, vector)` automatically on write (when an embedding endpoint is configured) and via `/v1/reindex` backfill.
  - `search_records_hybrid` scans the full filtered corpus via FTS5 BM25 + stored vector cosine similarity, fuses ranks with RRF (`k = 60`), and modulates fact scores by `confidence * retention * status_mult`.
- **Deterministic Zero-LLM Entity Graph & Multi-Hop Memory PPR**:
  - Tables: `entities`, `entity_aliases`, `fact_entities`, and `fact_triples(fact_id, subject_entity_id, predicate, object_value)`.
  - On fact write, Thaladex accepts explicit `(subject, predicate, object, aliases)` fields or falls back to deterministic pattern-based extraction and canonicalization (lowercasing, whitespace normalization, and common alias normalization).
  - During `search_records_hybrid`, Thaladex runs `personalized_pagerank` over the memory graph (`episode <-> fact <-> entity` and `fact <-> superseded_fact`) seeded by Stage-1 hits to surface 2-hop+ entity-connected facts, annotating expanded hits with `graph_expanded: true` and `hop_distance`.
- **Bi-Temporal Versioning & Automated Contradiction Consolidation**:
  - Every fact stores `valid_from`, `valid_until`, `ingested_at`, and `supersedes_fact_id`. Queries with `as_of` enforce `valid_from <= as_of AND (valid_until IS NULL OR valid_until > as_of)`.
  - Active facts in the same `(layer, corpus)` sharing `(subject_entity_id, normalized_predicate)` with a different `object_value` are detected as contradictions.
  - Setting `auto_supersede: true` on `POST /v1/memory/facts` or invoking `POST /v1/memory/consolidate` (`apply: false` for dry run, `apply: true` to apply) closes older conflicting facts non-destructively (`status = 'superseded'`, `valid_until = newer.valid_from`, linking `supersedes_fact_id`) and logs `consolidation_supersede` in `folio_audit`.
- **Adaptive Retention Heuristic**:
  - `ebbinghaus_retention` computes `exp(-days / stability).clamp(0.15, 1.0)` where `stability = base_half_life_days * (1 + ln(1 + access_count))` (`45d` default, `180d` for `knowledge_base`/`semantic`, and fixed `1.0` exemption for `procedural`). This is a practical recency/frequency weighting heuristic, not a validated cognitive model.
- **Pre-Write Secret Redaction & Folio Ledger**:
  - Every episode and fact write passes through `redaction::check_secrets` before persistence. Blocked payloads return HTTP `422 REDACTION_BLOCKED` and append a sanitized entry to `folio_audit`.

### 2.5 Dual Surfaces (`mcp.rs`, `http.rs`, `ui.rs`)
- **MCP Stdio (`serve`)**: JSON-RPC 2.0 over stdin/stdout (1 MiB line cap) exposing `search` (with `layer`, `corpus`, `as_of`, and `memory_records`), `read_page`, `backlinks`, `recent_changes`, `append_log`, `memory_add_episode`, `memory_add_fact`, `memory_consolidate`, `memory_layers`, `memory_block_get`, `memory_block_set`, `memory_sleep`, and `memory_ingest_batch`.
- **HTTP API & Embedded UI (`serve-http`)**: Loopback-only Axum server (`1 MiB` request body limit, bounded TCP connection semaphore, bounded concurrent work permits, per-request timeout) serving REST routes plus zero-CDN `/viewer` and `/folio` pages with strict CSP (`frame-ancestors 'none'`), `nosniff`, `X-Frame-Options: DENY`, and client-side HTML entity escaping.

## 3. Scaling Boundaries & Non-Goals

- **Quantized ANN & Multi-Million Scale Envelope**: Vault chunks use exact `f32` cosine scoring, while `memory_vectors` uses the cached pure-Rust two-stage quantized ANN index (`src/ann.rs`, capped at `MAX_ANN_VECTORS = 1_000_000` per DB and `MAX_CACHED_DBS = 16`) with exact `f32` SQLite rescoring and `O(1)` `memory_meta.vec_gen` trigger invalidation. Benchmarked through `250,000` x 384d records (`98.19 ms` p50, `1.0000` R@10 vs exact); corpora exceeding `1,000,000` vectorized records fall back to bounded streaming scan until disk-backed ANN/sharding is added.
- **Zero-LLM Extraction Scope**: Entity/triple extraction is intentionally deterministic and offline-capable. Complex multi-clause narratives without explicit triple fields are still indexed by FTS5 and embeddings, but will not automatically synthesize arbitrary open-IE relations.
- **Single-Node Concurrency**: SQLite WAL supports concurrent readers with serialized writers. High-concurrency multi-writer workloads across separate hosts are out of scope for the embedded SQLite engine.


## v0.2 Cognitive, ANN & Production Resilience Architecture

- **Two-Stage Pure-Rust Quantized ANN (`src/ann.rs`)**: Flat-packed 64-bit sign bitplanes with 2-bit asymmetric query magnitude Carry-Save Adder (CSA) pre-filtering followed by 8-way unrolled symmetric `i8` dot-product scoring and exact `f32` SQLite rescoring (`#![forbid(unsafe_code)]`). Cached per-database in `AnnRegistry` (bounded to `16` DBs) and invalidated strictly via SQLite `AFTER INSERT/UPDATE/DELETE ON memory_vectors` triggers incrementing `memory_meta.vec_gen` (schema v5), avoiding cache thrashing on search audit writes or fact access-count updates.
- **Unified Vault + Memory Stage-2 Reranking**: Both Vault chunks (`search.rs`) and `memory_records` (`mcp.rs::attach_memory_search`) support fail-open `POST /v1/rerank` over-fetching with strict IPv4/IPv6/IMDS SSRF guards and concurrency permits.
- **HippoRAG-2 Entity Synonymy & Opt-In LLM Cognitive Sidecar (`src/cognitive.rs`)**: Entity embeddings (`entity_vectors`) and offline stem/alias overlap populate `entity_synonym_edges` traversed during bounded Memory Graph PPR. When `llm_endpoint` (`/v1/chat/completions`) is configured, Thaladex optionally performs write-time OpenIE extraction (`extract: true`), contextual summaries, and sleep-time semantic contradiction/reflection passes (`POST /v1/memory/sleep`), always failing open to deterministic zero-LLM mode when unconfigured or offline.
- **Pinned Core Memory Blocks & Transactional Batch Ingest**: `memory_blocks` provides always-in-context mutable working memory with optimistic locking (`expected_version` -> HTTP `409`), size caps (`<= 16,384` chars), and pre-write secret redaction. `POST /v1/memory/ingest/batch` writes up to 500 episodes/facts atomically in one SQLite transaction after validating and redacting every item upfront.
