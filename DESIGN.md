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
  - When `config.rerank_endpoint` is set, Stage-1 over-fetches candidates (for memory search, `config.rerank_candidates` clamped to `5..=60`, default `24`; for vault search, `limit.saturating_mul(3).clamp(10, 100)`) and submits them to `POST /v1/rerank` (default model `bge-reranker`, validated by `validate_rerank_endpoint`).
  - On valid response, memory hits blend normalized Stage-1 RRF with normalized Stage-2 rerank scores using `config.rerank_blend_weight` (`0.0..=1.0`, default `0.65`), annotate `rerank_score`, and set `"reranked": true` / `"memory_reranked": true`.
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
- **MCP Stdio (`serve`)**: JSON-RPC 2.0 over stdin/stdout (1 MiB line cap) exposing `search` (with `layer`, `corpus`, `as_of`, and `memory_records`), `read_page`, `backlinks`, `recent_changes`, `append_log`, `memory_add_episode`, `memory_add_fact`, `memory_consolidate`, `memory_layers`, `memory_block_get`, `memory_block_set`, `memory_sleep`, `memory_ingest_batch`, and (v0.3) `memory_compile_context`, `memory_verify_ledger`, `memory_scenes`, `memory_foresight`, and `memory_trajectories` (18 tools total).
- **HTTP API & Embedded UI (`serve-http`)**: Loopback-only Axum server (`1 MiB` request body limit, bounded TCP connection semaphore, bounded concurrent work permits, per-request timeout) serving REST routes plus zero-CDN `/viewer` and `/folio` pages with strict CSP (`frame-ancestors 'none'`), `nosniff`, `X-Frame-Options: DENY`, and client-side HTML entity escaping.

## 3. Scaling Boundaries & Non-Goals

- **Quantized ANN & Multi-Million Scale Envelope**: Vault chunks use exact `f32` cosine scoring, while `memory_vectors` uses the cached pure-Rust two-stage quantized ANN index (`src/ann.rs`, capped at `MAX_ANN_VECTORS = 1_000_000` per DB and `MAX_CACHED_DBS = 16`) with exact `f32` SQLite rescoring and `O(1)` `memory_meta.vec_gen` trigger invalidation. Benchmarked through `250,000` x 384d records (`98.19 ms` p50, `1.0000` R@10 vs exact). v0.3 adds the disk-backed `.tseg` engine (`src/ann_disk.rs`, Section 4.4) benchmarked at `1,000,000` x 384d under a `128 MiB` RAM budget; it ships as a tested library component and is not yet wired into the live HTTP/MCP search path, so corpora beyond the in-RAM cap still fall back to bounded streaming scan in v0.3.
- **Zero-LLM Extraction Scope**: Entity/triple extraction is intentionally deterministic and offline-capable. Complex multi-clause narratives without explicit triple fields are still indexed by FTS5 and embeddings, but will not automatically synthesize arbitrary open-IE relations.
- **Single-Node Concurrency**: SQLite WAL supports concurrent readers with serialized writers. High-concurrency multi-writer workloads across separate hosts are out of scope for the embedded SQLite engine.

## v0.2 Cognitive, ANN & Production Resilience Architecture

- **Two-Stage Pure-Rust Quantized ANN (`src/ann.rs`)**: Flat-packed 64-bit sign bitplanes with 2-bit asymmetric query magnitude Carry-Save Adder (CSA) pre-filtering followed by 8-way unrolled symmetric `i8` dot-product scoring and exact `f32` SQLite rescoring (`#![forbid(unsafe_code)]`). Cached per-database in `AnnRegistry` (bounded to `16` DBs) and invalidated strictly via SQLite `AFTER INSERT/UPDATE/DELETE ON memory_vectors` triggers incrementing `memory_meta.vec_gen` (schema v5), avoiding cache thrashing on search audit writes or fact access-count updates.
- **Unified Vault + Memory Stage-2 Reranking**: Both Vault chunks (`search.rs`) and `memory_records` (`mcp.rs::attach_memory_search`) support fail-open `POST /v1/rerank` over-fetching with strict IPv4/IPv6/IMDS SSRF guards and concurrency permits.
- **HippoRAG-2 Entity Synonymy & Opt-In LLM Cognitive Sidecar (`src/cognitive.rs`)**: Entity embeddings (`entity_vectors`) and offline stem/alias overlap populate `entity_synonym_edges` traversed during bounded Memory Graph PPR. When `llm_endpoint` (`/v1/chat/completions`) is configured, Thaladex optionally performs write-time OpenIE extraction (`extract: true`), contextual summaries, and sleep-time semantic contradiction/reflection passes (`POST /v1/memory/sleep`), always failing open to deterministic zero-LLM mode when unconfigured or offline.
- **Pinned Core Memory Blocks & Transactional Batch Ingest**: `memory_blocks` provides always-in-context mutable working memory with optimistic locking (`expected_version` -> HTTP `409`), size caps (`<= 16,384` chars), and pre-write secret redaction. `POST /v1/memory/ingest/batch` writes up to 500 episodes/facts atomically in one SQLite transaction after validating and redacting every item upfront.

## 4. v0.3 Architecture

v0.3 adds four subsystems. All remain pure Rust under `#![forbid(unsafe_code)]`, deterministic (zero LLM calls), and covered by dedicated integration suites (`tests/v03_compiler_ledger.rs`, `tests/v03_cognitive_scenes.rs`, `tests/v03_disk_ann.rs`).

### 4.1 Submodular MMR Token-Budget Context Compiler (`src/compiler.rs`)

- **Surfaces**: `POST /v1/context/compile` and MCP `memory_compile_context`. Request fields: `query`, `token_budget` (default `2048`, bounded to `64..=65,536`), `diversity_lambda` (default `0.72`), `as_of`, `layer`, `corpus`, `max_candidates` (default `60`, cap `200`), `pack_format` (`markdown`, `xml`, `json`, or `compact`), `max_per_episode` (optional soft per-episode diversity cap; `0` disables), `expand_neighbors` (default `true`, selective +-1 sibling turn expansion on top hits), and per-source toggles `include_core_blocks`, `include_vault`, `include_foresight`, `include_scenes`, `include_trajectories` (all default `true`).
- **Harvest**: pinned core memory blocks, hybrid memory search (facts and episodes, respecting `as_of`), vault search, and proactive signals from `src/scenes.rs` as typed candidates (`foresight:<id>`, `scene:<id>`, `trajectory:<id>`). Memory and vault scores are max-normalized per source group; proactive signals arrive pre-calibrated in `[0, 1]` (foresight `0.50 + 0.30 * rel + 0.15 * priority_norm + 0.05 * due_soon`, scene `0.35 + 0.50 * rel`, trajectory `0.35 + 0.40 * rel + 0.10 * success_rate`).
- **Selection**: core blocks are packed first under a `75%` budget cap (when other candidates exist). The remaining pool is selected greedily by MMR marginal utility `lambda * score - (1 - lambda) * max_jaccard`, divided by a mild length penalty `sqrt(1 + tokens / 64)`, among candidates that still fit the remaining budget. Token-set Jaccard similarity `>= 0.80` (or exact id/citation/text duplicates) marks an item `redundant`.
- **Token accounting**: a deterministic estimator returns `max(word_units * 1.3, ceil(chars / 4), 1)` so prose, code, JSON, and CJK text are budgeted conservatively without a tokenizer dependency. The final pack never exceeds `token_budget`.
- **Explainability**: every selected item reports `citation`, `score`, `marginal_gain`, and `tokens`; every rejected item reports `why_dropped` (`redundant`, `budget_exceeded`, `superseded`, `empty`). The response adds `tokens_used`, `budget_utilization`, `diversity_score`, and a `why_empty` code when nothing could be packed.

### 4.2 Tamper-Evident SHA-256 Hash-Chained Audit Ledger (`src/ledger.rs`)

- **Schema**: `folio_audit` gains `prev_hash` and `entry_hash` columns, added idempotently so legacy databases open unchanged. Pre-v0.3 rows are counted as `legacy_unchained_entries`.
- **Chaining**: each row stores `entry_hash = SHA256("v1|" || seq || "|" || prev_hash || "|" || ts || "|" || actor || "|" || action || "|" || target || "|" || detail_hash)`, where `detail_hash` is a length-prefixed SHA-256 over all payload fields (so delimiter shifts cannot forge a match) and the first chained row links to `prev_hash = "GENESIS"`.
- **Concurrency**: appends run inside an `IMMEDIATE` SQLite write transaction so concurrent writers serialize and can never fork the chain.
- **Verification**: `GET /v1/ledger/verify`, MCP `memory_verify_ledger`, and CLI `thaladex-memory <config> verify-ledger` recompute the chain in sequence order and detect modified payloads, actors, targets, or timestamps; deleted or reordered rows; and blanked or altered hashes. The report returns `ok`, `total_entries`, `chained_entries`, `legacy_unchained_entries`, `head_hash`, `first_broken_seq`, and `reason`.
- **Threat model**: the chain is tamper-evident, not tamper-proof. An attacker with full database write access could recompute every hash, so operators who need stronger guarantees should periodically record `head_hash` outside the host.

### 4.3 Hierarchical Memory Scenes, Foresight States & Procedural Agent Trajectories (`src/scenes.rs`)

- **Schema** (created idempotently on `MemoryStore::open`): `mem_scenes` + `scene_members` (episode or fact membership), `foresight_states` (status `open`, `resolved`, or `expired`; priority `1..=5`; optional `due_at` and `source_episode_id`), and `agent_trajectories` (task pattern, trigger entities, up to `64` steps, outcome `success`, `failure`, or `partial`, lesson, success/failure counts, confidence).
- **Memory Scenes**: `POST /v1/memory/scenes/rebuild` deterministically clusters active episodes and facts by shared normalized entities and temporal proximity (default `14`-day window, bounded `60 s` to `365 d`, up to `10,000` items per corpus) and replaces stale scenes transactionally. Each scene stores a title, summary, centroid entities, and time span; `GET /v1/memory/scenes` lists them and MCP `memory_scenes` exposes both operations.
- **Foresight States**: `POST /v1/memory/foresight` records forward-looking commitments ("re-check the NVMe firmware after the next kernel update") with trigger entities and priority; `POST /v1/memory/foresight/{id}/resolve` closes them, and overdue items are marked `expired`. Open foresight matching a query is surfaced proactively with `match_reasons` (default horizon `7` days).
- **Procedural Agent Trajectories**: `POST /v1/memory/trajectories` records how a task was performed and what was learned; repeated patterns accumulate `success_count` / `failure_count`, and matches report `overlap` and `success_rate` so proven procedures outrank failed ones.
- **Proactive signals**: `proactive_context_signals(query, corpus, as_of)` returns matched foresight, scenes, and trajectories in one call; the context compiler (4.1) consumes it directly.
- **Input bounds**: titles `<= 256` chars, foresight descriptions `<= 4,096`, trajectory lessons `<= 2,048`, steps `<= 1,024` chars each, and `<= 32` trigger entities.

### 4.4 Pure-Rust Disk-Backed Quantized `.tseg` ANN (`src/ann_disk.rs`)

- **Segment format**: immutable `.tseg` files (`magic = "TDXSEG01"`, version 1) with canonical, bounds-checked section offsets and a trailing 32-byte SHA-256 checksum verified on open. Truncated headers, corrupted payloads or footers, and symlinked paths are rejected. Segments are published atomically through a temporary file and rename.
- **Out-of-core builder**: `DiskSegmentBuilder` streams vectors in two passes, keeping exact `f32` data strictly on disk while training spherical k-means++ coarse centroids on a bounded reservoir and building a Vamana-style alpha-pruned navigable graph over those centroids.
- **Quantized partitions**: vectors are stored contiguously per partition as 1-bit binary + asymmetric 4-bit codes (`BinaryAsym4`) or 1-bit binary + symmetric `i8` codes (`BinarySymI8`).
- **Bounded-RAM query path** (`DiskSegment`, `DiskSegmentStore`): Stage 0 runs Vamana beam search over in-RAM centroids; Stage 1 scores quantized partition blocks through an LRU cache that strictly honors `max_ram_bytes` (default `128 MiB`); Stage 2 rescores only the top candidates with exact `f32` cosine via safe positioned reads (`160` exact reads per query in the benchmark). `DiskSegmentStore` merges multiple segments with delta segments and tombstones and exposes cache telemetry.
- **Measured envelope**: `1,000,000` x 384d, `1.67 GiB` on disk, `119.96 MiB` estimated index RAM, `2.34 ms` warm p50, `0.9967` Recall@10 vs exact (synthetic clustered vectors; see [BENCHMARKS.md](BENCHMARKS.md) Section 2.1).
- **Integration status**: v0.3 ships the engine and its test suite; routing `memory_vectors` through `.tseg` segments in the live search path is follow-up work.

### 4.5 Zero-GPU-VRAM Accelerator Placement

The reference deployment keeps the memory engine off the discrete GPU entirely: Stage-1 embeddings run on the Intel NPU (`bge-small-en-v1.5`), and Stage-2 cross-encoder reranking runs on the Arc iGPU through OpenVINO (`bge-reranker-v2-m3` FP16, served over loopback `/v1/rerank` by `benchmarks/external/bench_npu_reranker.py --serve-ov-model`). Thaladex itself only speaks OpenAI-compatible HTTP, so any other placement (discrete GPU, CPU, or cloud) works without code changes, and every accelerator remains fail-open.

## v0.6.0 Architecture Updates

- **Default Profile:** `configs/v06-recommended.toml` and `deploy/thaladex-memory.toml.example` default to Combined mode (`rerank_mode = "combined"`, `rerank_conditional_margin = 0.15`). Pure-Rust standalone operation remains in `configs/v06-rust-only.toml`.
- **Durability & Withdrawal Contract:** Scoped `source_ref_tombstones` and `v06_sources` persist withdrawals across restarts (HTTP `409 SOURCE_REF_TOMBSTONED` on unkeyed retry). In-place downgrade to `v0.5.x` is unsafe because older binaries ignore `source_ref_tombstones`; rollback requires restoring a full pre-upgrade snapshot.
- **Security Hardening:** Adds `src/compiler.rs` provenance marker escaping (`CAND-008`), expanded `src/redaction.rs` patterns preserving benign `Thread-Token` (`CAND-009`), fast-path `layer`/`corpus` checks (`CAND-004`), `embed_missing` withdrawal filtering (`CAND-010`), bounded `O(N)` overlap (`CAND-001`), and hardened loopback/auth/size checks in `thaladex_proxy.py` (`CAND-005`).
- **Context Continuity:** `src/reader_state.rs`, `src/kv_records.rs`, and `src/structured_agg.rs` handle reader-state propagation and table-safe structured aggregation.
