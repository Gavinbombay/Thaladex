# How Thaladex Works

Thaladex Memory v0.6.0 is a single Rust binary, `thaladex-memory`, with `forbid(unsafe_code)` on the whole crate. It is a local memory engine for an AI agent: a Markdown and code vault, plus episodic and bi-temporal facts, in SQLite. Search fuses lexical and vector hits, can expand a graph, and can ask an optional reranker for a second opinion. A context compiler then packs a cited subset that fits a token budget. Every accepted write and every refusal can be checked later on a hash-chained audit ledger.

If the embedding service, reranker, or optional chat sidecar is down, Thaladex keeps serving with SQLite full-text search and the deterministic extractors. Accelerators are helpful. They are not required.

## Mental model

Think of a notebook, an index, and a clerk.

- The **notebook** is two trees on disk: `vault_root` for Markdown, optional `code_roots` for source, and `state_root` for SQLite. There is no separate vector database and no graph server.
- The **index** is SQLite in WAL mode: FTS5 text, packed `f32` vectors, entity links, scenes, and the audit ledger.
- The **clerk** is the compiler. It does not dump the search list at the model. It picks a diverse set that fits `token_budget` and says why each leftover was dropped.
- The **two doors** are the same engine. `serve` speaks MCP JSON-RPC on stdin and stdout. `serve-http` speaks HTTP on loopback and also serves the `/viewer` and `/folio` pages.

A fact keeps its history. A newer statement can close the older window. It does not erase the row. Search can ask `as_of` and see the world as it was.

## Overview and purpose

The crate `thaladex-memory` is one library plus one binary. The modules that carry a request are:

| Module | Job |
| --- | --- |
| `http`, `mcp`, `ui` | Loopback HTTP, MCP stdio, and the embedded pages |
| `chunk`, `code`, `index` | Heading-aware Markdown chunks, heuristic code chunks, incremental SQLite index |
| `memory`, `store` | Episodes, facts, entities, vectors, blocks, batch ingest |
| `embedding`, `ann`, `ann_disk` | Optional `/v1/embeddings`, in-RAM ANN, and disk `.tseg` segments |
| `search`, `ppr`, `rerank` | Vault fusion, Personalized PageRank, optional `/v1/rerank` |
| `compiler`, `scenes`, `cognitive` | Token-budget pack, scenes and foresight, optional chat sidecar |
| `redaction`, `ledger`, `log` | Pre-write secret refusal, SHA-256 audit chain, stderr logs |

Default layers are `agent_memory`, `knowledge_base`, `episodic`, `semantic`, and `procedural`. A fact citation looks like `episode:<id>#fact:<id>`.

## Runtime location

Configuration is a TOML or JSON file. `Config::default()` binds `127.0.0.1:5890`, reads `./vault`, and writes `./state`. The sample settings file and `thaladex-memory demo` use port `15830`. Any non-loopback `bind` is rejected at startup.

```sh
thaladex-memory init [DIR]
thaladex-memory demo
thaladex-memory CONFIG index
thaladex-memory CONFIG serve
thaladex-memory CONFIG serve-http
thaladex-memory CONFIG verify-ledger
```

`init` creates a config file mode `0600`, a `state` directory mode `0700`, and a starter vault. `demo` fills a temporary workspace and opens the viewer.

`serve-http` builds the vault index once, then listens. `serve` builds it, refreshes it on `hourly_seconds` (default 3600) from a background thread, and reads MCP from stdin. A failed refresh keeps the previous index and writes a warning to stderr. `index` prints page count, model, dimension, and `built_at`, then exits. `verify-ledger` prints the chain report and exits `1` when `ok` is false.

SQLite files live under `state_root`, including the vault index and `memory_layers.sqlite`. WAL allows concurrent readers and one writer at a time. This is a single-node store.

Optional sidecars are OpenAI-compatible HTTP:

- `endpoints`: ordered `/v1/embeddings` list. The recorded model name defaults to `nomic-embed-text` in code and to `bge-small-en-v1.5` in `init` and the demo.
- `rerank_endpoint`: `/v1/rerank`. Default model name `bge-reranker`.
- `llm_endpoint`: `/v1/chat/completions`, used only when a write or sleep pass sets extraction or reflection on.

The reference placement runs embeddings on an Intel NPU and reranking on an integrated GPU, which leaves discrete GPU memory for the model you chat with. Thaladex itself only sends those HTTP calls. Loopback, another local server, or an allowlisted host all use the same client. Point the lists at the service you run.

## Request lifecycle

```mermaid
flowchart LR
    Agent["Agent, CLI, or browser"] --> Door["MCP stdio or loopback HTTP"]
    Door --> Guard["Pre-write secret check"]
    Guard --> DB["SQLite WAL notebook"]
    Guard --> Chain["Hash-chained folio audit"]
    Door --> Find["Hybrid search"]
    Find --> Words["SQLite FTS5 BM25"]
    Find --> Vec["Embeddings and ANN when present"]
    Find --> Graph["Personalized PageRank"]
    Find --> Second["Optional rerank"]
    Door --> Pack["Token-budget compiler"]
    Pack --> Find
    Door --> Pages["Viewer and folio UI"]
```

### 1. A write

HTTP bodies are capped at 1 MiB (`1048576` bytes). A mutating call with a non-empty body must be `application/json`. MCP lines share that 1 MiB cap. Past it, HTTP returns `413` and MCP refuses the line.

1. `redaction::check_secrets` scans the text before any insert. PEM private-key blocks are refused. So are high-confidence token prefixes and raw bearer strings. The matched value is never echoed. HTTP returns `422` with `code: REDACTION_BLOCKED` and the rule name. A sanitized line is appended to `folio_audit`.
2. Episodes and facts land in `memory_layers.sqlite` with foreign keys on. Pass `subject`, `predicate`, `object`, and aliases when you have them. Otherwise Thaladex folds entities with deterministic patterns: lowercasing, whitespace cleanup, and common aliases. Those patterns run offline. A long paragraph is stored and searched as text, and only the relations the patterns can see become triples.
3. When an embedding endpoint is configured and reachable, the new row gets a vector in `memory_vectors`. A later `POST /v1/reindex` (also mounted at `POST /v1/sync`) backfills rows that missed one.
4. The audit append runs inside an `IMMEDIATE` SQLite transaction. Each new row stores `prev_hash` and `entry_hash`. The hash is SHA-256 over a versioned string of sequence, previous hash, time, actor, action, target, and a length-prefixed hash of the payload. The first chained row uses previous hash `GENESIS`. Rows written before v0.3 stay in the file and are counted as `legacy_unchained_entries`.
5. `auto_supersede: true` on a fact, or `POST /v1/memory/consolidate` with `apply: true`, closes an older active fact that shares layer, corpus, subject, and predicate but has a different object. The older row becomes `superseded`, its `valid_until` is set, and `supersedes_fact_id` links forward. `apply: false` is a dry run. Nothing is deleted.
6. `PUT /v1/memory/blocks` updates a pinned core block. Send `expected_version`. A stale version returns `409`. Block text is capped at 16384 characters and goes through the same redaction check.
7. `POST /v1/memory/ingest/batch` checks and redacts every item first, then writes up to 500 episodes and facts in one transaction.

Vault and code indexing is separate from memory writes. `index::build` walks the vault and code roots, skips denied names before it chunks them, and reuses embeddings when the SHA-256 content digest is unchanged. Denied names include `.env` files, names containing `secret`, `credentials`, `id_rsa`, `id_ed25519`, and extensions `key`, `pem`, and `token`, plus dotfiles, `target`, `node_modules`, and `__pycache__`. Code chunking is a line heuristic for `rs`, `py`, `ts`, `js`, `md`, `toml`, `sh`, and `yml`, not a language parser. Each chunk is stored with a structural header of source path and heading so a short fragment still names its file.

`POST /v1/memory/sleep` with `apply: true` rebuilds scenes, expires overdue foresight, and, when `memory_vectors` holds more than 500000 rows, compacts a disk ANN segment. If `llm_endpoint` is set and healthy, sleep can also write reflection facts. If that sidecar is missing or fails, the deterministic steps still finish.

### 2. A search

`POST /v1/search` and the MCP tool `search` take `query`, optional `layer`, `corpus`, `as_of`, and `limit`. `as_of` is RFC 3339. A fact matches when `valid_from` is at or before that instant and `valid_until` is null or still ahead. Limit is capped at 100.

Vault ranking and memory ranking both run, then the response carries `results` and `memory_records`.

**Vault (`search.rs`).** FTS5 BM25 and exact `f32` cosine are ranked separately and merged with reciprocal rank fusion at `k = 60`. There is no cosine cutoff, so a UUID, a commit SHA, or an error code can win on the lexical side alone. Frontmatter can change salience, recency, backlink weight, and supersession. Personalized PageRank then walks wiki links, Markdown links, and frontmatter edges `supersedes`, `superseded_by`, and `conflicts_with`. Direct supersession edges outrank conflicts, which outrank ordinary neighbors. Each expanded hit can carry `hop_distance` and `graph_path`.

**Memory (`memory.rs`).** The same fusion runs over `facts_fts` and `episodes_fts` plus stored vectors, across the filtered corpus. Fact scores are scaled by confidence, retention, and status. Retention is `exp(-days / stability)`, clamped from 0.15 to 1.0. Stability grows with the log of access count. The base is 45 days, or 180 days for `knowledge_base` and `semantic`. The `procedural` layer stays at 1.0. This is a ranking heuristic, not a clinical model. Entity links and synonym edges feed a second PageRank so a related fact can surface more than one hop away. Those hits are marked `graph_expanded`.

**Which vector index.** If a compiled `.tseg` segment matches the query dimension and model, memory search uses that segment plus a live delta of newer rows, then rescores lexical misses from SQLite. Otherwise an in-RAM quantized index is used once the table has at least 512 vectors (`ANN_MIN_VECTORS`). Otherwise Thaladex streams exact cosine from SQLite. The in-RAM index is capped at 1000000 vectors per database and 16 cached databases. `POST /v1/memory/ann/compact` builds a segment on demand. Segments are immutable, SHA-256 checked, and published by rename. The disk engine is pure Rust. Vault chunks stay on exact cosine in `search.rs`.

**Rerank.** When `rerank_endpoint` is set, Stage 1 over-fetches and `POST /v1/rerank` scores the pool. Memory search clamps `rerank_candidates` to the range 5 through 60, default 24. Vault search uses three times the limit, clamped from 10 to 100. A valid response blends normalized fusion with the rerank score using `rerank_blend_weight` (default 0.65) and sets `reranked` or `memory_reranked` to true. An unset, blocked, slow, or malformed reranker leaves Stage-1 order and sets those flags to false.

**Empty is explicit.** `why_empty` is one of `empty_corpus`, `filter_mismatch`, `embedding_backend_offline`, `lexical_only_no_match`, or `no_match`. Memory hits clear that field, because the query did find something. `mode` is `hybrid`, `vector-only`, or `keyword-only`.

Embedding calls accept loopback by default. Link-local addresses, `metadata.google.internal`, and other metadata hostnames are rejected. Redirects are disabled. Response bodies are capped at 8000000 bytes. At most two embedding calls run at once, gated by a file lock. A non-loopback host needs `allowed_embedding_hosts`. Plain HTTP to a non-loopback host also needs `allow_insecure_http_hosts`. The same checks cover rerank and chat URLs. `GET /health` reports each sidecar as `unconfigured`, `configured`, `healthy`, or `degraded`, and sets `degraded: true` when any of them is degraded. The payload has no URLs and no filesystem paths.

### 3. A context pack

`POST /v1/context/compile` and MCP `memory_compile_context` harvest pinned blocks, hybrid memory, vault hits, and proactive signals from scenes, foresight, and trajectories.

- `token_budget` defaults to 2048 and must sit between 64 and 65536.
- `diversity_lambda` defaults to 0.72.
- `max_candidates` defaults to 60 and is capped at 200.
- `pack_format` is `markdown`, `xml`, `json`, or `compact`.
- `expand_neighbors` defaults to true and adds the previous and next sibling turn for top hits.
- `max_per_episode` is an optional soft cap so one long session cannot fill the pack. Zero disables it.

Core blocks are packed first, using at most 75 percent of the budget when other candidates exist. The rest are chosen by maximal marginal relevance: relevance minus a Jaccard penalty, with a mild length penalty. Jaccard at or above 0.80, or an identical id, citation, or text, is `redundant`. For non-empty text the token estimate is the larger of a 1.3x word count (long words add extra units) and one token per four characters, and it is at least one. Empty text counts as zero. This estimate is conservative. Leave headroom for the model's own tokenizer. The pack never exceeds the budget.

Each selected item includes `citation`, `score`, `marginal_gain`, and `tokens`. Each rejected item includes `why_dropped`: `redundant`, `budget_exceeded`, `superseded`, `empty`, or `below_relevance_floor`. If nothing is selected, `why_empty` explains the pack: `no_candidates`, `all_superseded`, `budget_too_small`, `all_empty`, or `no_matching_context`.

Scenes are rebuilt with `POST /v1/memory/scenes/rebuild` by shared entities and a default 14 day window. Foresight is a dated reminder (`POST /v1/memory/foresight`, resolve or expire). Trajectories record up to 64 steps and a success, failure, or partial outcome, with running success and failure counts. The compiler reads all three as proactive signals.

### 4. Doors, tools, and pages

HTTP defaults are 128 accepted connections, 16 requests in flight, and a 30 second request timeout. The accept loop takes a connection permit before `accept`, so idle sockets count. Work that finds the index builder busy, or the query gate busy, returns `503`.

MCP `full` advertises 18 tools: `search`, `read_page`, `backlinks`, `recent_changes`, `append_log`, `memory_add_episode`, `memory_add_fact`, `memory_consolidate`, `memory_layers`, `memory_block_get`, `memory_block_set`, `memory_sleep`, `memory_ingest_batch`, `memory_compile_context`, `memory_verify_ledger`, `memory_scenes`, `memory_foresight`, and `memory_trajectories`. `mcp_profile = "lean"` advertises five: `memory_compile_context`, `memory_add_episode`, `memory_foresight`, `memory_trajectories`, and `memory_sleep`. A direct `tools/call` for a hidden tool still runs. Lean only shortens the catalog.

`GET /` and `GET /viewer` serve the explorer: search, compiler playground, graph, scenes, foresight, and trajectories. `GET /folio` serves the ledger page. Both pages are in the binary. They set a strict Content-Security-Policy, `nosniff`, and `X-Frame-Options: DENY`. `GET /v1/ledger/verify` and MCP `memory_verify_ledger` recompute the chain and return `ok`, counts, `head_hash`, and `first_broken_seq` when a row was edited, deleted, or reordered.

The chain is tamper-evident. Someone who can rewrite the database can recompute every hash. Copy `head_hash` somewhere outside that file if you need an anchor.

## Health and logs

- `GET /health` returns `status: ok`, `service: thaladex-memory`, `version`, `degraded`, and the three sidecar labels. It does not block on the sidecar.
- `GET /v1/ledger/verify` or `thaladex-memory CONFIG verify-ledger` checks the hash chain.
- `GET /v1/memory/layers` includes `disk_ann` status beside the layer list.
- Logs are single-line UTC records on stderr: time, level, component, message. Newlines inside a message are flattened so one event stays one line. MCP stdout is reserved for JSON-RPC. Search text that looks like a secret is stored in the audit line as `[REDACTED QUERY]`.

A healthy process with no sidecars is normal. `degraded: false` and sidecar state `unconfigured` means lexical search, redaction, the ledger, and the compiler are the whole system.

## Failure modes and safety boundaries

- **`422 REDACTION_BLOCKED`.** The write matched a secret rule. Nothing from that payload was stored. Remove the secret and retry. The audit line records the rule, not the secret.
- **`409` on a block write.** `expected_version` lost a race. Read the block and send the current version.
- **`413` or MCP "exceeds one MiB".** Shrink the body or the JSON-RPC line.
- **`415`.** A non-empty write was not JSON.
- **`400`.** The search body has no `query`, the JSON is invalid, or a field failed validation.
- **`503`.** Too many connections are waiting on the index build or the query gate. Retry. The hourly MCP refresh keeps the old index when a rebuild fails.
- **`why_empty: filter_mismatch`.** The corpus has rows, and this layer, corpus, or `as_of` excluded all of them. Widen the filter before you assume the memory is blank.
- **`why_empty: embedding_backend_offline`.** Endpoints are configured and none answered, and lexical search also missed. `GET /health` shows the sidecar state. Keyword search still runs for later queries.
- **`why_empty: budget_too_small` on compile.** Candidates existed and none fit. Raise `token_budget` or shorten the source text.
- **`why_dropped: redundant`.** The compiler kept a near-duplicate already. That is the diversity rule working.
- **Ledger `ok: false`.** `first_broken_seq` is the first row whose stored hash does not match a fresh computation. Treat the file as untrusted until you know who wrote it.
- **Bind rejected.** `bind must be loopback`. Keep the HTTP port on `127.0.0.1` or `::1` and put a proxy you trust in front if a remote client needs it.
- **Sidecar URL rejected.** The host is not loopback and is not allowlisted, the path is not the expected `/v1/...` path, the URL embeds a user or password, or it targets metadata or link-local space. Fix the config. Search continues without that stage.
- **ANN cap.** Past 1000000 in-RAM vectors the index refuses to grow. Compact to `.tseg` or narrow the database. Disk segments are how a larger corpus stays under a RAM budget. Until you compact, search uses the bounded scan.
- **SQLite is one writer.** Concurrent agents can read. Heavy multi-writer load on one file will queue. Thaladex is not a multi-node cluster.
- **Redaction is a high-confidence filter.** It catches common key shapes. It is not a general data-loss policy. Do not point `code_roots` at a tree you would not show the agent.
- **The ledger and the files share a host.** File permissions on `state_root` are the access boundary. `init` locks the directory down. A later copy of the SQLite file is a copy of the memory.

## Verification

Rust 1.85 or newer:

```sh
cargo build --release --locked --bin thaladex-memory
cargo test --workspace --locked
```

The repository records 178 passed, 0 failed, and 3 ignored for that workspace test run, with clippy clean. Re-run it on the tree you ship. GitHub Actions on `main` and on pull requests runs check, clippy as errors, test, an unsafe-code guard, a dash-character style check, and a syntax check of the benchmark scripts.

With the server up:

```sh
curl -sS http://127.0.0.1:5890/health
curl -sS http://127.0.0.1:5890/v1/ledger/verify
```

Use port `15830` if you started `demo` or the sample settings. `thaladex-memory CONFIG verify-ledger` is the same chain check from the shell.

Then write one episode, one fact, and one compile against a disposable `state_root`. Confirm the fact citation, a non-empty `compiled_text`, and `why_dropped` on anything the budget left out. A query that cannot match should return a `why_empty` code. Stop the embedding process and confirm `/health` flips that sidecar to `degraded` while lexical search still answers.

Published timings and quality numbers, including the disk segment measurements and the end-to-end judge runs, live in `BENCHMARKS.md` with the scripts under `benchmarks/`. Those figures belong to the protocols in that file. The security review is summarized in `AUDIT.md` and the reporting path is `docs/SECURITY.md`. The audit is a structured review with the published Cloudflare checklist, not a third-party penetration test.

## v0.4.0 Retrieval, Telemetry & Query Hardening

- **Long-query gated FTS5 stop-words:** Short queries preserve all terms; multi-sentence queries with `> 32` unique terms filter English stop-words (preserving `not`) to prevent BM25 flooding on long activity logs.
- **Filtered-ANN exact fallback cap fix:** Ensures filtered multi-corpus queries fall back to exact cosine scoring whenever ANN candidates fall short of the full requested limit.
- **Expanded query limit (`MAX_QUERY_CHARS = 8192`):** Accepts multi-paragraph agent prompts cleanly while bounding FTS5 terms.
- **Built-in token and session savings telemetry:** Every `/v1/context/compile` and MCP `memory_compile_context` response reports `sessions_used`, `sessions_total`, `corpus_tokens_est`, and `tokens_saved_pct`.
- **MCP & rerank hardening:** Tolerant float-form integer parsing (`limit: 5.0`), whitespace-only reranker fail-open guard, and Intel NPU 3720 4-bucket (`128,256,384,512`) Cadence v2.0 reranking.

## v0.6.0 Additions

- **Combined selective reranking default (`configs/v06-recommended.toml`):** Pairs local `bge-small-en-v1.5` embeddings with conditional Cadence v2.0 Stage-2 reranking (`rerank_mode = "combined"`, `rerank_conditional_margin = 0.15`), skipping unnecessary external reranker calls on decisive queries while keeping a standalone `configs/v06-rust-only.toml` option.
- **Durable tombstones & admission layer (`src/memory.rs`, `src/reader_state.rs`, `integrations/context-proxy/reader_state.py`):** Persistent `source_ref_tombstones` enforce HTTP `409 SOURCE_REF_TOMBSTONED` across restarts on both batch and single ingestion routes. The context proxy enforces one immutable permitted view, `0700`/`0600` withdrawal checkpoints (`--withdrawal-state`, `--init-withdrawal-state`), and strict loopback header/size/content-type guards.
- **Structured record continuity (`src/kv_records.rs`, `src/structured_agg.rs`):** Preserves complete structured outcomes and numeric/categorical aggregates without cross-table bleed, with overlap computation bounded to `MAX_OVERLAP_CHARS = 512` (`O(N)`).
