# Thaladex v1.0 Contract Surface

Status: Documents the `v0.7.0` compatibility boundary (schema `user_version = 8` unchanged, `thaladex-memory 0.7.0` reported by `--version` and `GET /health`). Final `v1.0.0` contract freeze remains open under [docs/ROADMAP.md](ROADMAP.md) (`v0.9` row `094` and `v1.0` rows `125`/`126`).

Scope: Stable CLI entrypoints, HTTP routes, MCP tools, completeness diagnostics, and shipped configuration profiles for operators and integrators.

## CLI

Positional invocation (no `--config` flag):

```text
thaladex-memory init [DIR] [--force]
thaladex-memory demo [--port PORT] [--seed-only]
thaladex-memory -h | --help
thaladex-memory -V | --version
thaladex-memory <CONFIG_PATH> index
thaladex-memory <CONFIG_PATH> verify-ledger
thaladex-memory <CONFIG_PATH> serve
thaladex-memory <CONFIG_PATH> serve-http
thaladex-memory <CONFIG_PATH> serve-proxy
```

`serve` runs MCP stdio with periodic background index refresh. `serve-http` rebuilds the index once then serves the Axum HTTP + viewer stack on the configured loopback `bind` address. `serve-proxy` requires a `[proxy]` table in the config and runs the native Rust context proxy.

## HTTP API (`serve-proxy`, loopback bind enforced at config validation)

| Method | Path | Purpose |
| :--- | :--- | :--- |
| GET | `/health` | Public liveness (`ok`, `uptime`, `version`, `mode`; no internal counters) |
| GET | `/v1/proxy/status` | Loopback headers required; bearer auth when `proxy.auth_token` is set; returns `tombstone_epoch` and `store_gen` |
| GET | `/v1/models` | Pinned upstream model list (loopback headers + optional bearer) |
| POST | `/v1/chat/completions` | Context proxy chat (loopback headers + optional bearer) |
| POST | `/v1/memory/withdraw` | Scoped withdrawal alias |
| POST | `/v1/memory/withdraw_source` | Scoped withdrawal |

## HTTP API (`serve-http`, loopback bind enforced at config validation)

| Method | Path | Purpose |
| :--- | :--- | :--- |
| GET | `/` | Viewer UI |
| GET | `/viewer` | Viewer UI |
| GET | `/folio` | Folio UI |
| GET | `/health` | Liveness + version |
| POST | `/v1/search` | Hybrid retrieval |
| GET | `/v1/page` | Vault page |
| GET | `/v1/backlinks` | Vault backlinks |
| GET | `/v1/recent` | Recent vault changes |
| POST | `/v1/reindex` | Rebuild index |
| POST | `/v1/sync` | Rebuild index (alias) |
| GET | `/v1/memory/layers` | Layer listing |
| GET, POST | `/v1/memory/episodes` | List / add episode |
| POST | `/v1/memory/store_payload` | Cold payload archive |
| POST | `/v1/memory/payload_upload` | Chunked payload upload |
| POST | `/v1/memory/read_payload_span` | Payload span read |
| GET | `/v1/memory/episodes/status` | Episode cursor status |
| POST | `/v1/memory/expand_span` | Chunk / cold blob expansion |
| POST | `/v1/memory/occurrences` | Occurrence recall |
| GET, POST | `/v1/memory/facts` | List / add fact |
| POST | `/v1/memory/consolidate` | Consolidation pass |
| POST | `/v1/memory/sleep` | Sleep / maintenance orchestration |
| POST | `/v1/memory/maintenance` | Maintenance pass |
| POST | `/v1/memory/ann/compact` | Disk ANN compaction |
| GET, PUT | `/v1/memory/blocks` | Working memory blocks |
| POST | `/v1/memory/ingest/batch` | Batch ingest |
| POST | `/v1/memory/episodes/batch` | Batch ingest (alias) |
| POST | `/v1/memory/withdraw` | Source withdrawal |
| GET | `/v1/memory/graph` | Memory graph export |
| POST | `/v1/memory/scenes/rebuild` | Scene rebuild |
| GET | `/v1/memory/scenes` | Scene listing |
| GET, POST | `/v1/memory/foresight` | Foresight list / add |
| POST | `/v1/memory/foresight/expire` | Foresight expiry |
| POST | `/v1/memory/foresight/{id}/resolve` | Foresight resolve |
| GET, POST | `/v1/memory/trajectories` | Trajectory list / record |
| GET | `/v1/folio` | Folio API |
| POST | `/v1/context/compile` | Token-budget context compile |
| GET | `/v1/ledger/verify` | Ledger verification |

## MCP tools (23, `mcp::tool_catalog`)

| Tool | Summary |
| :--- | :--- |
| `search` | Hybrid vault/code/cognitive search with completeness block |
| `read_page` | Read a vault Markdown page |
| `backlinks` | Wiki/Markdown backlinks |
| `recent_changes` | Vault recency listing |
| `append_log` | Append-only vault history note |
| `memory_recall_occurrences` | Chronological occurrence listing (no collapse) |
| `memory_expand_span` | Chunk range or `blob:sha256:` cold expansion |
| `memory_add_episode` | Episodic write with redaction |
| `memory_store_payload` | Cold payload ingestion |
| `memory_upload_payload_chunk` | Chunked payload upload framing |
| `memory_read_payload_span` | Payload span read |
| `memory_add_fact` | Fact write |
| `memory_consolidate` | Scoped consolidation |
| `memory_sleep` | Sleep policy + optional maintenance |
| `memory_block_get` | Fetch working-state block |
| `memory_block_set` | Upsert working-state block |
| `memory_ingest_batch` | Transactional batch ingest |
| `memory_layers` | Layer / corpus discovery |
| `memory_compile_context` | Compiler parity with HTTP |
| `memory_scenes` | Scene query |
| `memory_verify_ledger` | Audit ledger verification |
| `memory_foresight` | Foresight query / write |
| `memory_trajectories` | Trajectory record / list |

Stdio MCP lines are capped at `mcp::MCP_STDIO_DEFAULT_LIMIT` (1,048,576 bytes). Oversized single-line tool calls are rejected on stdio.

## Completeness contract

`CompletenessReport` is attached to `POST /v1/context/compile`, `POST /v1/search`, `memory_compile_context`, and `search` tool results.

Key fields:

- `is_complete`: true only when results exist and no incompleteness flag is active.
- `completeness_status`: one of `complete`, `missing`, `excluded`, `partially_retrieved`, `contradictory`, `budget_displaced`, `degraded`, plus scope-specific labels such as `excluded_by_scope` on compile.
- Boolean dimensions: `missing`, `excluded`, `partially_retrieved`, `contradictory`, `budget_displaced`, `degraded`.
- `partial_containers`: bounded span coverage for multi-chunk sources (including cold `blob:sha256:` archives).
- `recovery_hint`: optional actionable follow-up (for example `memory_expand_span(...)` chunk indices, not line numbers).
- `compiled_text` byte identity is preserved; inline `[INCOMPLETE_MEMORY: ...]` notices are opt-in via `THALADEX_INCOMPLETE_INLINE_NOTICE=1` on compile only.

Partial cold payload behavior is covered by `crates/thaladex-memory/tests/c7_cold_completeness.rs`.

## Configuration compatibility

- Shipped profiles: `configs/v05-*.toml`, `configs/v06-*.toml`, `configs/v10-*.toml`, and `deploy/*.toml.example` must parse through `Config::load` (see `crates/thaladex-memory/tests/c8_l4_shipped_configs.rs`).
- `bind` must remain loopback (`127.0.0.1` or `::1`).
- SQLite `user_version` remains `8` (`MEMORY_SCHEMA_VERSION`); newer schemas fail closed.
- v0.6.x configs without `[proxy]` continue to load; native `serve-proxy` is opt-in via `[proxy]`.
- Stage-2 rerank modes: `off`, `rust_heuristic`, `external`, `combined` with optional `rerank_conditional_margin` for combined skip logic.