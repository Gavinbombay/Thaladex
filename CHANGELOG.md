# Changelog

All notable changes to Thaladex are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] - 2026-12-12

### Added
- CLI `-V` / `--version` flag (`thaladex-memory 0.5.0`), matching `GET /health` and MCP `initialize` `serverInfo.version`.
- Configurable `rerank_mode` (`off`, `rust_heuristic`, `external`, `combined`) and `rerank_conditional_margin` (`THALADEX_RERANK_CONDITIONAL_MARGIN`) with skipped/invoked counters and structured telemetry; at `0.15`, skips `23.53%` (`36/153`) of external Cadence NPU HTTP calls on 153-QA while improving 3-bench average on both `Qwen3-30B-A3B` (`66.98%`) and `Gemma 4 12B` (`63.17%`).
- Configurable `length_penalty_mode` (`current_v04`, `legacy_v032`, `intent_gated`) and `default_pack_format` (`THALADEX_DEFAULT_PACK_FORMAT`).
- Active-tail exclusion (`exclude_hashes`, `exclude_texts`) and bounded working-state slot cap (`max_core_block_tokens`) on `CompileRequest` (HTTP and MCP).
- Schema v8 in-place SQLite upgrade adding `store_gen` triggers (`trg_sgen_*`, 21 triggers) and bounded compile LRU cache (`compile_cache_entries`, `0.224 ms` p50 cache hit = `480x` to `1,113x` faster than uncached compile).
- Structure-aware markdown pipe and TSV table-header repetition across split vault chunks in `src/chunk.rs` (`tests/v05_p2_table_chunk.rs`; `31/31` chunks retain full 18-column TSV headers on `8302c264-0` vs `1/32` baseline; `+4.26 pp` on vault-indexed CL-bench-Life 27, `p=0.0226`).
- Linear-time `longest_contiguous_span` and slash-compound tokenization in `src/rerank.rs` (`tests/v05_p2_rust_margin_tok.rs`; `+4.26 pp` `16/0` flips `p=0.000031` on CL-bench-Life 27 pure-Rust path).
- Persistence chaos test suite (`tests/v05_persistence_chaos.rs`, 6 tests covering SIGKILL WAL recovery, 16-thread contention, backup/restore parity, schema v7 -> v8 upgrade with portable CI fallback, dead-Cadence fail-open, and `delete_fact` propagation).
- Packaged validated context proxy (`integrations/context-proxy/thaladex_proxy.py`, `test_proxy.py` 14/14 PASS, `README.md`) and release configs (`configs/v05-recommended.toml`, `configs/v05-rust-only.toml`), verified against `Config::load`.

### Artifact SHA-256 Manifest
- `target/release/thaladex-memory` (`0.5.0`): `19b404bee1f23adf97fcfbfe12ac711f27e81143597f18c136672b8e4f855baa`
- `integrations/context-proxy/thaladex_proxy.py`: `ec43ed60093b1097185836ec70617d007ef2eb3477f816f027413afd3de1358a`
- `configs/v05-recommended.toml`: `25dd6da1b860726f002f673996b588646692e1c574e02bddfcd2d2b89b054104`
- `configs/v05-rust-only.toml`: `3e1252cff04bb15d7d8db176c5f0ba55c6a401f30357962543cca52e4407016c`

### Ignored Rust Tests (3 Total, Opt-In Heavy / Live-Server Only)
- `crates/thaladex-memory/src/ann.rs:1565` (`ann::tests::bench_250k_384d_latency_memory_and_recall`): 250K x 384-d in-RAM ANN latency/memory stress benchmark; ignored in default `cargo test` due to runtime/RAM footprint. Run manually: `cargo test --release --locked -- --ignored bench_250k_384d_latency_memory_and_recall --nocapture`.
- `crates/thaladex-memory/tests/integration.rs:477` (`live_embeddings_smoke`): opt-in read-only smoke test against live local embedding servers; ignored in default offline CI. Run manually: `cargo test --locked --test integration -- --ignored live_embeddings_smoke --nocapture`.
- `crates/thaladex-memory/tests/v03_disk_ann.rs:840` (`bench_disk_ann_1m_scale`): heavy 250K + 1M x 384-d NVMe disk-ANN stress benchmark; ignored in default `cargo test` due to disk/runtime footprint. Run manually: `cargo test --release --locked --test v03_disk_ann -- --ignored bench_disk_ann_1m_scale --nocapture`.

### Known Limitations & Honest Regressions
- **Statistical power (`n = 1` deterministic seed)**: Small discordant flip counts yield low McNemar power; non-significant negative deltas (`p > 0.05`) are reported honestly as observed regressions, never as proven quality parity.
- **Benchmark-specific observed regressions**: `Gemma 4 12B cand_margin015` on CL-bench-Life 27 (`-1.07 pp`, `0/4`, `p=0.125`), `Gemma 4 12B cand_rust_v2` on 153-QA (`-1.67 pp`, `1/3`, `p=0.625`), and `Qwen3-30B cand_margin015` on CL-bench-Life 27 (`-0.26 pp`, `1/2`, `p=1.0`).
- **Vault-index vs batch-ingest path**: `src/chunk.rs` table-header repetition executes on vault-indexed documents (`thaladex-memory index` + `include_vault: true`), not on pre-chunked facts sent to `/v1/memory/ingest/batch`.
- **OpenCode `v2.3.2` interop**: Zero MCP-schema/proxy overflows occurred (`max_prompt <= 27,439` inside `32,768`), but `opencode v2.3.2` triggered its internal auto-compaction template check earlier on MCP-attached arms and aborted sessions with `compaction.failed` on `Qwen3.6-35B-A3B`.
- **Synthetic A8 vs natural-language QA**: The 120-session A8 longitudinal suite (`100.0%` recall/supersession/deletion/restart) uses deterministic mechanical string checks and complements, rather than replaces, natural-language LLM-judged QA and stochastic multi-turn `lmx` coding evaluations.

### Verified Rollback & Upgrade Safety
- Live rollback qualification (`verify_v04_rollback_and_backup.py`) verified BOTH paths against genuine `v0.4.0` (`38c27d9a...`) and `v0.5.0` (`19b404be...`):
  - **Path A (Direct `v0.4.0` on upgraded `v8` DB)**: Reopened cleanly (`200 OK`), compiled v0.5 facts (`200 OK`), accepted new v0.4 writes (`201 Created`), and maintained `PRAGMA integrity_check = ok`.
  - **Path B (Consistent `VACUUM INTO` v7 Backup Restore)**: Restored pre-upgrade `v7` snapshot (clearing `-wal`/`-shm`), verified exact SHA-256 parity, `PRAGMA user_version = 7`, `PRAGMA integrity_check = ok`, and full read/write/compile under `v0.4.0`.
- **Release-cut & full rollback procedure (human-gated)**:
  1. Take a consistent pre-upgrade SQLite backup: `sqlite3 /path/to/memory_layers.sqlite "VACUUM INTO '/path/to/memory_layers.v7.bak.sqlite'"` and verify `PRAGMA integrity_check = ok`.
  2. Backup `/usr/local/bin/thaladex-memory` to `/usr/local/bin/thaladex-memory.v040.bak` before installing `0.5.0`.
  3. Full git rollback (never partial range revert): if merged and pushed, run `git revert -m 1 <merge_commit>`; if unpushed on `main`, run `git reset --hard b1f56d4a4c027e4c0020a83ba1a2cb6b97a33a25`.
  4. Full runtime rollback: stop service, restore `/usr/local/bin/thaladex-memory.v040.bak`, optionally restore `memory_layers.v7.bak.sqlite` (removing stale `-wal`/`-shm`), restart service, and verify `GET /health` reports `0.4.0` and `PRAGMA integrity_check = ok`.

### Preserved v0.6 Backlog
- Expose `MemoryStore::delete_fact` on HTTP (`DELETE /v1/memory/facts/{id}`), MCP (`memory_delete_fact`), and CLI.
- Investigate `opencode v2.3.2` compaction template compatibility for MCP-attached sessions on local 35B models.
- Split `thaladex_proxy_v4.py` changes (pressure-gated non-compacted spillover vs latest-turn protection budget) into separate single-lever ablations.
- Preserved rejected v0.5 levers (not promoted): `A3a`/`A3b`/`A4`/`A5` coding proxy variants, `legacy_v032 + compact`, `p2_chrono` (`THALADEX_CHRONO_PACK=1`), `p2_compact_md` (`compact_markdown`), and bundled `thaladex_proxy_v4.py`.

## [0.4.0] - 2026-12-08

### Added
- Built-in token and session savings telemetry on `CompileResponse` (`/v1/context/compile` and MCP `memory_compile_context`): `sessions_used`, `sessions_total`, `corpus_tokens_est`, and `tokens_saved_pct`.
- `MemoryStore::corpus_footprint` lightweight SQLite query for per-layer/per-corpus session and token counts.
- `tests/v04_hardening.rs` (7 tests covering float-form MCP integers, `quantize_int8` guards, reranker whitespace fail-open, 12-byte inline SQLite range boundary, long-query gated FTS5 stop-words, `MAX_QUERY_CHARS = 8192`, and compile savings telemetry).
- Publication-grade light-mode editorial benchmark charts (`docs/assets/github-v04-*.png`) covering v0.3 vs v0.4 upgrade, Cadence v2.0 tournament, 12-model cross-arm matrix, Qwen4 35B WITH vs WITHOUT (96 GB GPU), 12 GB RTX 3060 VRAM proof, raw-vs-Thaladex Frontier cost/accuracy, and 5-arm surgical post-training.
- Zero-compile release packaging via `dist-workspace.toml`, `.github/workflows/release.yml` (Linux `x86_64` and `aarch64` archives, SHA-256 checksums, shell installer, and Homebrew tap automation), and `[package.metadata.binstall]` in `crates/thaladex-memory/Cargo.toml`.
- Community governance files: `CONTRIBUTING.md`, root `SECURITY.md`, GitHub issue forms (`bug_report.yml`, `benchmark_receipt.yml`, `feature_request.yml`), and `PULL_REQUEST_TEMPLATE.md`.

### Changed
- Raised `MAX_QUERY_CHARS` from `2048` to `8192` so multi-paragraph agent prompts compile without HTTP 400 truncation errors.
- Gated FTS5 English stop-word filtering in `sanitize_fts5_query` strictly to long multi-sentence queries (`> 32` unique terms), preserving short-query recall while lifting CL-bench-Life Behavioral Records by `+14.39 pp`.
- Tightened filtered-ANN exact cosine fallback threshold in `memory.rs` from `capped_limit.min(10)` to full `capped_limit`.
- Updated MCP integer argument parsing to accept exact integer-valued floats (`1000.0 -> 1000`) while rejecting fractions and non-finite values.
- Added whitespace-only query fail-open guard in `rerank.rs`.

## [0.3.3] - 2026-11-28

### Added
- NPU-first, zero-GPU-VRAM memory path (`bge-small-en-v1.5` embeddings on Intel NPU + OpenVINO `bge-reranker-v2-m3` FP16 on Arc 140T iGPU).
- Submodular MMR token-budget context compiler (`POST /v1/context/compile` and MCP `memory_compile_context`) with `marginal_gain` and `why_dropped` diagnostics.
- Tamper-evident SHA-256 hash-chained `folio_audit` ledger with `GET /v1/ledger/verify`, MCP `memory_verify_ledger`, and CLI `verify-ledger`.
- Hierarchical memory scenes (`mem_scenes`), prioritized foresight states (`foresight_states`), and procedural agent trajectories (`agent_trajectories`).
- Pure-Rust disk-backed quantized `.tseg` ANN engine (`src/ann_disk.rs`) with SHA-256 segment integrity verification.
- First-run `thaladex-memory demo` and `thaladex-memory init` onboarding commands, `lean` MCP profile, and zero-CDN Observatory (`/viewer`) and Folio (`/folio`) web UIs.
- Architecture and operations guide (`HOW-IT-WORKS.md`) and 3-model LoCoMo head-to-head benchmark receipts (`BENCHMARKS.md`).

[0.4.0]: https://github.com/Gavinbombay/Thaladex/releases/tag/v0.4.0
[0.3.3]: https://github.com/Gavinbombay/Thaladex/releases/tag/v0.3.3
