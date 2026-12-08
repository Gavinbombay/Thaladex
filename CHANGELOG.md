# Changelog

All notable changes to Thaladex are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
