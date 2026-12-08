# Changelog

## [0.4.0] - 2026-12-08

### Added
- Built-in token and session savings telemetry on `CompileResponse` (`/v1/context/compile` and MCP `memory_compile_context`): `sessions_used`, `sessions_total`, `corpus_tokens_est`, and `tokens_saved_pct`.
- `MemoryStore::corpus_footprint` lightweight SQLite query for per-layer/per-corpus session and token counts.
- `tests/v04_hardening.rs` (7 tests covering float-form MCP integers, `quantize_int8` guards, reranker whitespace fail-open, 12-byte inline SQLite range boundary, long-query gated FTS5 stop-words, `MAX_QUERY_CHARS = 8192`, and compile savings telemetry).
- Publication-grade light-mode editorial benchmark charts (`docs/assets/github-v04-*.png`) covering v0.3 vs v0.4 upgrade, Cadence v2.0 tournament, 12-model cross-arm matrix, raw-vs-Thaladex Frontier cost/accuracy, and 5-arm surgical post-training.

### Changed
- Raised `MAX_QUERY_CHARS` from `2048` to `8192` so multi-paragraph agent prompts compile without HTTP 400 truncation errors.
- Gated FTS5 English stop-word filtering in `sanitize_fts5_query` strictly to long multi-sentence queries (`> 32` unique terms), preserving short-query recall while lifting CL-bench-Life Behavioral Records by `+14.39 pp`.
- Tightened filtered-ANN exact cosine fallback threshold in `memory.rs` from `capped_limit.min(10)` to full `capped_limit`.
- Updated MCP integer argument parsing to accept exact integer-valued floats (`1000.0 -> 1000`) while rejecting fractions and non-finite values.
- Added whitespace-only query fail-open guard in `rerank.rs`.
