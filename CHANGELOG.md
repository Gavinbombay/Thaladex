# Changelog

All notable changes to Thaladex are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Zero-compile release packaging via `dist-workspace.toml`, `.github/workflows/release.yml` (Linux `x86_64` and `aarch64` archives, SHA-256 checksums, shell installer, and Homebrew tap automation), and `[package.metadata.binstall]` in `crates/thaladex-memory/Cargo.toml`.
- Community governance files: `CHANGELOG.md`, `CONTRIBUTING.md`, root `SECURITY.md`, GitHub issue forms (`bug_report.yml`, `benchmark_receipt.yml`, `feature_request.yml`), and `PULL_REQUEST_TEMPLATE.md`.
- Top-of-fold quickstart install commands, copy-paste MCP JSON client config snippet, and link to `Gavinbombay/cadence-reranker-v1` in `README.md`.

## [0.3.3] - 2026-11-28

### Added
- NPU-first, zero-GPU-VRAM memory path (`bge-small-en-v1.5` embeddings on Intel NPU + OpenVINO `bge-reranker-v2-m3` FP16 on Arc 140T iGPU).
- Submodular MMR token-budget context compiler (`POST /v1/context/compile` and MCP `memory_compile_context`) with `marginal_gain` and `why_dropped` diagnostics.
- Tamper-evident SHA-256 hash-chained `folio_audit` ledger with `GET /v1/ledger/verify`, MCP `memory_verify_ledger`, and CLI `verify-ledger`.
- Hierarchical memory scenes (`mem_scenes`), prioritized foresight states (`foresight_states`), and procedural agent trajectories (`agent_trajectories`).
- Pure-Rust disk-backed quantized `.tseg` ANN engine (`src/ann_disk.rs`) with SHA-256 segment integrity verification.
- First-run `thaladex-memory demo` and `thaladex-memory init` onboarding commands, `lean` MCP profile, and zero-CDN Observatory (`/viewer`) and Folio (`/folio`) web UIs.
- Architecture and operations guide (`HOW-IT-WORKS.md`) and 3-model LoCoMo head-to-head benchmark receipts (`BENCHMARKS.md`).

[Unreleased]: https://github.com/Gavinbombay/Thaladex/compare/v0.3.3...HEAD
[0.3.3]: https://github.com/Gavinbombay/Thaladex/releases/tag/v0.3.3
