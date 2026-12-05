# Contributing to Thaladex

Thank you for your interest in contributing to Thaladex.

## Workflow

1. Fork the repository and create a short-lived branch from `main` (for example, `feat/your-change` or `fix/your-bug`).
2. Use [Conventional Commits](https://www.conventionalcommits.org/) for commit messages and PR titles:
   - `feat:` new functionality
   - `fix:` bug fixes
   - `perf:` performance improvements
   - `docs:` documentation updates
   - `ci:` CI and release workflow changes
   - `chore:` maintenance and packaging tasks
3. Keep changes focused and include unit or integration tests for new behavior.

## Local Checks Before Opening a PR

Run the full Rust verification suite from the repository root:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

## Safety and Hygiene Requirements

- Maintain `#![forbid(unsafe_code)]` in crate roots (`crates/thaladex-memory/src/lib.rs` and `crates/thaladex-memory/src/main.rs`).
- Never commit secrets, API keys, private hostnames, or LAN IP literals.
- Keep all tracked text files free of em dashes (`U+2014`) and en dashes (`U+2013`), enforced automatically by CI.
- Verify no stray credentials or private paths exist before pushing.
