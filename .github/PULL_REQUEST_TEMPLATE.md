## Summary

Describe what this PR changes and why.

## Checklist

- [ ] PR title follows Conventional Commits (`feat:`, `fix:`, `perf:`, `docs:`, `ci:`, `chore:`)
- [ ] `cargo fmt --all -- --check` passes
- [ ] `cargo clippy --workspace --all-targets --locked -- -D warnings` passes
- [ ] `cargo test --workspace --locked` passes
- [ ] `#![forbid(unsafe_code)]` preserved in crate roots
- [ ] Zero em dashes (`U+2014`) and zero en dashes (`U+2013`) in modified files
- [ ] Hygiene scan (`crew-scan.py` or equivalent) passes with 0 secret/private-path hits
