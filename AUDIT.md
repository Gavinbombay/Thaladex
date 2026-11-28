# Security Audit: Thaladex Memory Engine

Audit date: 2026-11-27
Audited commit: `572f69e4f47047c084eac1645a5cfb057ebc9374`
Target: Thaladex Memory Engine (`thaladex-memory`)
Engine: Pure-Rust (`#![forbid(unsafe_code)]`)
Auditor: Antigravity Swarm Security Lane
Overall Status: PASS (zero open findings)

## 1. Executive Summary

A comprehensive security audit of the open-source Thaladex memory engine was conducted prior to public release. The engine provides bi-temporal factual memory, multi-tier episodic storage, hybrid lexical/vector search, and embedded loopback web management interfaces (`/viewer` and `/folio`).

All identified findings were resolved directly in the codebase and validated with automated regression tests. The workspace compiles with zero unsafe code, passes `cargo clippy --workspace --all-targets -- -D warnings` with zero warnings, passes all unit and integration test suites (79 passed, 0 failed, 1 ignored), and scores `0 / 0 / 0` on hygiene scans.

## 2. Threat Model & Boundaries

- Input Boundaries:
  - HTTP JSON endpoints: `/v1/search`, `/v1/memory/episodes`, `/v1/memory/facts`, `/v1/reindex`, `/v1/sync`.
  - MCP stdio interface: tools (`search`, `read_page`, `backlinks`, `recent_changes`, `append_log`).
  - Embedded web UI: `/viewer` and `/folio`.
- External Integration Boundaries:
  - Upstream embedding and reranking endpoints (Diffuser, Ollama, OpenAI, vLLM, etc.).
- Persistence Boundaries:
  - SQLite database for episodes, bi-temporal facts, and audit records.
  - Markdown vault directory and code repositories.

## 3. Findings and Mitigations

### SEC-01: DOM-Based XSS in Embedded Loopback UI (High) - FIXED
- Description: The embedded `/viewer` and `/folio` web interfaces dynamically rendered search excerpts, citations, episode titles, why_empty diagnostic codes, and folio audit logs into `.innerHTML` template literals without HTML entity escaping. An attacker could craft an indexed markdown document containing malicious payload tags (`<img src=x onerror=...>`) that execute in the operator browser upon search or folio inspection.
- Remediation: Implemented client-side context-aware HTML entity escaping (`esc(s)`) across all dynamic fields in `/viewer` and `/folio`. Configured strict HTTP defense-in-depth headers on all UI routes:
  - `Content-Security-Policy: default-src self unsafe-inline; object-src none; base-uri none; frame-ancestors none;`
  - `X-Content-Type-Options: nosniff`
  - `X-Frame-Options: DENY`
- Validation: Added end-to-end integration tests in `crates/thaladex-memory/tests/thaladex_features.rs` verifying header enforcement and entity escaping.

### SEC-02: Rerank Endpoint Path Mismatch and Cloud Metadata SSRF (Medium) - FIXED
- Description: Rerank endpoint validation previously called `validate_endpoint` which strictly required `/v1/embeddings`, rejecting valid `/v1/rerank` endpoints. Additionally, link-local addresses (`169.254.0.0/16`) and cloud metadata hostnames (`metadata.google.internal`) were not explicitly blocked in default validation rules.
- Remediation: Implemented dedicated `validate_rerank_endpoint` expecting `/v1/rerank`. Added explicit rejection of cloud metadata hosts and link-local ranges across all service endpoint validators. Non-loopback HTTP endpoints remain restricted behind explicit `allow_insecure_http_hosts` configurations.
- Validation: Unit and integration tests verify that loopback rerankers (`http://127.0.0.1:5820/v1/rerank`) succeed while cloud metadata endpoints (`http://169.254.169.254/...`, `http://metadata.google.internal/...`) fail closed.

### SEC-03: Pre-Write Secret Redaction Delimiter Gap (Medium) - FIXED
- Description: The pre-write secret redaction engine split tokens on whitespace and standard punctuation, but omitted URL parameter delimiters (`?`, `&`), file path separators (`/`, `\\`), and several common token prefixes (such as HuggingFace `hf_` and PyPI `pypi-`). A secret contained inside a URL query string (e.g. `?api_key=sk-...`) could bypass prefix stripping.
- Remediation: Expanded token boundary splitting to parse query parameters, file paths, pipes, and backticks. Added pattern matchers for HuggingFace and PyPI tokens.
- Validation: Regression tests verify rejection of secrets in query strings and path arguments.

### SEC-04: Path Traversal Defense Verification (Low / Info) - VERIFIED CLEAN
- Description: Evaluated file access in `index::member`, `open_page`, and MCP tools (`read_page`, `append_log`).
- Result: `valid_relative` enforces path normalization and disallows parent directory segments (`..`), absolute roots, symlinks, and hardlinks. Directory-relative open semantics prevent concurrent path substitution attacks.

### SEC-05: SQL Injection Resistance Verification (Low / Info) - VERIFIED CLEAN
- Description: Evaluated SQLite database interactions in `src/memory.rs` and `src/store.rs`.
- Result: All user inputs in `episodes`, `facts`, and `folio_audit` queries utilize parameterized bindings (`?1`, `?2`, etc.). Dynamic string interpolation in query builders is strictly limited to compile-time schema constants.

### SEC-06: Resource Exhaustion and Denial-of-Service Guards - VERIFIED CLEAN
- Description: Evaluated HTTP payload limits, request timeout policies, and concurrent connection controls.
- Result: Inbound request bodies are hard-bounded at 2 MB via `to_bytes(..., BODY_LIMIT)`. Work admission is guarded by an atomic concurrency semaphore and timeout wrapper.

## 4. Verification Receipts

- Audited commit SHA: `572f69e4f47047c084eac1645a5cfb057ebc9374`
- Open findings: `0`
- `cargo test --workspace --locked`: 79 passed, 0 failed, 1 ignored (opt-in live embeddings test).
- `cargo clippy --workspace --all-targets -- -D warnings`: PASS (0 warnings, `#![forbid(unsafe_code)]`).
- `crew-scan.py`: 0 raw hits, 0 unruled hits, 0 namegrep hits.
- Style check: 0 em dashes and 0 en dashes across documentation and source code.
