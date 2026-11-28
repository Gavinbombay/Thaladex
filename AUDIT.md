# Internal Security Audit: Thaladex Memory Engine

- **Audit Type**: AI-assisted internal security audit and automated regression verification
- **Important Scope Disclosure**: This document records an **AI-assisted internal security review** performed by the project maintainers and automated agent lanes. It is **not** an independent third-party security firm audit, penetration test, or formal compliance certification.
- **Baseline Audited Commit**: `572f69e4f47047c084eac1645a5cfb057ebc9374` (2026-11-27)
- **Target**: Thaladex Memory Engine (`thaladex-memory`)
- **Language Safety Guarantee**: Pure Rust (`#![forbid(unsafe_code)]`)
- **Internal Review Status**: PASS (zero open findings in reviewed scope)

## 1. Executive Summary

An AI-assisted internal security audit of the Thaladex memory engine was conducted prior to public release, covering input validation, SSRF containment, path traversal resistance, SQL injection safety, pre-write secret redaction, resource bounds, and XSS/framing protections on the embedded loopback web UI (`/viewer` and `/folio`).

All findings (`SEC-01` through `SEC-03`) were fixed directly in the codebase and covered by automated Rust regression tests. Controls verified clean (`SEC-04` through `SEC-06`) were validated against source and test suites. Subsequent retrieval and memory upgrades (multi-hop PPR, wired Stage-2 reranking, FTS5/vector hybrid memory search, entity graph tables, contradiction consolidation, and MCP memory tools) retain `#![forbid(unsafe_code)]`, parameterized SQLite queries, bounded inputs, and fail-open SSRF-validated reranking.

## 2. Threat Model & Boundaries

- **Input Boundaries**:
  - Loopback HTTP JSON endpoints: `/v1/search`, `/v1/page`, `/v1/backlinks`, `/v1/recent`, `/v1/reindex`, `/v1/sync`, `/v1/memory/layers`, `/v1/memory/episodes`, `/v1/memory/facts`, `/v1/memory/consolidate`, `/v1/memory/graph`, `/v1/folio`.
  - MCP stdio JSON-RPC interface: `search`, `read_page`, `backlinks`, `recent_changes`, `append_log`, `memory_add_episode`, `memory_add_fact`, `memory_consolidate`, `memory_layers`.
  - Embedded zero-CDN web UI: `/viewer` and `/folio`.
- **External Integration Boundaries**:
  - Upstream OpenAI-compatible `/v1/embeddings` and `/v1/rerank` endpoints (Diffuser, Ollama, llama.cpp, vLLM, or explicitly allowlisted hosts).
- **Persistence Boundaries**:
  - Local SQLite database (WAL mode) for episodes, bi-temporal facts, FTS5 indexes, vectors, entity graph tables, and append-only `folio_audit` records.
  - Local Markdown vault directory and optional read-only code roots.

## 3. Findings and Mitigations

### SEC-01: DOM-Based XSS in Embedded Loopback UI (High) - FIXED
- **Description**: The embedded `/viewer` and `/folio` web interfaces previously interpolated search excerpts, citations, episode titles, `why_empty` diagnostic codes, and folio audit logs into `.innerHTML` template literals without HTML entity escaping. A crafted indexed Markdown document containing payload tags (`<img src=x onerror=...>`) could execute in the operator browser during search or audit inspection.
- **Remediation**: Added context-aware HTML entity escaping (`esc(s)`) across all dynamic fields in `/viewer` and `/folio`. Applied strict HTTP defense-in-depth response headers on UI routes:
  - `Content-Security-Policy: default-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none';`
  - `X-Content-Type-Options: nosniff`
  - `X-Frame-Options: DENY`
- **Validation**: End-to-end integration tests in `crates/thaladex-memory/tests/thaladex_features.rs` verify header enforcement and HTML entity escaping.

### SEC-02: Rerank Endpoint Path Mismatch and Cloud Metadata SSRF (Medium) - FIXED
- **Description**: Rerank endpoint validation previously reused `validate_endpoint`, which required `/v1/embeddings` and rejected valid `/v1/rerank` endpoints. In addition, link-local ranges (`169.254.0.0/16`) and cloud metadata hostnames (`metadata.google.internal`, `instance-data`) were not explicitly rejected by default.
- **Remediation**: Added `validate_rerank_endpoint` requiring `/v1/rerank` and added explicit blocking of link-local and cloud metadata hosts across all service endpoint validators. Non-loopback hosts require explicit allowlisting (`allowed_embedding_hosts`), and non-loopback plain HTTP requires explicit opt-in (`allow_insecure_http_hosts`). Redirects are disabled (`reqwest::redirect::Policy::none()`).
- **Validation**: Unit and integration tests verify loopback `/v1/rerank` endpoints pass validation while untrusted and cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`) fail closed and cause Stage-2 reranking to fail open safely.

### SEC-03: Pre-Write Secret Redaction Delimiter Gap (Medium) - FIXED
- **Description**: Pre-write secret scanning initially split tokens on whitespace and basic punctuation, missing URL query delimiters (`?`, `&`), path separators (`/`, `\`), pipes, backticks, and token prefixes such as Hugging Face (`hf_`) and PyPI (`pypi-`). Secrets embedded inside query strings could bypass prefix matching.
- **Remediation**: Expanded token boundary splitting to include query parameters, path separators, pipes, and backticks, and added matchers for Hugging Face and PyPI tokens.
- **Validation**: Regression tests verify rejection (`422 REDACTION_BLOCKED`) for secrets inside query strings and path arguments.

### SEC-04: Path Traversal Defense Verification (Low / Info) - VERIFIED CLEAN
- **Description**: Evaluated file access in `index::member`, `index::open_page`, and MCP tools (`read_page`, `append_log`).
- **Result**: Path validation rejects parent traversal (`..`), absolute paths, symlinks, and hardlinks, and uses directory-relative open semantics (`rustix::fs`) to prevent TOCTOU path substitution.

### SEC-05: SQL Injection Resistance Verification (Low / Info) - VERIFIED CLEAN
- **Description**: Evaluated SQLite interactions in `src/memory.rs` and `src/store.rs`.
- **Result**: User-supplied inputs in episodes, facts, entity tables, FTS5 lookups, and `folio_audit` queries use parameterized bindings (`?1`, `?2`, ...). FTS5 search terms are tokenized and safely quoted prior to execution.

### SEC-06: Resource Exhaustion and Denial-of-Service Guards (Low / Info) - VERIFIED CLEAN
- **Description**: Evaluated HTTP body caps, connection admission, concurrency limits, and request timeouts in `src/http.rs` and `src/config.rs`.
- **Result**: Inbound HTTP request bodies are capped at `1 MiB` (`BODY_LIMIT = 1_048_576`), vault page reads default to `2 MiB` (`max_page_bytes`), TCP connections are bounded prior to HTTP parsing by a semaphore (`max_http_connections = 128`), active requests are bounded by `max_concurrent_http_requests = 16` with per-request deadlines (`http_request_timeout_secs = 30`), and upstream embedding/rerank responses enforce strict byte caps (`8 MB` / `4 MB`).

## 4. Baseline Verification Receipts

- Baseline audited commit SHA: `572f69e4f47047c084eac1645a5cfb057ebc9374`
- Open findings at baseline: `0`
- Baseline `cargo test --workspace --locked`: 79 passed, 0 failed, 1 ignored (opt-in live embeddings test)
- Baseline `cargo clippy --workspace --all-targets -- -D warnings`: PASS (0 warnings, `#![forbid(unsafe_code)]`)
- Hygiene scan (`crew-scan.py`): `0 / 0 / 0` (0 raw hits, 0 unruled hits, 0 namegrep hits)
- Note: Post-merge test totals and benchmark receipts are tracked separately in [BENCHMARKS.md](BENCHMARKS.md).
