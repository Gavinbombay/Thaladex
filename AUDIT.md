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
  - Loopback HTTP JSON endpoints: `/v1/search`, `/v1/page`, `/v1/backlinks`, `/v1/recent`, `/v1/reindex`, `/v1/sync`, `/v1/memory/layers`, `/v1/memory/episodes`, `/v1/memory/facts`, `/v1/memory/consolidate`, `/v1/memory/sleep`, `/v1/memory/blocks`, `/v1/memory/ingest/batch`, `/v1/memory/graph`, `/v1/folio`.
  - MCP stdio JSON-RPC interface: `search`, `read_page`, `backlinks`, `recent_changes`, `append_log`, `memory_add_episode`, `memory_add_fact`, `memory_consolidate`, `memory_layers`, `memory_block_get`, `memory_block_set`, `memory_sleep`, `memory_ingest_batch`.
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

### Post-Merge Security Hardening Pass (2026-11-28, AI-Assisted Adversarial Audit)

Following the multi-hop PPR, wired Stage-2 reranker, unified FTS5+vector memory retrieval, entity graph, contradiction consolidation, and MCP memory tool upgrades, an additional AI-assisted adversarial review identified six concrete security and resource-exhaustion findings (`SEC-07` through `SEC-12`). All six were remediated in code, covered by automated unit and integration regression tests, and re-verified clean:

- **SEC-07: Pre-Write Timestamp Validation, Secret Label Screening & Audit Redaction (High) - FIXED**
  - Enforced strict RFC 3339 parsing and 64-byte length bounds on `valid_from`, `valid_until`, and `as_of` across writes, listings, and search.
  - Added `redaction::check_secrets` screening on `layer` and `corpus` labels during episode writes, enforced `validate_label` on search filters, masked secret-bearing queries as `[REDACTED QUERY]` in `folio_audit`, and truncated all audit columns.
- **SEC-08: Secret Redaction Delimiter & Multi-Occurrence Bypass Hardening (High) - FIXED**
  - Expanded token punctuation stripping (`.`, `!`, `<`, `>`, `#`, `*`, quotes, brackets) so sentence-ending and Markdown-wrapped secrets cannot evade prefix rules.
  - Updated `bearer ` matching to scan all occurrences (`match_indices`) and updated `generic_secret_assignment` to parse the first delimited RHS token after each matched secret key (blocking JSON objects and inline-commented assignments).
- **SEC-09: Multi-Hop Vault BFS O(V^2) Path-Cloning DoS & PPR Input Bounds (High) - FIXED**
  - Replaced per-node `Vec<String>` path cloning in `bfs_shortest_paths` with `O(V + E)` parent pointers, enforced `DEFAULT_MAX_HOPS = 6`, `DEFAULT_MAX_VISITED_NODES = 4096`, and `MAX_PPR_EDGES = 100_000`, deduplicated edges, stripped self-loops, and filtered non-finite (`NaN`/`INFINITY`) weights and damping values in `personalized_pagerank`.
- **SEC-10: IPv6/IMDS SSRF Gaps & Reranker Client/Permit Hardening (Medium) - FIXED**
  - Parsed endpoint hosts as `IpAddr` (including `to_ipv4_mapped()`), blocking IPv4/IPv6 link-local (`169.254.0.0/16`, `fe80::/10`), AWS IPv6 IMDS (`fd00:ec2::254`), Alibaba IMDS (`100.100.100.200`), unspecified IPs, GCP aliases (`metadata`, `metadata.goog`, `metadata.google.internal`), and trailing-dot FQDNs.
  - Added `rerank_endpoint` validation to `Config::validate()` (fail-closed at config load / MCP entry), reused a shared `OnceLock` HTTP client with per-request timeouts, gated outbound rerank calls with `try_query_permit`, and required HTTP `2xx` (`status().is_success()`, rejecting `3xx` payloads).
- **SEC-11: SQLite Migration Locking & Bounded Streaming Vector Scan (Medium) - FIXED**
  - Added `PRAGMA busy_timeout` (`5000 ms`) and gated DDL plus one-time FTS5/entity backfill migrations behind `PRAGMA user_version = 5` inside `TransactionBehavior::Immediate`, eliminating repeated full-table rescans on read/write requests.
  - Replaced full-table BLOB `.collect()` in `search_records_hybrid` with a streaming cursor and zero-allocation `O(K)` top-K `BinaryHeap`, capped batch sizes for `embed_missing` (`500`) and `consolidate` (`5000`), and wrapped multi-statement writes in transactions.
- **SEC-12: Cross-Layer / Cross-Corpus Supersession Scoping (Low) - FIXED**
  - Scoped `supersedes_fact_id` updates strictly to matching `(layer, corpus)` (`WHERE id = ?2 AND layer = ?3 AND corpus = ?4` requiring `updated == 1`) and filtered memory PPR supersession edge traversal by `(layer, corpus, as_of)`.

### Independent Codex Luna (`gpt-6-luna`, High Reasoning) Audit Pass (2026-11-28)

An independent read-only security audit was executed on commit `6ea87d8` (`a42caed..6ea87d8`) via Codex Luna (`gpt-6-luna`, `reasoning effort: high`) covering the upgraded Rust engine (`memory.rs`, `ppr.rs`, `search.rs`, `rerank.rs`, `config.rs`, `embedding.rs`, `redaction.rs`, `http.rs`, `mcp.rs`, `ui.rs`) and `benchmarks/run_benchmarks.py`.

- **Rust Engine Result**: `0` confirmed Critical, High, or Medium security vulnerabilities. Verified controls clean across parameterized FTS5 queries, bounded PPR/BFS traversal, rerank status/size/index/finite checks, HTTP body/concurrency/timeout limits, and UI XSS escaping.
- **THX-1: Benchmark Fixture Path Traversal in `benchmarks/run_benchmarks.py` (Medium) - FIXED**
  - **Description**: `ThaladexServer.start()` joined `page["path"]` from user-supplied `--datasets-dir` JSON fixtures to the temporary vault directory without blocking absolute paths or `..` traversal segments.
  - **Remediation**: Rejected non-string, empty, NUL-containing, absolute, and `..`-containing fixture paths and enforced `Path.resolve().is_relative_to(vault_base)` before creating directories or writing files.
- **Residual Defense-in-Depth Hardening Applied**:
  - **Canonical UTC Timestamp Normalization (`memory.rs`)**: Normalized all RFC 3339 timestamps (`valid_from`, `valid_until`, `as_of`, and `Utc::now()`) to fixed-width UTC (`YYYY-MM-DDTHH:MM:SS.nnnnnnnnnZ`) and migrated existing `facts` timestamps during `PRAGMA user_version = 5` upgrade so SQLite string comparisons remain exact across mixed timezone offsets (including `as_of` query parameters in `list_facts`, `search_records_hybrid`, and MCP search).
  - **Expanded Secret Redaction Coverage (`redaction.rs`)**: Added base64 `+` and `/` characters to the Bearer token alphabet and expanded generic secret assignment scanning across multiline `key:\n  <secret>` payloads.
- **Documented Deployment Boundaries (Non-Blocking)**:
  - Single-operator loopback HTTP model has no application-level authentication on shared hosts; deploy on dedicated/loopback operator environments or front with an authenticating reverse proxy.
  - Host allowlists for non-loopback embedding/rerank URLs validate hostname strings rather than pinning resolved DNS IPs at connect time.

### Independent Codex Luna v0.2 Audit Pass (`gpt-6-luna`, High Reasoning, 2026-11-28)

An independent read-only security audit was executed on commit `7f72732` (`a311564..7f72732`) via Codex Luna (`gpt-6-luna`, `reasoning effort: high`) covering `ann.rs`, schema v5 `memory_meta.vec_gen` triggers, `cognitive.rs`, unified memory Stage-2 reranking, HippoRAG-2 entity synonymy, `POST /v1/memory/sleep`, Core Memory Blocks, transactional batch ingest, external benchmark evaluators, and documentation alignment.

- **Rust Engine Result**: `0` confirmed Critical, High, or Medium security vulnerabilities. Verified clean across `#![forbid(unsafe_code)]`, parameterized SQL, bounded batch validation and atomic rollback, memory-block size/redaction/optimistic-versioning checks, capped synonym-pair scans, and bounded LLM response/output handling.
- **THX-2: Predictable Benchmark Download Temp Files in `benchmarks/external/` (Medium) - FIXED**
  - **Description**: `eval_locomo.py` and `eval_longmemeval.py` previously defaulted to a shared `/tmp/thaladex-ext-datasets` directory and opened a predictable `<dataset>.json.tmp` path with `"wb"`, which could follow a pre-planted symlink on multi-user systems.
  - **Remediation**: Switched default cache directory to a per-user `0700` directory with fail-closed `os.chmod(0o700)` and post-chmod `st_mode & 0o077 == 0` / `st_uid == os.getuid()` verification, rejected symlink targets, created unique temporary files using `os.open(..., O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)`, verified `S_ISREG`, enforced a `256 MiB` download size cap, and atomically replaced targets via `os.replace`.
- **Additional Hardening & Documentation Alignment Applied**:
  - Added `MAX_ANN_VECTORS = 1_000_000` per-DB cap enforced on both cold load (rejecting/skipping cache entry) and incremental `upsert_if_loaded` (evicting cached index to fall back to exact streaming scan) in `ann.rs` / `memory.rs`.
  - Updated `README.md`, `DESIGN.md`, and `AUDIT.md` to reflect the v0.2 quantized ANN architecture and full 13-tool MCP / HTTP route inventory accurately.

## 4. Baseline Verification Receipts

- Baseline audited commit SHA: `572f69e4f47047c084eac1645a5cfb057ebc9374`
- Open findings at baseline: `0`
- Baseline `cargo test --workspace --locked`: 79 passed, 0 failed, 1 ignored (opt-in live embeddings test)
- Baseline `cargo clippy --workspace --all-targets -- -D warnings`: PASS (0 warnings, `#![forbid(unsafe_code)]`)
- Hygiene scan (`crew-scan.py`): `0 / 0 / 0` (0 raw hits, 0 unruled hits, 0 namegrep hits)
- Post-merge verification (`2026-11-28`):
  - `cargo test --workspace --locked`: 124 passed, 0 failed, 2 ignored (`51` unit + `60` integration + `5` production chaos + `8` feature tests).
  - `cargo clippy --workspace --all-targets -- -D warnings`: PASS (0 warnings, `#![forbid(unsafe_code)]`).
  - Open findings after post-merge re-verification: `0` (`SEC-01` through `SEC-12` fixed or verified clean).
  - Reproducible retrieval quality and scale benchmark receipts are published in [BENCHMARKS.md](BENCHMARKS.md).
