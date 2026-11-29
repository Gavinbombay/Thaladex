# Security Audit Summary (Thaladex)

## Verdict: CLEAN PASS

- **Audit Framework**: Cloudflare Security Audit Skill (`cloudflare/security-audit-skill`, 6-phase standard profile, vendored Node validators)
- **Audited Release / Commit**: Thaladex v0.3 (`a764b24`, covering both the full v0.3 audit `1a6000e..8de81a1` and the UX + Live Disk ANN delta audit `8de81a1..a764b24`)
- **Language Safety Guarantee**: Pure Rust (`#![forbid(unsafe_code)]`, zero `unsafe` blocks across the workspace)
- **Final Counts**: `0` confirmed vulnerabilities, `0` open `needs_validation` leads (`23` total candidate leads audited across v0.3 + delta, all resolved / verified clean)
- **Validator Receipts**:
  - v0.3 Core (`8de81a1`): `validate-findings.cjs` exit `0` (`PASS: 13 findings valid`), `validate-coverage-ledger.cjs` exit `0` (`PASS: 24 coverage units valid`)
  - v0.3 UX + Live Disk ANN Delta (`a764b24`): `validate-findings.cjs` exit `0` (`PASS: 10 findings valid`), `validate-coverage-ledger.cjs` exit `0` (`PASS: 16 coverage units valid`)
- **Workspace & Hygiene Verification**:
  - `cargo test --workspace --locked`: `155 passed, 0 failed, 3 ignored`
  - `cargo clippy --workspace --all-targets --locked -- -D warnings`: `0` warnings
  - `benchmarks/prod_stress.py` (release binary): `4/4` gates PASS (`52/52` `100.0%` `SIGKILL` crash durability, `PRAGMA integrity_check == ok`)
  - Hygiene scanner (`crew-scan.py` on `git archive HEAD`): `0` raw / `0` unruled / `0` namegrep hits

---


## v0.3 UX, CLI & Live Disk ANN Delta Audit (2026-11-29, Commit `a764b24`)

- **Scope**: `crates/thaladex-memory/src/ui.rs`, `src/demo.rs`, `src/main.rs`, `src/config.rs`, `src/mcp.rs`, `src/ann_disk.rs`, `src/memory.rs`, `src/http.rs` (`8de81a1..a764b24`).
- **Result**: First-pass `CLEAN PASS` (`0` confirmed, `0` open `needs_validation`, `10` verified clean; `validate-findings.cjs` exit `0`, `validate-coverage-ledger.cjs` exit `0`).
- **Verified Clean Controls**:
  - **Embedded Observatory & Folio UI (`src/ui.rs`)**: Zero `.innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, `eval`, or dynamic inline handlers; 100% DOM-builder / `.textContent` + `createElementNS` SVG rendering, zero external CDNs, strict `Content-Type: application/json` on all POSTs, strict CSP / `X-Frame-Options: DENY` / `nosniff`.
  - **CLI Onboarding (`src/demo.rs`, `src/main.rs`)**: `init` enforces `OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::EXCL`, `0600` config, `0700` state dir, refuses overwrite without `--force`; `demo` uses `0700` temp workspace, binds strictly to `127.0.0.1` (`1..=65535`), seeds zero-secret synthetic data.
  - **Lean MCP Profile (`src/config.rs`, `src/mcp.rs`)**: Typed `McpProfile` enum (`Full` 18 tools vs `Lean` 5 tools) with `deny_unknown_fields`.
  - **Live-Wired `.tseg` Disk ANN (`src/ann_disk.rs`, `src/memory.rs`, `src/http.rs`)**: Closed `ADISK-02/03/05/06/07` (`top_k`/`rescore_k <= 4096`, `MAX_PARTITIONS <= 2048`, `OFlags::NONBLOCK | OFlags::NOFOLLOW`, tombstone RAM budget cap, 32-bit safe `sha256_prefix`), `0700` `ann_segments/` dir, validated SHA-256 segment filenames, SQLite corpus/layer/`as_of` filtering on disk hits, and chained `folio_audit` `"ann_compact"` logging.

---

## v0.3 Cloudflare Security Audit (2026-11-29, Commit `8de81a1`)

- **Scope**: `crates/thaladex-memory/src/compiler.rs`, `src/ledger.rs`, `src/scenes.rs`, `src/ann_disk.rs`, `src/memory.rs`, `src/http.rs`, `src/mcp.rs`, `src/main.rs`, `benchmarks/external/bench_npu_reranker.py`, `benchmarks/external/eval_e2e_judge.py`, and `.github/workflows/ci.yml`.
- **Methodology**: 6-phase Cloudflare Security Audit Skill (Reconnaissance, Trust Boundary Mapping, Parallel Attack-Class Hunting, Independent Phase-5 Refutation/Verification, Structured Coverage Ledger, and 2-Iteration Delta Re-Audit after remediation).

### Closed Findings in v0.3 Remediation (`8de81a1`)

1. **`THX-V03-HTTP-LOOPBACK-CROSS-SITE-WRITE` - FIXED**
   - **Summary**: Unauthenticated loopback HTTP endpoints previously parsed request bodies with `serde_json::from_slice` regardless of `Content-Type` and did not validate `Host`, `Origin`, or `Sec-Fetch-Site` headers, leaving browser-reachable loopback binds exposed to simple cross-origin `text/plain` POST writes and DNS rebinding.
   - **Remediation** (`crates/thaladex-memory/src/http.rs`): Added strict loopback header validation in `bounded()` enforcing loopback `Host` (`localhost`, `127.0.0.1`, `::1`, returning `403`), rejecting `Sec-Fetch-Site: cross-site` and non-loopback `Origin` headers (`403`), and requiring `Content-Type: application/json` on all mutating HTTP methods (`POST`, `PUT`, `PATCH`, `DELETE`) with non-empty bodies (`415`).
   - **Regression Test**: `v03_security_remediation_csrf_host_and_readonly_foresight_get` in `crates/thaladex-memory/tests/v03_cognitive_scenes.rs`.

2. **`THX-V03-FORESIGHT-GET-AUTOEXPIRE-CALLER-CLOCK` - FIXED**
   - **Summary**: `GET /v1/memory/foresight?auto_expire=true&as_of=...` and MCP `memory_foresight` `action=match` previously allowed a caller-controlled future `as_of` timestamp to trigger a cross-corpus status mutation on a read path without writing a `folio_audit` entry.
   - **Remediation** (`src/http.rs`, `src/scenes.rs`, `src/mcp.rs`): Made `GET /v1/memory/foresight` and MCP `action=match` strictly read-only (rejecting `auto_expire=true` with `400` / error); added dedicated `POST /v1/memory/foresight/expire` and MCP `action=expire` requiring an explicit non-empty `corpus`, using the authoritative server UTC clock (`Utc::now()`), and recording a `folio_audit` (`foresight_expire`) row; hardened `scenes::expire_overdue_foresight` to clamp cutoff `<= Utc::now()` and always stamp `updated_at` with server UTC time.
   - **Regression Test**: `v03_security_remediation_csrf_host_and_readonly_foresight_get`.

3. **`BENCH-V03-RERANK-SERVE-UNBOUNDED-DOCS` - FIXED**
   - **Summary**: Optional loopback OpenVINO `--serve-ov-model` rerank mode in `benchmarks/external/bench_npu_reranker.py` capped HTTP body bytes (`4 MiB`) but did not bound document list length or batch size on CPU/GPU inference.
   - **Remediation** (`benchmarks/external/bench_npu_reranker.py`): Enforced `MAX_SERVE_RERANK_DOCS = 256`, `MAX_SERVE_DOC_CHARS = 16384`, `MAX_SERVE_QUERY_CHARS = 4096`, fixed 20-row micro-batching in `score_pairs` (`CPU_GPU_INFER_BATCH_SIZE = 20`), loopback `Host` / `Origin` / `Sec-Fetch-Site` enforcement (`403`), and `Content-Type: application/json` (`415`).

### Verified Clean Controls in v0.3 (`10` Hypotheses Verified Clean)
- **SHA-256 Hash-Chained Audit Ledger (`src/ledger.rs`)**: Length-prefixed injective canonical framing (`compute_detail_hash`), `BEGIN IMMEDIATE` serialized chain append, tamper and row-deletion detection verified.
- **Context Compiler (`src/compiler.rs`)**: Hard clamped `max_candidates` (`1..=200`), `token_budget` (`64..=65536`), full XML entity escaping (`xml_escape`), serializer-built JSON, and secret-masked audit summaries.
- **Memory Scenes, Foresight & Trajectories (`src/scenes.rs`)**: Parameterized SQLite queries and pre-write secret redaction (`422 REDACTION_BLOCKED`) across titles, descriptions, steps, lessons, notes, and trigger entities.
- **Disk-Backed `.tseg` Segment Parser (`src/ann_disk.rs`)**: Checked header/offset arithmetic (`checked_mul`/`checked_add`), canonical exact file-length verification before allocation, constant-time SHA-256 footer verification over `[0, footer)`, `O_NOFOLLOW | O_CLOEXEC` + `fstat` regular-file check, atomic `NamedTempFile` `0600` + `fsync` + rename, zero `unsafe`.
- **GitHub Actions CI (`.github/workflows/ci.yml`)**: `push`/`pull_request` only, `permissions: contents: read`, no secrets, no `github.event.*` shell interpolation, ref-scoped Rust cache.

---

## Prior Release Audit Trail (v0.1 and v0.2)

### v0.2 Delta Audit (2026-11-28, Commits `a311564..1a6000e`)
- **Framework**: Cloudflare Security Audit Skill (`cloudflare/security-audit-skill`, Codex Luna `gpt-6-luna`, `reasoning effort: high`).
- **Closed Findings**:
  - `THX-2`: Hardened external benchmark dataset download caching (`benchmarks/external/eval_locomo.py`, `eval_longmemeval.py`) with per-user `0700` fail-closed cache directories, unique `O_CREAT | O_EXCL | O_NOFOLLOW` `0600` temp files, `256 MiB` download caps, and atomic `os.replace`.
  - Enforced `MAX_ANN_VECTORS` (`1,000,000`) consistently on cold-load and incremental vector upserts (`src/ann.rs`).
  - Serialized cold-start WAL schema initialization via `SCHEMA_INIT_LOCK` (`OnceLock<Mutex<()>>`) in `MemoryStore::open`.
- **Result**: `CLEAN PASS` (`0` open findings).

### v0.1.x Baseline & Hardening Audits (2026-11-27 to 2026-11-28)
- **Framework**: Cloudflare Security Audit Skill (Codex Luna `gpt-6-luna`, `reasoning effort: high`).
- **Closed Findings**:
  - `SEC-01` (High): Context-aware HTML entity escaping (`esc(s)`) plus strict `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, and `X-Frame-Options: DENY` headers on `/viewer` and `/folio`.
  - `SEC-02` (Medium): Dedicated `/v1/rerank` path validator, IPv4/IPv6 link-local and cloud metadata SSRF blocking (`169.254.0.0/16`, `fe80::/10`, `::ffff:169.254.169.254`, `metadata.google.internal`), and disabled HTTP redirects (`Policy::none()`).
  - `SEC-03` (Medium): Expanded pre-write secret redaction delimiters (`?`, `&`, `/`, `\`, pipes, backticks) and token matchers (`422 REDACTION_BLOCKED`).
  - `SEC-04` through `SEC-06`: Verified clean path traversal containment (`rustix::fs`), parameterized SQLite/FTS5 queries, and HTTP connection/body/timeout resource guards (`1 MiB` body cap, `128` connection cap, `16` concurrent requests, `30 s` deadline).
  - `SEC-07` through `SEC-12` + `THX-1`: Strict RFC 3339 canonical UTC timestamp normalization (schema v3), secret screening on labels/corpora, bounded query/hop/entity limits, cross-corpus supersession guard, and benchmark fixture path containment (`resolve().is_relative_to(vault_base)`).
- **Result**: `CLEAN PASS` (`0` open findings).
