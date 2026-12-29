# Security Audit Summary (Thaladex)

## v0.7.0 Security Closure & Authority Hardening (2026-12-29, Code Commit `71f5176`)

- **Base -> Release Code:** `cbba612ea085d872a04dbf3e3a9d13e1d78419fd` -> `71f5176eb081480753952a08f61649f757b71753` (version `0.7.0`).
- **Release Binary SHA-256:** `47a22f4fc2cc45491bf22941e0d420d2c76374a05bc631291c95fa51efa5e11e`.
- **Finding Resolved (`eligibility.rs:443`, Cycle 10 Luna Low):** Added `resolve_structured_role(source_role: Option<&str>) -> EffectiveRole` in `crates/thaladex-memory/src/eligibility.rs`. Hard `RoleCondition::{UserAuthored, AssistantAuthored}` verification now strictly requires structured `episodes.role` provenance (`user`/`human` or `assistant`/`ai`/`model`). Inline speaker labels (`User:`, `Human:`, `Assistant:`, `AI:`) remain strictly limited to `SelectedItem.inferred_role` display and soft `1.12x` preference tie-breaking when `episodes.role` is absent, and never override structured roles.
- **Regression Tests:** `crates/thaladex-memory/tests/v070_role_authority_hardening.rs` (`5/5 PASS`: `adv1`, `adv2`, `adv3`, `legit1`, `legit2`). Full workspace suite: `596` passed, `0` failed, `3` ignored opt-in heavy/live benchmarks; `clippy --all-targets -- -D warnings` clean; `#![forbid(unsafe_code)]`; `MEMORY_SCHEMA_VERSION = 8`.
- **Independent Audits:**
  - **Security Re-Audit (`gpt-6-luna`, `reasoning effort: high` verified):** **`LUNA_AUDIT_V070_FINAL: PASS`** (`0` Critical, `0` High, `0` Medium, `0` Low, `1` Info coverage note: empty structured roles and inline `Human:`/`AI:` variants are handled in `resolve_structured_role` but not directly asserted in `v070_role_authority_hardening.rs`).
  - **Hygiene Scan (`crew-scan.py` on clean `git archive`):** `c10=128`, `v070=128`, `NEW=[]`, `namegrep hits: 0`.
  - **Independent Evidence Audit (`grok-4.7` medium):** **`GROK_AUDIT_V070_FINAL: PASS`** (verified SHAs, counts, arithmetic, 126-row roadmap, launch docs, and charts).

## v0.6.0 Security Hardening & 4-Wave Cloudflare Security Audit (2026-12-22, RC `46d49e1`)

- **Base -> Hardened RC:** `b7c6748047a00e354c4085fbf60e908219b93b6a` -> `46d49e1bc09426d45d34b2cee65160bb5637f4fa` (`8 files changed, 1117 insertions(+), 24 deletions(-)`).
- **Binary SHA-256:** `4daa4f851c17467eacf4feec84e71c17d4c31161ce25498045bc3b937ebaab24`.
- **Methodology:** 4 bounded read-only source-audit waves following the Cloudflare Security Audit Skill (`gpt-6-luna`, `reasoning_effort = high` verified in each log header), independently validated with both Cloudflare Node validators (`validate-findings.cjs` and `validate-coverage-ledger.cjs`, `8/8` checks exit `0`), plus OS-enforced `bwrap --unshare-net --clearenv` security regression tests.

### Patched Security Findings (`7` Fixed, `1` Confirmed Non-Bug)

| ID | File(s) | Remediation | Regression Test | Status |
| :--- | :--- | :--- | :--- | :--- |
| `CAND-001` | `src/structured_agg.rs` | Windowed `longest_suffix_prefix_overlap_chars` to `MAX_OVERLAP_CHARS` (`512`) chars (`O(N^2)` -> `O(N)`, UTF-8 safe). | `cand001_overlap_windowing_parity_and_linear_perf` | Fixed |
| `CAND-003` | `src/memory.rs`, `src/http.rs` | Added `source_ref_tombstones` table returning HTTP `409 SOURCE_REF_TOMBSTONED` across restarts on batch and single ingestion routes without poisoning empty stores. | `cand003_unkeyed_source_ref_withdrawal_blocks_resurrection_and_preserves_scope` | Fixed |
| `CAND-004` | `src/memory.rs` | Enforced `layer` and `corpus` predicates on `compile_parent` fast path. | `cand004_compile_parent_enforces_layer_and_corpus_on_fast_path` | Fixed |
| `CAND-005` | `integrations/context-proxy/thaladex_proxy.py` | Added loopback `Host`, `Origin`, `Sec-Fetch-Site` (`403`), `Transfer-Encoding`/`Content-Length` (`400`), `64 MiB` cap (`413`), JSON `Content-Type` (`415`), method allowlist (`405`), and optional constant-time `--auth-token` (`401`). | `test_proxy_sec_hardening.py` (`5/5`) | Fixed |
| `CAND-008` | `src/compiler.rs` | Zero-copy-on-clean helpers strip CR/LF in header fields and escape forged `## [` and `[digits]` provenance starts. | `cand008_neutralizes_markdown_and_compact_provenance_forgery` | Fixed |
| `CAND-009` | `src/redaction.rs` | Added Stripe prefixes (`sk_live_`, `rk_live_`, `sk_test_`, `rk_test_`) and 9 left-bounded secret keys; explicitly preserved benign `Thread-Token` header. | `cand009_redaction_blocks_stripe_and_password_keys_and_allows_thread_token` | Fixed |
| `CAND-010` | `src/memory.rs` | `embed_missing` skips retracted facts and facts linked to withdrawn `v06_sources`. | `cand010_embed_missing_skips_retracted_and_withdrawn_records` | Fixed |
| `CAND-007` | `src/ann_disk.rs`, `src/memory.rs` | Confirmed `DiskSegmentStore` stores facts only and re-verifies against SQLite `facts JOIN memory_vectors`. | Confirmed clean in `w1-patches` | Non-bug |

### 4-Wave Audit Summary

| Wave | Surface | Units | Status | Findings (Conf / NV / Rej) | Verdict |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `w1-patches` | All 7 patches + `CAND-007` | `8` (`8 covered`) | Complete | `0 / 0 / 0` | `no_confirmed_findings` |
| `w2-http-ui` | `http.rs`, `ui.rs` | `5` (`5 covered`) | Complete | `0 / 0 / 0` | `no_confirmed_findings` |
| `w3-mcp-sidecars` | `mcp.rs`, `rerank.rs`, `embedding.rs` | `3` (`3 covered`) | Complete | `0 / 0 / 0` | `no_confirmed_findings` |
| `w4-proxy-packaging` | `thaladex_proxy.py`, `config/main/ledger/log.rs`, `deploy/`, `Cargo.lock` | `1` (`1 candidate`) | Source review complete (original `incomplete` tag preserved: single ledger row / no separate verifier pass) | `0 / 1 / 0` | `0 confirmed`, `1 needs_validation` |
| **Total** | 4 waves | **`17`** (`16 covered`, `1 candidate`, `0 blocked`) | All 8 validator checks exit `0` | **`0 / 1 / 0`** | **No confirmed vulnerabilities** |

### Deployment-Dependent `needs_validation` Note & Residual Observations
- **`thaladex:proxy-checkpoint-path-race` (`w4-proxy-packaging`, `needs_validation`, mitigated operationally):** `thaladex_proxy.py` opens the `--withdrawal-state` sidecar lock without `O_NOFOLLOW`. **Mitigation verified (`10/10` tests):** keep the `--withdrawal-state` directory owned solely by the proxy service account with `0700` directory and `0600` file permissions and clean parent-chain permissions. Optional post-`v0.6.0` hardening: `dirfd` + `O_NOFOLLOW` lock/checkpoint handling.
- **Duplicate-header residual note (`w1-patches`, non-confirmed):** `thaladex_proxy.py` uses `HTTPMessage.get(...)` instead of `get_all(...)` for security headers; explicit duplicate rejection is queued post-`v0.6.0`.
- **Rollback boundary:** Empirical systemd drill confirmed in-place downgrade from `v0.6.0` to `v0.5.1` ignores `source_ref_tombstones` (HTTP `201`); restore a full pre-upgrade snapshot instead.
- **Verification note:** `bwrap --unshare-net --clearenv` security suite PASS (`5/5` Python + `3/3` integration + `3/3` lib); `182/182` byte-identical compiled-context parity verified against `b7c67480`.

---

## Verdict: CLEAN PASS

- **Audit Framework**: Cloudflare Security Audit Skill (`cloudflare/security-audit-skill`, vendored Node validators + isolated `bwrap --unshare-net` offline test execution)
- **Audited Release / Commit**: Thaladex v0.3.2 (working tree delta on `3f56e83`, covering v0.3.1 retrieval/batching + v0.3.2 score blending, compact packing, neighbor expansion, structured logging, and `/health` sidecar visibility, plus prior v0.3 core and UX/Disk-ANN audits)
- **Audit Execution Runner**: Gemini 4 Hydrogen High (v0.3.1 + v0.3.2 delta); Codex Luna (`gpt-6-luna`, `reasoning effort: high`) on v0.1, v0.2, and v0.3 baselines
- **Language Safety Guarantee**: Pure Rust (`#![forbid(unsafe_code)]`, zero `unsafe` blocks across the workspace, zero new Cargo crates in v0.3.2)
- **Final Counts**: `0` confirmed vulnerabilities, `0` open `needs_validation` leads (`10` delta coverage units verified clean + `1` explicitly out-of-scope external judge script in v0.3.1/v0.3.2; `23` prior v0.3 leads resolved)
- **Validator Receipts**:
  - v0.3.1 + v0.3.2 Delta (`3f56e83` working tree): `validate-findings.cjs` exit `0` (`PASS: 0 findings valid`), `validate-coverage-ledger.cjs` exit `0` (`PASS: 11 coverage units valid`)
  - v0.3 Core (`8de81a1`): `validate-findings.cjs` exit `0` (`PASS: 13 findings valid`), `validate-coverage-ledger.cjs` exit `0` (`PASS: 24 coverage units valid`)
  - v0.3 UX + Live Disk ANN Delta (`a764b24`): `validate-findings.cjs` exit `0` (`PASS: 10 findings valid`), `validate-coverage-ledger.cjs` exit `0` (`PASS: 16 coverage units valid`)
- **Workspace & Hygiene Verification**:
  - `cargo clippy --workspace --all-targets --locked --offline -- -D warnings` (inside `bwrap --unshare-net`): `0` warnings
  - `cargo test --workspace --locked --offline` (inside `bwrap --unshare-net`): `170 passed, 0 failed, 3 ignored`
  - `benchmarks/prod_stress.py` (release binary): `4/4` gates PASS (`100.0%` `SIGKILL` crash durability, `PRAGMA integrity_check == ok`)
  - Hygiene scanner (`crew-scan.py` on clean tracked+new export, excluding `target/` and untouched `benchmarks/external/eval_e2e_judge.py`): `0` raw / `0` unruled / `0` namegrep hits

---


## v0.3.1 + v0.3.2 Retrieval, Packing & Polish Delta Audit (2026-12-01, Working Tree on `3f56e83`)

- **Runner**: Gemini 4 Hydrogen High (Cloudflare Security Audit Skill `SKILL.md` + `validate-findings.cjs` + `validate-coverage-ledger.cjs`).
- **Scope**: `crates/thaladex-memory/Cargo.toml`, `Cargo.lock`, `crates/thaladex-memory/src/memory.rs`, `src/compiler.rs`, `src/cognitive.rs`, `src/config.rs`, `src/mcp.rs`, `src/embedding.rs`, `src/log.rs`, `src/http.rs`, `src/rerank.rs`, `src/index.rs`, `src/ann_disk.rs`, `src/chunk.rs`, `src/search.rs`, `src/main.rs`, `src/lib.rs`, `src/demo.rs`, `src/ui.rs`, and tests (`tests/integration.rs`, `tests/v03_compiler_ledger.rs`, `tests/v032_retrieval_packing.rs`). `benchmarks/external/eval_e2e_judge.py` recorded as `out_of_scope` in the coverage ledger.
- **Result**: `CLEAN PASS` (`0` confirmed vulnerabilities, `0` open `needs_validation`, `10` covered delta units + `1` out-of-scope unit; `validate-findings.cjs` exit `0`, `validate-coverage-ledger.cjs` exit `0`).
- **Verified Clean Controls**:
  - **Manifest & Memory Safety (`Cargo.toml`, `Cargo.lock`, `src/lib.rs`, `src/main.rs`)**: Package bumped to `0.3.2` with crates.io metadata only; `Cargo.lock` diff is a single version string; `#![forbid(unsafe_code)]` intact with `0` `unsafe` blocks workspace-wide.
  - **Config & Score Blending (`src/config.rs`, `src/memory.rs`, `src/rerank.rs`)**: `rerank_candidates` validated in `1..=60`; `rerank_blend_weight` validated finite in `0.0..=1.0` and defensively clamped at runtime; `min_max_normalize` and `blend_rerank_scores` handle empty slices, tied scores, `NaN`/`Inf`, and duplicate/out-of-range `RerankCandidate` indices without panics or division by zero.
  - **SQLite Batching, Relative Dates & Neighbor Isolation (`src/memory.rs`, `src/cognitive.rs`)**: `set_vectors_batch` validates finite non-empty vectors and runs inside `BEGIN IMMEDIATE` parameterized transactions; `resolve_relative_dates` caps output at `8` unique dates, uses checked calendar math, and receives strictly RFC 3339-validated `valid_from` timestamps; `episode_neighbor_facts` uses parameterized `?1..?6` bindings enforcing `layer`, `corpus`, active-status (excluding `superseded` when `as_of` is `None`), and bi-temporal `as_of` bounds.
  - **Context Compiler Packing (`src/compiler.rs`)**: `PackFormat::Compact` outputs lean `[n] text` lines while `PackFormat::Xml` preserves `xml_escape` and `PackFormat::Json` uses `serde_json`; `expand_neighbors` is capped at `MAX_NEIGHBOR_EXPANSIONS = 4` active facts; `max_per_episode` soft-defers over-cap items within bounded candidate/token limits (`<= 200` candidates, `64..=65536` tokens); audit logs retain `check_secrets` query masking.
  - **Batched Embeddings & SSRF Containment (`src/embedding.rs`, `src/index.rs`)**: `embed_batch` chunks at `16`, validates every endpoint via `validate_endpoint`, disables proxies and HTTP redirects (`Policy::none()`), enforces an `8,000,000`-byte response read cap, validates finite/non-zero/uniform vector dimensions, and falls back with a 3-failure circuit breaker.
  - **Health Endpoint, Loopback Guards & MCP Surface (`src/http.rs`, `src/embedding.rs`, `src/mcp.rs`)**: `GET /health` performs zero network I/O, reads a `64`-entry bounded `SIDECAR_HEALTH` map, returns only static status strings (`"unconfigured"`, `"configured"`, `"healthy"`, `"degraded"`) plus package version (no URLs, paths, or secrets), and stays behind `validate_loopback_headers`; MCP `attach_memory_search` clamps `fetch_limit <= 60`, passes `layer`/`corpus`/`as_of` to `episode_neighbor_facts`, and masks secret queries in `folio_audit`.
  - **Structured Stderr Logging (`src/log.rs` and converted `eprintln!` sites)**: Zero-new-crate UTC ISO-8601 stderr logger replaces `
` and `
` with spaces in both `component` and `message` fields to prevent log-line forging while keeping CLI/MCP `stdout` clean.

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
