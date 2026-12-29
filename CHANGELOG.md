# Changelog

All notable changes to Thaladex are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.0] - 2026-12-29

Release version **`0.7.0`** (`71f5176`, `Cargo.toml` and `Cargo.lock` bumped from `1.0.0-rc.1` to `0.7.0`, zero unrelated dependency changes; `thaladex-memory --version` and `GET /health` report `0.7.0`). `v0.7.0` is **not** `v1.0.0`: `v0.8`, `v0.9`, and `v1.0` milestones remain explicitly open in [docs/ROADMAP.md](docs/ROADMAP.md) (`77` Verified, `42` Incomplete, `2` Deferred, `5` Superseded across `126` rows).

### Fixed (v0.7.0 Closure, Option B)

- **Hard role-authority provenance (`eligibility.rs`)**: Closed the Cycle 10 Luna Low finding (`eligibility.rs:443`). Hard `RoleCondition::{UserAuthored, AssistantAuthored}` verification now requires structured `episodes.role` provenance (`resolve_structured_role`); inline speaker labels (`User:`, `Human:`, `Assistant:`, `AI:`) remain strictly limited to `SelectedItem.inferred_role` display and soft `1.12x` preference tie-breaking when `episodes.role` is absent, and never override structured roles. Added `tests/v070_role_authority_hardening.rs` (5/5 adversarial and legitimate regression tests).
- **Corpus-local BM25 (`OPP-12`)**: Cycle 10 (`cbba612e`) isolated FTS5 Okapi BM25 IDF/`avgdl` per corpus and layer via snapshot-scoped temp tables invalidated on `store_gen`.
- **History score-unit alignment & neighbor eligibility gate**: Aligned historical predecessor score units with active `0..1` blended scale and verified eligibility before neighbor attachment.
- **Combined rerank pool & damping calibration**: Matched Stage-1 fetch width to `config.rerank_candidates` on Combined/External with post-rerank `truncate(max_candidates)`, narrow-spread external damping (`< 0.05`), and smooth `below_window_scale` tail floor.
- **Version metadata**: `crates/thaladex-memory/Cargo.toml` and `Cargo.lock` (`thaladex-memory` entry only) updated to `0.7.0`.

### Verified (v0.7.0 Binary `47a22f4f...`)

- **Tests & Security**: `596` passed, `0` failed, `3` ignored (opt-in heavy/live benchmarks); `0` clippy warnings; `0` `.py` edits vs `5bd8fdc`; `MEMORY_SCHEMA_VERSION = 8`; `#![forbid(unsafe_code)]`; `crew-scan.py` `0` new findings; `LUNA_AUDIT_V070_FINAL: PASS` (`gpt-6-luna` high, `0` Critical/High/Medium/Low, `1` Info coverage note).
- **Retrieval & Unseen `511`-item Cohort**: `108/108` CL-Bench tasks byte-identical to Cycle 10 `21d60d73`; all `65` changed QA tasks live-requalified on local dual-GPU RTX 3060 (`36 -> 37`, `1 F->P` on `disc_rust 195a1a1b` preference, `0 P->F`). Recommended default **`rust_only` (`configs/v10-rust-only.toml`)** scored **`308/511` (`+2.74 pp`)** on unseen (`0/0` LoCoMo-94/LME-60 regressions, `199->213/357` CL-Bench-Unseen-27, `67.6 ms` CLB p50). Optional **`combined` (`configs/v10-recommended.toml`)** scored `288/511` (`-0.59 pp`: QA `+1.06/+1.67 pp`, CL-Bench `197->192`, strict `9->6`, `12x-20x` slower compile).
- **Persistent-Agent Regressions**: `Q08` `0/2 -> 2/2 PASS` (`Q11-NC`/`Q12-NC` `2/2`, `NC_OK: True`); `P01` `5/5 PASS` (`1` `expand_span` recovery); `Temporal v2` `20/20 PASS` (`T01..T06-NC`, `NC_OK: True`).
- **5-Trial Proxy Concurrency Reconciliation**: `>= 1000 ms` SYN-retransmit tail events: Rust `0`, Python `5` (`ThreadingHTTPServer` `request_queue_size=5`). Median (min..max): cold start `11.18 (10.58..12.31)` vs `134.47 (86.89..149.15) ms`; steady/peak RSS `11.79/18.86` vs `50.80/65.47 MiB`; SSE TTFT p50 `0.99 (0.60..1.31)` vs `11.04 (10.72..11.82) ms`; withdrawal `1.04 (0.65..2.44)` vs `3.76 (2.17..5.50) ms`; `c16` `1,860.04` vs `474.09 (14.85..1,153.09) RPS`; `c32` `1,418.73 (1,399.35..1,806.99)` vs `31.50 (25.94..1,620.47) RPS`.
- **DX, Upgrade & Contracts**: `v0.6.0 -> v0.7.0` populated upgrade `ok: true`, `10/10` configs parse, `VACUUM INTO` SHA parity (`a52cbc82...`), `SIGTERM` WAL `0`, `SIGKILL` integrity `ok`, `23` MCP tools, `/health` returns only `mode, ok, uptime, version` (`"0.7.0"`), `/v1/proxy/status` `401/401/200`.

### Historical Pre-0.7 Track Notes (Retained for Auditability)

#### [Prior 1.0.0-rc.1 Track Label - Re-targeted to 0.7.0]

### Added

- **Production DX (C8-L4)**: Runnable Rust examples (`crates/thaladex-memory/examples/embedded_memory.rs`, `crates/thaladex-memory/examples/http_client_workflow.rs`), Bash `scripts/install-local.sh` (user-prefix install, SHA-256 verification, dry-run, uninstall), `configs/v10-*.toml`, `docs/V10-CONTRACTS.md`, and populated upgrade verification (`scripts/test_c8_l4_dx_upgrade.py` outside the repo root).
- **v1.0 contract documentation**: Stable CLI, HTTP, MCP (23 tools), and completeness semantics frozen in `docs/V10-CONTRACTS.md` with schema user_version `8` unchanged.

### Changed

- **Deployment units**: `deploy/thaladex-memory-{http,index}.service` document loopback-only pure-Rust operation, starter `MemoryMax=4G`, and sizing notes in `docs/UPGRADE-AND-ROLLBACK.md`.
- **Upgrade path**: `docs/UPGRADE-AND-ROLLBACK.md` adds v0.6.0 to v1.0.0-rc.1 steps with `VACUUM INTO` backups, binary restore rollback, and optional `git revert -m 1` packaging guidance.

### Capability baseline (Cycles 1 through 8, evidence-grounded)

- **Cycles 1 to 3 (shipped v0.3.x through v0.4.x)**: Hybrid lexical/vector retrieval, bi-temporal facts, DiskANN scale, Cadence v2.0 reranking path, zero-compile release packaging (see `[0.4.0]` and `[0.3.3]` history below).
- **Cycle 4 (v0.5.0)**: Schema v8 `store_gen` triggers, compile LRU cache, selective Cadence margin gating (`23.53%` skip rate on 153-QA per `[0.5.0]`), persistence chaos suite, packaged context proxy.
- **Cycle 5 (v0.5.1)**: Deterministic triple parsing hardening, batch ingest proxy upgrades (documented in `[0.5.1]`).
- **Cycle 6 (v0.6.0 / v0.6.1)**: Combined default profile, durable `source_ref_tombstones`, completeness diagnostics, reader-state propagation, security hardening (`[0.6.0]`, `[0.6.1]`).
- **Cycles 7 to 8 (v1.0 RC track)**: Native Rust `serve-proxy`, cold `blob:sha256:` payloads, `memory_expand_span` / `memory_recall_occurrences`, maintenance/sleep passes, shipped-config validation tests, and operator upgrade guides (this release).

### Benchmarks

- **RC.1 competitive shootout slot**: Pending locked post-RC reproduction per `docs/COMPETITIVE-BENCHMARK-PLAN.md` (no new unmeasured headline deltas claimed here).
- **Carried v0.6.0 qualification facts** (unchanged for schema v8): LoCoMo `62/93` (`66.67%`), LongMemEval `36/60` (`60.00%`), CL-Bench 27 `288/376` (`76.60%`, `-13.76%` reader tokens vs `v0.5.1` on the combined profile) per `[0.6.0]`.

### Cycle 9 Final Qualification Summary (`d15bca8`, binary `bea490fecb...`, historical Cycle 9 control)

- **Security (`LUNA_AUDIT_V10_FINAL: PASS`)**: Moved `tombstone_epoch` and `store_gen` off public `GET /health` to authenticated loopback `GET /v1/proxy/status` (Critical `0`, High `0`, Medium `0`, Low `0`, Info `0`).
- **Native Rust proxy vs legacy Python (historical C9 single-trial superseded by v0.7.0 5-trial reconciliation above)**: Single-trial C9 bursts hit Python's `request_queue_size=5` SYN-retransmit timer (`1025-1854 ms` tails). Use the v0.7.0 5-trial medians and ranges above for all performance claims. Legacy Python retained only as deprecated historical archive outside production packaging.
- **Clean event-time traditional benchmarks (`529` items, 0 fake `2026-01-01` notes)**: `rust_only` pooled `365/529 -> 371/529` (`+1.13 pp`, CL-Bench `268 -> 273`, `5 F->P / 0 P->F`, `p=0.0625`); `combined` pooled `389/529 -> 388/529` (`-0.19 pp`, CL-Bench `289 -> 291`, `-1,235` tokens; LongMemEval-60 `35/60 -> 33/60`, `-3.33 pp`, `0/2`, `p=0.50`, disclosed boundary trade-off from `(anchor YYYY-MM-DD)` provenance).
- **Local AI & VRAM efficiency (RTX 3060 12 GB, 24 QA)**: `Qwen3-8B Q8_0` raw `32K` FP16-KV fails to allocate context; `Q4_K_M` raw `16K` scores `9/24` (`37.5%`, `6.82 s` prefill, `5.46 Wh`); `Q8_0` + `v1.0` (`4K`) fits in `8,492 MiB` and scores `13/24` (`54.2%`, `1.30 s` prefill, `1.55 Wh`). No physical KV-cache compression claimed.
- **Final-binary showcases (`bea490fecb...`, `PARTIAL_RUN` slices)**: `Q08` (`10a1b2f7` vs `bea490fecb`) `0/2` (`3` calls, `9,455` tok) -> `2/2` (`1` call, `3,723` tok, `-60.6%`, rollup `ENGINE_IMPROVEMENT`); `P01` (`c6_cand` `a6ec264a` vs `bea490fecb`) `1/5` (`6` calls, `30,759` tok) -> `5/5` (`3` calls, `14,777` tok, `-52.0%`, 4 `ENGINE_ATTRIBUTABLE` flips; rollup `NC_OK: false` because NCs omitted); `32K N02` (`a6ec264a` vs `bea490fecb`, `UD-IQ2_XXS`) `0/4` (`94,389` tok, `err=1`) -> `2/4` (`26,203` tok, `err=0`, `-72.2%`, `expand_span` called twice on chunks 5 and 8; rollup `NC_OK: false` because NCs omitted). `V02` baseline overflowed `32K` at `39,354` tokens.
- **Tests & contracts**: `577` passed / `0` failed / `3` ignored, `MEMORY_SCHEMA_VERSION = 8`, `#![forbid(unsafe_code)]`, `23` MCP tools, full `VACUUM INTO` snapshot rollback verified with `v0.6.0`.

## [0.6.1] - 2026-12-28

- Added deterministic evidence eligibility checks and structured completeness reports for compile and search over HTTP and MCP.
- Made PageRank scoring deterministic, added recovery for transient embedding failures, and aligned proxy token estimates with Rust.
- Corrected structured sums, units, and ratio labels, and trimmed redundant table-derived context.
- Added explicit lexical search, reported busy WAL checkpoints, and guarded passive clauses from incorrect supersession.
- Hardened proxy checkpoint opens and header validation, corrected commit compile counting, and tightened the local viewer content security policy.

## [0.6.0] - 2026-12-22

### Added
- **Combined release profile as default (`configs/v06-recommended.toml`, `deploy/thaladex-memory.toml.example`)**: Pairs local `bge-small-en-v1.5` embeddings with selective Cadence v2.0 Stage-2 reranking (`rerank_mode = "combined"`, `rerank_conditional_margin = 0.15`). Standalone pure-Rust profiles remain at `configs/v06-rust-only.toml` and `deploy/thaladex-memory-rust-only.toml.example`.
- **Reader-state propagation & structured record continuity**: Added `src/reader_state.rs`, `src/kv_records.rs`, `src/structured_agg.rs`, and `integrations/context-proxy/reader_state.py` to preserve complete structured record outcomes, avoid cross-table aggregate bleed, propagate reader thinking/model state to the compiler, and extract explicit single-event dates.
- **Persistent `source_ref_tombstones` & durable proxy checkpointing**: Added `source_ref_tombstones` (`CAND-003`) returning HTTP `409 SOURCE_REF_TOMBSTONED` across restarts on both batch and single ingestion routes while preserving corpus boundaries. Added `deploy/thaladex-context-proxy.service` and `0700`/`0600` `--withdrawal-state` checkpoint guidance.
- **Refreshed v0.6.0 release documentation & visuals**: Updated `README.md`, `BENCHMARKS.md`, `AUDIT.md`, `SECURITY.md`, `docs/SECURITY.md`, `HOW-IT-WORKS.md`, `DESIGN.md`, and `docs/badges/security-audit.svg` with `docs/assets/thaladex-v06-release.png` and three true-zero proportional `github-v06-*.png` charts.

### Security
- **7 verified hardening patches** (base `b7c67480` -> `46d49e1`, `CAND-007` confirmed non-bug in `MemoryStore`):
  - `CAND-001` (`src/structured_agg.rs`): Windowed overlap computation to `MAX_OVERLAP_CHARS` (`512`) chars (`O(N^2)` -> `O(N)`, UTF-8 safe).
  - `CAND-003` (`src/memory.rs`, `src/http.rs`): Persistent `source_ref_tombstones` blocking resurrection of withdrawn unkeyed `source_ref` writes with HTTP `409 SOURCE_REF_TOMBSTONED`.
  - `CAND-004` (`src/memory.rs`): Enforced `layer` and `corpus` predicates on `compile_parent` fast path.
  - `CAND-005` (`integrations/context-proxy/thaladex_proxy.py`): Loopback `Host`, `Origin`, `Sec-Fetch-Site`, `Transfer-Encoding`, `Content-Length`, body size (`64 MiB`), JSON `Content-Type`, HTTP method allowlist, and optional constant-time `--auth-token` / `THALADEX_PROXY_AUTH_TOKEN`.
  - `CAND-008` (`src/compiler.rs`): Header CR/LF stripping and escaping of forged `## [` and `[digits]` provenance markers.
  - `CAND-009` (`src/redaction.rs`): Stripe prefixes (`sk_live_`, `rk_live_`, `sk_test_`, `rk_test_`) and 9 left-bounded secret keys while preserving benign `Thread-Token`.
  - `CAND-010` (`src/memory.rs`): `embed_missing` skips retracted facts and facts attached to withdrawn `v06_sources`.
- **4-wave Codex Luna (`gpt-6-luna`, `effort = high`) Cloudflare Security Audit**: `17` coverage units (`16 covered`, `1 candidate`, `0 blocked`), `8/8` Node validator checks passing, **`0` confirmed vulnerabilities**, `1` deployment-dependent `needs_validation` note (`thaladex:proxy-checkpoint-path-race`, mitigated by `0700`/`0600` checkpoint layout verified `10/10`; Wave 4 original `incomplete` status preserved in `AUDIT.md`).

### Changed
- Improved `v0.6.0` Combined (`cand_margin015`) vs `v0.5.1` on Qwen3-30B-A3B (carried forward from `b7c67480` via `182/182` byte-identical compiled-context parity):
  - LoCoMo (`n = 93`): `56/93` (`60.22%`) -> `62/93` (`66.67%`, `+10.71%` relative)
  - LongMemEval (`n = 60`): `30/60` (`50.00%`) -> `36/60` (`60.00%`, `+20.00%` relative)
  - CL-Bench 27 (`n = 376`): `276/376` (`73.40%`) -> `288/376` (`76.60%`, `+4.35%` relative), reader tokens `125,123 -> 107,911` (`-13.76%`), strict solves `12/27 -> 12/27` (parity).
- Qualified on live local RTX 3060 / dual-GPU coding agents (`16/16 VALID`, `0` overflows, `0` KV reuse, live withdrawal active): OpenCode Gemma-4-12B-Q5_K_XL (4K `4/4` `79.17s`, 8K `4/4` `114.60s`), OpenCode Qwen3-Coder-30B-A3B-IQ2_M (8K `4/4` `44.36s`), and LMX Devstral-Small-2-24B-IQ2_M (8K dual-GPU `4/4` `1159.57s`).
- Fixed stale `v0.3.x` text in `.github/workflows/release.yml` Linux installer check.

### Artifact SHA-256 Manifest (Hardened RC `46d49e1`)
- `thaladex-memory` (`0.6.0`): `4daa4f851c17467eacf4feec84e71c17d4c31161ce25498045bc3b937ebaab24`
- `integrations/context-proxy/thaladex_proxy.py`: `c0d1f4c7c77d5e4d98ea14009d9f48ba35e521a282354e46c0d487f6a9a23907`
- `integrations/context-proxy/reader_state.py`: `3c9cc1e2a1370861d01f3ceecfc51466fbae2d307b16229f616f9d669e02b2e0`

### Upgrade & Known Limitations
- **Rollback boundary**: In-place downgrade from `v0.6.0` to `v0.5.1` is unsafe because `v0.5.1` ignores `source_ref_tombstones` (empirically returns HTTP `201` on a tombstoned retry). Always restore a complete pre-upgrade state snapshot when rolling back.
- **Residual items (deferred to post-`v0.6.0`)**: Multi-message chronological date resolution, broader unseen QA confirmation, `dirfd` + `O_NOFOLLOW` checkpoint locking, and explicit duplicate-header rejection via `get_all(...)` in `thaladex_proxy.py`.

## [0.6.0-rc.6] - 2026-12-16

### Fixed
- **Production withdrawal persistence (P0-A, F12)**: Corrected withdrawal replay ordering after deferred ingestion (`reset_task(..., defer_init=True)` -> `archive_positions` in `plan_exact`) and direct `IsolatedThaladex.ingest_episodes_batch` calls via post-ingest hook; covered both batch and legacy `add_episode` branches; surfaced replay failures fail-closed via `WithdrawalReplayError` instead of swallowing exceptions; preserved corpus boundaries and legitimate subsequent writes.
- **Systemd installation, service startup, upgrade & rollback (P0-B, F07)**: Added `deploy/thaladex-memory.sysusers`, `deploy/thaladex-memory.toml.example`, `WorkingDirectory=/var/lib/thaladex-memory`, `ConfigurationDirectory=thaladex-memory`, and full least-privilege hardening to `deploy/thaladex-memory-{http,index}.service`; reconciled `docs/UPGRADE-AND-ROLLBACK.md` and `README.md`; verified real isolated systemd startup, health, ingestion, retrieval, vault indexing, graceful WAL=0 shutdown/restart, and populated-fixture v0.5.1 upgrade/rollback.
- **Benchmark validity & evidence integrity (P0-C)**: Added authoritative `benchmarks/qualification/verified_runners.py` validity gate rejecting timeouts, non-zero exit codes, incomplete grading, missing digests, failed cache isolation, and malformed accounting while keeping validity separate from task pass/fail; added explicit cache-isolation and withdrawal fields to OpenCode summary receipts and fixed isolated store teardown; added 11 adversarial/control tests (`test_validity_gates.py`) and additive `docs/RC5-EVIDENCE-ERRATUM.md` withdrawing the unsupported RC5 14/14 claim.
- **F15 regression coverage (P1-D)**: Replaced byte-identical F15 test fixture with realistic varied mandatory restatements, unique specifications, and redundant boilerplate across tight/medium/generous budgets without modifying compiler ranking code; verified full-suite release mutation kills against M1, M2 (exact RC4 pre-damping), M3, and M4 alongside separate end-to-end HTTP pipeline measurement.

## [0.6.0-rc.5] - 2026-12-16

### Fixed
- **Compiler ranking & regression integrity (N1, F15, F16)**: Implemented representative-first cross-episode cluster damping so restated mandatory requirements retain their first representative while subsequent near-duplicate copies are damped; scoped same-episode superset domination to same-episode candidate groups; replaced vacuous compiler tests with mutation-verified regression tests (both mutations killed).
- **Long-session continuity beyond 200 episodes (F01, F02, F05, F22)**: Added indexed `GET /v1/memory/episodes/status` endpoint and `total_count`/`truncated`/`server_cap` metadata on `GET /v1/memory/episodes`; upgraded context-proxy opening verification to distinguish `active`, `withdrawn`, `missing`, and `unverifiable` fail-closed states beyond 200 and 500+ archived episodes.
- **Oversized tool output recovery (N3)**: Added bounded lossless multi-chunk archival for oversized tool messages (`--max-tool-archive-chars`) using line-aligned chunking and per-chunk server acknowledgment before history discard, with explicit fail-closed refusal (`oversized_tool_output_exceeds_archive_ceiling`) above the hard safety ceiling.
- **Conservative instruction supersession (F03, F04, N4)**: Fixed colon-delimited replacement cues, excluded superseded openings from retrieval queries, and guarded against negated clauses, quoted text, code spans, and blockquotes.
- **Evidence, audit, lifecycle & isolation (N2, N5, N6, N7, N8, N9, N11, N12, F12, F13)**: Fixed `plan_exact` to populate `omitted_source_ids` from `omitted_support.omitted_ids`; made `verify-ledger` distinguish `empty`, `unchained`, `partial`, `verified`, and `failed` (failing closed when not `verified`); filtered `list_facts` to current active facts by default (`?include_historical=true` for historical rows); enforced secret redaction and optional `layer`/`corpus` scoping on `withdraw_source`; removed retained `memory_vectors` on withdrawal and excluded withdrawn episodes from `embed_missing`; included DB inode in compile cache keys and re-verified `(db_inode, store_gen)` on cache hits; persisted proxy withdrawals across task rebuilds; added `delete_fact_scoped` and `supersedes_fact_id` foreign key on fresh schemas.
- **Operational reliability & durability (F14, F18, N10)**: Standardized HTTP error classification (`400`/`404`/`409`/`503`/`500`) across routes; guarded proxy `do_POST` against malformed JSON (returning HTTP 400); added graceful `SIGINT`/`SIGTERM` `PRAGMA wal_checkpoint(TRUNCATE)` shutdown handling.
- **Packaging, deployment & docs (F06, F07, F08, F09, F19, F20, N13)**: Fixed systemd unit positional config arguments, `StateDirectory`, `ReadWritePaths`, and `[Install]`; added `configs/v06-*.toml`, exact-mode quickstart, local trust boundary, upgrade/rollback guide, binary-independent proxy tests, and pinned `rustfmt.toml`.

### Verified Test Baselines (RC5)
- Rust workspace: 267 passed, 0 failed, 3 ignored across 27 test targets (`cargo test --release`).
- Context proxy: 78 passed, 0 failed (`unittest`).

## [0.5.1] - 2026-12-13

### Fixed
- **Deterministic Triple Parser & Memory Integrity (Fix 1):** Hardened `extract_triple` against pronoun/generic subjects and numbered-list prefixes (`146. ...`) without mutating verbatim source statements; preserved multi-word proper-noun subjects before copula relations; enforced conservative single-valued predicate eligibility in both `auto_supersede` and `consolidate` so unknown or multi-valued predicates default to preserving both facts. Reduced false-positive supersessions on `mab_test_time_learning_1` (`786 -> 1`, `-99.87%`) and `LongMemEval-S` (`19 -> 0`) while restoring legitimate conflict supersessions on `CR0` (`0 -> 106`) and `CR1` (`0 -> 537`).
- **Context-Compile Budget Validation (Fix 2):** Added `budget_tokens` alias alongside canonical `token_budget` on `POST /v1/context/compile` with strict HTTP `400` rejection for zero/negative values, invalid types, and duplicate/conflicting parameters (zero silent fallbacks).
- **Proxy Transactional Batch Ingestion (Fix 4):** Upgraded `integrations/context-proxy/thaladex_proxy.py` from sequential episode-only `POST /v1/memory/episodes` to transactional `POST /v1/memory/ingest/batch` (`<= 160` items/request) with deterministic zero-LLM-call fact extraction, `user`/`assistant` message-role filtering (`system`/`tool` persist as episodes with `facts: []`), RFC3339 source timestamps (`valid_from`), explicit `auto_supersede: false` (automatic consolidation strictly disabled), per-episode `422 REDACTION_BLOCKED` fallback isolation, and in-process SHA-256 retry deduplication.

### Added
- **Proxy Compatibility & Telemetry:** Added `--clamp-max-tokens` for strict OpenAI-compatible downstream backends and multi-engine TensorFold native/`vulkan-tf` usage telemetry extraction in `integrations/context-proxy/thaladex_proxy.py`.

### Known Limitations & Deferred Candidates
- **Known Correctness Defect (Passive-Voice Copula Supersession):** 1 remaining false-positive supersession in the 5,897-fact `mab_test_time_learning_1` banking corpus (`old:3571` `"The wrong exchange rate was used for my cash withdrawal"` -> `new:3814` `"The wrong exchange rate was used when I purchased an item."`). Tracked as a known correctness defect, not benign behavior.
- **v0.5.x Hardening Candidate (Persistent Ingestion Idempotency):** Proxy retry deduplication is in-process only; cross-restart replay or commit-then-drop transport failures against a shared persistent DB can duplicate episodes/facts until server-side `Idempotency-Key` / persistent content-hash dedup is added to `POST /v1/memory/ingest/batch`.
- **v0.6 Architectural Review Item (Saturated-Pool Multi-Hop PPR):** Experimental Fix 3 modifications are excluded from `v0.5.1`; multi-hop PPR ranking under saturated Stage-1 pools is archived for independent `v0.6` architectural review.

### Artifact SHA-256 Manifest
- `target/release/thaladex-memory` (`0.5.1`): `e758c75d1ea8c386f98d02ec2c1fa6ab0228932fc09285a0fa7e04bb5799e866`
- `integrations/context-proxy/thaladex_proxy.py`: `7b2d3902e3f2726e4d4edb0c89545c14ba2fcd3ab3768fdb58106b039ae187a2`

## [0.5.0] - 2026-12-12

### Added
- CLI `-V` / `--version` flag (`thaladex-memory 0.5.0`), matching `GET /health` and MCP `initialize` `serverInfo.version`.
- Configurable `rerank_mode` (`off`, `rust_heuristic`, `external`, `combined`) and `rerank_conditional_margin` (`THALADEX_RERANK_CONDITIONAL_MARGIN`) with skipped/invoked counters and structured telemetry; at `0.15`, skips `23.53%` (`36/153`) of external Cadence NPU HTTP calls on 153-QA while improving 3-bench average on both `Qwen3-30B-A3B` (`66.98%`) and `Gemma 4 12B` (`63.17%`).
- Configurable `length_penalty_mode` (`current_v04`, `legacy_v032`, `intent_gated`) and `default_pack_format` (`THALADEX_DEFAULT_PACK_FORMAT`).
- Active-tail exclusion (`exclude_hashes`, `exclude_texts`) and bounded working-state slot cap (`max_core_block_tokens`) on `CompileRequest` (HTTP and MCP).
- Schema v8 in-place SQLite upgrade adding `store_gen` triggers (`trg_sgen_*`, 21 triggers) and bounded compile LRU cache (`compile_cache_entries`, `0.224 ms` p50 cache hit = `480x` to `1,113x` faster than uncached compile).
- Structure-aware markdown pipe and TSV table-header repetition across split vault chunks in `src/chunk.rs` (`tests/v05_p2_table_chunk.rs`; `31/31` chunks retain full 18-column TSV headers on `8302c264-0` vs `1/32` baseline; `+4.26 pp` on vault-indexed CL-bench-Life 27, `p=0.0226`).
- Linear-time `longest_contiguous_span` and slash-compound tokenization in `src/rerank.rs` (`tests/v05_p2_rust_margin_tok.rs`; `+4.26 pp` `16/0` flips `p=0.000031` on CL-bench-Life 27 pure-Rust path).
- Persistence chaos test suite (`tests/v05_persistence_chaos.rs`, 6 tests covering SIGKILL WAL recovery, 16-thread contention, backup/restore parity, schema v7 -> v8 upgrade with portable CI fallback, dead-Cadence fail-open, and `delete_fact` propagation).
- Packaged validated context proxy (`integrations/context-proxy/thaladex_proxy.py`, `test_proxy.py` 14/14 PASS, `README.md`) and release configs (`configs/v05-recommended.toml`, `configs/v05-rust-only.toml`), verified against `Config::load`.

### Artifact SHA-256 Manifest
- `target/release/thaladex-memory` (`0.5.0`): `19b404bee1f23adf97fcfbfe12ac711f27e81143597f18c136672b8e4f855baa`
- `integrations/context-proxy/thaladex_proxy.py`: `ec43ed60093b1097185836ec70617d007ef2eb3477f816f027413afd3de1358a`
- `configs/v05-recommended.toml`: `25dd6da1b860726f002f673996b588646692e1c574e02bddfcd2d2b89b054104`
- `configs/v05-rust-only.toml`: `3e1252cff04bb15d7d8db176c5f0ba55c6a401f30357962543cca52e4407016c`

### Ignored Rust Tests (3 Total, Opt-In Heavy / Live-Server Only)
- `crates/thaladex-memory/src/ann.rs:1565` (`ann::tests::bench_250k_384d_latency_memory_and_recall`): 250K x 384-d in-RAM ANN latency/memory stress benchmark; ignored in default `cargo test` due to runtime/RAM footprint. Run manually: `cargo test --release --locked -- --ignored bench_250k_384d_latency_memory_and_recall --nocapture`.
- `crates/thaladex-memory/tests/integration.rs:477` (`live_embeddings_smoke`): opt-in read-only smoke test against live local embedding servers; ignored in default offline CI. Run manually: `cargo test --locked --test integration -- --ignored live_embeddings_smoke --nocapture`.
- `crates/thaladex-memory/tests/v03_disk_ann.rs:840` (`bench_disk_ann_1m_scale`): heavy 250K + 1M x 384-d NVMe disk-ANN stress benchmark; ignored in default `cargo test` due to disk/runtime footprint. Run manually: `cargo test --release --locked --test v03_disk_ann -- --ignored bench_disk_ann_1m_scale --nocapture`.

### Known Limitations & Honest Regressions
- **Statistical power (`n = 1` deterministic seed)**: Small discordant flip counts yield low McNemar power; non-significant negative deltas (`p > 0.05`) are reported honestly as observed regressions, never as proven quality parity.
- **Benchmark-specific observed regressions**: `Gemma 4 12B cand_margin015` on CL-bench-Life 27 (`-1.07 pp`, `0/4`, `p=0.125`), `Gemma 4 12B cand_rust_v2` on 153-QA (`-1.67 pp`, `1/3`, `p=0.625`), and `Qwen3-30B cand_margin015` on CL-bench-Life 27 (`-0.26 pp`, `1/2`, `p=1.0`).
- **Vault-index vs batch-ingest path**: `src/chunk.rs` table-header repetition executes on vault-indexed documents (`thaladex-memory index` + `include_vault: true`), not on pre-chunked facts sent to `/v1/memory/ingest/batch`.
- **OpenCode `v2.3.2` interop**: Zero MCP-schema/proxy overflows occurred (`max_prompt <= 27,439` inside `32,768`), but `opencode v2.3.2` triggered its internal auto-compaction template check earlier on MCP-attached arms and aborted sessions with `compaction.failed` on `Qwen3.6-35B-A3B`.
- **Synthetic A8 vs natural-language QA**: The 120-session A8 longitudinal suite (`100.0%` recall/supersession/deletion/restart) uses deterministic mechanical string checks and complements, rather than replaces, natural-language LLM-judged QA and stochastic multi-turn `lmx` coding evaluations.

### Verified Rollback & Upgrade Safety
- Live rollback qualification (`verify_v04_rollback_and_backup.py`) verified BOTH paths against genuine `v0.4.0` (`38c27d9a...`) and `v0.5.0` (`19b404be...`):
  - **Path A (Direct `v0.4.0` on upgraded `v8` DB)**: Reopened cleanly (`200 OK`), compiled v0.5 facts (`200 OK`), accepted new v0.4 writes (`201 Created`), and maintained `PRAGMA integrity_check = ok`.
  - **Path B (Consistent `VACUUM INTO` v7 Backup Restore)**: Restored pre-upgrade `v7` snapshot (clearing `-wal`/`-shm`), verified exact SHA-256 parity, `PRAGMA user_version = 7`, `PRAGMA integrity_check = ok`, and full read/write/compile under `v0.4.0`.
- **Release-cut & full rollback procedure (human-gated)**:
  1. Take a consistent pre-upgrade SQLite backup: `sqlite3 /path/to/memory_layers.sqlite "VACUUM INTO '/path/to/memory_layers.v7.bak.sqlite'"` and verify `PRAGMA integrity_check = ok`.
  2. Backup `/usr/local/bin/thaladex-memory` to `/usr/local/bin/thaladex-memory.v040.bak` before installing `0.5.0`.
  3. Full git rollback (never partial range revert): if merged and pushed, run `git revert -m 1 <merge_commit>`; if unpushed on `main`, run `git reset --hard b1f56d4a4c027e4c0020a83ba1a2cb6b97a33a25`.
  4. Full runtime rollback: stop service, restore `/usr/local/bin/thaladex-memory.v040.bak`, optionally restore `memory_layers.v7.bak.sqlite` (removing stale `-wal`/`-shm`), restart service, and verify `GET /health` reports `0.4.0` and `PRAGMA integrity_check = ok`.

### Preserved v0.6 Backlog
- Expose `MemoryStore::delete_fact` on HTTP (`DELETE /v1/memory/facts/{id}`), MCP (`memory_delete_fact`), and CLI.
- Investigate `opencode v2.3.2` compaction template compatibility for MCP-attached sessions on local 35B models.
- Split `thaladex_proxy_v4.py` changes (pressure-gated non-compacted spillover vs latest-turn protection budget) into separate single-lever ablations.
- Preserved rejected v0.5 levers (not promoted): `A3a`/`A3b`/`A4`/`A5` coding proxy variants, `legacy_v032 + compact`, `p2_chrono` (`THALADEX_CHRONO_PACK=1`), `p2_compact_md` (`compact_markdown`), and bundled `thaladex_proxy_v4.py`.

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
