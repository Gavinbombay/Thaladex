# Thaladex

### Your context window is not your memory.

[![License: Apache License 2.0](docs/badges/license.svg)](LICENSE)
[![Build: Rust forbid(unsafe_code)](docs/badges/build.svg)](#quickstart)
[![Security audit: 0 C/H/M/L, v0.7.0](docs/badges/security-audit.svg)](AUDIT.md)

![Thaladex v0.7.0: Your context window is not your memory](docs/assets/thaladex-v07-release.png)

**Thaladex is a portable, single-binary, `#![forbid(unsafe_code)]` Rust memory engine (`v0.7.0`) built to make the AI resources you already have go further, without demanding bigger context windows, bigger GPUs, or extra LLM calls.** Its core memory engine requires `0 B` GPU VRAM (running locally on CPU or Intel NPU/iGPU; optional inference backends vary), delivers `0.224 ms` p50 compiled-context cache hits (`2.34 ms` warm p50 ANN at `1M` vectors), and works with both local models and MCP clients including Claude, Gemini, Codex, Cursor, and OpenCode. It combines Markdown/code vault indexing with SQLite-backed episodic and bi-temporal factual memory, hybrid lexical/vector retrieval with selective Stage-2 reranking (upgraded pure-Rust heuristic + companion [Cadence v2.0](https://github.com/Gavinbombay/Cadence)), multi-hop graph expansion, a token-budget context compiler, a tamper-evident SHA-256 audit ledger, and an embedded zero-CDN web explorer.


> **v0.7.0 Release (`71f5176`):** `thaladex-memory 0.7.0` ships a native Rust recommended default (`configs/v10-rust-only.toml`), zero mandatory Python runtime dependencies (`serve-proxy`), corpus-local BM25 (`OPP-12`), structured-role hard authority (`eligibility.rs`), `596` passed / `0` failed / `3` ignored tests, `MEMORY_SCHEMA_VERSION = 8`, and `0` C/H/M/L findings in the `v0.7.0` security re-audit. This release is **not** `v1.0.0`: `42` tracked commitments remain open across `v0.8`, `v0.9`, and `v1.0` in [docs/ROADMAP.md](docs/ROADMAP.md). See [CHANGELOG.md](CHANGELOG.md) and [BENCHMARKS.md](BENCHMARKS.md).

### 3-Command Quickstart

```sh
# Install via Homebrew, cargo-binstall, or the release shell installer
brew install gavinbombay/tap/thaladex-memory
# or: cargo binstall thaladex-memory
# or: curl -fsSL https://github.com/Gavinbombay/Thaladex/releases/latest/download/thaladex-memory-installer.sh | sh

# Launch the zero-config seeded demo UI at http://127.0.0.1:15830/viewer
thaladex-memory demo
```

Add to Claude Code, Cursor, Codex, or OpenCode MCP config:

```json
{
  "mcpServers": {
    "thaladex": {
      "command": "thaladex-memory",
      "args": ["/path/to/thaladex.toml", "serve"]
    }
  }
}
```

Thaladex is **NPU-first and zero-GPU-VRAM by design**: its reference memory path runs both embeddings and [Cadence v2.0](https://github.com/Gavinbombay/Cadence) cross-encoder reranking on an Intel NPU 3720, so 100% of your discrete GPU VRAM stays free for the LLM. Don't have an NPU? It remains hardware-agnostic: point it at any OpenAI-compatible `/v1/embeddings` and `/v1/rerank` endpoint on your iGPU or CPU (Diffuser, Ollama, llama.cpp, vLLM, OpenVINO, or cloud providers), and it degrades gracefully to built-in SQLite FTS5 BM25 lexical search when those backends are offline or unconfigured.

[For AI agents](#for-ai-agents) · [What's new in v0.7.0](#whats-new-in-v070) · [Road to v1.0](#road-to-v10) · [Capabilities & limitations](#capabilities-and-current-limitations) · [Architecture](#architecture) · [Benchmarks](BENCHMARKS.md) · [Quickstart](#quickstart) · [Design](DESIGN.md) · [Security notes](docs/SECURITY.md) · [Security audit](AUDIT.md)

## Why Thaladex exists

Thaladex targets recurring failure modes in local agent memory setups:
1. **Silent Recall Failures**: When retrieval returns zero results, agents rarely know whether the corpus is empty, filters excluded everything, or the embedding backend went offline. Thaladex returns explicit `why_empty` root-cause codes, and its context compiler reports `why_dropped` for every candidate it leaves out.
2. **Temporal Overwrites & Drift**: Mutating facts in place erases historical context and hides contradictions. Thaladex tracks bi-temporal validity windows (`valid_from`, `valid_until`, `ingested_at`, `supersedes_fact_id`) with point-in-time `as_of` queries and automated contradiction consolidation.
3. **Lexical Erasure**: Pure vector pipelines with hard cosine cutoffs frequently drop exact identifiers such as UUIDs, commit SHAs, kernel flags, and error codes. Thaladex fuses SQLite FTS5 BM25 and cosine similarity via Reciprocal Rank Fusion (`k=60`) with no hard cosine floor.
4. **VRAM Contention**: Memory stacks that run embedders and rerankers on the same discrete GPU as the LLM shrink the context and model size you can afford. Thaladex keeps its accelerated path on the NPU and iGPU.

## What's new in v0.7.0

`v0.7.0` establishes a pure-Rust production runtime with zero mandatory Python dependencies, strengthens corpus isolation and hard role-authority provenance, and documents an honest four-stage roadmap (`v0.7 -> v0.8 -> v0.9 -> v1.0`) rather than prematurely calling the engine `v1.0.0`.

### Highlights in `v0.7.0`

1. **Native Rust default (`rust_only`) + corpus-local BM25 (`OPP-12`) + hard role authority (`eligibility.rs`):** On a zero-overlap unseen `511`-item holdout (`LoCoMo conv-43` `94` QA, `LongMemEval-Unseen-60`, `CL-Bench-Unseen-27` `357` rubrics), recommended default `configs/v10-rust-only.toml` improved **`294 -> 308/511` (`+2.74 pp`)** with **`0/0` QA regressions** and gains across all three CL-Bench categories (`199 -> 213/357`, `+3.92 pp`, `67.6 ms` CLB p50). Optional Combined/Cadence (`configs/v10-recommended.toml`) remains available for QA-focused setups (`LoCoMo-94` `53->54`, `LME-60` `41->42`), with its CL-Bench trade-offs disclosed honestly (`197->192`, strict `9->6`, `12x-20x` slower compile). Hard `UserAuthored` and `AssistantAuthored` eligibility checks now strictly require structured `episodes.role` provenance (`resolve_structured_role`), limiting inline speaker labels to display and soft tie-breaking.
2. **Native Rust `serve-proxy` (`0` Python production runtime deps):** Reconciled across 5 independent trials with equal authenticated HTTP `200`/`401` withdrawal during a `2 s` upstream stall. `>= 1000 ms` SYN-retransmit tail events: **Rust `0`, Python `5`** (Python stdlib `ThreadingHTTPServer` inherits `request_queue_size = 5`). Median comparisons: cold start `11.18 ms` vs `134.47 ms`, steady RSS **`11.79` vs `50.80 MiB`** (`peak 18.86` vs `65.47 MiB`), SSE TTFT p50 **`0.99` vs `11.04 ms`**, withdrawal `1.04` vs `3.76 ms`, and `c32` throughput **`1,418.73` vs `31.50 RPS`** (`p95 18.40 ms` vs `1,013.92 ms`).
3. **Fixed `12 GB` VRAM efficiency (`Qwen3-8B`, `n = 24` stratified QA):** Bounded context compilation lets higher-precision weights fit in `12 GB` VRAM without touching GPU attention kernels: `Q8_0` raw `32K` failed to allocate; `Q4_K_M` raw `16K` scored `9/24` (`6,820.8 ms` prefill, `5.46 Wh`); `Q4_K_M` + Thaladex `4K` scored `12/24` (`1,411.4 ms`, `1.47 Wh`); and **`Q8_0` + Thaladex `4K` fit in `8,492 MiB` and scored `13/24` (`1,296.6 ms`, `5.3x` faster prefill, `1.55 Wh`)**. *Note:* `n = 24` is a compact hardware-fit demonstration, and no physical KV-cache compression is claimed.
4. **Persistent-agent qualification on the exact `v0.7.0` binary (`47a22f4f`):** `Q08` supersession improved from `v0.6.0` `0/2` to **`2/2` (`1` call)** with `Q11-NC` / `Q12-NC` **`2/2`** (`NC_OK: True`); `P01` targeted cold-memory recovery via `memory_expand_span` passed **`5/5`** (`3` calls, `1` expand); and `Temporal v2` passed **`20/20`** across all `6` scenarios (`NC_OK: True`).
5. **Security, contracts & durability:** **`596` passed, `0` failed, `3` ignored** (opt-in heavy/live benchmarks); `clippy --all-targets -- -D warnings` clean; `0` `.py` production edits; `MEMORY_SCHEMA_VERSION = 8`; `#![forbid(unsafe_code)]`; `23` MCP tools; `/health` reports only `mode`, `ok`, `uptime`, and `version` (`"0.7.0"`); `VACUUM INTO` backup/restore SHA-256 parity; `SIGTERM` WAL `0` bytes; `SIGKILL` integrity `ok`; and `LUNA_AUDIT_V070_FINAL: PASS` (`0` Critical, `0` High, `0` Medium, `0` Low, `1` Info coverage note).

## What's new in v0.6.0

`v0.6.0` is a quality, durability, and security release built around real local coding agents and long-horizon memory workloads. The default release profile (`configs/v06-recommended.toml` and `deploy/thaladex-memory.toml.example`) selects **Combined mode** (`rerank_mode = "combined"`, `rerank_conditional_margin = 0.15`, local Cadence v2.0 Stage-2 reranking with selective skip on decisive queries). A standalone zero-sidecar profile remains available at `configs/v06-rust-only.toml`.

### Highlights in `v0.6.0`

1. **Higher recall across all three memory benchmarks (Combined vs `v0.5.1`, Qwen3-30B-A3B):**
   - **LoCoMo (`n = 93`):** `56/93` (`60.22%`) -> **`62/93` (`66.67%`, `+10.71%` relative)**
   - **LongMemEval (`n = 60`):** `30/60` (`50.00%`) -> **`36/60` (`60.00%`, `+20.00%` relative)**
   - **CL-Bench 27 (`n = 376` rubrics):** `276/376` (`73.40%`) -> **`288/376` (`76.60%`, `+4.35%` relative)**, strict solves **`12/27 -> 12/27`** (parity), reader prompt tokens **`125,123 -> 107,911` (`-13.76%`)**
   - *Carry-forward note:* Hardened `v0.6.0` (`46d49e1`) carries forward these `b7c67480` benchmark results via **`182/182` byte-identical compiled-context parity** (`qa153` `153/153`, `CL-Bench 27` `27/27`, and both large structured-aggregate fixtures).
2. **`16/16` live coding-agent finalizers passed with `0` overflows:** Hardened `v0.6.0` passed all 4 pinned local RTX 3060 / dual-GPU configurations (`n = 4` tasks per arm, `0` KV reuse, live withdrawal active, `0` errors): OpenCode on `Gemma-4-12B-Q5_K_XL` (4K: `4/4` in `79.17s`; 8K: `4/4` in `114.60s`), OpenCode on `Qwen3-Coder-30B-A3B-IQ2_M` (8K: `4/4` in `44.36s`), and LMX on `Devstral-Small-2-24B-IQ2_M` (8K dual-GPU: `4/4` in `1159.57s`).
3. **Durable withdrawal, tombstoning & admission-layer safety:** Added persistent `source_ref_tombstones` and `v06_sources` enforcement so withdrawn unkeyed `source_ref` retries return HTTP `409 SOURCE_REF_TOMBSTONED` across restarts on both batch and single ingestion routes (`CAND-003`). The context proxy (`integrations/context-proxy/thaladex_proxy.py`) maintains a single immutable permitted view, atomic withdrawal checkpoints (`--withdrawal-state`, `--init-withdrawal-state`, `0700`/`0600` layout), and exact reader-state propagation (`reader_state.py`).
4. **7 security hardening patches & 4-wave Cloudflare audit:** Resolved `CAND-001` (bounded `O(N)` overlap windowing), `CAND-003` (persistent tombstones), `CAND-004` (fast-path layer/corpus scoping), `CAND-005` (proxy loopback/header/size/optional bearer-token enforcement), `CAND-008` (compiler provenance forgery escaping), `CAND-009` (Stripe & password/secret redaction preserving benign `Thread-Token`), and `CAND-010` (`embed_missing` skips retracted/withdrawn facts). A 4-wave Codex Luna (`gpt-6-luna`, `effort = high`) Cloudflare Security Audit across `17` coverage units returned **`0` confirmed vulnerabilities** and `1` deployment-dependent `needs_validation` note (`thaladex:proxy-checkpoint-path-race`, mitigated by `0700`/`0600` checkpoint layout verified `10/10`).
5. **Structured record continuity & safe rollback packaging:** Complete structured record retrieval preserves outcomes and numeric/categorical aggregates without cross-table bleed, alongside explicit single-event date extraction. Ships hardened systemd units (`deploy/thaladex-memory-{http,index}.service`, `deploy/thaladex-memory.sysusers`, `deploy/thaladex-context-proxy.service`) and [docs/UPGRADE-AND-ROLLBACK.md](docs/UPGRADE-AND-ROLLBACK.md) (**important:** in-place downgrade from `v0.6.0` to `v0.5.1` is unsafe; restore your pre-upgrade snapshot instead).
6. **Test coverage:** **`364` passing Rust workspace tests** (`0` failed, `3` ignored heavy/live-server tests), **`39` passing exported context-proxy tests** (`105` including full RC hardening suite), and OS-enforced `bwrap --unshare-net` security regression tests.

### `v0.6.0` Benchmark Snapshot

![Thaladex v0.6.0 Combined recall across LoCoMo, LongMemEval, and CL-Bench 27](docs/assets/github-v06-memory-benchmarks.png)

![Thaladex v0.6.0 CL-Bench 27 criteria passed, reader tokens, and full task solves](docs/assets/github-v06-clbench-efficiency.png)

![Thaladex v0.6.0 hardened live coding-agent finalizers: 16 of 16 passed with zero overflows](docs/assets/github-v06-coding-finalizers.png)

*Earlier `v0.5.0` highlights preserved in [CHANGELOG.md](CHANGELOG.md) and [BENCHMARKS.md](BENCHMARKS.md): schema v8 + `0.224 ms` p50 compile LRU cache, `98.7%` fewer context tokens vs full-history replay over 120 sessions (`A8`), and table-header-preserving vault chunking.*

## What is Implemented

- **Unified Hybrid Memory & Vault Retrieval**: Full-corpus SQLite FTS5 BM25 + vector cosine Reciprocal Rank Fusion (`k=60`) across both the Markdown/code vault and the episodic/factual `MemoryStore` (no 200-record scan cap).
- **True Multi-Hop Personalized PageRank (PPR)**: Power-iteration graph expansion across 1-hop, 2-hop, 3-hop, and deeper Vault links (`[[...]]`, Markdown links, and frontmatter `supersedes`/`superseded_by`/`conflicts_with`) with BFS `hop_distance` and `graph_path` tracking, plus entity-graph multi-hop expansion across linked episodes and facts.
- **Unified Stage-2 Cross-Encoder Reranking (Vault + Memory)**: Optional `POST /v1/rerank` stage over-fetching Stage-1 candidates across both Vault `results` (`reranked: true/false`) and `memory_records` (`memory_reranked: true/false`) with strict SSRF validation and automatic fail-open fallback. A loopback OpenVINO `/v1/rerank` server ships in `benchmarks/external/bench_npu_reranker.py --serve-ov-model`.
- **Submodular MMR Token-Budget Context Compiler (`src/compiler.rs`)**: `POST /v1/context/compile` and MCP `memory_compile_context` pack core blocks, foresight, scenes, trajectories, facts, episodes, and vault chunks into Markdown, XML, JSON, or lean `compact` packs strictly inside `token_budget`, emitting `marginal_gain`, `why_dropped`, and v0.4.0 savings telemetry (`sessions_used`, `sessions_total`, `corpus_tokens_est`, `tokens_saved_pct`).
- **Tamper-Evident SHA-256 Hash-Chained Audit Ledger (`src/ledger.rs`)**: `prev_hash` + `entry_hash` on every `folio_audit` row, verified via `GET /v1/ledger/verify`, MCP `memory_verify_ledger`, or CLI `verify-ledger`.
- **Hierarchical Memory Scenes, Foresight States & Procedural Agent Trajectories (`src/scenes.rs`)**: deterministic entity + time clustering into `mem_scenes`, prioritized due-dated `foresight_states`, and `agent_trajectories` with running success rates (see [DESIGN.md](DESIGN.md)).
- **Pure-Rust Quantized ANN Engines**: in-RAM two-stage Binary CSA bitplane + symmetric `i8` index with exact `f32` SQLite rescoring (`src/ann.rs`, `98.19 ms` p50 over HTTP at `250,000` x 384d, `1.0000` Recall@10) plus the disk-backed `.tseg` engine (`src/ann_disk.rs`) for million-scale corpora under bounded RAM.
- **HippoRAG-2 Entity Synonymy, Opt-In LLM Sidecar & Sleep Consolidation**: Builds dense/offline entity synonym links (`entity_synonym_edges`), supports opt-in OpenAI-compatible `/v1/chat/completions` extraction (`extract: true`) and semantic reflection during `POST /v1/memory/sleep` (always failing open to deterministic zero-LLM mode).
- **Pinned Core Memory Blocks & Transactional Batch Ingest**: Letta-style versioned working memory blocks (`GET`/`PUT /v1/memory/blocks`, optimistic concurrency `expected_version` with HTTP `409`, pre-write redaction) plus atomic `POST /v1/memory/ingest/batch` (up to 500 items per transaction).
- **Bi-Temporal Fact Versioning & Contradiction Consolidation**: Tracks event time (`valid_from`, `valid_until`) alongside ingestion time (`ingested_at`), supports point-in-time `as_of` queries, and resolves conflicting active `(subject, predicate)` facts via `auto_supersede: true` or `POST /v1/memory/consolidate`.
- **Deterministic Zero-LLM Entity & Triple Extraction**: Extracts canonicalized entities, aliases, and `(subject, predicate, object)` triples deterministically on write without requiring an external LLM call.
- **Adaptive Retention Heuristic & Cognitive Layers**: Applies an exponential retention weighting curve (`exp(-t / S)`) modulated by access frequency and recency across `agent_memory`, `knowledge_base`, `episodic`, and `semantic` layers, while keeping `procedural` facts exempt from decay.
- **Pre-Write Secret Redaction Guard**: Rejects writes containing common API keys, private keys, or provider tokens with HTTP `422 REDACTION_BLOCKED` and logs a sanitized, hash-chained event to the `folio_audit` ledger.
- **Non-Silent `why_empty` Diagnostics**: Every empty search returns a deterministic code (`empty_corpus`, `filter_mismatch`, `embedding_backend_offline`, `lexical_only_no_match`, or `no_match`).
- **Dual MCP + HTTP Surfaces & Embedded Zero-CDN UI**: 18 MCP stdio tools (`search`, `read_page`, `backlinks`, `recent_changes`, `append_log`, `memory_add_episode`, `memory_add_fact`, `memory_consolidate`, `memory_layers`, `memory_block_get`, `memory_block_set`, `memory_sleep`, `memory_ingest_batch`, `memory_compile_context`, `memory_verify_ledger`, `memory_scenes`, `memory_foresight`, `memory_trajectories`) and a loopback-only Axum HTTP API with `/viewer` and `/folio`.

## Benchmarks at a Glance

All numbers are reproducible with the scripts in [`benchmarks/`](benchmarks/); full tables, protocols, and historical v0.3.3/v0.2 baselines live in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark (v0.5.0 & v0.4.0) | Result |
| :--- | :--- |
| **v0.5.0 Held-out coding (`32` unseen tasks, RTX 3060 `12 GB`, `-c 8192`)** | **`75.0%` (`24/32`)** vs `65.6%` (`21/32`) v0.4.0 and `59.4%` (`19/32`) native, **`0` context overflows**, `0` GPU OOMs across `482` turns (`p = 0.2266` vs native; `n = 32`) |
| **v0.5.0 Longitudinal memory (`A8`, `120` sessions)** | **`98.7%` fewer context tokens** vs full-history replay, `100.0%` deterministic recall/supersession/restart checks |
| **v0.5.0 3-Bench QA Avg (`LoCoMo` + `LongMemEval` + `CL-bench-Life`)** | **`66.98%`** (`+6.51 pp` vs v0.4.0) on `Qwen3-30B-A3B`; **`63.17%`** (`+1.00 pp`) on `Gemma 4 12B`; selective Cadence NPU skips **`23.5%`** of external calls |
| **v0.5.0 Compile LRU cache (Schema v8)** | **`0.224 ms`** p50 cache hit (`480x` to `1,113x` faster than uncached compile), live-verified `v0.4.0` rollback compatibility |
| `Qwen4-35B-A3B` (4-bit) WITH vs WITHOUT (`153` QA, `96 GB` GPU) | Thaladex `v0.4.0` + `33M` NPU (`4K`, `22.7 GB` VRAM): **`63.0%`** (`0.36 s` TTFT, `-96.4%` tokens) vs Raw `128K` `47.9%` (`15.3 s`, `25.9 GB`) and Raw `32K` `41.0%` (`+15.1 pp` / `+22.0 pp`) |
| Fixed `12 GB` GPU VRAM proof (`Qwen3-8B`, RTX 3060) | `Q8_0` + Thaladex `v0.4.0` (`4K`) fits in **`8.5 GB`** (`47.9%`, `1.35 s` TTFT); `Q8_0` + Raw `32K` OOM crashes; forced `Q4` + Raw `32K` scores `30.1%` (`23.5 s`) |
| `Gemma 4 12B Q8_0` (`rerank_off` -> `Cadence v2.0` NPU) | LongMemEval `41.7%` -> **`55.0%`** (`+13.3 pp`), Behavioral Logs `48.9%` -> **`59.7%`** (`+10.8 pp`), CL-bench 27 **`71.3%`**, `4-bit + NPU (53.0%) > 8-bit solo (51.5%)` |
| Intel NPU 4-bucket reranking (`Cadence v2.0`, `0 MB` GPU VRAM) | LoCoMo compile `1207 ms` -> **`251 ms`** (`4.8x` faster), `0.477 s` warm cache, `2.48x` faster than CPU FP16, `1.0000` Spearman rank parity |
| Cloud API savings (`Claude Sonnet`, `30`-QA canary) | **`83.1%`** fewer prompt tokens (`356,680` -> `60,244`), **`4.39x`** lower bill (`$2.52` -> `$0.57`), `100%` Cat 5 refusal |
| Disk-backed `.tseg` ANN (`1M x 384d`, NVMe) | `2.34 ms` warm p50, `119.96 MiB` index RAM, `0.9967` Recall@10 |
| Production chaos (`prod_stress.py`) | `4/4` PASS, `1,702.41 req/s`, `49/49` `SIGKILL` durability, `21.44 MiB` peak RSS |
| Workspace tests | **`221 passed, 0 failed, 3 ignored`**, `0` clippy warnings (`-D warnings`) |

### v0.4.0 Competitor Shootout, Upgrade Lift & Token Savings

![Thaladex v0.4.0 3-Model Shootout](docs/assets/github-v04-3model-shootout.png)

![Thaladex v0.3 vs v0.4 Upgrade](docs/assets/github-v04-v03-vs-v04-upgrade.png)

![Thaladex v0.4.0 Quant Scaling and Cloud Frontier](docs/assets/github-v04-quants-and-frontier.png)

![Thaladex v0.4.0 Token, Session and Cost Savings](docs/assets/github-v04-tokens-and-sessions.png)

| Model (Same Hardware & Pinned Judge) | Thaladex v0.4.0 (`33M` NPU) | Mem0 2.2.1 | Qdrant Local | ChromaDB Local | 8K Window |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-8B` (2-Bench Avg)** | **50.5% (#1)** | 43.0% | 39.2% | 39.2% | 16.2% |
| **`Qwen3-30B-A3B-Thinking` (2-Bench Avg)** | **46.7% (#1, 95% Cat 5)** | 11.6% | 38.2% | 37.2% | 12.9% |
| **Matched `v0.4.0` Parity (`Qwen3-30B-Instruct`)** | **56.23%** (`33M` NPU, `0 MB` GPU) | vs `56.48%` (`568M` iGPU, `-0.25 pp`, `182 ms` faster LME p50) | | | |
| **Total Ingest (`1,796` turns / `121` sessions)** | **41.7s (`0` LLM calls)** | `101.1 min` to `5.99 hr` (`518` LLM calls) | `33.1s` (`0`) | `31.9s` (`0`) | `0s` |
| **Peak Process RAM (RSS)** | **14.9 to 22 MiB** | `145.4` to `187.1 MiB` | `116.4` to `152.0 MiB` | `120.0` to `160.0 MiB` | `54.2 MiB` |

Full v0.4.0 breakdowns (including `Qwen4-35B-A3B`, `Gemma 4 12B/26B`, quant scaling, cloud frontier canaries, and historical v0.3.3 tables) are published in [BENCHMARKS.md](BENCHMARKS.md).

## Capabilities and Current Limitations

Thaladex is engineered for transparency. Before adopting it, review its current boundaries:

| Area | Current Implementation | Known Limitation |
| :--- | :--- | :--- |
| **Vector Indexing** | In-RAM two-stage quantized ANN (`src/ann.rs`) plus live disk-backed `.tseg` segments (`src/ann_disk.rs`, `POST /v1/memory/ann/compact`, auto-compacted above `500,000` vectors in `/v1/memory/sleep`) benchmarked at `1,000,000` x 384d (`2.34 ms` warm p50, `0.9967` R@10) | In-RAM ANN is capped at `1,000,000` vectors per DB and `16` cached DBs. The `1M`-vector `.tseg` scale benchmark uses synthetic clustered vectors. |
| **Answer Quality** | Reproducible E2E LLM-as-Judge harness with per-question traces and SHA-256 manifests (`LoCoMo 93 QA`, `LongMemEval 60 QA`, `CL-Bench 27`) | v0.6.0 scores carry forward from `b7c67480` via `182/182` byte-identical context parity. Independent unseen confirmation on long-horizon QA remains limited; multi-message chronological date resolution is deferred beyond v0.6.0. |
| **Context Compiler** | Deterministic submodular MMR selection with a calibrated pure-Rust token estimator | Token counts are a conservative estimate, not a model-specific tokenizer; leave headroom for tight provider limits. |
| **Entity & Triple Extraction** | Deterministic zero-LLM pattern matching, canonicalization, and explicit triple fields | Not an LLM-driven open-IE pipeline unless the opt-in `llm_endpoint` sidecar is configured. |
| **Temporal Decay** | Adaptive exponential retention heuristic (`exp(-t / S)`) with `procedural` exemption | A practical scoring heuristic for recency and reinforcement, not a clinically validated cognitive model. |
| **Audit Ledger** | SHA-256 hash chain over `folio_audit` with full-chain verification | Tamper-evident, not tamper-proof: a party with write access can rewrite the whole chain, so export the `head_hash` externally if you need anchoring. Rows written before v0.3 are reported as `legacy_unchained_entries`. |
| **Deployment Topology** | Single-node local SQLite (WAL mode), loopback-only HTTP + MCP stdio | Not a distributed multi-node cluster or multi-tenant cloud service. |
| **Security Review** | 4-wave Cloudflare Security Audit Skill (`gpt-6-luna`, `effort = high`, `17` coverage units, `8/8` Node validator checks) plus `bwrap --unshare-net` regression tests | Agent-driven source review, not a third-party penetration test. Reports `0` confirmed vulnerabilities and `1` deployment-dependent `needs_validation` note (`thaladex:proxy-checkpoint-path-race`, mitigated via `0700`/`0600` layout; Wave 4 original `incomplete` tag preserved in [AUDIT.md](AUDIT.md)). |

## For AI agents

- Record session context as **Episodes** under an explicit `layer` (`agent_memory`, `knowledge_base`, `episodic`, `semantic`, or `procedural`) and `corpus`.
- Attach structured **Facts** to episodes with optional `subject`, `predicate`, `object`, `valid_from`, and `auto_supersede: true` so updates close superseded windows non-destructively.
- Before answering, call `memory_compile_context` (or `POST /v1/context/compile`) with a `token_budget` to get one deduplicated, cited context pack instead of stitching raw search results together.
- Record **Foresight States** for follow-ups you must not forget, and **Agent Trajectories** after finishing multi-step tasks so successful procedures resurface next time.
- Pass `as_of` (RFC 3339 timestamp) to `/v1/search`, `/v1/memory/facts`, or `/v1/context/compile` when reconstructing historical state.
- Inspect `why_empty` and `why_dropped` before assuming information does not exist.
- Never write secrets or credentials; pre-write redaction rejects them with `422 REDACTION_BLOCKED`.

## Architecture

```mermaid
flowchart LR
    Agent["AI Agent / CLI / MCP Client"] -->|"HTTP /v1/* + 18 MCP tools"| Engine["Thaladex Engine (#![forbid(unsafe_code)])"]
    Engine -->|"Pre-write Guard"| Redact["Secret Redaction (422 Refusal)"]
    Redact -->|"Hash-Chained Audit"| Ledger["folio_audit SHA-256 Ledger (/v1/ledger/verify)"]
    Redact -->|"Persist"| DB["SQLite WAL (Vault + Memory + Entity Graph + Scenes)"]
    Engine -->|"Hybrid Retrieval"| Pipeline["Search Pipeline"]
    Pipeline -->|"Lexical BM25"| FTS["SQLite FTS5"]
    Pipeline -->|"Embeddings (Optional)"| Embed["/v1/embeddings (Intel NPU / Diffuser / Local / Cloud)"]
    Pipeline -->|"Quantized ANN"| ANN["In-RAM ANN + Disk .tseg Segments"]
    Pipeline -->|"Multi-Hop Graph"| PPR["Personalized PageRank + BFS Paths"]
    Pipeline -->|"Stage-2 Rerank (Optional)"| Rerank["Cadence v2.0 /v1/rerank (NPU / iGPU / CPU, Fail-Open)"]
    Engine -->|"Token-Budget Packing"| Compiler["Context Compiler (MMR + why_dropped)"]
    Compiler -->|"Candidates"| Pipeline
    Compiler -->|"Proactive Signals"| Scenes["Scenes + Foresight + Trajectories"]
    Engine -->|"Zero-CDN UI"| UI["Embedded Loopback UI (/viewer + /folio)"]
```

See [DESIGN.md](DESIGN.md) for the full schema, retrieval pipeline, core subsystems, and scaling analysis.


### First-Run Onboarding, Lean MCP & Observatory UI
- **Zero-Config Demo**: Run `thaladex-memory demo` to launch a pre-seeded temporary workspace with linked docs, bi-temporal facts, clustered scenes, foresight reminders, trajectories, and a chained audit ledger at `http://127.0.0.1:15830/viewer` and `/folio`.
- **Workspace Scaffold**: Run `thaladex-memory init [DIR]` to generate a safe `0600` loopback `config.toml`, `0700` `state/` directory, and starter vault.
- **Lean MCP Profile**: Set `mcp_profile = "lean"` in `config.toml` to expose the 5 essential everyday tools (`memory_compile_context`, `memory_add_episode`, `memory_foresight`, `memory_trajectories`, `memory_sleep`) for smaller local LLMs (default `"full"` exposes all 18 tools).
- **Zero-CDN Observatory & Folio UI**: `/viewer` includes an interactive Context Compiler playground (token budget meter + `why_dropped` diagnostics), bi-temporal Hybrid Search, SVG Memory Graph, Scenes, Foresight, and Trajectories; `/folio` displays a live SHA-256 Chain Integrity verification banner.
- **Live Disk-Backed `.tseg` ANN**: Call `POST /v1/memory/ann/compact` (or let `POST /v1/memory/sleep` auto-compact above 500,000 vectors) to spill vectors into immutable SHA-256 verified `.tseg` segments on NVMe with live delta/tombstone overlays during hybrid search.

## Quickstart

### 1. Build and Test from Source

Prerequisites: Rust 1.85+ toolchain.

```sh
git clone https://github.com/Gavinbombay/Thaladex.git
cd Thaladex

cargo build --release --locked --bin thaladex-memory
cargo test --workspace --locked
```

### 2. Configure and Serve

`thaladex-memory` takes a TOML or JSON configuration path followed by a mode (`index`, `serve` for MCP stdio, `serve-http` for the loopback HTTP server, or `verify-ledger` to check the audit hash chain and exit):

```sh
mkdir -p ./vault ./state
./target/release/thaladex-memory configs/v06-recommended.toml serve-http
```

The sample configuration binds to `127.0.0.1:15830` (`Config::default()` binds to `127.0.0.1:5890`). Non-loopback bind addresses are rejected at startup.

Optional retrieval and sidecar config fields:
- `rerank_endpoint` / `rerank_model`: OpenAI-compatible `/v1/rerank` sidecar (recommended: [Cadence v2.0](https://github.com/Gavinbombay/Cadence) `cadence-reranker-v2` on NPU/iGPU/CPU, or `bge-reranker`).
- `rerank_candidates`: Stage-1 candidate pool forwarded to Stage-2 reranking (`1..=60`, default `24` for memory search).
- `rerank_blend_weight`: blend weight for normalized Stage-2 rerank score vs normalized Stage-1 RRF score (`0.0..=1.0`, default `0.65`).
- `mcp_profile`: `"full"` (all 18 MCP tools, default) or `"lean"` (compact core toolset).
- `GET /health`: returns non-blocking service status (`status: "ok"`, `service`, `version`, `degraded`) and per-sidecar state (`embeddings`, `rerank`, `llm`: `"unconfigured"`, `"configured"`, `"healthy"`, or `"degraded"`).

### 3. Ingest an Episode, Record a Bi-Temporal Fact, and Consolidate

```sh
# 1. Ingest an episode
curl -sS -X POST http://127.0.0.1:15830/v1/memory/episodes \
  -H "Content-Type: application/json" \
  -d '{
    "layer": "procedural",
    "corpus": "fleet-ops",
    "title": "Dual-GPU NVMe Drop Resolution",
    "content": "Resolved NVMe drop on the GPU node by setting IOMMU passthrough and disabling ASPM."
  }'

# 2. Record a bi-temporal fact linked to episode_id 1
curl -sS -X POST http://127.0.0.1:15830/v1/memory/facts \
  -H "Content-Type: application/json" \
  -d '{
    "episode_id": 1,
    "statement": "GPU node kernel_params is amd_iommu=on iommu=pt pcie_aspm=off.",
    "subject": "GPU node",
    "predicate": "kernel_params",
    "object": "amd_iommu=on iommu=pt pcie_aspm=off",
    "valid_from": "2026-11-27T12:00:00Z",
    "auto_supersede": true,
    "confidence": 0.95
  }'

# 3. Optional: inspect or apply contradiction consolidation across a corpus
curl -sS -X POST http://127.0.0.1:15830/v1/memory/consolidate \
  -H "Content-Type: application/json" \
  -d '{"corpus": "fleet-ops", "apply": true}'
```

### 4. Search with Temporal `as_of` and Explicit Diagnostics

```sh
curl -sS -X POST http://127.0.0.1:15830/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "GPU node kernel parameters for NVMe stability",
    "layer": "procedural",
    "corpus": "fleet-ops",
    "limit": 5,
    "as_of": "2026-11-27T18:00:00Z"
  }'
```

When a query finds no matches, `/v1/search` reports a deterministic `why_empty` reason rather than failing silently:

```json
{
  "mode": "keyword-only",
  "model": "bge-small-en-v1.5",
  "reranked": false,
  "why_empty": "filter_mismatch",
  "cite_chips": [],
  "results": [],
  "memory_records": []
}
```

### 5. Compile a Token-Budgeted Context Pack and Verify the Ledger

```sh
# Pack the most useful, non-redundant memory into 1,024 tokens
curl -sS -X POST http://127.0.0.1:15830/v1/context/compile \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How did we fix the NVMe drops?",
    "corpus": "fleet-ops",
    "token_budget": 1024,
    "pack_format": "markdown"
  }'

# Verify the SHA-256 hash-chained audit ledger (HTTP or CLI)
curl -sS http://127.0.0.1:15830/v1/ledger/verify
./target/release/thaladex-memory examples/sample-settings.toml.example verify-ledger
```

`POST /v1/context/compile` (and MCP `memory_compile_context`) supports `pack_format` (`"markdown"`, `"xml"`, `"json"`, or `"compact"` for lean `[n] text` lines), `max_per_episode` (optional soft cap per source episode so one long session cannot crowd out others; `0` disables), and `expand_neighbors` (boolean, default `true`, expands top matched facts with immediate +-1 sibling turns).

The compile response returns `compiled_text`, `selected` items (with `citation`, `score`, `marginal_gain`, `tokens`), `dropped` items with `why_dropped`, plus `tokens_used`, `budget_utilization`, and `diversity_score`. The ledger report returns `ok`, `total_entries`, `chained_entries`, `head_hash`, and `first_broken_seq` when tampering is detected.

### 6. Explore the Embedded Web UI

Open the loopback web interfaces in a local browser:
- **Interactive Memory Graph & Search**: `http://127.0.0.1:15830/viewer`
- **Append-Only Folio Audit Ledger**: `http://127.0.0.1:15830/folio`

## Benchmarks & Reproducibility

Thaladex ships zero-dependency Python 3 benchmark runners under [`benchmarks/`](benchmarks/) that drive the compiled `thaladex-memory` binary: the 4-track feature suite and scale sweep (`run_benchmarks.py`), production chaos gates (`prod_stress.py`), retrieval-only LoCoMo-10 and LongMemEval evaluators, the zero-VRAM reranker shootout, and the end-to-end LLM-as-Judge harness (`benchmarks/external/`).

```sh
# Quick lexical smoke benchmark (1,000 scale records)
python3 benchmarks/run_benchmarks.py --binary target/release/thaladex-memory --quick --scales 1000

# End-to-end LLM-as-Judge on LoCoMo with any OpenAI-compatible reader
python3 benchmarks/external/eval_e2e_judge.py --dataset locomo \
  --binary target/release/thaladex-memory \
  --llm-url http://127.0.0.1:18088/v1/chat/completions --llm-model Qwen3-8B-Q4_K_M \
  --max-questions 200 --out-dir /tmp/thaladex-e2e/locomo
```

See [BENCHMARKS.md](BENCHMARKS.md) and [`benchmarks/external/README.md`](benchmarks/external/README.md) for full methodology, results, and caveats.

## Security & Verification

Thaladex enforces `#![forbid(unsafe_code)]` across the workspace, validates upstream embedding/rerank URLs against loopback/allowlist rules, blocks cloud metadata endpoints, enforces pre-write secret redaction, hash-chains every new audit record, and applies strict CSP/framing headers to embedded UI routes. GitHub Actions CI runs `cargo check`, `cargo clippy -D warnings`, `cargo test`, an unsafe-code guard, and an em/en dash style check, and benchmark script syntax checks on pushes to `main` and on pull requests.

See [AUDIT.md](AUDIT.md) for the v0.7.0 security closure (`0` Critical/High/Medium/Low, `1` Info note), the v0.6.0 4-wave Cloudflare Security Audit (`0` confirmed vulnerabilities, `1` deployment-mitigated `needs_validation` note), and the prior release audit trail. See [docs/SECURITY.md](docs/SECURITY.md) for vulnerability disclosure procedures.

## Road to v1.0

Thaladex follows a four-stage path (`v0.7 -> v0.8 -> v0.9 -> v1.0`, see [docs/ROADMAP.md](docs/ROADMAP.md) for all `126` tracked commitments: `77` Implemented & Verified, `42` Incomplete, `2` Deliberately Deferred, `5` Superseded), keeping `0` default write-path LLM calls, safe Rust (`#![forbid(unsafe_code)]`), and transparent benchmark receipts at every step:

| Version | Status | Delivered / Planned Scope |
| :--- | :--- | :--- |
| **`v0.3.3`** | Shipped | SQLite hybrid FTS5 + vector RRF, multi-hop PPR, bi-temporal facts, SHA-256 audit ledger, DiskANN `.tseg` 1M-vector scale |
| **`v0.4.0`** | Shipped | Cadence v2.0 NPU 4-bucket reranking, fixed `12 GB` GPU VRAM proof, long-query recall hardening, zero-compile release packaging |
| **`v0.5.0`** | **Shipped (2026-12-12)** | Subtractive audit, schema v8 + `0.224 ms` compile LRU cache, selective Cadence margin gating (`-23.5%` calls), upgraded pure-Rust reranker, table-aware chunking, packaged context proxy (`24/32` held-out RTX 3060 coding, `0` overflows), `98.7%` 120-session replay token reduction, persistence chaos + live-verified `v0.4.0` rollback |
| **`v0.6.0`** | **Shipped (2026-12-22)** | Combined default (`cand_margin015`), `+10.71%` LoCoMo / `+20.00%` LongMemEval / `+4.35%` CL-Bench 27 (`-13.76%` tokens vs `v0.5.1`), `16/16` live local RTX 3060 / dual-GPU OpenCode/LMX finalizers (`0` overflows), durable `source_ref_tombstones` (`409`), 7 security patches, 4-wave Cloudflare audit (`0` confirmed), hardened systemd packaging, and refreshed scientific-instrumentation release visuals |
| **`v0.7.0`** | **Shipped (2026-12-29)** | Corpus-local BM25 (`OPP-12`), structured-role hard authority (`eligibility.rs`), unseen `511`-item holdout (`rust_only` `308/511`), 5-trial proxy reconciliation, native Rust default (`0` Python runtime deps), `LUNA_AUDIT_V070_FINAL: PASS` (`0` C/H/M/L) |
| **`v0.8.x`** | Open (`23` rows) | Memory intelligence & substantive architectural completion (role/structural scoring, additive `OPP-10` PPR, `OPP-11..18/21`, durable prefs, NOD A/B/C, HorizonKV A/B/C) |
| **`v0.9.x`** | Open (`17` rows) | Remaining architecture closure, scalability, competitive benchmarking, interoperability, sustained validation, `.tseg` format freeze |
| **`v1.0.0`** | Target (`2` rows: `125`, `126`) | Simplification, redundancy reduction, stability, documentation, final security & confidence qualification |

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.
