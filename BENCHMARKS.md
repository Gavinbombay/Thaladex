# Thaladex Benchmarks

This document publishes Thaladex's reproducible retrieval-quality, scale, end-to-end answer-quality, and production-chaos measurements. Every number below was measured against the compiled `target/release/thaladex-memory` binary (`cargo build --release --workspace --locked`) or the release-mode Rust test harness on the reference machine described in Section 1, using zero-dependency Python 3 runners under [`benchmarks/`](benchmarks/).

- **Section 2.0** holds the **v0.4.0 verified results** (`Qwen4-35B` WITH vs WITHOUT, fixed `12 GB` VRAM proof, v0.3 vs v0.4 upgrade, 4-bucket Intel NPU latency, quant scaling, cloud frontier canary, and token/cost savings).
- **Section 2** preserves the **v0.3 verified results** (disk-backed ANN at 1M scale, zero-GPU-VRAM reranker shootout, end-to-end LLM-as-Judge evaluation, and v0.3 production chaos gates).
- **Section 3** keeps the **v0.2 baseline references** (full-suite retrieval-only LoCoMo-10 and LongMemEval, in-RAM ANN scale, and the 4-track feature suite) so regressions and improvements stay comparable.
- **Appendix A** summarizes the hardware matrix and embedding model notes behind the NPU-first design.

## 1. Reference Hardware & Environment

- **Host**: Intel Core Ultra 9 285H mini PC (16 logical cores, Intel NPU, Intel Arc 140T iGPU), 60 GiB RAM, NVMe SSD
- **OS**: Linux 7.0.0-43-generic (`x86_64`)
- **Memory-side accelerators (0 bytes discrete GPU VRAM)**:
  - Stage-1 embeddings: local OpenAI-compatible server on the **Intel NPU** (`http://127.0.0.1:18610/v1/embeddings`, model `bge-small-en-v1.5`, 384 dimensions)
  - Stage-2 reranking: **[Cadence v2.0](https://github.com/Gavinbombay/Cadence)** (`33M` FP16, 4-bucket `128/256/384/512` on **Intel NPU**, `0 MB` discrete GPU VRAM) for v0.4.0, alongside the v0.3 OpenVINO `bge-reranker-v2-m3` FP16 **Intel Arc 140T iGPU** baseline over loopback `POST /v1/rerank`
- **Optional LLM sidekick (E2E evaluation only)**: discrete NVIDIA RTX 3060 12GB running `Qwen3-8B-Q4_K_M` through an OpenAI-compatible `/v1/chat/completions` server, used strictly as the Answer and Judge LLM
- **Runners**: Python 3.14 standard library only (`benchmarks/run_benchmarks.py`, `benchmarks/prod_stress.py`, `benchmarks/external/*.py`)
- **v0.4.0 Workspace Rust Tests**: **`185 passed, 0 failed, 3 ignored`** (up from `178` in v0.3), `0` clippy warnings (`-D warnings`), `#![forbid(unsafe_code)]` (the ignored tests are heavy opt-in release stress benchmarks such as the 1M x 384d disk ANN run)
- **v0.2 baseline**: `124 passed, 0 failed, 2 ignored` (`51` unit + `60` integration + `5` production chaos + `8` feature tests)

## 2.0-v0.6 v0.6.0 Release Benchmarks & Live Qualification

All `v0.6.0` Combined-mode (`rerank_mode = "combined"`, `rerank_conditional_margin = 0.15`) comparisons run matched `Qwen3-30B-A3B` evaluations with strict zero KV-cache reuse against production `v0.5.1`. Hardened `v0.6.0` (`46d49e1`) verified **`182/182` byte-identical compiled-context parity** against frozen `b7c67480`, carrying forward the memory benchmark results without drift.

![Thaladex v0.6.0 Combined recall across LoCoMo, LongMemEval, and CL-Bench 27](docs/assets/github-v06-memory-benchmarks.png)

![Thaladex v0.6.0 CL-Bench 27 criteria passed, reader tokens, and full task solves](docs/assets/github-v06-clbench-efficiency.png)

![Thaladex v0.6.0 hardened live coding-agent finalizers: 16 of 16 passed with zero overflows](docs/assets/github-v06-coding-finalizers.png)

### Combined Mode Memory Benchmarks (`v0.5.1` vs `v0.6.0`, `Qwen3-30B-A3B`)

| Benchmark | Sample | `v0.5.1` Combined | `v0.6.0` Combined | Relative Change |
| :--- | ---: | ---: | ---: | ---: |
| **LoCoMo** | `93` questions | `56/93` (`60.22%`) | **`62/93` (`66.67%`)** | **`+10.71%`** |
| **LongMemEval** | `60` questions | `30/60` (`50.00%`) | **`36/60` (`60.00%`)** | **`+20.00%`** |
| **CL-Bench 27** (rubrics) | `376` rubrics | `276/376` (`73.40%`) | **`288/376` (`76.60%`)** | **`+4.35%`** |
| **CL-Bench 27** (strict solves) | `27` tasks | `12/27` (`44.44%`) | `12/27` (`44.44%`) | Parity |
| **CL-Bench 27** (reader tokens) | `27` tasks | `125,123` | **`107,911`** | **`-13.76%`** |

### Compiled-Context Parity Proof (`b7c67480` vs Hardened `46d49e1`)

| Suite | Checked | Byte-Identical | Diffs | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `qa153` Combined (`LoCoMo` + `LongMemEval`) | `153` | **`153`** | `0` | `mean_chars = 8736.9` vs `8736.9` |
| `CL-Bench 27` Combined | `27` | **`27`** | `0` | Exact match against frozen baseline |
| `P3 705d4f79` (`72` chunks, budget `3200`) | `1` | **`1`** | `0` | `len = 7195`, `agg_len = 1812` |
| `P3 d7c2ba0e` (`99` chunks, budget `3200`) | `1` | **`1`** | `0` | `len = 11225`, `agg_len = 3811` |
| **Total** | **`182`** | **`182`** | **`0`** | **`100.0%` byte-identical** |

### Live Coding-Agent Finalizers on Hardened `v0.6.0` (`46d49e1`, local RTX 3060 12 GB / dual-GPU 20 GB)

All four finalizers ran with `0` KV reuse, `0` context overflows, live withdrawal enforcement active (`oc_same_store_withdrawal` on all 3 OpenCode arms and `robust-concurrent-version` on Devstral), and zero relaxed HTTP protections:

| Configuration | Runtime / GPU | Tasks Passed | Verdict | Elapsed (s) | Calls (Bad Cache / Erase) |
| :--- | :--- | ---: | :--- | ---: | ---: |
| `Gemma-4-12B-Q5_K_XL` (4K) | OpenCode / RTX 3060 | **`4/4`** | `VALID` | `79.17` | `8` (`0` / `0`) |
| `Gemma-4-12B-Q5_K_XL` (8K) | OpenCode / RTX 3060 | **`4/4`** | `VALID` | `114.60` | `8` (`0` / `0`) |
| `Qwen3-Coder-30B-A3B-IQ2_M` (8K) | OpenCode / RTX 3060 | **`4/4`** | `VALID` | `44.36` | `8` (`0` / `0`) |
| `Devstral-Small-2-24B-IQ2_M` (8K) | LMX / Dual 3060+2070 | **`4/4`** | `VALID` | `1159.57` | `4` (`0` / `0`) |
| **Total** | 4 arms | **`16/16`** | **`VALID`** | | **`28` (`0` / `0`)** |

*Test suites & verification:* `364` passing Rust workspace tests (`0` failed, `3` ignored heavy/live-server tests), `39` passing exported context-proxy unit tests (`105` including full RC hardening suite), `10/10` proxy checkpoint `0700` layout tests, and `bwrap --unshare-net` security regression tests. Note: `n = 4` tasks per coding arm and carried-forward QA suites are reported honestly without overclaiming statistical significance on unseen domains.

## 2.0-v0.5 v0.5.0 Release Qualification Benchmarks

All v0.5.0 end-to-end memory scores were evaluated under the exact same pinned judge (`Qwen3-30B-A3B-Instruct-2507-Q4_K_M`, FP16-KV) across LoCoMo (`93` QA), LongMemEval (`60` QA), and CL-bench-Life (`27` tasks, `376` rubrics) on the reference NUC + RTX 3060 12 GB rig. Workspace tests: **`221 passed, 0 failed, 3 ignored`** (`0` clippy warnings with `-D warnings`, `#![forbid(unsafe_code)]`).

### v0.5.0 Artifact SHA-256 Manifest
- Release binary (`target/release/thaladex-memory`, `0.5.0`): `19b404bee1f23adf97fcfbfe12ac711f27e81143597f18c136672b8e4f855baa`
- Packaged context proxy (`integrations/context-proxy/thaladex_proxy.py`): `ec43ed60093b1097185836ec70617d007ef2eb3477f816f027413afd3de1358a`
- Recommended config (`configs/v05-recommended.toml`): `25dd6da1b860726f002f673996b588646692e1c574e02bddfcd2d2b89b054104`
- Pure-Rust config (`configs/v05-rust-only.toml`): `3e1252cff04bb15d7d8db176c5f0ba55c6a401f30357962543cca52e4407016c`

### Final Combined Memory Regression (`exp/v05-candidate`, `Qwen3-30B` & `Gemma 4 12B`)

| Model & Config | Ref | LoCoMo (93) | LME (60) | 2-Bench Avg (`F->P / P->F`, `p`) | CLB27 Rubric (376) (`F->P / P->F`, `p`) | 3-Bench Avg (Delta vs W2 / v0.4.0) |
|---|---|---:|---:|---|---|---|
| **`Qwen3-30B` `cand_margin015`** (`v05-recommended.toml`, `23.5%` Cadence skipped) | `w2_comb` | **`66.67%`** | **`61.67%`** | **`64.17%`** (`+3.04 pp`, `4/0`, `p=0.125`) | `72.61%` (`11/27` strict, `-0.26 pp`, `1/2`, `p=1.0`) | **`66.98%`** (`+1.94 pp` / `+6.51 pp`) |
| **`Qwen3-30B` `cand_rust_v2`** (`v05-rust-only.toml`, `0` Cadence calls) | `w2_rust` | `64.52%` | `56.67%` | **`60.59%`** (`+0.83 pp`, `2/1`, `p=1.0`) | **`71.81%`** (`8/27` strict, `+4.26 pp`, **`16/0`**, `p=0.000031`) | **`64.33%`** (`+1.97 pp` / `+3.86 pp`) |
| **`Gemma 4 12B` `cand_margin015`** (`v05-recommended.toml`) | `w2_comb` | `61.29%` | **`56.67%`** | **`58.98%`** (`+1.43 pp`, `3/2`, `p=1.0`) | `71.54%` (`10/27` strict, `-1.07 pp`, `0/4`, `p=0.125`) | **`63.17%`** (`+0.60 pp` / `+1.00 pp`) |
| `Gemma 4 12B` `cand_rust_v2` (`v05-rust-only.toml`) | `w2_rust` | `62.37%` | `53.33%` | `57.85%` (`-1.67 pp`, `1/3`, `p=0.625`) | `69.41%` (`11/27` strict, `+0.53 pp`, `5/3`, `p=0.7266`) | `61.70%` (`-0.94 pp` / `-0.47 pp`) |
| **`Qwen3-30B` `p2_table` (Vault-Indexed `chunk.rs`)** | `vault_ref` | n/a | n/a | n/a | **`77.13%`** (`290/376`, Behavioral `71.94%`, `2/0` vs vault ref; **`30/14` `p=0.0226`** vs `w2_comb`) | Vault-index path (`31/31` TSV headers on `8302c264-0`) |

### Coding, TerminalBench, OpenCode & Longitudinal Qualification

| Suite | Arm / Binary | Result | Overflows / Bloat | Operational / Telemetry Notes |
|---|---|---|---|---|
| Held-Out Coding Shards 2-5 (`32` tasks, `-c 8192`) | Wave 2 `v05-validated-baseline` + `thaladex_proxy.py` | **`22/32 (68.75%)`** | **`0` / `0`** | `4.93x` faster `gpu_prompt_ms`, `-31%` Wh/pass vs v0.4.0 |
| **Held-Out Coding Shards 2-5 (`32` tasks, `-c 8192`)** | **Step 2 Final Integrated `v0.5.0` (`19b404be...`) + `thaladex_proxy.py` (`ec43ed60...`)** | **`24/32 (75.0%)`** (`6/8` on Shards 2, 3, 4, 5; `+15.62 pp` vs native `8/3 p=0.2266`, `+9.38 pp` vs v0.4.0 `6/3 p=0.5078`, `+6.25 pp` vs W2 `7/5 p=0.7744`) | **`0` / `0`** (`ov/oom/gen/har = 0/0/0/0`) | `67.74%` KV hit, `241.1 ms` `gpu_prompt_ms`, `4162.8 ms` `e2e_ttft_ms`, `188/0/221/294` cmp/blt/spl/byp, `85.80 Wh` (`3.57 Wh/pass`), peak `65.0 C` |
| TerminalBench Shard 1 (`9` tasks, `-c 8192`) | `v05-validated-baseline` + `thaladex_proxy.py` | `1/9` (same as `native` & `v0.4.0`) | **`0` / `0`** | `4.91x` faster `gpu_prompt_ms` (`888.0 -> 180.7 ms`), `+24.49 pp` KV hit, `-14.8%` Wh vs v0.4.0 |
| OpenCode `bouncer_policy_club` (`REQ-13`, `-c 32768`) | `solo` / `thaladex_lean` / `streamline_thaladex_lean` | `5/12` / `1/12` / `1/12` | **`0` / `0`** | `0` MCP-schema overflows; `opencode v2.3.2` internal `compaction.failed` template abort on 35B |
| A8 120-Session Longitudinal (`999` facts, `500` queries) | `v0.5.0` `persist_rust` / `persist_combined` | **`100.0%`** all metrics | `0.0%` neg transfer | `75.41 ms` / `367.57 ms` med, `~98.7%` token savings vs naive full history |
| Live Rollback Qualification (`verify_v04_rollback_and_backup.py`) | `frozen-v040` (`38c27d9a`) + `v0.5.0` (`19b404be`) | **PASS (Path A + Path B)** | `integrity_check = ok` | Verified direct v0.4.0 reopen/write on v8 DB AND `VACUUM INTO` v7 restore |

### Statistical & Scope Limitations
- All end-to-end LLM benchmarks were run with `n = 1` deterministic seed (`temperature = 0`, `seed = 42`). Small discordant flip counts have limited McNemar statistical power; non-significant negative deltas (`p > 0.05`, such as `Gemma 4 12B cand_margin015` CLB27 `-1.07 pp` `0/4` `p=0.125`, `Gemma 4 12B cand_rust_v2` 153-QA `-1.67 pp` `1/3` `p=0.625`, and `Qwen3-30B cand_margin015` CLB27 `-0.26 pp` `1/2` `p=1.0`) are observed regressions and are **not** claimed as proven quality parity.
- `src/chunk.rs` table-header repetition applies to vault-indexed documents (`thaladex-memory index` + `include_vault: true`), whereas fact-level `/v1/memory/ingest/batch` relies on caller-side chunking.
- A8 longitudinal checks are synthetic and mechanical; `lmx` multi-turn coding trajectories remain subject to stochastic model variance.
- The 3 ignored Rust tests (`crates/thaladex-memory/src/ann.rs:1565`, `crates/thaladex-memory/tests/integration.rs:477`, `crates/thaladex-memory/tests/v03_disk_ann.rs:840`) are opt-in 250K/1M scale or live-embedding-server tests documented in `CHANGELOG.md`.

## 2.0 v0.4.0 Verified Benchmarks (Competitor Shootout, v0.3 vs v0.4 Upgrade, Quants & Token Savings)

All v0.4.0 end-to-end scores below were graded by the exact same pinned judge (`Qwen3-30B-A3B-Instruct-2507-Q4_K_M`, FP16-KV) across LoCoMo (`93` QA, including `20` Cat 5 unanswerable hallucination traps), LongMemEval (`60` QA), and CL-bench-Life (`27` canonical long-log tasks, `376` rubrics).

### 2.0.1 Controlled `Qwen4-35B-A3B` (4-bit) WITH vs WITHOUT Thaladex (`96 GB` Blackwell GPU, 153 QA)

![Thaladex v0.4.0 Qwen4-35B WITH vs WITHOUT](docs/assets/github-v04-qwen4-with-vs-without.png)

All four arms ran to completion on a `96 GB` Blackwell GPU using identical `Qwen4-35B-A3B UD-Q4_K_M` weights, identical LoCoMo (`93` QA) + LongMemEval (`60` QA) questions, and the exact same pinned `Qwen3-30B-A3B-Instruct` judge:

| Arm (`Qwen4-35B-A3B UD-Q4_K_M`, 96 GB GPU) | Peak VRAM (Measured) | LoCoMo (93) | Cat 5 | LongMemEval (60) | 2-Bench Avg | LME Cold TTFT | Prompt Tokens (153 QA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Without Thaladex: Raw `32K` Window | `23.4 GB` | `75.3%` | `95.0%` | `6.7%` | `41.0%` | `3.4 s` | `4.35M` |
| Without Thaladex: Raw `128K` Window | `25.9 GB` | `74.2%` | `95.0%` | `21.7%` | `47.9%` | `15.3 s` | `10.20M` |
| Thaladex `v0.4.0` Base (No rerank, `4K`) | `22.7 GB` | `68.8%` | `95.0%` | `51.7%` | `60.2%` | `0.36 s` | `0.37M` |
| **Thaladex `v0.4.0` + `33M` NPU (`4K`)** | **`22.7 GB` (`-3.2 GB`)** | `71.0%` | **`95.0%`** | **`55.0%`** | **`63.0%` (`+15.1 pp` vs 128K)** | **`0.36 s` (`42x` faster)** | **`0.37M` (`-96.4%`)** |

#### Fixed `12 GB` GPU VRAM Physics Proof (`Qwen3-8B`, Local RTX 3060 `12 GB`)

| Arm (`Qwen3-8B`, Same 153 QA & Pinned Judge) | Peak VRAM | 12 GB Status | LoCoMo (93) | LME (60) | 2-Bench Avg | LME Cold TTFT |
|---|---:|---|---:|---:|---:|---:|
| `Q8_0` (8-bit) + Raw `32K` FP16 KV | `13.1 GB` (`4.6 GB` KV) | **OOM Crash on 12 GB** | - | - | - | - |
| `Q4_K_M` (4-bit) + Raw `128K` Q8_0 KV | `16.8 GB` | **OOM on 12 GB** | `37.6%` | `20.0%` | `28.8%` | `158.7 s` (`117x` slower) |
| `Q4_K_M` (4-bit, forced) + Raw `32K` | `9.3 GB` | Fits 12 GB | `45.2%` | `15.0%` | `30.1%` | `23.5 s` (`17.4x` slower) |
| `Q4_K_M` (4-bit) + Thaladex `v0.4.0` (`4K`) | `5.3 GB` | Fits 12 GB | `51.6%` | `36.7%` | `44.1%` | `1.47 s` |
| **`Q8_0` (8-bit) + Thaladex `v0.4.0` (`4K`)** | **`8.5 GB`** | **Fits 12 GB (`3.5 GB` spare)** | **`59.1%`** | **`36.7%`** | **`47.9%` (`+17.8 pp` vs 32K)** | **`1.35 s`** |

#### Matched Reranker Parity (`v0.4.0`, `Qwen3-30B-A3B-Instruct`, Same Config & Pinned Judge)

- **Matched `v0.4.0` pair:** `v0.4.0 + 568M bge-reranker-v2-m3` iGPU = **`56.48%`** (`61.29%` LoCoMo / `51.67%` LME) vs `v0.4.0 + 33M Cadence v2.0` NPU = **`56.23%`** (`59.14%` LoCoMo / `53.33%` LME). Net delta is only `-0.25 pp` while NPU runs `182 ms` faster on LME p50 with `0 MB` GPU VRAM.
- **3-Model Local Shootout (`v0.4.0` `33M` NPU, `22 MiB` RAM, `0` write LLMs):** `#1` on `Qwen3-8B` (**`50.5%`** vs Mem0 `43.0%`, Qdrant `39.2%`, ChromaDB `39.2%`) and `#1` on `Qwen3-30B-Thinking` (**`46.7%`**, `95%` Cat 5, `+3.2 pp` over `v0.3.3` `43.5%`, vs Qdrant `38.2%`, ChromaDB `37.2%`, Mem0 `11.6%`).

### 2.0.2 What Changed: v0.3 vs v0.4 Upgrade & Native `rerank_off` vs `rerank_on` (`Gemma 4 12B Q8_0`)

![Thaladex v0.3 vs v0.4 Upgrade](docs/assets/github-v04-v03-vs-v04-upgrade.png)

| Configuration (Same v0.4.0 Binary & Pinned Judge) | LoCoMo (93) | Cat 5 (20) | LongMemEval (60) | 2-Bench Avg | CL-bench 27 (376) | Strict Solved | Behavioral Logs | 3-Bench Composite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Thaladex v0.4.0 (`rerank_off`, hybrid RRF only) | `61.3%` | `90.0%` | `41.7%` | `51.5%` | `67.6%` (`254/376`) | `11/27` (`40.7%`) | `55.4%` | `56.8%` |
| **Thaladex v0.4.0 + Cadence v2.0 (`rerank_on`, 33M NPU)** | `60.2%` | `90.0%` | **`55.0%` (`+13.3 pp`)** | **`57.6%` (`+6.1 pp`)** | **`71.3%` (`268/376`, `+3.7 pp`)** | **`14/27` (`51.9%`)** | **`59.7%` (`+10.8 pp` vs v0.3 `48.9%`)** | **`62.2%` (`+5.3 pp`)** |

#### Intel NPU 4-Bucket Latency (`B=1`, OpenVINO FP16, `EXECUTION_DEVICES=["NPU"]`)

| Bucket (`B=1`) | Intel NPU (20 docs) | Per-Doc Latency | CPU FP16 (20 docs) | NPU Speedup | Rank Parity |
|---|---:|---:|---:|---:|---:|
| `S=128` | `122.4 ms` | `6.12 ms/doc` | `~295 ms` | `2.41x` | `1.0000` Spearman |
| `S=256` | `274.2 ms` | `13.71 ms/doc` | `~620 ms` | `2.26x` | `1.0000` Spearman |
| `S=384` | `417.0 ms` | `20.85 ms/doc` | `~1,020 ms` | `2.45x` | `1.0000` Spearman |
| `S=512` | `592.2 ms` | `29.61 ms/doc` | `1,471.5 ms` | **`2.48x`** | `1.0000` Spearman |

- **LoCoMo compile latency:** `1207 ms -> 251 ms` (**`4.8x` faster** than v0.3 NPU).
- **4-bucket persistent cache warm reload:** `0.477 s`.

### 2.0.3 Quant Scaling (`2-bit / 4-bit / 8-bit`) & Cloud Frontier Canary

![Thaladex v0.4.0 Quant Scaling and Cloud Frontier](docs/assets/github-v04-quants-and-frontier.png)

- **4-bit + NPU beats 8-bit without it (`Gemma 4 12B`):** `8-bit (no rerank)` scores `51.5%` 2-bench avg; `4-bit + NPU` scores **`53.0%`**; `8-bit + NPU` scores **`57.6%`** (`+6.1 pp` overall, `+13.3 pp` on LongMemEval).
- **2-bit MoE holds up; 2-bit dense collapses:** `Qwen 9B 2-bit` collapses to `28.6%` (`4-bit` recovers to `49.8%`), while `Qwen4 35B MoE 2-bit` holds `57.6%` and `Gemma 4 26B MoE 8-bit` leads all open-weight models at **`59.5%`** (`+6.7 pp` from NPU reranking, `67.7%` LoCoMo).
- **Cloud Frontier Canary (`30` Stratified QA, `100%` Cat 5 across all):** `Claude Sonnet` `80.0%` (`+6.7 pp` LME), `Gemini Flash` `73.3%` (`+6.7 pp` LME), `Claude Haiku 4.5` `60.0%` (`+6.7 pp` LoCoMo).

### 2.0.4 Token, Session & Cloud API Cost Savings

![Thaladex v0.4.0 Token, Session and Cost Savings](docs/assets/github-v04-tokens-and-sessions.png)

| Workload / Model | Raw Full Context | With Thaladex v0.4.0 + NPU | Reduction / Savings |
|---|---:|---:|---:|
| LoCoMo (`93` QA, WordPiece tokens) | `2,243,890` | `223,710` | **`90.0%` fewer tokens** (`~10x` smaller) |
| LongMemEval Oracle (`60` QA) | `428,960` | `182,040` | **`57.6%` fewer tokens** |
| CL-bench-Life 27 (`376` rubrics, 50K-char logs) | `1,152,000` | `279,600` | **`75.7%` fewer tokens** (`71.3%` vs `66.8%` cloud) |
| **Claude Sonnet (`30`-QA Canary, Pure Context)** | `356,680` tok (`$2.5220`) | **`60,244` tok (`$0.5742`)** | **`83.1%` fewer tokens, `4.39x` cheaper (`-77.2%` bill)** |
| Live Local Vault (`CompileResponse` built-in) | `26` sessions (`17,905` tok) | **`1` session (`470` tok)** | **`97.4%` token cut** (`sessions_used=1/26`) |

*Note: On small oracle subsets that fit inside a 200K cloud context window, raw full-context stuffing reaches `96.7%` on `Claude Sonnet` at `4.39x` higher API cost (`$2.52` vs `$0.57`). Thaladex v0.4.0 cuts context tokens by `83.1%` (`73.3%` canary accuracy, `100%` Cat 5, `688.5 ms` p50) and enables local 12B models to outperform cloud Frontier on dense 50K-char behavioral logs (`71.3%` vs `66.8%`).*

## 2. v0.3 Verified Benchmarks

### 2.1 Pure-Rust Disk-Backed Quantized `.tseg` ANN Scale (`1M x 384d`, `#![forbid(unsafe_code)]`, NVMe)

`src/ann_disk.rs` adds an immutable, SHA-256-checksummed `.tseg` segment engine that keeps exact `f32` vectors strictly on disk and serves queries under a hard `max_ram_bytes` budget: Vamana beam search over coarse centroids in RAM, quantized partition scoring (1-bit binary + asymmetric 4-bit, `BinaryAsym4`) through a bounded LRU block cache, and exact `f32` cosine rescoring of only the top candidates via positioned disk reads.

Workload: deterministic synthetic clustered unit vectors (384d; 256 clusters at 250K, 512 clusters at 1M), `30` held-out queries, Recall@10 measured against exact brute-force top-10 computed inline while streaming. Segments are written to and read from NVMe.

| Metric | 250,000 x 384d | 1,000,000 x 384d |
| :--- | :---: | :---: |
| Coarse partitions (`K`) / quantization | `1000` / `BinaryAsym4` | `2000` / `BinaryAsym4` |
| RAM budget (`max_ram_bytes`, default) | `128 MiB` | `128 MiB` |
| Build time | `4.05 s` | `12.23 s` |
| Open + full SHA-256 verify | n/a | `1.14 s` |
| Segment size on disk | `428.81 MiB` | `1,712.11 MiB` (1.67 GiB, exact `f32` strictly on disk) |
| Estimated index RAM | `38.45 MiB` | `119.96 MiB` |
| Process `VmRSS` / `VmHWM` | `60.04 MiB` / `83.71 MiB` | `187.79 MiB` / `208.73 MiB` |
| Cold query p50 / p95 | `1.25 ms` / `1.59 ms` | `7.38 ms` / `17.06 ms` |
| Warm query p50 / p95 | `0.98 ms` / `1.10 ms` | `2.34 ms` / `3.03 ms` |
| Exact `f32` disk reads per query | `160.0` | `160.0` |
| **Recall@10 vs exact brute force** | **`1.0000`** | **`0.9967`** |

Reading: at 1M x 384d the full-precision corpus (1.67 GiB) never enters RAM; the index stays near `120 MiB` while warm queries answer in `2.34 ms` p50 with `0.9967` Recall@10. For comparison, the v0.2 in-RAM `AnnIndex` (Section 3.3) measured `6.10 ms` average and `118.70 MiB` at only 250K.

> Scope note: in v0.3 `ann_disk.rs` ships as a tested library engine (segment build, open, verify, multi-segment delta merge with tombstones, bounded-RAM search). The HTTP `memory_records` path still uses the v0.2 in-RAM `src/ann.rs` index; wiring `.tseg` segments into the live search path is planned follow-up work.

### 2.2 Zero-GPU-VRAM NPU + iGPU Reranker Shootout (`benchmarks/external/bench_npu_reranker.py`)

**Design goal: keep 100% of discrete GPU VRAM reserved for the user's LLM.** Thaladex's memory path (Stage-1 embeddings plus Stage-2 cross-encoder reranking) runs entirely on the Intel Core Ultra NPU, Arc 140T iGPU, and CPU. Every candidate below consumes **0 bytes of discrete GPU VRAM**.

Protocol: live Thaladex Stage-1 Hybrid RRF + Entity-Graph PPR over Intel NPU `bge-small-en-v1.5` embeddings retrieves `30` candidates per query; each reranker reorders them. Latency is measured on 20-document batches (`max_length = 256`). Quality slices: LoCoMo `conv-26` + `conv-30` (`302` evidence-bearing QA) and `100` stratified LongMemEval oracle QA across all 6 categories.

**Stage-1 baseline (no reranker)**: LoCoMo R@10 `0.6694`, MRR `0.4566`, NDCG@10 `0.4941`; LongMemEval R@10 `0.9283`, MRR `0.8410`, NDCG@10 `0.8339`.

| Reranker | Backend | Params | Disk | LoCoMo 20-doc p50 / p95 (ms) | LME 20-doc p50 (ms) | LoCoMo R@10 (delta) | LoCoMo MRR | LME R@10 (delta) | Discrete VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ms-marco-MiniLM-L6-v2` | OpenVINO Arc 140T iGPU | 22.7M | 86.8 MB | **`11.74`** / `23.70` | `23.41` | `0.7039` (+3.45) | `0.5889` | `0.9383` (+1.00) | `0` |
| `ms-marco-MiniLM-L6-v2` | OpenVINO CPU (Ultra 9 285H) | 22.7M | 86.8 MB | `181.68` / `277.23` | `375.88` | `0.7039` (+3.45) | `0.5889` | `0.9383` (+1.00) | `0` |
| `ms-marco-MiniLM-L6-v2` | OpenVINO Intel NPU | 22.7M | 86.8 MB | `164.74` / `167.57` | `168.84` | `0.7039` (+3.45) | `0.5889` | `0.9383` (+1.00) | `0` |
| `jina-reranker-v1-tiny-en` | OpenVINO Arc 140T iGPU | 33.0M | 126.2 MB | `16.30` / `35.70` | `36.25` | `0.6672` (-0.22) | `0.5119` | `0.9317` (+0.34) | `0` |
| `jina-reranker-v1-turbo-en` | OpenVINO Arc 140T iGPU | 38.0M | 144.3 MB | `21.38` / `44.73` | `51.46` | `0.6409` (-2.85) | `0.5040` | `0.9383` (+1.00) | `0` |
| `jina-reranker-v1-turbo-en` | OpenVINO CPU (Ultra 9 285H) | 38.0M | 144.3 MB | `165.80` / `221.52` | `482.86` | `0.6409` (-2.85) | `0.5040` | `0.9383` (+1.00) | `0` |
| `bge-reranker-base` (FP16) | OpenVINO Arc 140T iGPU | 278.0M | 530.7 MB | `40.98` / `72.00` | `90.41` | `0.6930` (+2.36) | `0.5508` | `0.9417` (+1.34) | `0` |
| **`bge-reranker-v2-m3` (FP16)** | **OpenVINO Arc 140T iGPU** | 568.0M | 1083.6 MB | **`96.94`** / `121.59` | `224.15` | **`0.7439` (+7.45)** | **`0.6196`** | **`0.9483` (+2.00)** | **`0`** |

Takeaways:
- **Best quality**: `bge-reranker-v2-m3` FP16 on the Arc 140T iGPU lifts LoCoMo R@10 by `+7.45 pts` and MRR from `0.4566` to `0.6196` at `96.9 ms` p50 per 20 documents, with zero discrete VRAM. In a separate pilot pass the same model served through `llama-server` Vulkan on the same iGPU was roughly 6x slower; those llama-server candidates are not part of this JSON artifact (rerun the script without `--skip-llama` to reproduce them on your hardware).
- **Best latency**: `ms-marco-MiniLM-L6-v2` on the iGPU reranks 20 documents in `11.7 ms` p50 for a `+3.45 pts` LoCoMo lift, a good default for latency-sensitive agents.
- **Placement**: on this machine the iGPU is the right home for cross-encoders (the NPU and CPU run the same MiniLM graph roughly 14x to 16x slower), while the NPU stays dedicated to the high-volume Stage-1 embedding stream.
- **Honest negatives**: the two Jina v1 models did not improve LoCoMo R@10 over the Stage-1 baseline on this slice.

### 2.3 End-to-End LLM-as-Judge Evaluation (`benchmarks/external/eval_e2e_judge.py`)

Retrieval recall is necessary but not sufficient, so v0.3 adds a full answer-quality harness that feeds each arm's top-10 retrieved context to a reader LLM and grades the answer with an LLM judge.

**Split-hardware protocol**:
- **Memory side (0 bytes discrete GPU VRAM)**: Intel NPU `bge-small-en-v1.5` embeddings + Arc 140T OpenVINO `bge-reranker-v2-m3` FP16 Stage-2 reranker.
- **LLM side**: local `Qwen3-8B-Q4_K_M` on a discrete NVIDIA RTX 3060 12GB, used strictly as Answer + Judge LLM (`temperature = 0.0`, `seed = 42`, `/no_think`, answer `96` / judge `64` max tokens).
- **Five arms over identical ingested data**: `no_memory`, `lexical_only` (FTS5 BM25), `vector_only` (exact cosine), `thaladex_hybrid` (RRF + Entity-Graph PPR), and `thaladex_hybrid_rerank` (hybrid + Stage-2 `bge-reranker-v2-m3`).
- Every run writes `summary_*.json`, a per-question `trace_*.jsonl`, and a `manifest_*.sha256.json` for audit.

#### LoCoMo-10 (200 stratified QA, 5 categories x 40, 5 arms = 1,000 graded pairs)

| Arm | Judge Acc (overall) | Judge Acc (answerable, cat 1 to 4) | Judge Acc (adversarial, cat 5) | Token F1 | Evidence R@10 | Retrieval p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_memory` | `20.00%` | `0.00%` | `100.00%` | `0.2093` | n/a | n/a |
| `lexical_only` | `37.00%` | `24.37%` | `87.50%` | `0.4038` | `0.5054` | `0.21` |
| `vector_only` | `45.50%` | `34.38%` | `90.00%` | `0.4681` | `0.5813` | `15.58` |
| `thaladex_hybrid` | `39.00%` | `28.12%` | `82.50%` | `0.4331` | `0.5929` | `44.08` |
| **`thaladex_hybrid_rerank`** | **`50.50%`** | **`41.25%`** | `87.50%` | **`0.5091`** | **`0.7358`** | `400.70` |

Per-category Judge Accuracy (and `thaladex_hybrid_rerank` Evidence R@10):

| Category | `no_memory` | `lexical_only` | `vector_only` | `thaladex_hybrid` | **`thaladex_hybrid_rerank`** | Rerank R@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Single-Hop | `0.0%` | `62.5%` | `67.5%` | `65.0%` | **`75.0%`** | `0.8250` |
| Multi-Hop | `0.0%` | `17.5%` | `30.0%` | `15.0%` | **`42.5%`** | `0.5792` |
| Open-Domain | `0.0%` | `7.5%` | `25.0%` | `20.0%` | **`30.0%`** | `0.5250` |
| Temporal | `0.0%` | `10.0%` | `15.0%` | `12.5%` | **`17.5%`** | `0.9750` |
| Adversarial | `100.0%` | `87.5%` | `90.0%` | `82.5%` | `87.5%` | `0.7750` |

#### LongMemEval Oracle (150 stratified QA, 6 categories x 25, 5 arms = 750 graded pairs)

| Arm | Judge Acc | Token F1 | Exact Match | Session R@5 | Session R@10 | Retrieval p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_memory` | `0.00%` | `0.0111` | `0.00%` | n/a | n/a | n/a |
| `lexical_only` | `37.33%` | `0.3534` | `23.33%` | `0.7653` | `0.7994` | `2.42` |
| `vector_only` | `31.33%` | `0.3034` | `20.00%` | `0.8094` | `0.8402` | `106.85` |
| `thaladex_hybrid` | `39.33%` | `0.3820` | `25.33%` | `0.8452` | `0.8668` | `65.57` |
| **`thaladex_hybrid_rerank`** | **`40.67%`** | `0.3790` | `23.33%` | **`0.8710`** | **`0.8896`** | `762.76` |

Per-category Judge Accuracy (and `thaladex_hybrid_rerank` Session R@10):

| Category | `no_memory` | `lexical_only` | `vector_only` | `thaladex_hybrid` | **`thaladex_hybrid_rerank`** | Rerank R@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `single-session-user` | `0%` | `68%` | `60%` | `68%` | **`76%`** | `1.0000` |
| `single-session-assistant` | `0%` | `56%` | `52%` | `56%` | **`60%`** | `1.0000` |
| `knowledge-update` | `0%` | `56%` | `44%` | **`68%`** | `60%` | `1.0000` |
| `temporal-reasoning` | `0%` | `36%` | `28%` | **`40%`** | `32%` | `0.9600` |
| `multi-session` | `0%` | `4%` | `4%` | `4%` | **`16%`** | `0.7773` |
| `single-session-preference` | `0%` | `4%` | `0%` | `0%` | `0%` | `0.6000` |

#### Honest Engineering Analysis

- **Reranking is the largest single lever.** On LoCoMo the full Thaladex stack reaches `50.50%` overall and `41.25%` on answerable questions (vs `0%` no-memory, `24.37%` lexical, `34.38%` vector), with Multi-Hop rising to `42.50%`. On LongMemEval it leads at `40.67%`, reaches perfect `1.0000` Session R@10 on 3 of 6 categories, and lifts `multi-session` 4x (`4%` to `16%`).
- **Hybrid without reranking is not a universal win.** On this 200-question LoCoMo slice `thaladex_hybrid` (`39.00%`) trails `vector_only` (`45.50%`) on judge accuracy despite slightly higher R@10 (`0.5929` vs `0.5813`); RRF promotes lexically matching but less answer-bearing turns. Stage-2 reranking fixes this ordering problem, which is why `thaladex_hybrid_rerank` is the recommended configuration.
- **The 8B Q4 reader is the bottleneck, not retrieval.** LoCoMo Temporal reaches `0.9750` R@10 yet only `17.5%` judge accuracy, and LongMemEval `temporal-reasoning` (`0.96` R@10) and `knowledge-update` (`1.00` R@10) stay at `32%` to `68%`. The evidence is in context; a local 8B Q4 model at `temperature = 0.0` with `/no_think` struggles with relative-date arithmetic ("the week before 9 June 2023") and with inferring implicit preferences (`single-session-preference` is `0%` to `4%` for every arm, including when the right session is retrieved). Reranking also slightly lowered LongMemEval `temporal-reasoning` and `knowledge-update` accuracy vs plain hybrid on this sample, which we report as measured.
- **Adversarial abstention**: `no_memory` scores `100%` on LoCoMo category 5 because the reader abstains when given no context, which is the correct answer for unanswerable questions; adversarial accuracy must be read alongside answerable accuracy.
- **Latency cost**: Stage-2 `bge-reranker-v2-m3` raises retrieval p50 from `44.08 ms` to `400.70 ms` on LoCoMo turns and from `65.57 ms` to `762.76 ms` on long LongMemEval sessions (still small next to `1.0 s` to `2.4 s` answer generation). `ms-marco-MiniLM-L6-v2` (Section 2.2) is the low-latency alternative.
- **Sample size**: 200 and 150 stratified questions (40 and 25 per category) give coarse per-category resolution (one LongMemEval question equals `4` points). Treat per-category deltas under roughly `10` points as noise.
- **Reproduce with a stronger reader**: the harness is model-agnostic. Point `--llm-url` (and optionally `--judge-url`) at any OpenAI-compatible `/v1/chat/completions` endpoint, local or frontier API (pass `--llm-auth-env VAR` so the key is read from the environment in memory only). Stronger readers are expected to convert more of the `0.96` to `1.00` recall into correct answers; see [`benchmarks/external/README.md`](benchmarks/external/README.md).

### 2.4 v0.3 Production Chaos & Crash Durability (`benchmarks/prod_stress.py`)

All **4/4** live binary production gates passed against the v0.3 release binary (`1.881 s` total elapsed):

| Production Gate | Result | Measured Details |
| :--- | :---: | :--- |
| Sustained Concurrency Load (`16` threads, `1,000` reqs) | **PASS** | **`1,702.41 req/s`**, `p50 3.91 ms`, `p95 13.05 ms`, `p99 58.23 ms`, `0.0%` errors, RSS `10.08 MiB` -> peak **`21.44 MiB`**, `PRAGMA integrity_check == ok` |
| `SIGKILL` (`kill -9`) Mid-Load Crash Recovery | **PASS** | **`49/49`** HTTP-201 acknowledged facts survived in SQLite and over HTTP (**`100.0%`** durability), `PRAGMA integrity_check == ok`, post-recovery write `201` + search `200` |
| Dual-Backend Failover & Offline Degradation | **PASS** | Mock loopback endpoints: primary hybrid (`4` hits) -> secondary failover hybrid (`3` hits) -> offline `keyword-only` + `why_empty == embedding_backend_offline` |
| Adversarial HTTP Chaos Sweep | **PASS** | Oversized `>1 MiB` `413` (`3/3`), malformed JSON `400` (`3/3`), secret redaction `422` (`7/7`, canary never echoed, `0` DB leaks), FTS5 bombs `200` (`3/3`), UI CSP/XSS headers on `/`, `/viewer`, `/folio` (`200`) |

Workspace verification for the same release: **`178 passed, 0 failed, 3 ignored`**, `0` clippy warnings with `-D warnings`.


### 2.4B Apples-to-Apples 30B LLM (`Qwen3-30B-A3B`) & Embedder Shootout (`bge-small` NPU vs `bge-m3` 1024d)

To test both a stronger reader LLM and whether a much heavier 1024d embedding model improves downstream answer accuracy once Stage-2 reranking is enabled, we ran `benchmarks/external/eval_e2e_judge.py` **100% on a single Intel Core Ultra 9 285H NUC (no discrete GPU; CPU package stayed 40 C to 68 C)**:
- **Reader & Judge LLM**: `Qwen3-30B-A3B-Instruct-2507-Q4_K_M` (30B MoE, 3B active params) on built-in Intel Arc 140T Vulkan (`12.5 tok/s`).
- **Stage-2 Reranker**: `bge-reranker-v2-m3` FP16 via OpenVINO on Arc 140T (`47 ms` avg / 20 docs).
- **Embedder A vs B**: 33M `bge-small-en-v1.5` (384d, Intel NPU) vs 606M `bge-m3-Q8_0` (1024d, 8K ctx, Arc 140T).

#### LoCoMo Stratified with `Qwen3-30B-A3B` (100 QA, 20/category x 3 arms)

| Arm | Overall Judge Acc | Single-Hop Acc | Adversarial Acc | Temporal Acc | Retrieval R@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `no_memory` | `20.00%` | `0.0%` | `100.0%` | `0.0%` | `0.00%` |
| `vector_only` (`bge-small`) | `45.00%` | `75.0%` | `80.0%` | `15.0%` | `59.67%` |
| **`thaladex_hybrid_rerank`** | **`49.00%`** | **`85.0%`** | **`90.0%`** | **`25.0%`** | **`71.58%`** |

#### LongMemEval Stratified with `Qwen3-30B-A3B`: `bge-small` (33M NPU) vs `bge-m3` (606M 1024d, 60 QA, 10/category)

| Arm / Embedder | Overall Judge Acc | Correct | Exact Match | Token F1 | Session R@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `no_memory` | `0.00%` | `0/60` | `0.00%` | `0.0107` | `0.00%` |
| **`thaladex_hybrid_rerank` (`bge-small`, 33M NPU)** | **`41.67%`** | **`25/60`** | **`26.67%`** | **`0.4061`** | `96.53%` |
| `thaladex_hybrid_rerank` (`bge-m3`, 606M 1024d) | `41.67%` | `25/60` | `26.67%` | `0.3957` | **`98.19%`** |

**Key Empirical Finding**: With Stage-2 cross-encoder reranking active, the tiny 2023 33M `bge-small` running on the Intel NPU matched the 18x larger 1024d `bge-m3` to the exact question (`25/60` vs `25/60`, `26.67%` EM each, and slightly higher Token F1 `0.4061` vs `0.3957`) while leaving discrete GPUs completely free for LLMs.

## 3. v0.2 Baseline References (Retrieval-Only, Zero-LLM)

The following full-suite results were measured on the same machine with the v0.2 engine and are kept as baseline references. They evaluate retrieval only (no reader LLM, no Stage-2 neural reranker) using Intel NPU `bge-small-en-v1.5` embeddings.

Both external evaluators auto-download official public datasets to `/tmp/thaladex-ext-datasets/` (never committed to git) and compare three apples-to-apples retrieval pipelines using the exact same embeddings and zero LLM calls:

1. **Lexical-only (FTS5 BM25)**
2. **Vector-only (Exact Cosine)** over the identical `bge-small-en-v1.5` embeddings
3. **Thaladex Hybrid RRF + Entity-Graph PPR** (`POST /v1/search`)

### 3.1 v0.2 Baseline: Real Public LoCoMo-10 (`snap-research/locomo`, 10 Conversations, 1,982 QA Pairs)

Dataset: `locomo10.json` (10 full multi-session conversations, 5,882 total dialogue turns, `1,982` QA pairs with ground-truth turn `dia_id` evidence; 4 items without evidence skipped).

| Pipeline | Evidence R@5 | Evidence R@10 | Evidence R@20 | MRR | NDCG@10 | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Lexical-only (FTS5 BM25) | `0.4821` | `0.5625` | `0.6323` | `0.4028` | `0.4246` | `0.81` | `1.29` |
| Vector-only (Exact Cosine, `bge-small-en-v1.5`) | `0.4824` | `0.5851` | `0.6769` | `0.3947` | `0.4212` | `44.61` | `57.34` |
| **Thaladex Hybrid RRF + Entity-Graph PPR** | **`0.5563`** | **`0.6549`** | **`0.7277`** | **`0.4549`** | **`0.4831`** | **`46.02`** | **`53.21`** |

Per-category breakdown across all 5 official LoCoMo categories:

| Category | Questions | Lexical R@10 | Vector R@10 | Thaladex R@5 | Thaladex R@10 | Thaladex R@20 | Thaladex MRR | Thaladex NDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1: Multi-Hop | 282 | `0.2126` | `0.4235` | `0.2697` | `0.3645` | `0.4657` | `0.3733` | `0.2929` |
| 2: Temporal | 321 | `0.6212` | `0.7051` | `0.6700` | `0.7469` | `0.8040` | `0.5670` | `0.5957` |
| 3: Open-Domain | 92 | `0.2791` | `0.3536` | `0.2790` | `0.3265` | `0.4111` | `0.2655` | `0.2486` |
| 4: Single-Hop | 841 | `0.6425` | `0.6704` | `0.6407` | `0.7388` | `0.8026` | `0.5026` | `0.5513` |
| 5: Adversarial | 446 | `0.6491` | `0.4877` | `0.5538` | `0.6816` | `0.7623` | `0.3750` | `0.4421` |

Honest reading of LoCoMo-10: Thaladex beats both Lexical-only (`+9.24 pts` R@10) and Vector-only (`+6.98 pts` R@10) overall and leads strongly on Temporal (`0.7469`), Single-Hop (`0.7388`), and Adversarial (`0.6816` vs Vector-only `0.4877`, `+19.39 pts`). In zero-LLM mode, Thaladex trails pure Vector-only slightly on Multi-Hop (`0.3645` vs `0.4235`) and Open-Domain (`0.3265` vs `0.3536`) because RRF blends a weaker lexical signal when questions paraphrase implicit world knowledge without shared surface terms. The v0.3 Stage-2 cross-encoder results in Sections 2.2 and 2.3 target exactly these categories.

### 3.2 v0.2 Baseline: Real Public LongMemEval (`xiaowu0162/longmemeval-cleaned`, 500 Questions, 940 Pooled Sessions)

Dataset: `longmemeval_oracle.json` (`protocol = pooled_oracle_sessions`, 940 unique sessions indexed, all `500` official questions evaluated).

| Pipeline | Session R@5 | Session R@10 | MRR | NDCG@10 | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lexical-only (FTS5 BM25) | `0.6592` | `0.7273` | `0.6507` | `0.6275` | `17.89` | `28.90` |
| Vector-only (Exact Cosine, `bge-small-en-v1.5`) | `0.6163` | `0.7364` | `0.5968` | `0.5895` | `228.84` | `269.81` |
| **Thaladex Hybrid RRF + Entity-Graph PPR** | **`0.6851`** | **`0.7939`** | **`0.6638`** | **`0.6560`** | **`86.11`** | **`97.18`** |

Per-category breakdown across all 6 official LongMemEval categories:

| Category | Questions | Lexical R@5 | Vector R@5 | Thaladex R@5 | Thaladex R@10 | Thaladex MRR | Thaladex NDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single-session-user` | 70 | `0.7714` | `0.6857` | `0.7571` | `0.8857` | `0.6026` | `0.6700` |
| `single-session-assistant` | 56 | `1.0000` | `0.9821` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `single-session-preference` | 30 | `0.2000` | `0.4000` | `0.3333` | `0.5667` | `0.2455` | `0.3185` |
| `multi-session` | 133 | `0.5189` | `0.5084` | `0.5964` | `0.7025` | `0.6270` | `0.5813` |
| `temporal-reasoning` | 133 | `0.5872` | `0.5001` | `0.5995` | `0.7219` | `0.5786` | `0.5624` |
| `knowledge-update` | 78 | `0.8526` | `0.7564` | `0.8269` | `0.9295` | `0.8460` | `0.8133` |

### 3.3 v0.2 Baseline: Pure-Rust In-RAM Quantized ANN Scale (`1K` to `250K` Records, 384d)

Thaladex v0.2 replaced full-table SQLite `f32` BLOB scans with a cached, `#![forbid(unsafe_code)]` two-stage quantized ANN engine (`src/ann.rs`: 2-bit asymmetric query magnitude bitplanes with Carry-Save Adder bit-parallel reduction + 8-way unrolled symmetric `i8` dot products + exact `f32` SQLite rescoring, invalidated strictly via `O(1)` `memory_meta.vec_gen` SQLite triggers). This engine still serves the live HTTP `memory_records` path in v0.3.

| Records | Oldest-Needle R@5 | HTTP Writes/s | Lexical p50 (ms) | Lexical p95 (ms) | SQLite Lexical (MiB) | 384d Vector p50 (ms) | 384d Vector p95 (ms) | ANN R@10 vs Exact | SQLite + Vectors (MiB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1,000 | `1.000` | `1155.9` | `12.04` | `14.76` | `0.72` | `9.26` | `11.59` | `1.0000` | `2.73` |
| 10,000 | `1.000` | `1328.8` | `22.65` | `49.16` | `5.43` | `15.36` | `37.17` | `1.0000` | `24.86` |
| 50,000 | `1.000` | `1027.6` | `33.46` | `40.95` | `25.50` | `32.14` | `104.26` | `1.0000` | `123.58` |
| 100,000 | `1.000` | `1042.4` | `52.87` | `59.96` | `48.36` | `49.96` | `185.34` | `1.0000` | `247.19` |
| 250,000 | `1.000` | `1606.5` | `233.54` | `247.14` | `121.28` | `98.19` | `585.53` | `1.0000` | `618.11` |

- **Speedup vs v0.1 Linear Scan at 250K**: `351.21 ms` -> **`98.19 ms` p50** (`3.58x` faster end-to-end over HTTP, including SQLite exact `f32` rescoring + FTS5; standalone in-memory `AnnIndex` search at 250K x 384d measures `6.10 ms` average with `0.9800` Recall@10 and `118.70 MiB` RAM). Note that `p95` (`585.53 ms`) reflects the one-time cold load of 250K vectors into `AnnRegistry` on query #1 of the 20-query probe window.

### 3.4 v0.2 Baseline: Production Chaos Gates

All 4 gates passed on v0.2 (`1.757 s` total): `2,203.02 req/s` (`p50 4.09 ms`, `p95 21.78 ms`, `p99 57.14 ms`, peak RSS `20.89 MiB`), `51/51` `SIGKILL` durability (`100.0%`), dual-backend failover, and the adversarial HTTP sweep. The v0.3 run measured lower throughput (`1,702` vs `2,203 req/s`) but lower tail latency (`p95 13.05` vs `21.78 ms`); sub-second 1,000-request bursts on a shared desktop host are sensitive to background load, and both runs had `0%` errors.

### 3.5 v0.2 Baseline: Feature-Verification 4-Track Suite (`benchmarks/run_benchmarks.py`)

#### Track 1: Multi-Hop Vault PPR & Conversational Memory Recall

| Mode | Overall R@5 | Overall R@10 | MRR | NDCG@10 | Vault 2-Hop R@10 | Vault 3-Hop R@10 | Mem 2-Hop R@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Lexical-only | `0.594` | `0.917` | `0.495` | `0.695` | `1.000` (4/4) | `1.000` (4/4) | `0.667` |
| Hybrid (RRF + PPR) | `0.594` | `0.917` | `0.434` | `0.659` | `1.000` (4/4) | `1.000` (4/4) | `0.667` |

#### Track 2: Bi-Temporal Updates & Contradiction Consolidation

| Metric | Result |
| :--- | :---: |
| Temporal Exact-Match Accuracy (24 queries) | `1.000` (24/24) |
| Stale-Fact Suppression Rate (8 current queries) | `1.000` (8/8) |
| Explicit Supersession / `auto_supersede` / `/v1/memory/consolidate` | `1.000` / `1.000` / `1.000` |

#### Track 3: Lexical-Erasure Stress Test & Unified Stage-2 Reranker

| Pipeline | Vault Exact-ID R@5 | Vault Paraphrase R@5 | Vault Overall R@5 | Vault MRR | Mem Exact-ID R@5 | Mem Paraphrase R@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lexical-only | `1.000` | `0.111` | `0.667` | `0.639` | `1.000` | `0.222` |
| Vector-only (unconstrained) | `0.867` | `0.778` | `0.833` | `0.688` | n/a | n/a |
| Vector-only (cosine >= 0.65) | `0.867` | `0.667` | `0.792` | `0.656` | n/a | n/a |
| Hybrid RRF (live NPU) | `1.000` | `0.778` | `0.917` | `0.780` | `1.000` | `0.556` |

- **Stage-2 Vault Mock `/v1/rerank`**: Baseline Top-1 = `0.000`, Reranked Top-1 = `1.000`, `wired = True`, `fail_open = True`.
- **Stage-2 Memory Mock `/v1/rerank`**: Baseline Top-1 = `0.000`, Reranked Top-1 = `1.000`, `memory_reranked = True`, `fail_open = True`.
- **Track 4a Abstention & Redaction**: `why_empty` accuracy = `10/10` (`1.000`), pre-write redaction `422 REDACTION_BLOCKED` = `True`.

## 4. Reproduction Commands

```sh
# 1. Build optimized release binary and run the workspace tests
cargo build --release --workspace --locked
cargo test --workspace --locked

# 2. v0.3 disk-backed .tseg ANN scale benchmark (250K + 1M x 384d, needs ~2 GiB free NVMe under /var/tmp)
cargo test --release -p thaladex-memory --test v03_disk_ann bench_disk_ann_1m_scale -- --ignored --nocapture

# 3. Production concurrency, SIGKILL durability, failover, and adversarial chaos suite
python3 benchmarks/prod_stress.py --binary target/release/thaladex-memory --concurrency 16 --requests 1000

# 4. Zero-GPU-VRAM reranker shootout (OpenVINO iGPU / NPU / CPU; add --skip-llama to skip llama-server Vulkan)
python3 benchmarks/external/bench_npu_reranker.py --binary target/release/thaladex-memory \
  --embedding-endpoint http://127.0.0.1:18610/v1/embeddings --embedding-model bge-small-en-v1.5 \
  --out /tmp/v03-eval-results/npu_reranker_shootout.json

# 5. Serve the winning reranker over loopback /v1/rerank on the Arc iGPU
python3 benchmarks/external/bench_npu_reranker.py \
  --serve-ov-model ~/models/embed-bench/ov-bge-reranker-v2-m3 --serve-device GPU --serve-port 18625

# 6. End-to-end LLM-as-Judge evaluation (any OpenAI-compatible reader / judge)
python3 benchmarks/external/eval_e2e_judge.py --dataset locomo --binary target/release/thaladex-memory \
  --llm-url http://127.0.0.1:18088/v1/chat/completions --llm-model Qwen3-8B-Q4_K_M \
  --rerank-url http://127.0.0.1:18625/v1/rerank --rerank-model bge-reranker-v2-m3 \
  --arms no_memory,lexical_only,vector_only,thaladex_hybrid,thaladex_hybrid_rerank \
  --max-questions 200 --out-dir /tmp/v03-eval-results/locomo
python3 benchmarks/external/eval_e2e_judge.py --dataset longmemeval --split oracle --binary target/release/thaladex-memory \
  --llm-url http://127.0.0.1:18088/v1/chat/completions --llm-model Qwen3-8B-Q4_K_M \
  --rerank-url http://127.0.0.1:18625/v1/rerank --rerank-model bge-reranker-v2-m3 \
  --arms no_memory,lexical_only,vector_only,thaladex_hybrid,thaladex_hybrid_rerank \
  --max-questions 150 --out-dir /tmp/v03-eval-results/longmemeval

# 7. v0.2 baselines: 4-track + 1K..250K in-RAM ANN suite and retrieval-only external benchmarks
python3 benchmarks/run_benchmarks.py --binary target/release/thaladex-memory --scales 1000,10000,50000,100000,250000
python3 benchmarks/external/eval_locomo.py --binary target/release/thaladex-memory --embedding-endpoint http://127.0.0.1:18610/v1/embeddings --embedding-model bge-small-en-v1.5 --api-key-env NE_TOKEN
python3 benchmarks/external/eval_longmemeval.py --binary target/release/thaladex-memory --split oracle --embedding-endpoint http://127.0.0.1:18610/v1/embeddings --embedding-model bge-small-en-v1.5 --api-key-env NE_TOKEN
```

## 5. Honest Caveats

- **Synthetic ANN workload**: the 1M x 384d `.tseg` benchmark uses deterministic synthetic clustered vectors and `30` queries. Real embedding distributions can be less clustered; re-run the ignored test or your own corpus before relying on the exact recall figure. `.tseg` segments are not yet wired into the live HTTP search path in v0.3.
- **E2E sample sizes and reader**: the LLM-as-Judge runs use 200 (LoCoMo) and 150 (LongMemEval oracle) stratified questions and the same local `Qwen3-8B-Q4_K_M` as reader and judge. Absolute accuracies are bounded by that reader; relative arm ordering is the meaningful signal. A same-model judge can share the reader's blind spots, so consider a separate `--judge-url` for publication-grade comparisons.
- **Reranker slices**: the shootout uses 302 LoCoMo and 100 LongMemEval questions; LongMemEval oracle Stage-1 recall is already high (`0.9283` R@10), which compresses headroom for every reranker.
- **v0.2 retrieval-only baselines**: Section 3 measures evidence and session retrieval (`Recall@K`, `MRR`, `NDCG@10`) without any reader LLM, and the Track 3 Stage-2 check uses a local mock `/v1/rerank` server to verify wiring and fail-open behavior.
- **Zero-LLM default**: all engine-side numbers were measured with `llm_endpoint = None`. The LLM in Section 2.3 is only the evaluation reader and judge; Thaladex itself made no LLM calls.

## Appendix A: Hardware Matrix & Embedding Model Notes

Single-query embedding latency and batch throughput measured during v0.3 hardware planning (OpenAI-compatible `/v1/embeddings` servers, short conversational chunks):

| Device | Role in Thaladex | Model | Latency (single query) | Throughput | Discrete VRAM used |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Intel Core Ultra 9 285H NPU | **Default Stage-1 embedder** | `bge-small-en-v1.5` (33M, 384d) | `16.5 ms` | `66 chunks/s` | `0` |
| Intel Core Ultra 9 285H CPU | Fallback embedder | `bge-small-en-v1.5` | `21.0 ms` | `27 chunks/s` | `0` |
| Intel Arc 140T iGPU (Vulkan) | Embedder alternative | `bge-small-en-v1.5` | `34.7 ms` | `83 chunks/s` | `0` |
| Intel Arc 140T iGPU (OpenVINO) | **Default Stage-2 reranker** | `bge-reranker-v2-m3` FP16 | `96.9 ms` / 20 docs | n/a | `0` |
| NVIDIA RTX 3060 12GB (optional sidekick) | Bulk re-embedding | `bge-small-en-v1.5` | `3.6 ms` | `644 chunks/s` | yes |
| NVIDIA RTX 3060 12GB (optional sidekick) | Long-context embedder | `bge-m3` (568M, 8K context) | `8.6 ms` | `226 chunks/s` | yes |
| NVIDIA RTX 3060 12GB (optional sidekick) | Larger embedder | `Qwen3-Embedding-0.6B` | `8.5 ms` | `207 chunks/s` | yes |
| NVIDIA RTX 3060 12GB (optional sidekick) | Reranker on discrete GPU | `bge-reranker-v2-m3` | `95.4 ms` | n/a | yes |

Notes:
- **The iGPU matches the discrete GPU on the reranker.** `bge-reranker-v2-m3` FP16 on the Arc 140T (`96.9 ms`) is within about 2% of the RTX 3060 (`95.4 ms`) while using zero discrete VRAM, which is why Thaladex places Stage-2 on the iGPU and leaves the discrete GPU entirely to the LLM.
- **A discrete GPU mainly helps bulk ingest.** The RTX 3060 embeds roughly 10x faster than the NPU in batch mode, useful for one-off re-indexing of large corpora; interactive query latency on the NPU (`16.5 ms`) is already well below reader LLM latency.
- **Reranking beats bigger embedders on short turns.** In our ablations, adding a Stage-2 cross-encoder to the 33M `bge-small-en-v1.5` embedder improved short conversational-turn retrieval (LoCoMo) more than swapping to 600M-class embedders (`bge-m3`, `Qwen3-Embedding-0.6B`). The 8K-context `bge-m3` did help on long multi-turn sessions (LongMemEval-style), where the 512-token `bge-small` window truncates content.


---

## 2.5 v0.3.3 3-Model 5-Way Head-to-Head Shootout (2026-12-02)

Same LoCoMo (`conv-26`, 93 QA including 20 Cat 5 Adversarial) and LongMemEval (`60` QA / `102` sessions) slices, identical strict binary JSON judge (`temperature = 0.0`, `seed = 42`), local NPU embedder (`bge-small-en-v1.5`), and local iGPU reranker (`bge-reranker-v2-m3` FP16).

![Thaladex 3-Model Accuracy](docs/assets/github-bench-3model-accuracy.png)

![Thaladex Efficiency](docs/assets/github-bench-efficiency.png)

![Thaladex Tokens](docs/assets/github-bench-tokens.png)

### `Qwen3-30B-A3B-Instruct-2507` (`Q4_K_M`, Dual-GPU CUDA 20 GB VRAM)
| Engine | LoCoMo (93 QA) | Cat 5 No Hallucination | LongMemEval (60 QA) | 2-Bench Avg | Total Ingest | Write LLM Calls | Peak RAM | GPU Avg W |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Thaladex v0.3.3** | **73.12%** | **90.0%** | 56.67% | **64.90% (#1)** | **41.7s** | **0** | **14.9 to 20.6 MiB** | **34.8 to 56.2 W** |
| Mem0 2.2.1 | 70.97% | 80.0% | 51.67% | 61.32% | 101.1 min | 518 | 145.4 to 187.1 MiB | 207.8 to 210.2 W |
| Qdrant Local | 53.76% | 80.0% | **58.33%** | 56.05% | 33.1s | 0 | 116.4 to 152.0 MiB | 67.2 to 92.6 W |
| ChromaDB Local | 54.84% | 80.0% | 56.67% | 55.76% | 31.9s | 0 | 120.0 to 160.0 MiB | 74.5 to 105.0 W |
| 8K Sliding Window | 37.63% | 90.0% | 1.67% | 19.65% | 0.0s | 0 | 30.4 to 54.2 MiB | 76.4 to 158.3 W |

### `Qwen3-30B-A3B-Thinking-2507` (`Q4_K_M`, Dual-GPU CUDA 20 GB VRAM)
| Engine | LoCoMo (93 QA) | LongMemEval (60 QA) | 2-Bench Avg | Total Ingest | Write LLM Calls | Peak RAM | GPU Avg W |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Thaladex v0.3.3** | **41.94%** | **45.00% (#1)** | **43.47% (#1)** | **42.1s** | **0** | **14.8 to 20.6 MiB** | **33.5 to 66.3 W** |
| Qdrant Local | 39.78% | 36.67% | 38.23% | 33.1s | 0 | 115.2 to 152.1 MiB | 68.3 to 104.4 W |
| ChromaDB Local | 37.63% | 36.67% | 37.15% | 31.7s | 0 | 120.4 to 161.1 MiB | 77.2 to 95.9 W |
| 8K Sliding Window | 25.81% | 0.00% | 12.90% | 0.0s | 0 | 30.5 to 54.3 MiB | 88.6 to 146.4 W |
| Mem0 2.2.1 | 21.51% | 1.67% | 11.59% | **5.99 hours** | 518 | 146.3 to 160.6 MiB | 205.2 W |

## 2.0-v1.0 Cycle 9 Qualification Summary (`d15bca8`, binary `bea490fecb...`)

Candidate binary for all Cycle 9 lanes: `release/v1.0.0-candidate` (`d15bca8`, SHA-256 `bea490fecb34fa94417c700e4c8ab2a32558c0ffc3dc8484e5f840c3293b58da`). Per-lane baseline and model matrix (local-only execution, `$0.00` cloud spend asserted with no external billing ledger attached):
- `C9-L1` & `Q08`: frozen `v0.6.0` (`10a1b2f7cc11`) vs `bea490fecb`, local RTX 3060 `qwen3-30b-instruct-q4km` reader & judge (`seed=42`, `temp=0.0`, Empty-KV double-erase).
- `P01`: `c6_cand` (`a6ec264a`) vs `bea490fecb`, local RTX 3060 `qwen3-30b-instruct-q4km`.
- `32K` `N02` & `V02`: `c6_cand` (`a6ec264a`) vs `bea490fecb`, local RTX 3060 `qwen3-30b-instruct-iq2xxs` at `ctx_size=32768`.
- `C9-L2`: `Qwen3-8B` (`Q8_0`, `Q4_K_M`) and `Qwen3-30B-A3B` (`UD-IQ2_XXS`, `Q4_K_M`) answering models, pinned `qwen3-30b-instruct-q4km` judge.
- `C9-L3`: native Rust proxy (`bea490fecb`) vs legacy Python proxy with benchmark-only authenticated withdrawal adapter.

### Clean Event-Time Traditional Benchmarks (`529` items, 0 fake `January 1, 2026` notes)

| Profile | Benchmark | v0.6.0 | v1.0 | Delta (pp) | F->P / P->F | McNemar p | Tokens (v0.6.0 -> v1.0) |
| --- | --- | --- | --- | ---: | --- | ---: | --- |
| `combined` | LoCoMo-93 | 65/93 (69.89%) | 64/93 (68.82%) | -1.08 | 2 / 3 | 1.000 | 216,400 -> 219,057 (pooled QA 406,397 -> 409,322) |
| `combined` | LongMemEval-60 | 35/60 (58.33%) | 33/60 (55.00%) | -3.33 | 0 / 2 | 0.500 | 189,997 -> 190,265 (pooled QA 406,397 -> 409,322) |
| `combined` | CL-Bench-27 (376) | 289/376 (76.86%) | 291/376 (77.39%) | +0.53 | 7 / 5 | 0.774 | 108,280 -> 107,045 |
| `combined` | Pooled (529) | 389/529 (73.53%) | 388/529 (73.35%) | -0.19 | 9 / 10 | 1.000 | 514,677 -> 516,367 |
| `rust_only` | LoCoMo-93 | 62/93 (66.67%) | 62/93 (66.67%) | +0.00 | 2 / 2 | 1.000 | 217,194 -> 219,802 (pooled QA 405,211 -> 408,556) |
| `rust_only` | LongMemEval-60 | 35/60 (58.33%) | 36/60 (60.00%) | +1.67 | 1 / 0 | 1.000 | 188,017 -> 188,754 (pooled QA 405,211 -> 408,556) |
| `rust_only` | CL-Bench-27 (376) | 268/376 (71.28%) | 273/376 (72.61%) | +1.33 | 5 / 0 | 0.0625 | 108,875 -> 107,708 |
| `rust_only` | Pooled (529) | 365/529 (69.00%) | 371/529 (70.13%) | +1.13 | 8 / 2 | 0.109 | 514,086 -> 516,264 |

Honest disclosure: combined LongMemEval-60 `-3.33 pp` (`0/2`, `p=0.50`) is non-significant, NOT proven parity; `b5ef892d` reflects a real boundary trade-off where explicit `(anchor YYYY-MM-DD)` wording displaced item `[15]` (`episode:101`) at the `2,600`-token ceiling.

### Native Rust Proxy vs Legacy Python (Historical C9 Single-Trial Superseded by Section 2.0-v0.7)

The C9 single-trial concurrency spike (`15.59 / 17.25 RPS` on Python) was caused by stdlib `ThreadingHTTPServer`'s `request_queue_size=5` hitting Linux's `~1000 ms` SYN-retransmit timer under simultaneous bursts. See **Section 2.0-v0.7** below for the reconciled 5-trial median and min..max measurements.

### Fixed 12 GB RTX 3060 VRAM Efficiency (`24` Stratified QA, No Physical KV Compression Claimed)

`Qwen3-8B Q8_0` raw `32K` FP16-KV fails to allocate context on 12 GB; `Q4_K_M` raw `16K` scores `9/24` (`37.5%`, `6,820.8 ms` prefill, `5.46 Wh`); `Q4_K_M` + `v1.0` (`4K`) scores `12/24` (`50.0%`, `1,411.4 ms`, `1.47 Wh`); `Q8_0` + `v1.0` (`4K`) fits in `8,492 MiB` and scores `13/24` (`54.2%`, `1,296.6 ms`, `1.55 Wh`).

### Final-Binary Agent Showcases (`bea490fecb...`)

- `Q08` (`PARTIAL_RUN`, `10a1b2f7` vs `bea490fecb`, NCs included): `v0.6.0` `0/2` (`3` calls, `9,455` tok) -> `v1.0` `2/2` (`1` call, `3,723` tok, `-60.6%` tokens, rollup `TARGETED_GUARDRAIL_IMPROVEMENT` / `ENGINE_IMPROVEMENT`).
- `P01` (`PARTIAL_RUN`, `c6_cand` `a6ec264a` vs `bea490fecb`, 1-scenario slice): `C6` `1/5` (`6` calls, `30,759` tok) -> `v1.0` `5/5` (`3` calls, `14,777` tok, `-52.0%` tokens, `4` `ENGINE_ATTRIBUTABLE` `F->P` flips; summary rollup reports `REGRESSION_OR_OVERCAUTION` / `NC_OK is false` / `ENGINE_REGRESSION` because NCs were omitted).
- `N02` (`PARTIAL_RUN`, `32K`, `UD-IQ2_XXS`, `a6ec264a` vs `bea490fecb`, 1-scenario slice): `C6` `0/4` (`94,389` tok, `err=1`) -> `v1.0` `2/4` (`26,203` tok, `err=0`, `-72.2%` tokens, `memory_expand_span` called twice on chunks 5 and 8, `2` `ENGINE_ATTRIBUTABLE` `F->P` flips; summary rollup reports `REGRESSION_OR_OVERCAUTION` / `NC_OK is false` / `ENGINE_REGRESSION` because NCs were omitted). `V02` baseline overflowed `32K` at `39,354` tokens.

## 2.0-v0.7 Thaladex v0.7.0 Benchmarks (`71f5176`, binary `47a22f4f...`)

Candidate: `release/v0.7.0-candidate` @ `71f5176eb081480753952a08f61649f757b71753`, `thaladex-memory 0.7.0` (`47a22f4fc2cc45491bf22941e0d420d2c76374a05bc631291c95fa51efa5e11e`), `596` passed / `0` failed / `3` ignored (`integration.rs:481`, `v03_disk_ann.rs:840`, `ann.rs:1590`).

### A. Traditional Retrieval Accuracy (Separated from Persistent-Agent Capabilities)

Unseen `511`-item held-out cohort (`FREEZE_MANIFEST_C10_UNSEEN.json` SHA-256 `8ff9f184...`, `0` overlap, `rc=60`, `blend=0.65`, `qwen3-30b-instruct-q4km`, `fake_jan2026 = 0`):

| Profile | LoCoMo-94 (F/P, p) | LME-60 (F/P, p) | CL-Bench-357 (F/P, naive / clustered p) | Strict-27 | Pooled-511 | Compile p50 (LOC/LME/CLB) |
| --- | --- | --- | --- | --- | --- | --- |
| **`rust_only` (Default)** | 53->53 (0.00pp, 0/0, p=1.0) | 42->42 (0.00pp, 0/0, p=1.0) | **199->213 (+3.92pp, 29/15, 0.0488 / 0.2403)** | 8->8 (3/3) | **294->308 (+2.74pp)** | 102.7 / 81.8 / 67.6 ms |
| `combined` (Optional) | 53->54 (+1.06pp, 3/2, p=1.0) | 41->42 (+1.67pp, 2/1, p=1.0) | 197->192 (-1.40pp, 16/21, 0.5114 / 1.0) | 9->6 (0/3) | 291->288 (-0.59pp) | 396.9 / 954.4 / 1328.6 ms |

- **v0.7.0 authority-fix requalification vs Cycle 10 (`21d60d73`)**: `108/108` CL-Bench tasks byte-identical across discovery and unseen suites. All `65` changed QA tasks were live-requalified on local dual-GPU RTX 3060 (`36 -> 37`, `1 F->P` on `disc_rust 195a1a1b` preference, `0 P->F`, `p=1.0`).
- **Effective v0.7.0 discovery totals** (vs C9 Control `bea490fecb`): `disc_rust` (`rc=32`) `378/529` (`LOC 60/93`, `LME 36/60`, `CLB 282/376`, strict `11/27`, clustered `p=0.2992`); `disc_comb_rc60` (`rc=60`) `373/529` (`LOC 64/93`, `LME 35/60`, `CLB 274/376`, strict `11/27`, clustered `p=0.9497`).
- **Statistical & ceiling honesty**: Task-clustered CL-Bench permutation p-values remain `>= 0.2196` due to `N=27` task clusters (`30ca87d9` Chunk `19` = `34` rubrics; `5b42dfa1` = `35` rubrics). On Cycle 9 combined oracle diagnostics, `41/56` (`73.2%`) failures remained unsolved even with exact oracle evidence under `qwen3-30b-instruct-q4km` + `96`-tok cap.

### B. Persistent-Agent Capabilities (Exact `v0.7.0` Binary `47a22f4f...` on Local RTX 3060)

- **`Q08` supersession**: `v0.6.0` `0/2` -> `v0.7.0` **`2/2` (PASS, `1` call)**; `Q11-NC` / `Q12-NC` **`2/2`, `2/2` (`NC_OK: True`)**.
- **`P01` targeted cold-memory recovery**: **`5/5` (PASS, `3` calls, `1` `expand_span` recovery)** (note: subset omits `P05-NC`/`P06-NC`).
- **`Temporal v2` (6 scenarios)**: **`20/20` (PASS, `T01 3/3`, `T02 3/3`, `T03 4/4`, `T04 5/5`, `T05 3/3`, `T06-NC 2/2`, `NC_OK: True`)**.

### C. Reconciled 5-Trial Native Rust vs Legacy Python Proxy (`47a22f4f...`)

Equal authenticated HTTP `200`/`401` withdrawal during `2 s` upstream stall. `>= 1000 ms` SYN-retransmit tail events: **Rust `0`, Python `5`**.

| Metric | Rust median (min..max) | Python median (min..max) |
| --- | --- | --- |
| `cold_start_ms` | 11.18 (10.58..12.31) | 134.47 (86.89..149.15) |
| `steady_rss_mib` / `peak_rss_mib` | 11.79 / 18.86 | 50.80 / 65.47 |
| `cpu_ms` | 100.0 (100.0..120.0) | 340.0 (320.0..350.0) |
| `sse_ttft_p50_ms` | 0.99 (0.60..1.31) | 11.04 (10.72..11.82) |
| `withdrawal_ms` | 1.04 (0.65..2.44) | 3.76 (2.17..5.50) |
| `c16_rps` / `c16_p95_ms` | 1860.04 (1254.96..1955.25) / 8.12 ms | 474.09 (14.85..1153.09) / 32.68 (13.37..1076.83) ms |
| `c32_rps` / `c32_p95_ms` | 1418.73 (1399.35..1806.99) / 18.40 ms | 31.50 (25.94..1620.47) / 1013.92 (18.31..1232.11) ms |

### D. Ignored Tests (3 Opt-In Heavy / Live Benchmarks)

1. `crates/thaladex-memory/tests/integration.rs:481` (`live_embeddings_smoke`): opt-in read-only probe against live local embedding server.
2. `crates/thaladex-memory/tests/v03_disk_ann.rs:840` (`bench_disk_ann_1m_scale`): heavy `250K` + `1M x 384d` NVMe release stress benchmark.
3. `crates/thaladex-memory/src/ann.rs:1590` (`bench_250k_384d_latency_memory_and_recall`): `250K x 384d` latency/memory/recall benchmark (`--release -- --ignored --nocapture`).
