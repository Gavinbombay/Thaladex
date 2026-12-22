# Legacy Behavior & Operational Limits (`v0.5.x`)

This document records exact legacy behaviors in the `v0.5.x` maintenance line so operators and evaluation harnesses do not confuse legacy operations with strict read-only or full-snapshot guarantees.

## 1. `POST /v1/memory/sleep` with `apply=false` is NOT Read-Only

Calling `POST /v1/memory/sleep` (or the MCP `memory_sleep` tool) with `"apply": false` skips applying proposed contradiction retirements, **but it is not a read-only dry inspection**:
- It can backfill missing embeddings in `memory_vectors` (`crates/thaladex-memory/src/memory.rs:5031-5042`).
- It can add entity synonym edges in `entity_synonym_edges` and append audit entries to `folio_audit` (`crates/thaladex-memory/src/memory.rs:5429-5446`).
- If an external LLM endpoint is configured (`llm_endpoint`), it can invoke configured enrichment/reflection (`crates/thaladex-memory/src/memory.rs:5165-5230`).
- Independently of sleep, HTTP callers can trigger disk `.tseg` ANN compaction via `POST /v1/memory/ann/compact` (`crates/thaladex-memory/src/http.rs:421-444`).

**Operator rule:** Keep dry inspection out of `/v1/memory/sleep` and `/v1/memory/ann/compact`. Never run `sleep(apply=false)` against a production database as a supposed read-only probe.

## 2. Legacy `as_of` Filters Fact Intervals Only

Passing `as_of` (an RFC 3339 timestamp) to `/v1/search`, `/v1/memory/facts`, or `/v1/context/compile` filters **fact validity intervals** (`valid_from` / `valid_until`). It **cannot establish a full historical snapshot** of the entire store:
- Live vault pages, core memory blocks (`memory_blocks`), scenes (`mem_scenes`), and procedural trajectories (`agent_trajectories`) are not point-in-time reconstructed by legacy `as_of`.
- Do not treat a legacy `as_of` compile response as a strict bitemporal or full-store historical snapshot.

## 3. Compile Response Cache vs. Inference Cache

Thaladex maintains two distinct in-process caches:
- **Compile response LRU cache** (`compile_lru_cache` in `crates/thaladex-memory/src/compiler.rs`): caches full rendered `CompileResponse` values keyed by `(state_root, store_gen, vault_fp, resolved options, query, ...)`. Until full dependency tracking arrives in `v0.8`, compile-cache reuse is **bypassed** for:
  1. Unverified time-sensitive requests (explicit `as_of` cutoff, relative-time / recency queries, or responses containing deadline-bound foresight states with `due_at`).
  2. Degraded requests (for example, configured embedding endpoint failure falling back to lexical-only, or configured external reranker failure/fallback).
  3. Changed-generation requests where `store_gen` or the vault index fingerprint (`vault_fp`) changed during compilation.
- **Inference / query-embedding cache** (`Embedder::cached_query_vector`): caches raw query embedding vectors to avoid redundant `/v1/embeddings` calls across stages. It is independent of prompt rendering and compile-cache eligibility.

## 4. Context Proxy Runtime & Hash Provenance

See [integrations/context-proxy/README.md](../integrations/context-proxy/README.md):
- The shipped `integrations/context-proxy/thaladex_proxy.py` launches an isolated `thaladex-memory` binary via `--binary` when `--mode thaladex` is selected (there is no `--thaladex-url` flag).
- The previously benchmarked v0.5 Wave 2 / Wave 3 proxy script hash differs from the shipped `v0.5.1` script. Always pin and hash the actual script and binary under test.
