# Native Rust context proxy

**Production entry point** `thaladex-memory CONFIG serve-proxy`. The Python runtime proxy is deprecated for production. Keep `integrations/context-proxy/` read-only for benchmark and test comparison only. The native service uses schema 8 and forbids unsafe Rust in the application crate.

## Start and operate

For local use, create a readable `./vault` directory and run the following from the repository root with the binary on PATH.

```sh
thaladex-memory configs/v10-proxy.toml serve-proxy
```

For systemd, install the binary at `/usr/local/bin/thaladex-memory`, copy `deploy/thaladex-proxy.toml.example` to `/etc/thaladex-memory/thaladex-proxy.toml` (root:thaladex-memory, 0640) and use `deploy/thaladex-context-proxy.service`. Provision the thaladex-memory user and group and create the private directory `/var/lib/thaladex-context-proxy` and its `vault` subdirectory owned by that account with mode 0700 before starting. The vault may be empty. The process builds its index at startup. Use one proxy owner per state directory. Back up the state, payloads and checkpoint together. Python owner checkpoints have a different format. Do not substitute them or assume legacy withdrawals have migrated.

The example listens on `127.0.0.1:18641`. Check `GET /health` for local readiness (`ok`, `uptime`, `version`, `mode` only). This does not probe the chat server. Set `proxy.auth_token` for bearer authentication on chat, model discovery, withdrawal, and `GET /v1/proxy/status` when local callers are untrusted. `GET /v1/proxy/status` always requires loopback `Host` / `Origin` checks (same as other JSON routes) and returns internal `tombstone_epoch` and `store_gen` when authorized. `GET /health` stays public and never exposes those counters. The incoming bearer token is stripped before upstream forwarding. Set top-level `llm_api_key_env` to the name of an environment variable for a separate upstream key.

## Parity matrix

| Capability | Legacy thaladex_proxy.py and reader_state.py | Native serve-proxy |
| --- | --- | --- |
| Chat | HTTP forwarding and projection | POST /v1/chat/completions, 1 MiB bounded JSON input, recursive and joined-text secret checks, pinned upstream, redirects disabled |
| Streaming | Forward events and collect replies | Incremental SSE bytes, including chunked field detection. Archive first-choice content only at clean EOF with a completion marker. Malformed, oversized, secret-bearing or interrupted captures are discarded. |
| Assistant archive | Capture upstream messages | Successful JSON assistant text and SSE deltas use scoped, Unicode-safe episode chunks. Capture limit 512 KiB, SSE line limit 64 KiB. Buffered response limit 16 MiB. |
| Withdrawal during forwarding | Invalidate stale projection and capture | Both POST /v1/memory/withdraw and /v1/memory/withdraw_source call the store directly. No upstream wait. A global epoch change suppresses outstanding reply writes even across scopes. Bytes continue to the client. |
| Durability | Python owner checkpoint, replay and restore controls | SQLite withdrawal plus checksummed proxy/withdrawal_checkpoint.json under state_root. Directory-relative O_NOFOLLOW opens, 0700 directory, 0600 file, file sync, atomic rename and directory sync. Startup checks checkpoint and store generation. |
| Token sizing | BPE estimator, optional tokenizer and observed usage | Direct compiler::estimate_tokens on message text. ResolvedReaderState and adaptive whole-item fitting reserve generation, configured overhead, retained messages and memory wrapper. Final prompt is checked again. |
| Reader options | Profile, alias inference and explicit thinking conflicts | Optional [proxy_reader] defaults, request reader_profile and reader_model overrides, model fallback, thinking on/off/unknown or boolean, chat_template_kwargs.enable_thinking. Conflicting explicit switches return 400. |
| Compaction | Conversation projection, tail and archive | Archive displaced user, assistant and tool text via MemoryStore::ingest_batch before scoped compilation. Preserve system and developer messages, latest query and recent tail including tool call boundaries. Short turns pass through without history ingestion. |
| Large outputs | Archive and substitute a compact reference | Large assistant and tool strings use in-process store_payload. Expand the returned blob reference with memory_expand_span in the same store and scope. No child process. |
| Isolation | Session identity and scoped events | Request-local layer and corpus filters on compilation, history, replies and offload. Scoped withdrawal headers supported. No shared conversation buffer. |
| Utility routes | Generic GET forwarding | GET /v1/models on the same pinned origin, public GET /health (ok, version, mode, uptime only), and authenticated GET /v1/proxy/status (adds store_gen and tombstone_epoch). Other paths return 404. |

### Scope and limits

Supply `x-thaladex-layer` and `x-thaladex-corpus` (defaults `agent_memory` and `task`). Optional `x-thaladex-session` partitions a corpus even when the layer and corpus match. Labels are 1 to 128 ASCII letters, digits, underscores, periods or hyphens. For direct store access the effective corpus is `session.` followed by lowercase SHA-256 hex of the corpus, one zero byte and the session ID. The prefix is reserved. The proxy strips these headers before forwarding. Repeat them for scoped withdrawal and supply a source_ref or producer_id and event_id. Without headers the existing withdrawal body scope applies.

These labels select data for trusted callers. They do not authenticate tenants. Vault documents are shared configuration. Core blocks lack a layer filter and are excluded from proxy compilation. Use separate state and vault directories for separate trust domains. SQLite writes serialize briefly. Compilation retries generation changes up to eight times, then returns 503. Neither compilation permits nor store locks span upstream I/O.

The larger of max_tokens and max_completion_tokens reserves generation space (zero if omitted). Set tool_and_template_overhead to cover the model template and tool definitions. compile_budget caps evidence. Impossible fits return 400. Token parity is with the Rust estimator. Vendor tokenizer counts can differ.

### Deferred legacy helpers

The native service omits generic URL forwarding, Python CLI flags and child-process management, upstream tokenizer probes and EMA calibration, working-state heuristics, candidate fact extraction, error-preserving spillover stubs, legacy event reconciliation, Python checkpoint owner and external rollback proofs, and benchmark traces. It does not replay the Python projection protocol. Only textual content is archived. The HTTP proxy does not expose the MCP expansion tool as a route.

## Runtime dependencies

* One native binary, readable TOML and vault, writable private local filesystem with SQLite WAL, file locks, atomic rename and sync support, and TCP sockets. No mandatory Python, interpreter, subprocess, separate memory daemon, LLM, GPU, embedding server or reranker service.
* The verified Linux x86-64 build dynamically links the ELF loader, libc, libm and libgcc_s and uses the kernel vDSO. SQLite is bundled by rusqlite. Rustls supplies TLS without a system OpenSSL runtime. Other Rust dependencies are linked into the binary. Exact versions are in Cargo.lock. Other targets can have different system libraries.
* A configured chat endpoint is required at startup. Hostnames require resolution. Chat and model discovery require a reachable OpenAI-compatible upstream, which can be a mock. Health, local storage and withdrawal work without a running model. The example uses lexical retrieval and Rust heuristic reranking. External embedding and rerank endpoints are opt-in.
* systemd, the service account and optional environment file apply to the packaged unit only. Build and comparison test tools are outside the production runtime.
