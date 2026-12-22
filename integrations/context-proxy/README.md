# Thaladex Context Proxy (`v0.5.1`)

Transparent OpenAI-compatible HTTP proxy that pairs local LLM inference servers (such as `llama-server`) with an isolated `thaladex-memory` subprocess to prevent context overflows and KV-cache thrash on consumer GPUs.

> **Important provenance and runtime notes:**
> - **Isolated binary per proxy session**: When `--mode thaladex` is selected, `thaladex_proxy.py` launches and manages its own isolated `thaladex-memory` binary specified via `--binary` (there is no `--thaladex-url` flag to attach to a shared daemon).
> - **Benchmarked hash differs**: The previously benchmarked v0.5 Wave 2 / Wave 3 proxy script hash differs from this shipped `v0.5.1` script (`integrations/context-proxy/thaladex_proxy.py`). Always record the exact SHA-256 of the running script and `--binary` in evaluation manifests rather than assuming historical benchmark parity.

## Verified CLI Examples

### Thaladex Memory Mode (isolated binary)

```bash
python3 integrations/context-proxy/thaladex_proxy.py \
  --mode thaladex \
  --binary /usr/local/bin/thaladex-memory \
  --listen-port 18083 \
  --upstream-port 18082 \
  --log-path /tmp/thaladex-proxy.jsonl \
  --ctx-size 8192 \
  --trigger pressure \
  --pressure-ratio 0.65 \
  --token-estimator tokenize \
  --gen-headroom-ratio 0.25 \
  --dynamic-tail \
  --spillover-chars 2400 \
  --exclude-tail \
  --bloat-gate strict_115 \
  --transparent-bypass
```

### Passthrough Control Mode

```bash
python3 integrations/context-proxy/thaladex_proxy.py \
  --mode passthrough \
  --listen-port 18083 \
  --upstream-port 18082 \
  --log-path /tmp/thaladex-passthrough.jsonl \
  --ctx-size 8192
```

## Unit Tests

Zero external dependencies (Python 3 standard library only):

```bash
python3 -W default -m unittest discover -s integrations/context-proxy -p "test_*.py" -v
```

## Exact-Mode Quickstart (v0.6)

The CLI `--trigger` flag defaults to `turn` for legacy compatibility. To engage the exact token-budget planner qualified in v0.6 RC4/RC5, pass `--trigger exact` explicitly:

```bash
python3 integrations/context-proxy/thaladex_proxy.py \
  --mode thaladex \
  --trigger exact \
  --ctx-size 8192 \
  --upstream-port 18080 \
  --log-path /tmp/thaladex-proxy.jsonl \
  --binary ./target/release/thaladex-memory \
  --pack-format compact \
  --max-tool-archive-chars 8388608
```

### Backend Requirements & Refusal Contract
- `--trigger exact` requires a llama.cpp-compatible upstream exposing `POST /apply-template` and `POST /tokenize` for exact rendered prompt token counting.
- If the upstream template/tokenizer endpoints are unavailable, the proxy fails closed with HTTP `503` (`template_or_tokenizer_unavailable`).
- Oversized tool outputs above `--max-ingest-chars` are archived losslessly via line-aligned chunks up to `--max-tool-archive-chars` (default 8 MiB / `8388608` chars) with durable per-chunk server acknowledgment before history discard. Wrapped tool outputs exceeding the hard archive ceiling fail closed in preflight (zero partial chunks ingested and zero checkpoint mutation) with HTTP `503` (`oversized_tool_output_exceeds_archive_ceiling`), returning `required_chars` and `configured_max_tool_archive_chars` in the JSON error payload.
- Malformed JSON request bodies return HTTP `400` (`invalid_json`).

#### Oversized Tool Archive Ceiling Recovery Procedure
If a request fails closed with `oversized_tool_output_exceeds_archive_ceiling` (HTTP `503`), recover without losing history or violating withdrawal guarantees:
1. **Preserve full state:** Keep the full client transcript, tool groups, acknowledged state, and `--withdrawal-state` owner checkpoint intact.
2. **Stop automatic retries:** Halt automated retry loops immediately. Never truncate, summarize away, or silently drop the offending tool turn.
3. **Verify finite headroom first:** Read `required_chars` and `configured_max_tool_archive_chars` from the `503` JSON error payload (for example, `required_chars: 8388649` against default `8388608`) and verify sufficient finite memory and disk headroom before raising `--max-tool-archive-chars` (for example, `--max-tool-archive-chars 9437184`).
4. **Restore the same owner checkpoint:** Restart the proxy pointing `--withdrawal-state` at the same owner checkpoint (`--withdrawal-owner`, plus expected epoch/digest continuity when pinned) so any pre-existing partial parts are reconciled by exact key or private rebuild. If state cannot be reconciled cleanly, retain the full input and keep refusing.
5. **Retry and verify:** Replay the exact unmodified input, then confirm archive acknowledgements, presence of the expected tail/sentinel marker, and absence of any withdrawn evidence.
