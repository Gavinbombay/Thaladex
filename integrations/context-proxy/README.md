# Thaladex Context Proxy (`v0.5.0`)

Transparent OpenAI-compatible HTTP proxy that pairs local LLM inference servers (such as `llama-server`) with a running `thaladex-memory` daemon to prevent context overflows and KV-cache thrash on consumer GPUs (such as 12 GB RTX 3060 cards).

This packaged script (`thaladex_proxy.py`) is the exact byte-identical binary validated in Thaladex v0.5 Wave 2 held-out coding benchmarks (`22/32` on Shards 2-5, `0` overflows, `0` bloat, `4.93x` faster GPU prompt processing, `-31%` Wh/pass) and Wave 3 TerminalBench Shard 1 (`0` overflows, `0` bloat, `4.91x` faster GPU prompt processing).

## Tested Wave 2 / v0.5 Flags

```bash
python3 integrations/context-proxy/thaladex_proxy.py \
  --listen 127.0.0.1:18083 \
  --upstream http://127.0.0.1:18082 \
  --thaladex-url http://127.0.0.1:18640 \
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

## Unit Tests

Zero external dependencies (Python 3 standard library only):

```bash
python3 -W default -m unittest discover -s integrations/context-proxy -p "test_*.py" -v
```
