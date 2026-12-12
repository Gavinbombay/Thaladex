#!/usr/bin/env python3
"""Transparent OpenAI proxy v3 with full telemetry, configurable binary, and isolated Wave 2 ablation toggles.

All Wave 2 flags default to exact v2 behavior when omitted.
Zero hardcoded benchmark filenames or task-specific strings; stdlib only.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

DEFAULT_TAIL_MSGS = 8
DEFAULT_COMPILE_BUDGET = 1200
DEFAULT_CHUNK_SIZE = 3500
DEFAULT_MAX_INGEST_CHARS = 21000
DEFAULT_QUERY_MAX_CHARS = 2000
DEFAULT_PRESSURE_RATIO = 0.65
DEFAULT_GEN_HEADROOM_RATIO = 0.25
DEFAULT_SPILLOVER_CHARS = 2400
DEFAULT_WORKING_STATE_MAX_TOKENS = 500
DEFAULT_WORKING_STATE_MAX_CHARS = 1800
EMA_ALPHA = 0.35
EMA_CPT_FLOOR = 3.6
DEFAULT_EMBED_ENDPOINT = "http://127.0.0.1:18610/v1/embeddings"
DEFAULT_EMBED_MODEL = "bge-small-en-v1.5"
DEFAULT_RERANK_ENDPOINT = "http://127.0.0.1:18629/v1/rerank"
DEFAULT_RERANK_MODEL = "cadence-v2-s512-minilm-bge-ov"

# Generic error/diagnostic markers (domain-agnostic, zero task-specific names).
GENERIC_ERROR_PATTERNS = (
    re.compile(r"\b(?:traceback|exception|error|failed|failure|fatal|panic|assertionerror)\b", re.I),
    re.compile(r"\b(?:syntaxerror|typeerror|valueerror|nameerror|keyerror|importerror|runtimeerror|oserror|ioerror)\b", re.I),
    re.compile(r"\b(?:permission denied|no such file|command not found|segmentation fault|killed|timed out|errno)\b", re.I),
    re.compile(r"\b(?:exit\s*(?:code|status)|returncode)\s*[:=]?\s*[1-9]\d*\b", re.I),
)
EXIT_CODE_RE = re.compile(
    r"(?:command exited with code|exit\s*(?:code|status)|returncode)\s*[:=]?\s*(\d+)",
    re.I,
)
CD_CMD_RE = re.compile(r"(?:^|[;&|]\s*)cd\s+([\"']?)([^\s;&|\"']+)\1")
PROMPT_CWD_RE = re.compile(r"[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+:(/[^\s#$\n]+)[#$]")
ABS_PATH_LINE_RE = re.compile(r"^(/[A-Za-z0-9._/\-]{2,180})$")
WRITE_PATH_PATTERNS = (
    re.compile(r"(?:>>?|\btee(?:\s+-a)?|\btouch|\bmkdir(?:\s+-p)?|\bgit\s+add)\s+[\"']?([A-Za-z0-9_./\-]+(?:\.[A-Za-z0-9_]+|/[A-Za-z0-9_./\-]+))[\"']?"),
    re.compile(r"\b(?:cp|mv)\s+(?:-[A-Za-z]+\s+)*[^\s]+\s+[\"']?([A-Za-z0-9_./\-]+(?:\.[A-Za-z0-9_]+|/[A-Za-z0-9_./\-]+))[\"']?"),
    re.compile(r"\bsed\s+-i(?:\S*)?\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s+[\"']?([A-Za-z0-9_./\-]+)[\"']?"),
    re.compile(r'"(?:path|file_path|filepath|target_file|filename)"\s*:\s*"([^"\n]{1,200})"'),
)
SALIENT_TOKEN_RE = re.compile(
    r"(?:/[A-Za-z0-9_.\-/]{3,}|[A-Za-z]+_[A-Za-z0-9_]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{3,}[A-Z0-9_]*|--[a-z][a-z0-9\-]+|[A-Za-z]+\d+[A-Za-z0-9_\-.]*)"
)


def find_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(url: str, body: Any = None, timeout: float = 15.0, method: str | None = None) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_method = method or ("POST" if body is not None else "GET")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=req_method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def msg_text(m: dict[str, Any]) -> str:
    c = m.get("content", "")
    if isinstance(c, str):
        base = c
    else:
        base = json.dumps(c)
    tool_calls = m.get("tool_calls")
    if tool_calls:
        tc_json = json.dumps(tool_calls)
        return f"{base}\n{tc_json}" if base else tc_json
    return base


def detect_error_signal(text: str) -> bool:
    for pat in GENERIC_ERROR_PATTERNS:
        if pat.search(text):
            return True
    return False


def extract_salient_terms(text: str) -> set[str]:
    found: set[str] = set()
    for m in SALIENT_TOKEN_RE.finditer(text):
        tok = m.group(0).strip(".,:;()[]{}\"'`").lower()
        if len(tok) >= 4:
            found.add(tok)
    return found


def build_error_preserving_stub(text: str, max_chars: int = DEFAULT_SPILLOVER_CHARS) -> str:
    """Create a bounded deterministic stub preserving head, generic error lines, and tail."""
    if len(text) <= max_chars:
        return text
    limit = max(256, max_chars)
    spilled = len(text)
    marker = f"\n[... spilled {spilled} chars to workspace memory; head + error lines + tail preserved ...]\n"

    # Extract unique generic diagnostic/error lines from the middle section.
    lines = text.splitlines()
    error_lines: list[str] = []
    seen_err: set[str] = set()
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if detect_error_signal(s):
            clipped = s[:220]
            if clipped not in seen_err:
                seen_err.add(clipped)
                error_lines.append(clipped)
                if len(error_lines) >= 8:
                    break

    err_block = ""
    if error_lines:
        err_block = "\n[Error/Diagnostic Excerpt]\n" + "\n".join(error_lines) + "\n"
        max_err = max(120, int(limit * 0.35))
        if len(err_block) > max_err:
            err_block = err_block[:max_err].rstrip() + "\n"

    avail = max(64, limit - len(marker) - len(err_block))
    head_len = max(32, int(avail * 0.45))
    tail_len = max(32, avail - head_len)
    head = text[:head_len].rstrip()
    tail = text[-tail_len:].lstrip()
    stub = f"{head}{marker}{err_block}{tail}"
    if len(stub) > limit:
        stub = stub[:limit]
    return stub


class TokenEstimator:
    """Prompt token estimator supporting heuristic (chars/4), upstream /tokenize, and conservative EMA."""

    def __init__(
        self,
        mode: str = "heuristic",
        upstream_host: str | None = None,
        upstream_port: int | None = None,
    ) -> None:
        self.mode = mode
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.ema_cpt: float = EMA_CPT_FLOOR
        self.calibrated: bool = False
        self.tokenize_failures: int = 0

    def observe_actual(self, sent_chars: int, actual_prompt_tokens: int) -> None:
        if sent_chars <= 0 or actual_prompt_tokens <= 0:
            return
        obs_cpt = max(1.5, min(6.0, sent_chars / float(actual_prompt_tokens)))
        if not self.calibrated:
            self.ema_cpt = obs_cpt
            self.calibrated = True
        else:
            self.ema_cpt = EMA_ALPHA * obs_cpt + (1.0 - EMA_ALPHA) * self.ema_cpt

    def effective_ema_cpt(self) -> float:
        # Conservative running-min floor (min(ema_cpt, 3.6)) ensures p95 underestimate <= 3%
        # across dense code/JSON/shell outputs on all tested model families.
        return min(self.ema_cpt, EMA_CPT_FLOOR)

    def estimate_text(self, text: str) -> int:
        if not text:
            return 0
        if self.mode == "tokenize" and self.upstream_host and self.upstream_port:
            tok = self._try_upstream_tokenize(text)
            if tok is not None:
                return tok
            # Clean fallback to conservative EMA when /tokenize is unavailable.
            return max(1, math.ceil(len(text) / self.effective_ema_cpt()))
        if self.mode == "ema":
            return max(1, math.ceil(len(text) / self.effective_ema_cpt()))
        # Default v2 heuristic: chars / 4.
        return max(1, math.ceil(len(text) / 4.0))

    def estimate_messages(self, messages: list[dict[str, Any]]) -> int:
        if not messages:
            return 0
        joined = "\n".join(f"{m.get('role', '')}: {msg_text(m)}" for m in messages)
        # Small per-message chat-template framing overhead (~4 tokens per message).
        return self.estimate_text(joined) + (len(messages) * 4 if self.mode != "heuristic" else 0)

    def _try_upstream_tokenize(self, text: str) -> int | None:
        try:
            url = f"http://{self.upstream_host}:{self.upstream_port}/tokenize"
            res = http_json(url, {"content": text}, timeout=1.5, method="POST")
            toks = res.get("tokens")
            if isinstance(toks, list):
                return len(toks)
            if isinstance(res.get("count"), int):
                return int(res["count"])
        except urllib.error.HTTPError as exc:
            exc.close()
            self.tokenize_failures += 1
        except Exception:
            self.tokenize_failures += 1
        return None


class WorkingStateTracker:
    """Deterministic, 0-LLM generalized working-state tracker (cwd, exit status, error, modified paths)."""

    def __init__(self, max_chars: int = DEFAULT_WORKING_STATE_MAX_CHARS) -> None:
        self.max_chars = max_chars
        self.cwd: str | None = None
        self.last_exit: int | None = None
        self.last_error: str | None = None
        self.modified_paths: list[str] = []
        self._dirty: bool = False

    def reset(self) -> None:
        self.cwd = None
        self.last_exit = None
        self.last_error = None
        self.modified_paths = []
        self._dirty = False

    def _record_path(self, raw_path: str) -> None:
        p = raw_path.strip().rstrip(".,;:)")
        if not p or len(p) > 200 or p.startswith("-"):
            return
        if p in ("/dev/null", "/dev/stdout", "/dev/stderr", ".", ".."):
            return
        if p in self.modified_paths:
            self.modified_paths.remove(p)
        self.modified_paths.append(p)
        if len(self.modified_paths) > 12:
            self.modified_paths = self.modified_paths[-12:]
        self._dirty = True

    def ingest_message(self, msg: dict[str, Any]) -> None:
        txt = msg_text(msg)
        if not txt:
            return
        for m in CD_CMD_RE.finditer(txt):
            cand = m.group(2).strip()
            if cand and cand != "-":
                if cand.startswith("/"):
                    self.cwd = cand
                elif self.cwd and self.cwd.startswith("/"):
                    self.cwd = os.path.normpath(os.path.join(self.cwd, cand))
                else:
                    self.cwd = cand
                self._dirty = True

        for m in PROMPT_CWD_RE.finditer(txt):
            self.cwd = m.group(1).strip()
            self._dirty = True

        for line in txt.splitlines():
            s = line.strip()
            if not s:
                continue
            if ABS_PATH_LINE_RE.match(s) and "/" in s and " " not in s and not s.startswith("//"):
                # Likely pwd output line when standalone absolute directory path.
                if not any(s.endswith(ext) for ext in (".log", ".txt", ".json", ".py", ".rs", ".sh", ".sql")):
                    self.cwd = s
                    self._dirty = True
            em = EXIT_CODE_RE.search(s)
            if em:
                code = int(em.group(1))
                self.last_exit = code
                if code == 0:
                    self.last_error = None
                self._dirty = True
            if detect_error_signal(s):
                self.last_error = s[:200]
                self._dirty = True

        for pat in WRITE_PATH_PATTERNS:
            for m in pat.finditer(txt):
                self._record_path(m.group(1))

    def render(self) -> str:
        lines: list[str] = ["[Working State]"]
        if self.cwd:
            lines.append(f"cwd: {self.cwd}")
        if self.last_exit is not None:
            lines.append(f"last_exit: {self.last_exit}")
        if self.last_error:
            lines.append(f"last_error: {self.last_error}")
        if self.modified_paths:
            lines.append("modified_paths: " + ", ".join(self.modified_paths))
        if len(lines) == 1:
            return ""
        out = "\n".join(lines)
        if len(out) > self.max_chars:
            out = out[: self.max_chars]
        return out

    def consume_dirty(self) -> bool:
        was = self._dirty
        self._dirty = False
        return was


class IsolatedThaladex:
    def __init__(
        self,
        tag: str,
        binary: str,
        embed_endpoint: str = DEFAULT_EMBED_ENDPOINT,
        embed_model: str = DEFAULT_EMBED_MODEL,
        embed_api_key_env: str | None = None,
        rerank_endpoint: str | None = DEFAULT_RERANK_ENDPOINT,
        rerank_model: str | None = DEFAULT_RERANK_MODEL,
        rerank_mode: str | None = None,
        rerank_candidates: int | None = None,
        length_penalty_mode: str | None = None,
        pack_format: str | None = None,
        compile_cache_entries: int = 0,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        max_ingest_chars: int = DEFAULT_MAX_INGEST_CHARS,
        query_max_chars: int = DEFAULT_QUERY_MAX_CHARS,
        expand_neighbors: bool = True,
        reader_profile: str = "standard",
    ) -> None:
        self.port = find_free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.binary = binary
        self.embed_endpoint = embed_endpoint
        self.embed_model = embed_model
        self.embed_api_key_env = embed_api_key_env
        self.rerank_endpoint = rerank_endpoint
        self.rerank_model = rerank_model
        self.rerank_mode = rerank_mode
        self.rerank_candidates = rerank_candidates
        self.length_penalty_mode = length_penalty_mode
        self.pack_format = pack_format
        self.compile_cache_entries = compile_cache_entries
        self.chunk_size = chunk_size
        self.max_ingest_chars = max_ingest_chars
        self.query_max_chars = query_max_chars
        self.expand_neighbors = expand_neighbors
        self.reader_profile = reader_profile
        self.tmp = Path(tempfile.mkdtemp(prefix=f"thaladex-v05-{tag[:12]}-"))
        self.proc: subprocess.Popen[bytes] | None = None

    def build_config_dict(self) -> tuple[dict[str, Any], dict[str, str]]:
        cfg: dict[str, Any] = {
            "vault_root": str(self.tmp / "vault"),
            "state_root": str(self.tmp / "state"),
            "endpoints": [self.embed_endpoint] if self.embed_endpoint else [],
            "model": self.embed_model,
            "timeout_ms": 15000,
            "hourly_seconds": 3600,
            "bind": f"127.0.0.1:{self.port}",
            "max_concurrent_http_requests": 8,
            "max_http_connections": 32,
            "http_request_timeout_secs": 60,
        }
        if self.embed_api_key_env:
            cfg["api_key_env"] = self.embed_api_key_env

        use_external_rerank = (
            self.rerank_mode in (None, "external", "combined")
            and bool(self.rerank_endpoint)
            and bool(self.rerank_model)
        )
        if use_external_rerank:
            cfg["rerank_endpoint"] = self.rerank_endpoint
            cfg["rerank_model"] = self.rerank_model
        if self.rerank_candidates is not None and self.rerank_candidates > 0:
            cfg["rerank_candidates"] = int(self.rerank_candidates)

        env = dict(os.environ)
        if self.rerank_mode is not None:
            env["THALADEX_RERANK_MODE"] = self.rerank_mode
        if self.length_penalty_mode is not None:
            env["THALADEX_LENGTH_PENALTY_MODE"] = self.length_penalty_mode
        if self.pack_format is not None:
            env["THALADEX_DEFAULT_PACK_FORMAT"] = self.pack_format
        if self.compile_cache_entries > 0:
            env["THALADEX_COMPILE_CACHE_ENTRIES"] = str(int(self.compile_cache_entries))
        return cfg, env

    def start(self) -> None:
        (self.tmp / "vault").mkdir(parents=True, exist_ok=True)
        (self.tmp / "state").mkdir(parents=True, exist_ok=True)
        cfg, env = self.build_config_dict()
        cfg_path = self.tmp / "config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        self.proc = subprocess.Popen(
            [self.binary, str(cfg_path), "serve-http"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(50):
            try:
                with urllib.request.urlopen(self.base + "/v1/memory/layers", timeout=1) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.15)
        raise RuntimeError(f"Isolated thaladex-memory serve-http failed to start (binary={self.binary})")

    def add_episode(self, title: str, content: str) -> float:
        t0 = time.perf_counter()
        text = content.strip()
        if not text:
            return 0.0
        chunk_size = max(128, self.chunk_size)
        parts = [text[i : i + chunk_size] for i in range(0, min(len(text), self.max_ingest_chars), chunk_size)]
        for idx, part in enumerate(parts):
            ep_title = title if len(parts) == 1 else f"{title}-part{idx + 1}"
            try:
                http_json(
                    self.base + "/v1/memory/episodes",
                    {
                        "corpus": "task",
                        "layer": "agent_memory",
                        "title": ep_title,
                        "content": part,
                        "source": "shell",
                    },
                    timeout=15.0,
                )
            except Exception:
                pass
        return (time.perf_counter() - t0) * 1000.0

    def set_memory_block(self, namespace: str, block_key: str, content: str) -> float:
        t0 = time.perf_counter()
        if not content.strip():
            return 0.0
        try:
            http_json(
                self.base + "/v1/memory/blocks",
                {
                    "namespace": namespace,
                    "block_key": block_key,
                    "content": content,
                    "max_chars": DEFAULT_WORKING_STATE_MAX_CHARS + 256,
                },
                timeout=10.0,
                method="PUT",
            )
        except Exception:
            pass
        return (time.perf_counter() - t0) * 1000.0

    def compile(
        self,
        query: str,
        token_budget: int = DEFAULT_COMPILE_BUDGET,
        exclude_texts: list[str] | None = None,
        include_core_blocks: bool = False,
        max_core_block_tokens: int | None = None,
    ) -> tuple[str, dict[str, Any], float]:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "query": query[: self.query_max_chars],
            "token_budget": token_budget,
            "corpus": "task",
            "include_vault": False,
            "include_core_blocks": include_core_blocks,
            "expand_neighbors": self.expand_neighbors,
        }
        if self.reader_profile and self.reader_profile != "standard":
            payload["reader_profile"] = self.reader_profile
        if self.pack_format:
            payload["pack_format"] = self.pack_format
        if self.rerank_mode:
            payload["rerank_mode"] = self.rerank_mode
        if self.length_penalty_mode:
            payload["length_penalty_mode"] = self.length_penalty_mode
        if exclude_texts:
            cleaned = [t[:8192] for t in exclude_texts if t and t.strip()][:256]
            if cleaned:
                payload["exclude_texts"] = cleaned
        if include_core_blocks and max_core_block_tokens is not None:
            payload["max_core_block_tokens"] = int(max_core_block_tokens)
        try:
            res = http_json(self.base + "/v1/context/compile", payload, timeout=15.0)
            ms = (time.perf_counter() - t0) * 1000.0
            return (res.get("compiled_text") or "").strip(), res, ms
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            return "", {"error": str(exc)}, ms

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2)
        shutil.rmtree(self.tmp, ignore_errors=True)


def classify_failure(
    http_status: int,
    finish_reason: str | None,
    error_text: str | None,
    prompt_tokens: int,
    ctx_size: int,
) -> str | None:
    """Strict 4-way failure classification: context_overflow, gpu_oom, generation_limit, harness_incompatibility."""
    err_l = (error_text or "").lower()
    if any(
        k in err_l
        for k in (
            "out of memory",
            "cuda error",
            "cublas",
            "ggml_backend_cuda",
            "vram",
            "hip out of memory",
            "metal out of memory",
        )
    ):
        return "gpu_oom"
    if any(
        k in err_l
        for k in (
            "exceeds the available context",
            "context length",
            "maximum context",
            "too many tokens",
            "n_ctx",
            "prompt is too long",
        )
    ) or (http_status == 400 and ctx_size > 0 and prompt_tokens > ctx_size):
        return "context_overflow"
    if finish_reason == "length":
        return "generation_limit"
    if http_status >= 400 or (error_text is not None and error_text.strip() != ""):
        return "harness_incompatibility"
    return None


def extract_metrics_from_response(raw_bytes: bytes, is_sse: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "uncached_tokens": 0,
        "completion_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "prompt_ms": 0.0,
        "predicted_ms": 0.0,
        "prompt_tps": 0.0,
        "decode_tps": 0.0,
        "finish_reason": None,
        "truncated": False,
        "error_text": None,
    }
    text = raw_bytes.decode("utf-8", errors="replace")
    objs: list[Any] = []
    if is_sse:
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                objs.append(json.loads(payload))
            except Exception:
                pass
    else:
        try:
            objs.append(json.loads(text))
        except Exception:
            out["error_text"] = text[:300]

    for obj in objs:
        if not isinstance(obj, dict):
            continue
        if "error" in obj:
            out["error_text"] = str(obj["error"])[:300]
        usage = obj.get("usage")
        if isinstance(usage, dict):
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            tt = int(usage.get("total_tokens") or (pt + ct))
            if pt:
                out["prompt_tokens"] = pt
            if ct:
                out["completion_tokens"] = ct
            if tt:
                out["total_tokens"] = tt
            ptd = usage.get("prompt_tokens_details") or {}
            if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                out["cached_tokens"] = int(ptd.get("cached_tokens") or 0)
        timings = obj.get("timings")
        if isinstance(timings, dict):
            if timings.get("cache_n") is not None and out["cached_tokens"] == 0:
                out["cached_tokens"] = int(timings.get("cache_n") or 0)
            if timings.get("prompt_n") is not None and out["prompt_tokens"] == 0:
                out["prompt_tokens"] = int(timings.get("prompt_n") or 0) + out["cached_tokens"]
            if timings.get("predicted_n") is not None and out["completion_tokens"] == 0:
                out["completion_tokens"] = int(timings.get("predicted_n") or 0)
            if timings.get("prompt_ms") is not None:
                out["prompt_ms"] = float(timings.get("prompt_ms") or 0.0)
            if timings.get("predicted_ms") is not None:
                out["predicted_ms"] = float(timings.get("predicted_ms") or 0.0)
            if timings.get("prompt_per_second") is not None:
                out["prompt_tps"] = float(timings.get("prompt_per_second") or 0.0)
            if timings.get("predicted_per_second") is not None:
                out["decode_tps"] = float(timings.get("predicted_per_second") or 0.0)
        choices = obj.get("choices") or []
        if choices and isinstance(choices[0], dict):
            fr = choices[0].get("finish_reason")
            if fr:
                out["finish_reason"] = fr
                if fr == "length":
                    out["truncated"] = True

    out["uncached_tokens"] = max(0, out["prompt_tokens"] - out["cached_tokens"])
    out["output_tokens"] = out["completion_tokens"]
    if out["total_tokens"] == 0:
        out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out


class ProxyState:
    def __init__(
        self,
        mode: str,
        ctx_size: int,
        disable_thinking: bool,
        log_path: Path,
        binary: str | None = None,
        tail_msgs: int = DEFAULT_TAIL_MSGS,
        compile_budget: int = DEFAULT_COMPILE_BUDGET,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        max_ingest_chars: int = DEFAULT_MAX_INGEST_CHARS,
        query_max_chars: int = DEFAULT_QUERY_MAX_CHARS,
        embed_endpoint: str = DEFAULT_EMBED_ENDPOINT,
        embed_model: str = DEFAULT_EMBED_MODEL,
        embed_api_key_env: str | None = None,
        rerank_endpoint: str | None = DEFAULT_RERANK_ENDPOINT,
        rerank_model: str | None = DEFAULT_RERANK_MODEL,
        rerank_mode: str | None = None,
        rerank_candidates: int | None = None,
        length_penalty_mode: str | None = None,
        pack_format: str | None = None,
        compile_cache_entries: int = 0,
        expand_neighbors: bool = True,
        # Wave 2 ablation flags (all default to exact v2 behavior)
        trigger: str = "turn",
        pressure_ratio: float = DEFAULT_PRESSURE_RATIO,
        token_estimator: str = "heuristic",
        gen_headroom_ratio: float = DEFAULT_GEN_HEADROOM_RATIO,
        dynamic_tail: bool = False,
        spillover_chars: int = DEFAULT_SPILLOVER_CHARS,
        exclude_tail: bool = False,
        bloat_gate: str = "none",
        adaptive_budget: bool = False,
        reader_profile: str = "standard",
        transparent_bypass: bool = False,
        sticky_epoch: str = "off",
        working_state_slots: bool = False,
        upstream_host: str | None = None,
        upstream_port: int | None = None,
        td_factory: Any = None,
    ) -> None:
        self.mode = mode
        self.ctx_size = ctx_size
        self.disable_thinking = disable_thinking
        self.log_path = log_path
        self.binary = binary
        self.tail_msgs = tail_msgs
        self.compile_budget = compile_budget
        self.chunk_size = chunk_size
        self.max_ingest_chars = max_ingest_chars
        self.query_max_chars = query_max_chars
        self.embed_endpoint = embed_endpoint
        self.embed_model = embed_model
        self.embed_api_key_env = embed_api_key_env
        self.rerank_endpoint = rerank_endpoint
        self.rerank_model = rerank_model
        self.rerank_mode = rerank_mode
        self.rerank_candidates = rerank_candidates
        self.length_penalty_mode = length_penalty_mode
        self.pack_format = pack_format
        self.compile_cache_entries = compile_cache_entries
        self.expand_neighbors = expand_neighbors
        self.trigger = trigger
        self.pressure_ratio = pressure_ratio
        self.token_estimator_mode = token_estimator
        self.gen_headroom_ratio = gen_headroom_ratio
        self.dynamic_tail = dynamic_tail
        self.spillover_chars = spillover_chars
        self.exclude_tail = exclude_tail
        self.bloat_gate = bloat_gate
        self.adaptive_budget = adaptive_budget
        self.reader_profile = reader_profile
        self.transparent_bypass = transparent_bypass
        self.sticky_epoch = sticky_epoch
        self.working_state_slots = working_state_slots
        self._td_factory = td_factory

        self.estimator = TokenEstimator(
            mode=token_estimator,
            upstream_host=upstream_host,
            upstream_port=upstream_port,
        )
        self.working_state = WorkingStateTracker()

        self.lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.log_cond = threading.Condition(self.log_lock)
        self.log_count = 0
        self.task_hash: str | None = None
        self.td: Any = None
        self.ingested_count = 0
        self.bypassed_turns = 0

        # Sticky-epoch state (A3a / A3b)
        self.epoch_compiled_text: str | None = None
        self.epoch_bridge_msgs: list[dict[str, Any]] | None = None
        self.epoch_terms: set[str] = set()
        self.epoch_tail_start: int = 0

    def gen_headroom_tokens(self) -> int:
        return max(0, int(self.ctx_size * self.gen_headroom_ratio))

    def observe_upstream_usage(self, sent_chars: int, actual_prompt_tokens: int) -> None:
        with self.lock:
            self.estimator.observe_actual(sent_chars, actual_prompt_tokens)

    def append_log(self, record: dict[str, Any]) -> None:
        line = json.dumps(record) + "\n"
        with self.log_cond:
            with open(self.log_path, "a", encoding="utf-8") as lf:
                lf.write(line)
                lf.flush()
            self.log_count += 1
            self.log_cond.notify_all()

    def wait_logs(self, expected_count: int, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        with self.log_cond:
            while self.log_count < expected_count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self.log_cond.wait(timeout=remaining)
            return True

    def reset_task(self, new_hash: str, first_msg_text: str) -> None:
        if self.td is not None:
            self.td.close()
        if self._td_factory is not None:
            self.td = self._td_factory(new_hash)
        else:
            if not self.binary:
                raise RuntimeError("--binary is required in thaladex mode")
            self.td = IsolatedThaladex(
                tag=new_hash,
                binary=self.binary,
                embed_endpoint=self.embed_endpoint,
                embed_model=self.embed_model,
                embed_api_key_env=self.embed_api_key_env,
                rerank_endpoint=self.rerank_endpoint,
                rerank_model=self.rerank_model,
                rerank_mode=self.rerank_mode,
                rerank_candidates=self.rerank_candidates,
                length_penalty_mode=self.length_penalty_mode,
                pack_format=self.pack_format,
                compile_cache_entries=self.compile_cache_entries,
                chunk_size=self.chunk_size,
                max_ingest_chars=self.max_ingest_chars,
                query_max_chars=self.query_max_chars,
                expand_neighbors=self.expand_neighbors,
                reader_profile=self.reader_profile,
            )
            self.td.start()
        self.task_hash = new_hash
        self.ingested_count = 1
        self.bypassed_turns = 0
        self.epoch_compiled_text = None
        self.epoch_bridge_msgs = None
        self.epoch_terms = set()
        self.epoch_tail_start = 0
        self.working_state.reset()
        self.td.add_episode("task-init", first_msg_text[:6000])

    def _select_tail(
        self,
        messages: list[dict[str, Any]],
        max_tail: int,
    ) -> list[dict[str, Any]]:
        """Select an assistant-aligned suffix leaving at least 1 earlier message after messages[0]."""
        n = len(messages)
        if n <= 3:
            return []
        effective_max = max_tail
        if (self.trigger == "pressure" or self.dynamic_tail) and n <= 1 + effective_max:
            # Allow early-turn compaction (e.g. m=5, 7, 9) by shrinking initial tail window
            # so at least 2 earlier messages after messages[0] can be archived into Thaladex.
            effective_max = max(2, n - 3)

        # Candidate start index in messages[2 .. n-2] (strictly > 1 so len(messages) > 1 + len(tail)).
        min_start = 2
        max_start = n - 2
        target_start = max(min_start, n - effective_max)

        # Preserve exact v2 alignment when possible: if target_start is not assistant, try target_start - 1
        # (extending tail by 1 if it still leaves >= 1 archived turn), else scan forward to next assistant.
        chosen_start: int | None = None
        if target_start <= max_start and messages[target_start].get("role") == "assistant":
            chosen_start = target_start
        elif target_start - 1 >= min_start and messages[target_start - 1].get("role") == "assistant":
            chosen_start = target_start - 1
        else:
            for idx in range(target_start + 1, max_start + 1):
                if messages[idx].get("role") == "assistant":
                    chosen_start = idx
                    break
            if chosen_start is None:
                for idx in range(target_start - 1, min_start - 1, -1):
                    if messages[idx].get("role") == "assistant":
                        chosen_start = idx
                        break

        if chosen_start is None:
            return []
        return [copy.deepcopy(m) for m in messages[chosen_start:]]

    def _apply_spillover_to_tail(self, tail: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        if not self.dynamic_tail or self.spillover_chars <= 0:
            return tail, 0
        spillovers = 0
        out: list[dict[str, Any]] = []
        for m in tail:
            role = m.get("role", "")
            content = m.get("content")
            if role in ("user", "tool") and isinstance(content, str) and len(content) > self.spillover_chars:
                nm = copy.deepcopy(m)
                nm["content"] = build_error_preserving_stub(content, self.spillover_chars)
                out.append(nm)
                spillovers += 1
            else:
                out.append(m)
        return out, spillovers

    def _shrink_tail_to_fit(
        self,
        first_msg: dict[str, Any],
        bridge_msgs: list[dict[str, Any]],
        tail: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Shrink active tail while strictly preserving assistant-first Jinja role alternation."""
        if not self.dynamic_tail:
            return tail
        headroom = self.gen_headroom_tokens()
        cur = list(tail)
        while len(cur) > 2:
            est = self.estimator.estimate_messages([first_msg] + bridge_msgs + cur)
            if est + headroom <= self.ctx_size:
                break
            # Find the earliest subsequent assistant-aligned suffix of length >= 2.
            next_assistant = None
            for idx in range(1, len(cur) - 1):
                if cur[idx].get("role") == "assistant":
                    next_assistant = idx
                    break
            if next_assistant is None:
                break
            cur = cur[next_assistant:]
        return cur

    def _build_bridge(self, compiled_text: str) -> list[dict[str, Any]]:
        bridge_a = {
            "role": "assistant",
            "content": '{"analysis":"Earlier turns archived in Thaladex workspace memory.","plan":"Continue from compiled workspace memory and recent turns.","commands":[]}',
        }
        bridge_u = {
            "role": "user",
            "content": f"## Relevant Earlier Workspace Memory (Thaladex Compiled)\n{compiled_text}\n\nProceed using this memory and the recent turns below.",
        }
        return [bridge_a, bridge_u]

    def process_messages(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not messages:
            return messages, {
                "mode": self.mode,
                "compacted": False,
                "thaladex_invoked": False,
                "thaladex_ingest_ms": 0.0,
                "thaladex_compile_ms": 0.0,
                "bloat_turn": False,
                "spillovers": 0,
                "epoch_reused": False,
                "freshness_supplement": False,
                "bypassed": False,
                "bypassed_turns": self.bypassed_turns,
            }

        first_txt = msg_text(messages[0])
        h = hashlib.sha256(first_txt.encode("utf-8")).hexdigest()[:16]
        ingest_ms = 0.0
        compile_ms = 0.0
        comp_meta: dict[str, Any] = {}
        compacted = False
        invoked = False
        spillovers = 0
        epoch_reused = False
        freshness_supplement = False
        bypassed = False
        effective_budget = self.compile_budget
        out_msgs = messages

        est_full = self.estimator.estimate_messages(messages)
        headroom = self.gen_headroom_tokens()

        if self.mode == "thaladex":
            with self.lock:
                if self.task_hash != h or len(messages) <= 2 or self.td is None:
                    self.reset_task(h, first_txt)
                    if self.working_state_slots:
                        self.working_state.ingest_message(messages[0])
                for idx in range(self.ingested_count, len(messages)):
                    m = messages[idx]
                    role = m.get("role", "unknown")
                    ingest_ms += self.td.add_episode(f"msg-{idx}-{role}", f"[{role}] {msg_text(m)}")
                    if self.working_state_slots:
                        self.working_state.ingest_message(m)
                self.ingested_count = len(messages)

                if self.working_state_slots and self.working_state.consume_dirty():
                    ws_text = self.working_state.render()
                    if ws_text:
                        ingest_ms += self.td.set_memory_block("task", "working_state", ws_text)

                # Determine whether compaction should trigger (A1a) or transparently bypass (A2c).
                if self.trigger == "pressure":
                    pressure_limit = int(self.ctx_size * self.pressure_ratio)
                    should_trigger = len(messages) > 3 and (
                        est_full > pressure_limit or (est_full + headroom) > self.ctx_size
                    )
                else:
                    should_trigger = len(messages) > 1 + self.tail_msgs

                # Transparent bypass (A2c): skip compaction when full chat + headroom fits cleanly.
                if self.transparent_bypass and (est_full + headroom) <= self.ctx_size:
                    if self.trigger != "pressure" or est_full <= int(self.ctx_size * self.pressure_ratio):
                        should_trigger = False
                        bypassed = True
                        self.bypassed_turns += 1

                # If sticky epoch is already active, keep reusing it on subsequent turns even
                # if current message count fluctuates, unless transparent bypass fired.
                if not should_trigger and self.sticky_epoch != "off" and self.epoch_bridge_msgs is not None and not bypassed:
                    should_trigger = len(messages) > 1 + self.tail_msgs

                if should_trigger:
                    tail = self._select_tail(messages, self.tail_msgs)
                    # Strictly enforce assistant-first tail after [messages[0], bridge_a, bridge_u]
                    # so Gemma 4 / Qwen Jinja chat templates never hit consecutive user-role 400s.
                    valid_boundary = (
                        len(messages) > 1 + len(tail)
                        and len(tail) >= 2
                        and tail[0].get("role") == "assistant"
                    )
                    if valid_boundary:
                        tail, spillovers = self._apply_spillover_to_tail(tail)

                        # Compute adaptive compile budget (A2c) when enabled.
                        if self.adaptive_budget:
                            sys_tail_tokens = self.estimator.estimate_messages([messages[0]] + tail)
                            slack = self.ctx_size - headroom - sys_tail_tokens - 120
                            effective_budget = max(300, min(1600, slack))

                        last_user_txt = msg_text(messages[-1])
                        query = f"{first_txt[-1200:]}\nLatest terminal state:\n{last_user_txt[-1000:]}"

                        # Sticky epoch reuse check (A3a / A3b).
                        can_reuse_epoch = (
                            self.sticky_epoch != "off"
                            and self.epoch_bridge_msgs is not None
                            and self.epoch_compiled_text is not None
                        )
                        if can_reuse_epoch:
                            # Keep growing tail from epoch boundary when possible so KV prefix stays frozen.
                            epoch_tail = [copy.deepcopy(m) for m in messages[self.epoch_tail_start :]]
                            if len(epoch_tail) >= 2:
                                epoch_tail, ep_spills = self._apply_spillover_to_tail(epoch_tail)
                                est_with_epoch = self.estimator.estimate_messages(
                                    [messages[0]] + self.epoch_bridge_msgs + epoch_tail
                                )
                                if est_with_epoch + headroom <= self.ctx_size:
                                    tail = epoch_tail
                                    spillovers = ep_spills
                                else:
                                    # Pressure exceeded with frozen epoch + growing tail -> refresh epoch!
                                    can_reuse_epoch = False
                            else:
                                can_reuse_epoch = False

                        if can_reuse_epoch and self.epoch_bridge_msgs is not None:
                            bridge = self.epoch_bridge_msgs
                            epoch_reused = True
                            # A3b: freshness_guarded appends a compact tail-side supplement on
                            # new error signals or novel salient entities WITHOUT mutating the frozen prefix.
                            if self.sticky_epoch == "freshness_guarded":
                                novel_terms = extract_salient_terms(last_user_txt) - self.epoch_terms
                                needs_fresh = detect_error_signal(last_user_txt) or len(novel_terms) >= 2
                                if needs_fresh:
                                    supp_budget = max(200, min(350, effective_budget // 3))
                                    excl = [msg_text(m) for m in tail] if self.exclude_tail else []
                                    if self.epoch_compiled_text:
                                        excl.append(self.epoch_compiled_text)
                                    supp_text, supp_meta, supp_ms = self.td.compile(
                                        query,
                                        token_budget=supp_budget,
                                        exclude_texts=excl or None,
                                        include_core_blocks=self.working_state_slots,
                                        max_core_block_tokens=DEFAULT_WORKING_STATE_MAX_TOKENS
                                        if self.working_state_slots
                                        else None,
                                    )
                                    compile_ms += supp_ms
                                    comp_meta = supp_meta
                                    invoked = True
                                    if supp_text:
                                        freshness_supplement = True
                                        # Append tail-side note to the latest message so prefix [0, bridge_a, bridge_u] is 100% frozen.
                                        tail_copy = copy.deepcopy(tail)
                                        last_m = tail_copy[-1]
                                        cur_c = msg_text(last_m)
                                        last_m["content"] = (
                                            f"{cur_c}\n\n[Supplemental Memory Refresh]\n{supp_text}"
                                        )
                                        tail = tail_copy
                                        self.epoch_terms.update(extract_salient_terms(supp_text))
                            tail = self._shrink_tail_to_fit(messages[0], bridge, tail)
                            cand_msgs = [messages[0]] + bridge + tail
                        else:
                            # Fresh compile (default v2 or new sticky epoch).
                            excl_texts = [msg_text(m) for m in tail] if self.exclude_tail else None
                            compiled_text, comp_meta, compile_ms = self.td.compile(
                                query,
                                token_budget=effective_budget,
                                exclude_texts=excl_texts,
                                include_core_blocks=self.working_state_slots,
                                max_core_block_tokens=DEFAULT_WORKING_STATE_MAX_TOKENS
                                if self.working_state_slots
                                else None,
                            )
                            invoked = True
                            if compiled_text:
                                bridge = self._build_bridge(compiled_text)
                                tail = self._shrink_tail_to_fit(messages[0], bridge, tail)
                                cand_msgs = [messages[0]] + bridge + tail
                                if self.sticky_epoch != "off":
                                    self.epoch_compiled_text = compiled_text
                                    self.epoch_bridge_msgs = copy.deepcopy(bridge)
                                    self.epoch_terms = extract_salient_terms(compiled_text)
                                    self.epoch_tail_start = max(1, len(messages) - len(tail))
                            else:
                                cand_msgs = messages

                        # A2b: Anti-bloat gate evaluation.
                        if cand_msgs is not messages:
                            chars_orig = sum(len(msg_text(m)) for m in messages)
                            chars_cand = sum(len(msg_text(m)) for m in cand_msgs)
                            ratio = chars_orig / max(1, chars_cand)
                            est_cand = self.estimator.estimate_messages(cand_msgs)

                            if self.bloat_gate == "strict_115" and ratio < 1.15:
                                # Drop compiled bridge when compression ratio < 1.15x.
                                if est_full + headroom <= self.ctx_size:
                                    out_msgs = messages
                                else:
                                    out_msgs = [messages[0]] + tail
                                    compacted = True
                            elif self.bloat_gate == "capacity_aware":
                                # Allow non-duplicate compiled evidence whenever total prompt + headroom fits ctx_size.
                                if est_cand + headroom <= self.ctx_size:
                                    out_msgs = cand_msgs
                                    compacted = True
                                else:
                                    # Too large for ctx_size: drop bridge to keep prompt safely inside ctx_size.
                                    out_msgs = [messages[0]] + self._shrink_tail_to_fit(messages[0], [], tail)
                                    compacted = True
                            else:
                                # "none": exact v2 behavior.
                                out_msgs = cand_msgs
                                compacted = True

                if not compacted and self.dynamic_tail and self.spillover_chars > 0 and len(messages) >= 2:
                    spilled_tail, early_spills = self._apply_spillover_to_tail(messages[1:])
                    if early_spills > 0:
                        out_msgs = [messages[0]] + spilled_tail
                        spillovers += early_spills

        chars_in = sum(len(msg_text(m)) for m in messages)
        chars_out = sum(len(msg_text(m)) for m in out_msgs)
        corpus_est = int(comp_meta.get("corpus_tokens_est") or 0)
        comp_used = int(comp_meta.get("tokens_used") or 0)
        saved_est = max(0, corpus_est - comp_used) if invoked and corpus_est > 0 else 0
        bloat_turn = bool(compacted and chars_out > chars_in)

        info: dict[str, Any] = {
            "mode": self.mode,
            "binary": self.binary,
            "task_hash": h,
            "msg_count_in": len(messages),
            "msg_count_out": len(out_msgs),
            "chars_in": chars_in,
            "chars_out": chars_out,
            "est_prompt_tokens": self.estimator.estimate_messages(out_msgs),
            "effective_compile_budget": effective_budget,
            "compression_ratio": round(chars_in / max(1, chars_out), 3),
            "compacted": compacted,
            "bloat_turn": bloat_turn,
            "spillovers": spillovers,
            "epoch_reused": epoch_reused,
            "freshness_supplement": freshness_supplement,
            "bypassed": bypassed,
            "bypassed_turns": self.bypassed_turns,
            "thaladex_invoked": invoked,
            "thaladex_ingest_ms": round(ingest_ms, 2),
            "thaladex_compile_ms": round(compile_ms, 2),
            "corpus_tokens_est": corpus_est,
            "compiled_tokens_used": comp_used,
            "corpus_tokens_saved": saved_est,
            "tokens_saved_pct": comp_meta.get("tokens_saved_pct"),
            "ctx_size": self.ctx_size,
            "toggles": {
                "tail_msgs": self.tail_msgs,
                "compile_budget": self.compile_budget,
                "chunk_size": self.chunk_size,
                "expand_neighbors": self.expand_neighbors,
                "rerank_enabled": bool(self.rerank_endpoint and self.rerank_model and self.rerank_mode not in ("off", "rust_heuristic")),
                "rerank_mode": self.rerank_mode,
                "rerank_candidates": self.rerank_candidates,
                "length_penalty_mode": self.length_penalty_mode,
                "pack_format": self.pack_format,
                "compile_cache_entries": self.compile_cache_entries,
                "trigger": self.trigger,
                "pressure_ratio": self.pressure_ratio,
                "token_estimator": self.token_estimator_mode,
                "gen_headroom_ratio": self.gen_headroom_ratio,
                "dynamic_tail": self.dynamic_tail,
                "spillover_chars": self.spillover_chars,
                "exclude_tail": self.exclude_tail,
                "bloat_gate": self.bloat_gate,
                "adaptive_budget": self.adaptive_budget,
                "reader_profile": self.reader_profile,
                "transparent_bypass": self.transparent_bypass,
                "sticky_epoch": self.sticky_epoch,
                "working_state_slots": self.working_state_slots,
            },
        }
        return out_msgs, info

    def shutdown(self) -> None:
        with self.lock:
            if self.td is not None:
                self.td.close()
                self.td = None


def make_handler(state: ProxyState, up_host: str, up_port: int):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _forward(
            self,
            method: str,
            path: str,
            body: bytes | None,
            req_headers: dict[str, str],
            capture: bool = False,
        ) -> tuple[int, bool, bytes, float, float]:
            conn = http.client.HTTPConnection(up_host, up_port, timeout=600)
            t_req = time.perf_counter()
            first_byte_ms = 0.0
            status = 0
            is_sse = False
            captured = bytearray()
            try:
                fwd_headers: dict[str, str] = {}
                for k, v in req_headers.items():
                    lk = k.lower()
                    if lk in ("host", "content-length", "connection", "transfer-encoding"):
                        continue
                    fwd_headers[k] = v
                if body is not None:
                    fwd_headers["Content-Length"] = str(len(body))
                conn.request(method, path, body=body, headers=fwd_headers)
                resp = conn.getresponse()
                status = resp.status
                is_sse = "text/event-stream" in (resp.getheader("Content-Type") or "").lower()
                self.send_response(resp.status, resp.reason)
                if is_sse:
                    for k, v in resp.getheaders():
                        if k.lower() in ("transfer-encoding", "connection", "content-length"):
                            continue
                        self.send_header(k, v)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        if first_byte_ms == 0.0:
                            first_byte_ms = (time.perf_counter() - t_req) * 1000.0
                        if capture:
                            captured.extend(chunk)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    data = resp.read()
                    first_byte_ms = (time.perf_counter() - t_req) * 1000.0
                    if capture:
                        captured.extend(data)
                    for k, v in resp.getheaders():
                        if k.lower() in ("transfer-encoding", "connection", "content-length"):
                            continue
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(data)
                    self.wfile.flush()
            finally:
                conn.close()
            total_ms = (time.perf_counter() - t_req) * 1000.0
            return status, is_sse, bytes(captured), first_byte_ms, total_ms

        def do_GET(self) -> None:
            self._forward("GET", self.path, None, dict(self.headers), capture=False)

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(clen) if clen > 0 else b""
            if self.path.rstrip("/") == "/v1/chat/completions" and raw_body:
                t_e2e_start = time.perf_counter()
                payload = json.loads(raw_body.decode("utf-8"))
                msgs = payload.get("messages", [])
                new_msgs, info = state.process_messages(msgs)
                proxy_overhead_ms = (time.perf_counter() - t_e2e_start) * 1000.0

                # Passthrough byte-for-byte parity when payload is unmodified.
                mutated = new_msgs is not msgs
                if mutated:
                    payload["messages"] = new_msgs
                if state.disable_thinking:
                    ctk = payload.get("chat_template_kwargs")
                    if not isinstance(ctk, dict):
                        ctk = {}
                    if "enable_thinking" not in ctk:
                        ctk["enable_thinking"] = False
                        payload["chat_template_kwargs"] = ctk
                        mutated = True
                if payload.get("stream") and state.mode != "passthrough":
                    so = payload.get("stream_options")
                    if not isinstance(so, dict):
                        so = {}
                    if not so.get("include_usage"):
                        so["include_usage"] = True
                        payload["stream_options"] = so
                        mutated = True

                mod_body = json.dumps(payload).encode("utf-8") if mutated else raw_body
                status, is_sse, captured, fb_ms, total_ms = self._forward(
                    "POST", self.path, mod_body, dict(self.headers), capture=True
                )
                rm = extract_metrics_from_response(captured, is_sse)
                if status == 200 and rm["prompt_tokens"] > 0:
                    state.observe_upstream_usage(int(info.get("chars_out") or 0), int(rm["prompt_tokens"]))
                info.update(rm)
                info["http_status"] = status
                info["client_first_byte_ms"] = round(fb_ms, 1)
                gpu_prompt_ms = rm["prompt_ms"] if rm["prompt_ms"] > 0 else fb_ms
                info["gpu_prompt_ms"] = round(rm["prompt_ms"], 1)
                info["ttft_ms"] = round(gpu_prompt_ms, 1)
                info["proxy_overhead_ms"] = round(proxy_overhead_ms, 1)
                info["e2e_ttft_ms"] = round(proxy_overhead_ms + fb_ms, 1)
                info["upstream_ms"] = round(total_ms, 1)
                info["ctx_util_pct"] = round((rm["prompt_tokens"] / max(1, state.ctx_size)) * 100.0, 2)
                failure_class = classify_failure(
                    status, rm.get("finish_reason"), rm.get("error_text"), int(rm["prompt_tokens"]), state.ctx_size
                )
                info["failure_class"] = failure_class
                info["overflow_or_oom"] = failure_class in ("context_overflow", "gpu_oom")
                info["ts"] = time.time()
                state.append_log(info)
            else:
                self._forward("POST", self.path, raw_body, dict(self.headers), capture=False)

    return Handler


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Thaladex v0.5 transparent OpenAI proxy (v3) with configurable binary, telemetry, and isolated Wave 2 ablation toggles."
    )
    ap.add_argument("--mode", choices=["thaladex", "passthrough"], default="thaladex")
    ap.add_argument(
        "--binary",
        default=None,
        help="Path to thaladex-memory binary (required when --mode thaladex; no hardcoded system binary).",
    )
    ap.add_argument("--listen-port", type=int, default=18083)
    ap.add_argument("--upstream-port", type=int, default=18082)
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--log-path", required=True)

    # Core v2 defaults
    ap.add_argument("--tail-msgs", type=int, default=DEFAULT_TAIL_MSGS)
    ap.add_argument("--compile-budget", type=int, default=DEFAULT_COMPILE_BUDGET)
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    ap.add_argument("--max-ingest-chars", type=int, default=DEFAULT_MAX_INGEST_CHARS)
    ap.add_argument("--query-max-chars", type=int, default=DEFAULT_QUERY_MAX_CHARS)
    ap.add_argument("--embed-endpoint", default=DEFAULT_EMBED_ENDPOINT)
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    ap.add_argument("--embed-api-key-env", default=None, help="Env var name holding bearer token for --embed-endpoint.")
    ap.add_argument("--rerank-endpoint", default=DEFAULT_RERANK_ENDPOINT)
    ap.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    ap.add_argument("--no-rerank", action="store_true", help="Disable Stage-2 reranking (default: enabled, matching v2).")
    ap.add_argument("--no-expand-neighbors", action="store_true", help="Disable neighbor expansion (default: enabled, matching v2).")

    # Wave 2 per-ablation toggles (all default to exact v2 behavior)
    ap.add_argument("--trigger", choices=["turn", "pressure"], default="turn", help="A1a compaction trigger mode.")
    ap.add_argument("--pressure-ratio", type=float, default=DEFAULT_PRESSURE_RATIO, help="A1a prompt pressure trigger ratio.")
    ap.add_argument("--token-estimator", choices=["heuristic", "tokenize", "ema"], default="heuristic", help="A1b prompt token estimator.")
    ap.add_argument("--gen-headroom-ratio", type=float, default=DEFAULT_GEN_HEADROOM_RATIO, help="A1b generation headroom ratio.")
    ap.add_argument("--dynamic-tail", action="store_true", help="A1c shrink active tail dynamically and spill oversized tool outputs.")
    ap.add_argument("--spillover-chars", type=int, default=DEFAULT_SPILLOVER_CHARS, help="A1c spillover char threshold for tail tool/user outputs.")
    ap.add_argument(
        "--exclude-tail",
        "--exclude-active-tail",
        dest="exclude_tail",
        action="store_true",
        help="A2a pass active-tail texts to Thaladex CompileRequest.exclude_texts.",
    )
    ap.add_argument("--bloat-gate", choices=["none", "strict_115", "capacity_aware"], default="none", help="A2b anti-bloat gate mode.")
    ap.add_argument("--adaptive-budget", action="store_true", help="A2c scale compile token budget to available slack (300..1600).")
    ap.add_argument("--reader-profile", choices=["standard", "small", "thinking", "auto"], default="standard", help="A2c Thaladex reader profile.")
    ap.add_argument("--transparent-bypass", action="store_true", help="A2c skip compaction when full chat + headroom fits ctx_size.")
    ap.add_argument("--sticky-epoch", choices=["off", "pure", "freshness_guarded"], default="off", help="A3a/A3b frozen prefix epoch mode.")
    ap.add_argument("--working-state-slots", action="store_true", help="A4 pin deterministic 0-LLM working-state memory_blocks (<=500 tok).")
    ap.add_argument("--compile-cache-entries", type=int, default=0, help="A5a Thaladex store_gen compile LRU cache entries (0=disabled).")
    ap.add_argument("--rerank-mode", choices=["off", "rust_heuristic", "external", "combined"], default=None, help="A5b/A7a Stage-2 rerank mode.")
    ap.add_argument("--rerank-candidates", type=int, default=None, help="A5b Stage-2 rerank candidate cap.")
    ap.add_argument("--length-penalty-mode", choices=["current_v04", "legacy_v032", "intent_gated"], default=None, help="A6 length penalty mode.")
    ap.add_argument("--pack-format", choices=["compact", "markdown"], default=None, help="A6 context pack format.")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.mode == "thaladex":
        if not args.binary:
            ap.error("--binary is required when --mode thaladex")
        if not Path(args.binary).is_file():
            ap.error(f"--binary path does not exist: {args.binary}")

    log_path = Path(args.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rerank_mode = "off" if args.no_rerank and args.rerank_mode is None else args.rerank_mode
    state = ProxyState(
        mode=args.mode,
        ctx_size=args.ctx_size,
        disable_thinking=args.disable_thinking,
        log_path=log_path,
        binary=args.binary,
        tail_msgs=args.tail_msgs,
        compile_budget=args.compile_budget,
        chunk_size=args.chunk_size,
        max_ingest_chars=args.max_ingest_chars,
        query_max_chars=args.query_max_chars,
        embed_endpoint=args.embed_endpoint,
        embed_model=args.embed_model,
        embed_api_key_env=args.embed_api_key_env,
        rerank_endpoint=None if args.no_rerank else args.rerank_endpoint,
        rerank_model=None if args.no_rerank else args.rerank_model,
        rerank_mode=rerank_mode,
        rerank_candidates=args.rerank_candidates,
        length_penalty_mode=args.length_penalty_mode,
        pack_format=args.pack_format,
        compile_cache_entries=args.compile_cache_entries,
        expand_neighbors=not args.no_expand_neighbors,
        trigger=args.trigger,
        pressure_ratio=args.pressure_ratio,
        token_estimator=args.token_estimator,
        gen_headroom_ratio=args.gen_headroom_ratio,
        dynamic_tail=args.dynamic_tail,
        spillover_chars=args.spillover_chars,
        exclude_tail=args.exclude_tail,
        bloat_gate=args.bloat_gate,
        adaptive_budget=args.adaptive_budget,
        reader_profile=args.reader_profile,
        transparent_bypass=args.transparent_bypass,
        sticky_epoch=args.sticky_epoch,
        working_state_slots=args.working_state_slots,
        upstream_host="127.0.0.1",
        upstream_port=args.upstream_port,
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.listen_port), make_handler(state, "127.0.0.1", args.upstream_port))
    server.daemon_threads = True

    def handle_sig(signum: int, frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)
    print(
        f"PROXY_V3_LISTENING mode={args.mode} binary={args.binary} "
        f"127.0.0.1:{args.listen_port} -> 127.0.0.1:{args.upstream_port} ctx={args.ctx_size} "
        f"trigger={args.trigger} est={args.token_estimator} epoch={args.sticky_epoch}",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        state.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
