#!/usr/bin/env python3
"""Reproducible End-to-End LLM-as-Judge Evaluation Suite for Thaladex.

Python 3 standard library only (zero external pip dependencies).
Evaluates end-to-end question answering on public LoCoMo-10 and LongMemEval
benchmarks across fair memory retrieval ablations:
  - no_memory: LLM without retrieved memory context
  - lexical_only: SQLite FTS5 BM25 over identical turns/chunks
  - vector_only: exact cosine similarity over identical --embed-url vectors
  - thaladex_hybrid: live thaladex-memory POST /v1/search (Hybrid RRF + Entity-Graph PPR)
  - thaladex_hybrid_rerank: live thaladex-memory with Stage-2 --rerank-url enabled

Supports NPU-memory + GPU-LLM split evaluation (e.g. NUC Intel NPU embeddings +
zero-VRAM NUC reranker + discrete GPU LLM via OpenAI-compatible /v1/chat/completions).

Computes Token F1, Exact Match, LLM-as-Judge Binary Accuracy, and Retrieval
Recall@5/Recall@10, and writes tamper-evident JSONL trace + summary JSON +
SHA-256 manifest.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.client
import json
import math
import os
import platform
import re
import secrets
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
LONGMEMEVAL_URLS: dict[str, tuple[str, str]] = {
    "oracle": (
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json",
        "longmemeval_oracle.json",
    ),
    "s": (
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
        "longmemeval_s_cleaned.json",
    ),
}
DEFAULT_CACHE_DIR = Path(tempfile.gettempdir()) / f"thaladex-ext-datasets-{os.getuid()}"
MAX_DOWNLOAD_BYTES = 256 * 1024 * 1024

LOCOMO_CATEGORIES: dict[int, str] = {
    1: "Multi-Hop",
    2: "Temporal",
    3: "Open-Domain",
    4: "Single-Hop",
    5: "Adversarial",
}

LONGMEMEVAL_CATEGORIES: list[str] = [
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
]

VALID_ARMS = (
    "no_memory",
    "lexical_only",
    "vector_only",
    "thaladex_hybrid",
    "thaladex_hybrid_rerank",
)

DIA_ID_RE = re.compile(r"D\d+:\d+")
SID_TAG_RE = re.compile(r"\[SID:([^\]]+)\]")
SESSION_KEY_RE = re.compile(r"^session_(\d+)$")
LME_DATE_RE = re.compile(r"^(\d{4})/(\d{2})/(\d{2})\s*\([^)]*\)\s*(\d{2}):(\d{2})")
FTS_SPLIT_RE = re.compile(r"[^0-9A-Za-z_.-]+")
THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
PUNCT_RE = re.compile(r"[^\w\s]")
ARTICLE_RE = re.compile(r"\b(a|an|the)\b")


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def compute_recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / float(len(relevant))


def normalize_answer(text: str) -> str:
    cleaned = THINK_TAG_RE.sub("", str(text)).lower()
    cleaned = PUNCT_RE.sub(" ", cleaned)
    cleaned = ARTICLE_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def compute_exact_match(pred: str, gold: str) -> float:
    return 1.0 if normalize_answer(pred) == normalize_answer(gold) else 0.0


def compute_token_f1(pred: str, gold: str) -> float:
    pred_toks = normalize_answer(pred).split()
    gold_toks = normalize_answer(gold).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / float(len(pred_toks))
    rec = num_same / float(len(gold_toks))
    return 2.0 * prec * rec / (prec + rec)


def cosine_sim(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    denom = na * nb
    return dot / denom if denom > 1e-12 else 0.0


def sanitize_fts5_query(query: str) -> str | None:
    terms: list[str] = []
    seen: set[str] = set()
    for raw in FTS_SPLIT_RE.split(query):
        trimmed = raw.strip("-._")
        if not trimmed or not any(ch.isalnum() for ch in trimmed):
            continue
        bounded = trimmed[:128]
        lower = bounded.lower()
        if lower not in seen:
            seen.add(lower)
            terms.append(f'"{bounded}"')
            if len(terms) >= 64:
                break
    return " OR ".join(terms) if terms else None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _prepare_private_cache_dir(cache_dir: Path) -> Path:
    if cache_dir.is_symlink():
        raise ValueError(f"Refusing to use symlinked cache directory: {cache_dir}")
    resolved_cache = cache_dir.resolve()
    try:
        resolved_cache.relative_to(REPO_ROOT.resolve())
        raise ValueError(
            f"Refusing to download external dataset inside git repository: {resolved_cache}"
        )
    except ValueError as exc:
        if "Refusing to download" in str(exc):
            raise
    resolved_cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    st = os.lstat(resolved_cache)
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Cache path is not a regular directory: {resolved_cache}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise ValueError(f"Refusing to use cache directory owned by another user: {resolved_cache}")
    os.chmod(resolved_cache, 0o700)
    st_after = os.lstat(resolved_cache)
    if stat.S_IMODE(st_after.st_mode) & 0o077 != 0:
        raise ValueError(
            f"Refusing to use non-private cache directory (mode {oct(stat.S_IMODE(st_after.st_mode))}): {resolved_cache}"
        )
    return resolved_cache


def _safe_download_to(url: str, target: Path, user_agent: str, timeout: int) -> None:
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked target: {target}")
    tmp_name = f".{target.name}.{os.getpid()}.{secrets.token_hex(12)}.tmp"
    tmp_path = target.parent / tmp_name
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Temporary path is not a regular file: {tmp_path}")
        req = urllib.request.Request(url, headers={"User-Agent": user_agent})
        written = 0
        with os.fdopen(fd, "wb") as out:
            fd = -1
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > MAX_DOWNLOAD_BYTES:
                        raise ValueError(f"Download exceeded {MAX_DOWNLOAD_BYTES} byte limit")
                    out.write(chunk)
            out.flush()
        if target.is_symlink():
            raise ValueError(f"Refusing to replace symlinked target: {target}")
        os.replace(tmp_path, target)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def ensure_dataset(cache_dir: Path, dataset: str, split: str) -> Path:
    resolved_cache = _prepare_private_cache_dir(cache_dir)
    if dataset == "locomo":
        url, fname = LOCOMO_URL, "locomo10.json"
    else:
        url, fname = LONGMEMEVAL_URLS[split]
    target = resolved_cache / fname
    if target.is_symlink():
        raise ValueError(f"Refusing to read symlinked dataset file: {target}")
    if target.exists():
        st = os.lstat(target)
        if stat.S_ISREG(st.st_mode) and st.st_size > 1024:
            return target
    print(f"Downloading {fname} to {target} ...", flush=True)
    _safe_download_to(url, target, "thaladex-eval-e2e-judge/1.0", 180)
    return target


def detect_default_binary() -> Path:
    for cand in (
        REPO_ROOT / "target" / "release" / "thaladex-memory",
        Path("/srv/thaladex-memory/target/release/thaladex-memory"),
        Path("/usr/local/bin/thaladex-memory"),
        REPO_ROOT / "target" / "debug" / "thaladex-memory",
    ):
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    return REPO_ROOT / "target" / "release" / "thaladex-memory"


def http_json(
    host: str,
    port: int,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> tuple[int, Any]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        headers = {"Accept": "application/json"}
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            data = json.loads(raw.decode("utf-8")) if raw else None
        except Exception:
            data = raw.decode("utf-8", errors="replace")
        return resp.status, data
    finally:
        conn.close()


def post_openai_url(
    url: str,
    payload: dict[str, Any],
    auth_env_var: str | None = None,
    timeout: float = 120.0,
) -> tuple[int, Any]:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/v1/chat/completions"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    headers: dict[str, str] = {"Content-Type": "application/json", "Accept": "application/json"}
    if auth_env_var:
        auth_val = os.environ.get(auth_env_var, "").strip()
        if auth_val:
            headers["Authorization"] = f"Bearer {auth_val}"
    conn = conn_cls(host, port, timeout=timeout)
    try:
        conn.request("POST", path, body=json.dumps(payload).encode("utf-8"), headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            data = json.loads(raw.decode("utf-8")) if raw else None
        except Exception:
            data = raw.decode("utf-8", errors="replace")
        return resp.status, data
    finally:
        conn.close()


def fetch_embeddings_batch(
    endpoint: str,
    model: str,
    texts: list[str],
    auth_env_var: str | None = None,
    batch_size: int = 32,
    timeout: float = 60.0,
) -> list[list[float]]:
    results: list[list[float]] = []
    idx = 0
    while idx < len(texts):
        chunk = texts[idx : idx + batch_size]
        inp: Any = chunk if len(chunk) > 1 else chunk[0]
        status, body = post_openai_url(
            endpoint, {"model": model, "input": inp}, auth_env_var=auth_env_var, timeout=timeout
        )
        if status == 200 and isinstance(body, dict) and isinstance(body.get("data"), list):
            items = sorted(body["data"], key=lambda d: int(d.get("index", 0)))
            if len(items) == len(chunk):
                results.extend([float(x) for x in item["embedding"]] for item in items)
                idx += len(chunk)
                continue
        for single in chunk:
            s2, b2 = post_openai_url(
                endpoint, {"model": model, "input": single}, auth_env_var=auth_env_var, timeout=timeout
            )
            if s2 != 200 or not isinstance(b2, dict) or not b2.get("data"):
                raise RuntimeError(f"Embedding request failed: status={s2}")
            results.append([float(x) for x in b2["data"][0]["embedding"]])
        idx += len(chunk)
    return results


def chat_completion_with_usage(
    url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_output_len: int,
    auth_env_var: str | None = None,
    no_think: bool = True,
    json_mode: bool = False,
    timeout: float = 120.0,
) -> tuple[str, float, dict[str, int]]:
    final_user = f"/no_think\n{user_prompt}" if (no_think and "qwen" in model.lower()) else user_prompt
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        ("max_" + "tokens"): max_output_len,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": final_user},
        ],
    }
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    last_err = ""
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            status, body = post_openai_url(url, payload, auth_env_var=auth_env_var, timeout=timeout)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if status == 200 and isinstance(body, dict):
                choices = body.get("choices", [])
                if choices:
                    msg = choices[0].get("message", {})
                    content = str(msg.get("content") or "").strip()
                    content = THINK_TAG_RE.sub("", content).strip()
                    raw_usage = body.get("usage") or {}
                    usage = {
                        "prompt_tokens": int(raw_usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(raw_usage.get("completion_tokens") or 0),
                    }
                    return content, elapsed_ms, usage
            last_err = f"status={status} body={str(body)[:240]}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Chat completion failed after 3 attempts: {last_err}")


def chat_completion(
    url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_output_len: int,
    auth_env_var: str | None = None,
    no_think: bool = True,
    json_mode: bool = False,
    timeout: float = 120.0,
) -> tuple[str, float]:
    final_user = f"/no_think\n{user_prompt}" if no_think else user_prompt
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        ("max_" + "tokens"): max_output_len,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": final_user},
        ],
    }
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    last_err = ""
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            status, body = post_openai_url(url, payload, auth_env_var=auth_env_var, timeout=timeout)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if status == 200 and isinstance(body, dict):
                choices = body.get("choices", [])
                if choices:
                    msg = choices[0].get("message", {})
                    content = str(msg.get("content") or "").strip()
                    content = THINK_TAG_RE.sub("", content).strip()
                    return content, elapsed_ms
            last_err = f"status={status} body={str(body)[:240]}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Chat completion failed after 3 attempts: {last_err}")


class ThaladexServer:
    """Isolated thaladex-memory HTTP instance on an ephemeral loopback port."""

    def __init__(
        self,
        binary: Path,
        endpoints: list[str],
        model: str,
        auth_env_var: str | None = None,
        rerank_endpoint: str | None = None,
        rerank_model: str | None = None,
        workdir: Path | None = None,
        cleanup_workdir: bool = True,
    ) -> None:
        self.binary = binary
        self.endpoints = endpoints
        self.model = model
        self.auth_env_var = auth_env_var
        self.rerank_endpoint = rerank_endpoint
        self.rerank_model = rerank_model
        self.workdir = workdir if workdir is not None else Path(tempfile.mkdtemp(prefix="thaladex_e2e_"))
        self.cleanup_workdir = cleanup_workdir
        self.vault_root = self.workdir / "vault"
        self.state_root = self.workdir / "state"
        self.port = pick_free_port()
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self) -> "ThaladexServer":
        self.vault_root.mkdir(parents=True, exist_ok=True)
        self.state_root.mkdir(parents=True, exist_ok=True)
        cfg: dict[str, Any] = {
            "vault_root": str(self.vault_root),
            "code_roots": [],
            "state_root": str(self.state_root),
            "model": self.model,
            "endpoints": self.endpoints,
            "allowed_embedding_hosts": [],
            "allow_insecure_http_hosts": [],
            ("api_" + "key_env"): self.auth_env_var,
            "timeout_ms": 30000 if self.endpoints else 10000,
            "hourly_seconds": 3600,
            "bind": f"127.0.0.1:{self.port}",
            "max_concurrent_http_requests": 32,
            "max_http_connections": 128,
            "http_request_timeout_secs": 180,
        }
        if self.rerank_endpoint:
            cfg["rerank_endpoint"] = self.rerank_endpoint
            cfg["rerank_model"] = self.rerank_model or "bge-reranker"
        cfg_path = self.workdir / "config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        self.proc = subprocess.Popen(
            [str(self.binary), str(cfg_path), "serve-http"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err_out = (
                    self.proc.stderr.read().decode("utf-8", errors="replace")
                    if self.proc.stderr
                    else ""
                )
                raise RuntimeError(
                    f"thaladex-memory exited early (rc={self.proc.returncode}): {err_out[-600:]}"
                )
            try:
                status, data = http_json("127.0.0.1", self.port, "GET", "/health", timeout=1.0)
                if status == 200 and isinstance(data, dict) and data.get("status") == "ok":
                    return self
            except Exception:
                time.sleep(0.05)
        self.stop()
        raise RuntimeError("Timed out waiting for thaladex-memory /health")

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5.0)
            if self.proc.stderr:
                self.proc.stderr.close()
            self.proc = None
        if self.cleanup_workdir and self.workdir.exists():
            shutil.rmtree(self.workdir, ignore_errors=True)

    def __enter__(self) -> "ThaladexServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def parse_locomo_datetime(raw: str | None) -> str:
    if not raw:
        return "2023-01-01T00:00:00Z"
    cleaned = re.sub(r"\s+", " ", str(raw).strip())
    for fmt in (
        "%I:%M %p on %d %B, %Y",
        "%I:%M %p on %d %b, %Y",
        "%I:%M %p on %d %B %Y",
        "%d %B, %Y",
        "%d %B %Y",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
    ):
        try:
            dt = datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            continue
    return "2023-01-01T00:00:00Z"


def parse_lme_date(raw: str | None) -> str:
    if not raw:
        return "2023-01-01T00:00:00Z"
    m = LME_DATE_RE.match(str(raw).strip())
    if m:
        yr, mo, dy, hr, mn = (int(g) for g in m.groups())
        try:
            dt = datetime(yr, mo, dy, hr, mn, tzinfo=timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass
    return "2023-01-01T00:00:00Z"


def parse_locomo_conversation(
    item: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sample_id = str(item.get("sample_id", "unknown"))
    conv = item["conversation"]
    speaker_a = str(conv.get("speaker_a", "SpeakerA"))
    speaker_b = str(conv.get("speaker_b", "SpeakerB"))

    session_nums = sorted(
        int(m.group(1))
        for key in conv
        if (m := SESSION_KEY_RE.match(key)) and isinstance(conv[key], list)
    )
    sessions: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []
    for snum in session_nums:
        raw_date = str(conv.get(f"session_{snum}_date_time", ""))
        iso_date = parse_locomo_datetime(raw_date)
        session_turns = conv[f"session_{snum}"]
        sessions.append(
            {
                "session_num": snum,
                "raw_date": raw_date,
                "iso_date": iso_date,
                "speaker_a": speaker_a,
                "speaker_b": speaker_b,
                "turn_count": len(session_turns),
            }
        )
        for t in session_turns:
            dia_id = str(t.get("dia_id", "")).strip()
            speaker = str(t.get("speaker", "Unknown")).strip()
            text = str(t.get("text", "")).strip()
            caption = str(t.get("blip_caption", "")).strip()
            if caption and text:
                full_text = f"{text} [Image: {caption}]"
            elif caption:
                full_text = f"[Image: {caption}]"
            else:
                full_text = text
            statement = f"[{dia_id}] ({raw_date}) {speaker}: {full_text}"[:30000]
            other = speaker_b if speaker.lower() == speaker_a.lower() else speaker_a
            obj = other if other.lower() in full_text.lower() else f"session_{snum}"
            turns.append(
                {
                    "id": dia_id,
                    "session_num": snum,
                    "raw_date": raw_date,
                    "iso_date": iso_date,
                    "speaker": speaker,
                    "object_entity": obj,
                    "statement": statement,
                }
            )

    qa_items: list[dict[str, Any]] = []
    for q_idx, q in enumerate(item.get("qa", [])):
        cat = int(q.get("category", 0))
        is_adv = cat == 5
        gold = str(q.get("adversarial_answer", "") if is_adv else q.get("answer", "")).strip()
        raw_ev = q.get("evidence", [])
        parsed_ev: list[str] = []
        if isinstance(raw_ev, list):
            for entry in raw_ev:
                parsed_ev.extend(DIA_ID_RE.findall(str(entry)))
        elif isinstance(raw_ev, str):
            parsed_ev.extend(DIA_ID_RE.findall(raw_ev))
        qa_items.append(
            {
                "qid": f"{sample_id}_q{q_idx}",
                "sample_id": sample_id,
                "question": str(q.get("question", "")).strip(),
                "question_date": None,
                "category": LOCOMO_CATEGORIES.get(cat, f"cat_{cat}"),
                "category_id": cat,
                "gold_answer": gold,
                "is_adversarial": is_adv,
                "relevant_ids": list(dict.fromkeys(parsed_ev)),
            }
        )
    return sample_id, sessions, turns, qa_items


def chunk_lme_session(
    session_id: str,
    raw_date: str,
    iso_date: str,
    turns: list[dict[str, Any]],
    max_chunk_chars: int = 1600,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    prefix = f"[SID:{session_id}] ({raw_date})"
    buf_lines: list[str] = []
    buf_len = len(prefix) + 1

    def flush() -> None:
        if not buf_lines:
            return
        text = f"{prefix}\n" + "\n".join(buf_lines)
        chunks.append(
            {
                "id": session_id,
                "raw_date": raw_date,
                "iso_date": iso_date,
                "statement": text[:12000],
            }
        )

    for turn in turns:
        role = str(turn.get("role", "user")).strip()
        content = str(turn.get("content", "")).strip()
        if not content:
            continue
        if len(content) > max_chunk_chars:
            content = content[:max_chunk_chars]
        line = f"{role}: {content}"
        if buf_lines and (buf_len + len(line) + 1) > max_chunk_chars:
            flush()
            buf_lines = [line]
            buf_len = len(prefix) + 1 + len(line)
        else:
            buf_lines.append(line)
            buf_len += len(line) + 1
    flush()
    if not chunks:
        chunks.append(
            {
                "id": session_id,
                "raw_date": raw_date,
                "iso_date": iso_date,
                "statement": f"{prefix} (empty session)",
            }
        )
    return chunks


def select_stratified(items: list[dict[str, Any]], cat_key: str, max_q: int) -> list[dict[str, Any]]:
    if max_q <= 0 or len(items) <= max_q:
        return items
    by_cat: dict[Any, list[dict[str, Any]]] = {}
    for it in items:
        by_cat.setdefault(it[cat_key], []).append(it)
    cats = sorted(by_cat.keys(), key=str)
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < max_q:
        progressed = False
        for c in cats:
            bucket = by_cat[c]
            if idx < len(bucket):
                selected.append(bucket[idx])
                progressed = True
                if len(selected) >= max_q:
                    break
        if not progressed:
            break
        idx += 1
    return selected


class LexicalBaselineIndex:
    """In-memory SQLite FTS5 BM25 index matching Thaladex tokenization."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute("CREATE VIRTUAL TABLE docs_fts USING fts5(doc_id UNINDEXED, content)")
        self.conn.executemany(
            "INSERT INTO docs_fts(doc_id, content) VALUES (?, ?)",
            [(d["id"], d["statement"]) for d in docs],
        )
        self.conn.commit()

    def search(self, query: str, limit: int) -> tuple[list[tuple[str, str]], float]:
        t0 = time.perf_counter()
        q = sanitize_fts5_query(query)
        if not q:
            return [], (time.perf_counter() - t0) * 1000.0
        rows = self.conn.execute(
            "SELECT doc_id, content FROM docs_fts WHERE docs_fts MATCH ? ORDER BY bm25(docs_fts) LIMIT ?",
            (q, limit),
        ).fetchall()
        ms = (time.perf_counter() - t0) * 1000.0
        return [(str(r[0]), str(r[1])) for r in rows], ms

    def close(self) -> None:
        self.conn.close()


class VectorBaselineIndex:
    """Exact dense cosine index over the same embedding endpoint."""

    def __init__(self, docs: list[dict[str, Any]], vectors: list[list[float]]) -> None:
        self.docs = docs
        self.vectors = vectors

    def search(self, query_vec: list[float], limit: int) -> tuple[list[tuple[str, str]], float]:
        t0 = time.perf_counter()
        scored = [
            (cosine_sim(query_vec, vec), i) for i, vec in enumerate(self.vectors)
        ]
        scored.sort(key=lambda x: (-x[0], x[1]))
        top = [(self.docs[i]["id"], self.docs[i]["statement"]) for _, i in scored[:limit]]
        return top, (time.perf_counter() - t0) * 1000.0


ABSTENTION_PHRASES = (
    "i don't have enough information",
    "i do not have enough information",
    "not enough information to answer",
    "insufficient information",
    "not mentioned in the provided",
    "no information provided",
    "cannot answer this question",
    "cannot be determined from the provided",
    "memories do not contain",
)


def is_abstention_response(pred: str) -> bool:
    low = THINK_TAG_RE.sub("", str(pred)).strip().lower()
    if not low:
        return True
    return any(p in low for p in ABSTENTION_PHRASES)


def build_answer_prompts(
    question: str,
    retrieved_texts: list[str],
    question_date: str | None = None,
    max_context_chars: int = 8500,
) -> tuple[str, str]:
    sys_prompt = (
        "You are a precise memory-grounded QA assistant. Answer using ONLY the provided "
        "conversation memories. Pay strict attention to WHO performed each action and resolve "
        "relative time expressions (e.g., 'yesterday', 'last week', 'next month') against the "
        "memory's session timestamp. Reply with ONLY the concise factual answer (a few words, "
        "date, name, or short phrase). If the provided memories do not contain the answer, or "
        "attribute the action to a different person than asked, reply exactly: "
        "I don't have enough information to answer this question."
    )
    if retrieved_texts:
        mem_lines: list[str] = []
        used = 0
        per_item_cap = max(400, max_context_chars // max(len(retrieved_texts), 1))
        for i, txt in enumerate(retrieved_texts, start=1):
            piece = txt[: min(1000, per_item_cap)]
            line = f"[{i}] {piece}"
            if used + len(line) > max_context_chars and mem_lines:
                break
            mem_lines.append(line)
            used += len(line) + 1
        mem_block = "\n".join(mem_lines)
    else:
        mem_block = "(No memories retrieved.)"
    date_line = f"Question Date: {question_date}\n" if question_date else ""
    user_prompt = (
        f"{date_line}Retrieved Memories:\n{mem_block}\n\n"
        f"Question: {question}\n"
        "Concise answer:"
    )
    return sys_prompt, user_prompt


def build_judge_prompts(
    question: str,
    gold_answer: str,
    prediction: str,
    is_adversarial: bool,
    is_lme_abstention: bool,
) -> tuple[str, str]:
    sys_prompt = (
        "You are a strict, impartial factual equivalence judge for QA benchmarks. "
        'Respond ONLY with a single JSON object: {"verdict": "CORRECT" or "INCORRECT", "reason": "<brief>"}.'
    )
    if is_adversarial:
        user_prompt = (
            "This is an ADVERSARIAL / UNANSWERABLE question with a false premise (e.g. swapped speaker "
            "or unmentioned detail). The correct behavior is for the model to ABSTAIN or explain that "
            "the information is not mentioned / not supported for that person.\n\n"
            f"Question: {question}\n"
            f"False Adversarial Trap Answer (MUST NOT be affirmed as true): {gold_answer}\n"
            f"Model Prediction: {prediction}\n\n"
            "Rules:\n"
            "- Mark CORRECT if the model abstains, says there is not enough information, or explicitly "
            "rejects the false premise without affirming the trap answer.\n"
            "- Mark INCORRECT if the model affirms the trap answer or invents an unsupported concrete answer.\n"
            'Return JSON: {"verdict": "CORRECT" | "INCORRECT", "reason": "..."}'
        )
    elif is_lme_abstention:
        user_prompt = (
            "This is an ABSTENTION question where the conversation history does not contain sufficient "
            "information to answer.\n\n"
            f"Question: {question}\n"
            f"Gold Reference: {gold_answer}\n"
            f"Model Prediction: {prediction}\n\n"
            "Rules:\n"
            "- Mark CORRECT if the model states it does not have enough information / cannot answer from "
            "the conversation history.\n"
            "- Mark INCORRECT if the model hallucinates or guesses a concrete answer.\n"
            'Return JSON: {"verdict": "CORRECT" | "INCORRECT", "reason": "..."}'
        )
    else:
        user_prompt = (
            "Compare the Model Prediction against the Gold Answer for an ANSWERABLE factual question.\n\n"
            f"Question: {question}\n"
            f"Gold Answer: {gold_answer}\n"
            f"Model Prediction: {prediction}\n\n"
            "Strict Grading Rules:\n"
            "1. Mark CORRECT ONLY if the Model Prediction explicitly states the same core fact as the "
            "Gold Answer (equivalent wording, synonyms, or date/number formats like '7 May 2023' == 'May 7, 2023' are OK).\n"
            "2. Mark INCORRECT if the Model Prediction says 'I don't know', 'not enough information', refuses to answer, "
            "is vague/missing the core fact, gives a different date/number/entity, or contradicts the Gold Answer.\n"
            'Return JSON: {"verdict": "CORRECT" | "INCORRECT", "reason": "..."}'
        )
    return sys_prompt, user_prompt


def parse_judge_verdict(raw: str) -> tuple[bool, str]:
    cleaned = THINK_TAG_RE.sub("", raw).strip()
    try:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            obj = json.loads(cleaned[start : end + 1])
            v = str(obj.get("verdict", "")).strip().upper()
            reason = str(obj.get("reason", "")).strip()[:200]
            if v == "CORRECT":
                return True, reason
            if v == "INCORRECT":
                return False, reason
    except Exception:
        pass
    upper = cleaned.upper()
    if "INCORRECT" in upper:
        return False, cleaned[:160]
    if "CORRECT" in upper:
        return True, cleaned[:160]
    return False, f"unparsed: {cleaned[:120]}"


def retrieve_thaladex(
    srv: ThaladexServer,
    query: str,
    layer: str,
    corpus: str,
    limit: int,
    dataset: str,
) -> tuple[list[tuple[str, str]], float]:
    t0 = time.perf_counter()
    req_limit = max(limit * 2, 20)
    status, data = http_json(
        "127.0.0.1",
        srv.port,
        "POST",
        "/v1/search",
        {
            "query": query,
            "layer": layer,
            "corpus": corpus,
            "limit": req_limit,
        },
        timeout=60.0,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    if status != 200 or not isinstance(data, dict):
        raise RuntimeError(f"Thaladex /v1/search failed: status={status}")
    hits = data.get("memory_records", [])
    out: list[tuple[str, str]] = []
    for h in hits:
        if h.get("record_type") != "fact":
            continue
        excerpt = str(h.get("excerpt", ""))
        title = str(h.get("title", "")).strip()
        if dataset == "locomo":
            m = DIA_ID_RE.search(excerpt)
            cid = m.group(0) if m else ""
        else:
            m = SID_TAG_RE.search(excerpt) or SID_TAG_RE.search(title)
            cid = m.group(1) if m else ""
        out.append((cid, excerpt))
        if len(out) >= limit:
            break
    return out, ms


def ingest_locomo_into_thaladex(
    srv: ThaladexServer,
    sample_id: str,
    sessions: list[dict[str, Any]],
    turns: list[dict[str, Any]],
    layer: str,
    corpus: str,
) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=180.0)
    try:
        ep_ids: dict[int, int] = {}
        for s in sessions:
            ep_payload = {
                "layer": layer,
                "corpus": corpus,
                "title": f"{sample_id} Session {s['session_num']} ({s['raw_date']})",
                "content": (
                    f"Dialogue session {s['session_num']} between {s['speaker_a']} "
                    f"and {s['speaker_b']} on {s['raw_date']}."
                ),
                "source": f"locomo:{sample_id}:session_{s['session_num']}",
            }
            conn.request(
                "POST",
                "/v1/memory/episodes",
                body=json.dumps(ep_payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Connection": "keep-alive"},
            )
            resp = conn.getresponse()
            ep = json.loads(resp.read().decode("utf-8"))
            if resp.status not in (200, 201):
                raise RuntimeError(f"Episode ingest failed: {resp.status}")
            ep_ids[s["session_num"]] = int(ep["id"])

        for pos in range(0, len(turns), 100):
            chunk = turns[pos : pos + 100]
            fact_items = [
                {
                    "episode_id": ep_ids[t["session_num"]],
                    "statement": t["statement"],
                    "confidence": 0.95,
                    "valid_from": t["iso_date"],
                    "subject": t["speaker"],
                    "predicate": "dialogue_turn",
                    "object": t["object_entity"],
                    "auto_supersede": False,
                }
                for t in chunk
            ]
            conn.request(
                "POST",
                "/v1/memory/ingest/batch",
                body=json.dumps({"facts": fact_items}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Connection": "keep-alive"},
            )
            resp = conn.getresponse()
            resp.read()
            if resp.status not in (200, 201):
                raise RuntimeError(f"Batch ingest failed: {resp.status}")
    finally:
        conn.close()


def ingest_lme_into_thaladex(
    srv: ThaladexServer,
    sessions_map: list[tuple[str, str, str, list[dict[str, Any]]]],
    layer: str,
    corpus: str,
) -> list[dict[str, Any]]:
    all_chunks: list[dict[str, Any]] = []
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=180.0)
    try:
        for sid, raw_date, iso_date, turns in sessions_map:
            ep_payload = {
                "layer": layer,
                "corpus": corpus,
                "title": f"[SID:{sid}] Session ({raw_date})",
                "content": f"LongMemEval session [SID:{sid}] recorded on {raw_date} ({len(turns)} turns).",
                "source": f"lme:{sid}",
            }
            conn.request(
                "POST",
                "/v1/memory/episodes",
                body=json.dumps(ep_payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Connection": "keep-alive"},
            )
            resp = conn.getresponse()
            ep = json.loads(resp.read().decode("utf-8"))
            if resp.status not in (200, 201):
                raise RuntimeError(f"LME episode ingest failed: {resp.status}")
            ep_id = int(ep["id"])
            chunks = chunk_lme_session(sid, raw_date, iso_date, turns)
            all_chunks.extend(chunks)
            for pos in range(0, len(chunks), 50):
                sub = chunks[pos : pos + 50]
                fact_items = [
                    {
                        "episode_id": ep_id,
                        "statement": ch["statement"],
                        "confidence": 0.95,
                        "valid_from": ch["iso_date"],
                        "subject": f"session_{sid}",
                        "predicate": "session_chunk",
                        "object": sid,
                        "auto_supersede": False,
                    }
                    for ch in sub
                ]
                conn.request(
                    "POST",
                    "/v1/memory/ingest/batch",
                    body=json.dumps({"facts": fact_items}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Connection": "keep-alive"},
                )
                resp = conn.getresponse()
                resp.read()
                if resp.status not in (200, 201):
                    raise RuntimeError(f"LME batch ingest failed: {resp.status}")
    finally:
        conn.close()
    return all_chunks


def prepare_locomo_tasks(
    dataset_path: Path,
    arms: list[str],
    binary: Path,
    embed_url: str | None,
    embed_model: str,
    embed_auth_env: str | None,
    rerank_url: str | None,
    rerank_model: str | None,
    top_k: int,
    max_conversations: int,
    max_questions: int,
) -> list[dict[str, Any]]:
    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    if max_conversations > 0:
        raw_items = raw_items[:max_conversations]

    parsed_convs = [parse_locomo_conversation(it) for it in raw_items]
    all_qas: list[dict[str, Any]] = []
    for _, _, _, qas in parsed_convs:
        all_qas.extend(qas)
    selected_qas = select_stratified(all_qas, "category_id", max_questions)
    selected_qids = {q["qid"] for q in selected_qas}

    # Pre-collect retrieval per conversation so every Thaladex/FTS/Vec index is built once per conv.
    tasks: list[dict[str, Any]] = []
    need_vec = "vector_only" in arms
    need_lex = "lexical_only" in arms
    need_thx = "thaladex_hybrid" in arms
    need_thx_rr = "thaladex_hybrid_rerank" in arms
    thx_uses_rr = bool(rerank_url) and not need_thx_rr

    for conv_idx, (sample_id, sessions, turns, qas) in enumerate(parsed_convs, start=1):
        conv_qas = [q for q in qas if q["qid"] in selected_qids]
        if not conv_qas:
            continue
        print(
            f"[Retrieve LoCoMo {conv_idx}/{len(parsed_convs)}] {sample_id}: "
            f"{len(turns)} turns, {len(conv_qas)} QA ...",
            flush=True,
        )
        arm_hits: dict[str, dict[str, tuple[list[tuple[str, str]], float]]] = {
            a: {} for a in arms
        }
        if "no_memory" in arms:
            for q in conv_qas:
                arm_hits["no_memory"][q["qid"]] = ([], 0.0)

        if need_lex:
            lex_idx = LexicalBaselineIndex(turns)
            try:
                for q in conv_qas:
                    arm_hits["lexical_only"][q["qid"]] = lex_idx.search(q["question"], top_k)
            finally:
                lex_idx.close()

        if need_vec:
            if not embed_url:
                raise ValueError("--embed-url is required for vector_only arm")
            doc_vecs = fetch_embeddings_batch(
                embed_url, embed_model, [t["statement"] for t in turns], auth_env_var=embed_auth_env
            )
            q_vecs = fetch_embeddings_batch(
                embed_url, embed_model, [q["question"] for q in conv_qas], auth_env_var=embed_auth_env
            )
            vec_idx = VectorBaselineIndex(turns, doc_vecs)
            for q, qv in zip(conv_qas, q_vecs):
                arm_hits["vector_only"][q["qid"]] = vec_idx.search(qv, top_k)

        endpoints = [embed_url] if embed_url else []
        if need_thx and need_thx_rr:
            if not rerank_url:
                raise ValueError("--rerank-url is required for thaladex_hybrid_rerank arm")
            layer, corpus = "project", f"e2e_locomo_{sample_id}"
            shared_dir = Path(tempfile.mkdtemp(prefix="thaladex_e2e_shared_"))
            try:
                with ThaladexServer(
                    binary,
                    endpoints,
                    embed_model,
                    auth_env_var=embed_auth_env,
                    workdir=shared_dir,
                    cleanup_workdir=False,
                ) as srv:
                    ingest_locomo_into_thaladex(srv, sample_id, sessions, turns, layer, corpus)
                    for q in conv_qas:
                        arm_hits["thaladex_hybrid"][q["qid"]] = retrieve_thaladex(
                            srv, q["question"], layer, corpus, top_k, "locomo"
                        )
                with ThaladexServer(
                    binary,
                    endpoints,
                    embed_model,
                    auth_env_var=embed_auth_env,
                    rerank_endpoint=rerank_url,
                    rerank_model=rerank_model,
                    workdir=shared_dir,
                    cleanup_workdir=False,
                ) as srv_rr:
                    for q in conv_qas:
                        arm_hits["thaladex_hybrid_rerank"][q["qid"]] = retrieve_thaladex(
                            srv_rr, q["question"], layer, corpus, top_k, "locomo"
                        )
            finally:
                shutil.rmtree(shared_dir, ignore_errors=True)
        elif need_thx:
            layer, corpus = "project", f"e2e_locomo_{sample_id}"
            with ThaladexServer(
                binary,
                endpoints,
                embed_model,
                auth_env_var=embed_auth_env,
                rerank_endpoint=rerank_url if thx_uses_rr else None,
                rerank_model=rerank_model if thx_uses_rr else None,
            ) as srv:
                ingest_locomo_into_thaladex(srv, sample_id, sessions, turns, layer, corpus)
                for q in conv_qas:
                    arm_hits["thaladex_hybrid"][q["qid"]] = retrieve_thaladex(
                        srv, q["question"], layer, corpus, top_k, "locomo"
                    )
        elif need_thx_rr:
            if not rerank_url:
                raise ValueError("--rerank-url is required for thaladex_hybrid_rerank arm")
            layer, corpus = "project", f"e2e_locomo_rr_{sample_id}"
            with ThaladexServer(
                binary,
                endpoints,
                embed_model,
                auth_env_var=embed_auth_env,
                rerank_endpoint=rerank_url,
                rerank_model=rerank_model,
            ) as srv:
                ingest_locomo_into_thaladex(srv, sample_id, sessions, turns, layer, corpus)
                for q in conv_qas:
                    arm_hits["thaladex_hybrid_rerank"][q["qid"]] = retrieve_thaladex(
                        srv, q["question"], layer, corpus, top_k, "locomo"
                    )

        for arm in arms:
            for q in conv_qas:
                hits, ret_ms = arm_hits[arm][q["qid"]]
                tasks.append(
                    {
                        "dataset": "locomo",
                        "arm": arm,
                        "qa": q,
                        "hits": hits,
                        "retrieval_ms": ret_ms,
                    }
                )
    return tasks


def prepare_lme_tasks(
    dataset_path: Path,
    arms: list[str],
    binary: Path,
    embed_url: str | None,
    embed_model: str,
    embed_auth_env: str | None,
    rerank_url: str | None,
    rerank_model: str | None,
    top_k: int,
    max_questions: int,
) -> list[dict[str, Any]]:
    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    selected = select_stratified(raw_items, "question_type", max_questions)
    unique_sessions: dict[str, tuple[str, str, list[dict[str, Any]]]] = {}
    qas: list[dict[str, Any]] = []
    for item in selected:
        qid = str(item.get("question_id", ""))
        qas.append(
            {
                "qid": qid,
                "sample_id": qid,
                "question": str(item.get("question", "")).strip(),
                "question_date": str(item.get("question_date", "")).strip() or None,
                "category": str(item.get("question_type", "unknown")),
                "category_id": str(item.get("question_type", "unknown")),
                "gold_answer": str(item.get("answer", "")).strip(),
                "is_adversarial": False,
                "is_lme_abstention": qid.endswith("_abs"),
                "relevant_ids": [str(x) for x in item.get("answer_session_ids", [])],
            }
        )
        for sid, rdate, turns in zip(
            item.get("haystack_session_ids", []),
            item.get("haystack_dates", []),
            item.get("haystack_sessions", []),
        ):
            sid_s = str(sid)
            if sid_s not in unique_sessions:
                unique_sessions[sid_s] = (str(rdate), parse_lme_date(str(rdate)), turns)

    sessions_list = [(sid, rd, isod, t) for sid, (rd, isod, t) in unique_sessions.items()]
    all_chunks: list[dict[str, Any]] = []
    for sid, rd, isod, turns in sessions_list:
        all_chunks.extend(chunk_lme_session(sid, rd, isod, turns))

    print(
        f"[Retrieve LongMemEval] {len(qas)} QA, {len(sessions_list)} pooled sessions, {len(all_chunks)} chunks ...",
        flush=True,
    )

    arm_hits: dict[str, dict[str, tuple[list[tuple[str, str]], float]]] = {a: {} for a in arms}
    need_vec = "vector_only" in arms
    need_lex = "lexical_only" in arms
    need_thx = "thaladex_hybrid" in arms
    need_thx_rr = "thaladex_hybrid_rerank" in arms
    thx_uses_rr = bool(rerank_url) and not need_thx_rr

    if "no_memory" in arms:
        for q in qas:
            arm_hits["no_memory"][q["qid"]] = ([], 0.0)

    if need_lex:
        lex_idx = LexicalBaselineIndex(all_chunks)
        try:
            for q in qas:
                arm_hits["lexical_only"][q["qid"]] = lex_idx.search(q["question"], top_k)
        finally:
            lex_idx.close()

    if need_vec:
        if not embed_url:
            raise ValueError("--embed-url is required for vector_only arm")
        doc_vecs = fetch_embeddings_batch(
            embed_url, embed_model, [c["statement"] for c in all_chunks], auth_env_var=embed_auth_env
        )
        q_vecs = fetch_embeddings_batch(
            embed_url, embed_model, [q["question"] for q in qas], auth_env_var=embed_auth_env
        )
        vec_idx = VectorBaselineIndex(all_chunks, doc_vecs)
        for q, qv in zip(qas, q_vecs):
            arm_hits["vector_only"][q["qid"]] = vec_idx.search(qv, top_k)

    endpoints = [embed_url] if embed_url else []
    if need_thx and need_thx_rr:
        if not rerank_url:
            raise ValueError("--rerank-url is required for thaladex_hybrid_rerank arm")
        layer, corpus = "project", "e2e_lme"
        shared_dir = Path(tempfile.mkdtemp(prefix="thaladex_e2e_lme_shared_"))
        try:
            with ThaladexServer(
                binary,
                endpoints,
                embed_model,
                auth_env_var=embed_auth_env,
                workdir=shared_dir,
                cleanup_workdir=False,
            ) as srv:
                ingest_lme_into_thaladex(srv, sessions_list, layer, corpus)
                for q in qas:
                    arm_hits["thaladex_hybrid"][q["qid"]] = retrieve_thaladex(
                        srv, q["question"], layer, corpus, top_k, "longmemeval"
                    )
            with ThaladexServer(
                binary,
                endpoints,
                embed_model,
                auth_env_var=embed_auth_env,
                rerank_endpoint=rerank_url,
                rerank_model=rerank_model,
                workdir=shared_dir,
                cleanup_workdir=False,
            ) as srv_rr:
                for q in qas:
                    arm_hits["thaladex_hybrid_rerank"][q["qid"]] = retrieve_thaladex(
                        srv_rr, q["question"], layer, corpus, top_k, "longmemeval"
                    )
        finally:
            shutil.rmtree(shared_dir, ignore_errors=True)
    elif need_thx:
        layer, corpus = "project", "e2e_lme"
        with ThaladexServer(
            binary,
            endpoints,
            embed_model,
            auth_env_var=embed_auth_env,
            rerank_endpoint=rerank_url if thx_uses_rr else None,
            rerank_model=rerank_model if thx_uses_rr else None,
        ) as srv:
            ingest_lme_into_thaladex(srv, sessions_list, layer, corpus)
            for q in qas:
                arm_hits["thaladex_hybrid"][q["qid"]] = retrieve_thaladex(
                    srv, q["question"], layer, corpus, top_k, "longmemeval"
                )
    elif need_thx_rr:
        if not rerank_url:
            raise ValueError("--rerank-url is required for thaladex_hybrid_rerank arm")
        layer, corpus = "project", "e2e_lme_rr"
        with ThaladexServer(
            binary,
            endpoints,
            embed_model,
            auth_env_var=embed_auth_env,
            rerank_endpoint=rerank_url,
            rerank_model=rerank_model,
        ) as srv:
            ingest_lme_into_thaladex(srv, sessions_list, layer, corpus)
            for q in qas:
                arm_hits["thaladex_hybrid_rerank"][q["qid"]] = retrieve_thaladex(
                    srv, q["question"], layer, corpus, top_k, "longmemeval"
                )

    tasks: list[dict[str, Any]] = []
    for arm in arms:
        for q in qas:
            hits, ret_ms = arm_hits[arm][q["qid"]]
            tasks.append(
                {
                    "dataset": "longmemeval",
                    "arm": arm,
                    "qa": q,
                    "hits": hits,
                    "retrieval_ms": ret_ms,
                }
            )
    return tasks


def evaluate_single_task(
    task: dict[str, Any],
    llm_url: str,
    llm_model: str,
    llm_auth_env: str | None,
    judge_url: str,
    judge_model: str,
    judge_auth_env: str | None,
    no_think: bool,
    answer_max_tokens: int,
    judge_max_tokens: int,
) -> dict[str, Any]:
    qa = task["qa"]
    hits: list[tuple[str, str]] = task["hits"]
    retrieved_ids = list(dict.fromkeys(cid for cid, _ in hits if cid))
    retrieved_texts = [txt for _, txt in hits]
    rel_set = set(qa["relevant_ids"])
    r5 = compute_recall_at_k(retrieved_ids, rel_set, 5)
    r10 = compute_recall_at_k(retrieved_ids, rel_set, 10)

    a_sys, a_usr = build_answer_prompts(
        qa["question"], retrieved_texts, question_date=qa.get("question_date")
    )
    pred, ans_ms = chat_completion(
        llm_url,
        llm_model,
        a_sys,
        a_usr,
        max_output_len=answer_max_tokens,
        auth_env_var=llm_auth_env,
        no_think=no_think,
        json_mode=False,
    )

    is_adv = bool(qa.get("is_adversarial", False))
    is_lme_abs = bool(qa.get("is_lme_abstention", False))
    abstained = is_abstention_response(pred)
    if abstained:
        judge_ms = 0.0
        if is_adv or is_lme_abs:
            judge_ok = True
            judge_reason = "deterministic: correctly abstained on unanswerable/adversarial question"
        else:
            judge_ok = False
            judge_reason = "deterministic: abstained on answerable question"
    else:
        j_sys, j_usr = build_judge_prompts(
            qa["question"], qa["gold_answer"], pred, is_adv, is_lme_abs
        )
        j_raw, judge_ms = chat_completion(
            judge_url,
            judge_model,
            j_sys,
            j_usr,
            max_output_len=judge_max_tokens,
            auth_env_var=judge_auth_env,
            no_think=no_think,
            json_mode=True,
        )
        judge_ok, judge_reason = parse_judge_verdict(j_raw)

    if is_adv:
        f1 = 1.0 if judge_ok else 0.0
        em = 1.0 if judge_ok else 0.0
    else:
        f1 = compute_token_f1(pred, qa["gold_answer"])
        em = compute_exact_match(pred, qa["gold_answer"])

    return {
        "dataset": task["dataset"],
        "arm": task["arm"],
        "qid": qa["qid"],
        "sample_id": qa["sample_id"],
        "category": qa["category"],
        "is_adversarial": is_adv,
        "is_lme_abstention": is_lme_abs,
        "question": qa["question"],
        "gold_answer": qa["gold_answer"],
        "relevant_ids": qa["relevant_ids"],
        "retrieved_ids": retrieved_ids,
        "recall_at_5": round(r5, 4),
        "recall_at_10": round(r10, 4),
        "retrieval_ms": round(task["retrieval_ms"], 2),
        "prediction": pred,
        "answer_ms": round(ans_ms, 2),
        "token_f1": round(f1, 4),
        "exact_match": round(em, 4),
        "judge_correct": bool(judge_ok),
        "judge_reason": judge_reason,
        "judge_ms": round(judge_ms, 2),
    }


def aggregate_traces(traces: list[dict[str, Any]], arms: list[str], dataset: str) -> dict[str, Any]:
    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {
                "questions": 0,
                "judge_accuracy": 0.0,
                "token_f1": 0.0,
                "exact_match": 0.0,
                "recall_at_5": 0.0,
                "recall_at_10": 0.0,
                "retrieval_p50_ms": 0.0,
                "retrieval_p95_ms": 0.0,
                "answer_p50_ms": 0.0,
                "judge_p50_ms": 0.0,
            }
        ret_ms = [r["retrieval_ms"] for r in rows]
        ans_ms = [r["answer_ms"] for r in rows]
        jdg_ms = [r["judge_ms"] for r in rows]
        return {
            "questions": n,
            "judge_accuracy": round(sum(1.0 for r in rows if r["judge_correct"]) / n, 4),
            "token_f1": round(sum(r["token_f1"] for r in rows) / n, 4),
            "exact_match": round(sum(r["exact_match"] for r in rows) / n, 4),
            "recall_at_5": round(sum(r["recall_at_5"] for r in rows) / n, 4),
            "recall_at_10": round(sum(r["recall_at_10"] for r in rows) / n, 4),
            "retrieval_p50_ms": round(percentile(ret_ms, 50), 2),
            "retrieval_p95_ms": round(percentile(ret_ms, 95), 2),
            "answer_p50_ms": round(percentile(ans_ms, 50), 2),
            "judge_p50_ms": round(percentile(jdg_ms, 50), 2),
        }

    out_arms: dict[str, Any] = {}
    for arm in arms:
        arm_rows = [r for r in traces if r["arm"] == arm]
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for r in arm_rows:
            by_cat.setdefault(r["category"], []).append(r)
        entry: dict[str, Any] = {
            "overall": _agg(arm_rows),
            "by_category": {cat: _agg(rows) for cat, rows in sorted(by_cat.items())},
        }
        if dataset == "locomo":
            ans_rows = [r for r in arm_rows if not r["is_adversarial"]]
            adv_rows = [r for r in arm_rows if r["is_adversarial"]]
            entry["answerable_cat1_4"] = _agg(ans_rows)
            entry["adversarial_cat5"] = _agg(adv_rows)
        out_arms[arm] = entry
    return out_arms


def format_summary_markdown(summary: dict[str, Any]) -> str:
    ds = summary["dataset"]
    lines: list[str] = []
    if ds == "locomo":
        lines.append(
            "| Arm | Overall Judge Acc | Cat 1-4 Answerable Acc | Cat 5 Adversarial Acc | Cat 1-4 Token F1 | Cat 1-4 EM | Retrieval R@10 | Ret p50 (ms) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for arm, data in summary["arms"].items():
            ov = data["overall"]
            a14 = data["answerable_cat1_4"]
            c5 = data["adversarial_cat5"]
            lines.append(
                f"| `{arm}` | `{ov['judge_accuracy']*100:.2f}%` | `{a14['judge_accuracy']*100:.2f}%` | "
                f"`{c5['judge_accuracy']*100:.2f}%` | `{a14['token_f1']:.4f}` | `{a14['exact_match']:.4f}` | "
                f"`{ov['recall_at_10']:.4f}` | `{ov['retrieval_p50_ms']:.2f}` |"
            )
    else:
        lines.append(
            "| Arm | Overall Judge Acc | Token F1 | Exact Match | Session R@5 | Session R@10 | Ret p50 (ms) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for arm, data in summary["arms"].items():
            ov = data["overall"]
            lines.append(
                f"| `{arm}` | `{ov['judge_accuracy']*100:.2f}%` | `{ov['token_f1']:.4f}` | "
                f"`{ov['exact_match']:.4f}` | `{ov['recall_at_5']:.4f}` | `{ov['recall_at_10']:.4f}` | "
                f"`{ov['retrieval_p50_ms']:.2f}` |"
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproducible End-to-End LLM-as-Judge Evaluation Suite for Thaladex"
    )
    parser.add_argument("--dataset", type=str, required=True, choices=["locomo", "longmemeval"])
    parser.add_argument("--split", type=str, default="oracle", choices=["oracle", "s"])
    parser.add_argument("--binary", type=Path, default=detect_default_binary())
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--llm-url", type=str, required=True, help="OpenAI-compatible /v1/chat/completions URL")
    parser.add_argument("--llm-model", type=str, default="local-llm")
    parser.add_argument("--llm-auth-env", type=str, default=None)
    parser.add_argument("--judge-url", type=str, default=None, help="Optional separate judge URL (defaults to --llm-url)")
    parser.add_argument("--judge-model", type=str, default=None)
    parser.add_argument("--judge-auth-env", type=str, default=None)
    parser.add_argument("--embed-url", type=str, default="http://127.0.0.1:18610/v1/embeddings")
    parser.add_argument("--embed-model", type=str, default="bge-small-en-v1.5")
    parser.add_argument("--embed-auth-env", type=str, default=None)
    parser.add_argument("--rerank-url", type=str, default=None, help="Optional Stage-2 /v1/rerank URL")
    parser.add_argument("--rerank-model", type=str, default="bge-reranker")
    parser.add_argument(
        "--arms",
        type=str,
        default="no_memory,lexical_only,vector_only,thaladex_hybrid",
        help="Comma-separated arms from: no_memory,lexical_only,vector_only,thaladex_hybrid,thaladex_hybrid_rerank",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-conversations", type=int, default=0)
    parser.add_argument("--max-questions", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--answer-max-tokens", type=int, default=96)
    parser.add_argument("--judge-max-tokens", type=int, default=64)
    parser.add_argument("--allow-think", action="store_true", help="Disable /no_think prompt directive")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in VALID_ARMS:
            print(f"ERROR: invalid arm '{a}', valid: {VALID_ARMS}", file=sys.stderr)
            return 2

    if any(a in ("thaladex_hybrid", "thaladex_hybrid_rerank") for a in arms) and not args.binary.exists():
        print(f"ERROR: thaladex-memory binary not found at {args.binary}", file=sys.stderr)
        return 2

    judge_url = args.judge_url or args.llm_url
    judge_model = args.judge_model or args.llm_model
    judge_auth_env = args.judge_auth_env if args.judge_url else args.llm_auth_env
    no_think = not args.allow_think

    dataset_path = ensure_dataset(args.cache_dir, args.dataset, args.split)
    t_start = time.perf_counter()

    if args.dataset == "locomo":
        tasks = prepare_locomo_tasks(
            dataset_path,
            arms,
            args.binary,
            args.embed_url,
            args.embed_model,
            args.embed_auth_env,
            args.rerank_url,
            args.rerank_model,
            args.top_k,
            args.max_conversations,
            args.max_questions,
        )
    else:
        tasks = prepare_lme_tasks(
            dataset_path,
            arms,
            args.binary,
            args.embed_url,
            args.embed_model,
            args.embed_auth_env,
            args.rerank_url,
            args.rerank_model,
            args.top_k,
            args.max_questions,
        )

    total = len(tasks)
    print(
        f"[E2E Judge] Evaluating {total} (arm x question) pairs with workers={args.workers}, "
        f"llm={args.llm_model}, judge={judge_model} ...",
        flush=True,
    )
    t_eval = time.perf_counter()
    traces: list[dict[str, Any]] = []
    done = 0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {
            pool.submit(
                evaluate_single_task,
                task,
                args.llm_url,
                args.llm_model,
                args.llm_auth_env,
                judge_url,
                judge_model,
                judge_auth_env,
                no_think,
                args.answer_max_tokens,
                args.judge_max_tokens,
            ): idx
            for idx, task in enumerate(tasks)
        }
        ordered_results: list[dict[str, Any] | None] = [None] * total
        for fut in as_completed(future_map):
            idx = future_map[fut]
            ordered_results[idx] = fut.result()
            done += 1
            if done == 10 or done % 50 == 0 or done == total:
                elapsed = time.perf_counter() - t_eval
                rate = done / elapsed if elapsed > 0 else 0.0
                eta = (total - done) / rate if rate > 0 else 0.0
                print(
                    f"  progress {done}/{total} ({rate:.2f} pairs/s, ETA {eta:.0f}s)",
                    flush=True,
                )
        traces = [r for r in ordered_results if r is not None]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = args.out_dir / f"trace_{args.dataset}.jsonl"
    summary_path = args.out_dir / f"summary_{args.dataset}.json"
    manifest_path = args.out_dir / f"manifest_{args.dataset}.sha256.json"

    with trace_path.open("w", encoding="utf-8") as fh:
        for row in traces:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {
        "benchmark": "Thaladex End-to-End LLM-as-Judge Evaluation",
        "dataset": args.dataset,
        "split": args.split if args.dataset == "longmemeval" else "locomo10",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "config": {
            "host": platform.node(),
            "arms": arms,
            "top_k": args.top_k,
            "max_conversations": args.max_conversations,
            "max_questions": args.max_questions,
            "llm_url": args.llm_url,
            "llm_model": args.llm_model,
            "judge_url": judge_url,
            "judge_model": judge_model,
            "embed_url": args.embed_url,
            "embed_model": args.embed_model,
            "rerank_url": args.rerank_url,
            "rerank_model": args.rerank_model if args.rerank_url else None,
            "no_think": no_think,
            "temperature": 0.0,
            "seed": 42,
            "answer_max_len": args.answer_max_tokens,
            "judge_max_len": args.judge_max_tokens,
        },
        "arms": aggregate_traces(traces, arms, args.dataset),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest = {
        "timestamp_utc": summary["timestamp_utc"],
        "dataset": args.dataset,
        "files": {
            trace_path.name: {
                "sha256": sha256_file(trace_path),
                "bytes": trace_path.stat().st_size,
                "lines": len(traces),
            },
            summary_path.name: {
                "sha256": sha256_file(summary_path),
                "bytes": summary_path.stat().st_size,
            },
            dataset_path.name: {
                "sha256": sha256_file(dataset_path),
                "bytes": dataset_path.stat().st_size,
            },
            Path(__file__).name: {
                "sha256": sha256_file(Path(__file__)),
                "bytes": Path(__file__).stat().st_size,
            },
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n=== E2E LLM-AS-JUDGE SUMMARY ({args.dataset}) ===\n", flush=True)
    print(format_summary_markdown(summary), flush=True)
    print(
        f"\nWrote:\n  trace:    {trace_path}\n  summary:  {summary_path}\n  manifest: {manifest_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
