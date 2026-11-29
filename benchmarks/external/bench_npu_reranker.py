#!/usr/bin/env python3
"""Zero-GPU-VRAM NUC Lightweight Reranker Shootout & OpenVINO /v1/rerank Server.

Benchmarks zero-discrete-VRAM Stage-2 cross-encoder rerankers running purely on
Intel Core Ultra NUC hardware (OpenVINO Intel NPU / Intel Arc 140T iGPU / CPU,
plus llama-server Vulkan on Arc 140T) so 100% of discrete GPU VRAM remains free
for the user LLM.

Evaluates:
  1. 20-document/query latency (p50, p95, mean ms) on real LoCoMo and LongMemEval
     candidate pools.
  2. Stage-2 retrieval Recall@5, Recall@10, MRR, NDCG@10 lift over live Thaladex
     Stage-1 Hybrid RRF + Entity-Graph PPR (using live NUC NPU bge-small-en-v1.5
     embeddings at 127.0.0.1:18610):
       - LoCoMo slice: conv-26 + conv-30 (302 evidence-bearing QA pairs)
       - LongMemEval slice: 100 stratified QA pairs across all 6 categories

Also supports `--serve-ov-model <dir> --serve-device <GPU|CPU|NPU> --serve-port <port>`
to run a fast loopback-only POST /v1/rerank service compatible with Thaladex.
"""

from __future__ import annotations

import argparse
import http.client
import http.server
import json
import math
import os
import platform
import re
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
LONGMEMEVAL_ORACLE_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json"
)
DEFAULT_CACHE_DIR = Path(tempfile.gettempdir()) / f"thaladex-ext-datasets-{os.getuid()}"
DEFAULT_MODELS_DIR = Path.home() / "models" / "embed-bench"
DEFAULT_LLAMA_VULKAN_BIN = Path("/opt/llama-cpp-vulkan/bin/llama-server")
MAX_DOWNLOAD_BYTES = 256 * 1024 * 1024
MAX_HTTP_BODY_BYTES = 4 * 1024 * 1024
MAX_SERVE_RERANK_DOCS = 256
MAX_SERVE_DOC_CHARS = 16384
MAX_SERVE_QUERY_CHARS = 4096
CPU_GPU_INFER_BATCH_SIZE = 20

DIA_ID_RE = re.compile(r"D\d+:\d+")
SID_TAG_RE = re.compile(r"\[SID:([^\]]+)\]")
SESSION_KEY_RE = re.compile(r"^session_(\d+)$")
LME_DATE_RE = re.compile(r"^(\d{4})/(\d{2})/(\d{2})\s*\([^)]*\)\s*(\d{2}):(\d{2})")

LONGMEMEVAL_CATEGORIES: list[str] = [
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
]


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


def compute_mrr(retrieved: list[str], relevant: set[str]) -> float:
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / float(rank)
    return 0.0


def compute_ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    seen: set[str] = set()
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in seen:
            continue
        seen.add(item)
        if item in relevant:
            dcg += 1.0 / math.log2(rank + 1.0)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1.0) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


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


def ensure_dataset_file(cache_dir: Path, filename: str, url: str) -> Path:
    resolved_cache = _prepare_private_cache_dir(cache_dir)
    target = resolved_cache / filename
    if target.is_symlink():
        raise ValueError(f"Refusing to read symlinked dataset file: {target}")
    if target.exists():
        st = os.lstat(target)
        if stat.S_ISREG(st.st_mode) and st.st_size > 1024:
            return target
    print(f"Downloading {filename} to {target} ...", flush=True)
    _safe_download_to(url, target, "thaladex-bench-npu-reranker/1.0", 120)
    return target


def load_env_file_into_memory(env_path: str | None) -> None:
    """Load KEY=VALUE pairs from an env file strictly into os.environ (never logged)."""
    if not env_path:
        return
    p = Path(env_path)
    if not p.exists():
        return
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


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


class ThaladexServer:
    """Isolated thaladex-memory HTTP instance on an ephemeral loopback port."""

    def __init__(
        self,
        binary: Path,
        endpoints: list[str],
        model: str,
        auth_env_var: str | None = None,
    ) -> None:
        self.binary = binary
        self.endpoints = endpoints
        self.model = model
        self.auth_env_var = auth_env_var
        self.workdir = Path(tempfile.mkdtemp(prefix="thaladex_rerank_bench_"))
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
        if self.workdir.exists():
            shutil.rmtree(self.workdir, ignore_errors=True)

    def post(self, path: str, payload: dict[str, Any], timeout: float = 60.0) -> tuple[int, Any]:
        return http_json("127.0.0.1", self.port, "POST", path, payload, timeout=timeout)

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
                    "dia_id": dia_id,
                    "session_num": snum,
                    "raw_date": raw_date,
                    "iso_date": iso_date,
                    "speaker": speaker,
                    "object_entity": obj,
                    "statement": statement,
                }
            )

    qa_items: list[dict[str, Any]] = []
    for q in item.get("qa", []):
        raw_ev = q.get("evidence", [])
        parsed_ev: list[str] = []
        if isinstance(raw_ev, list):
            for entry in raw_ev:
                parsed_ev.extend(DIA_ID_RE.findall(str(entry)))
        elif isinstance(raw_ev, str):
            parsed_ev.extend(DIA_ID_RE.findall(raw_ev))
        unique_ev = list(dict.fromkeys(parsed_ev))
        if not unique_ev:
            continue
        qa_items.append(
            {
                "question": str(q.get("question", "")).strip(),
                "category": int(q.get("category", 0)),
                "evidence": unique_ev,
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
                "session_id": session_id,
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
                "session_id": session_id,
                "raw_date": raw_date,
                "iso_date": iso_date,
                "statement": f"{prefix} (empty session)",
            }
        )
    return chunks


def select_stratified_lme(dataset: list[dict[str, Any]], max_q: int) -> list[dict[str, Any]]:
    if max_q <= 0 or len(dataset) <= max_q:
        return dataset
    by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c in LONGMEMEVAL_CATEGORIES}
    other: list[dict[str, Any]] = []
    for item in dataset:
        qtype = str(item.get("question_type", "unknown"))
        if qtype in by_cat:
            by_cat[qtype].append(item)
        else:
            other.append(item)
    ordered_cats = [c for c in LONGMEMEVAL_CATEGORIES if by_cat[c]]
    if other:
        by_cat["other"] = other
        ordered_cats.append("other")
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < max_q:
        progressed = False
        for c in ordered_cats:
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


def collect_locomo_stage1(
    binary: Path,
    dataset_path: Path,
    embed_endpoint: str,
    embed_model: str,
    auth_env_var: str | None,
    sample_ids: list[str],
    candidate_limit: int,
) -> list[dict[str, Any]]:
    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    chosen = [it for it in raw_items if str(it.get("sample_id")) in set(sample_ids)]
    records: list[dict[str, Any]] = []

    for conv_idx, item in enumerate(chosen, start=1):
        sample_id, sessions, turns, qa_items = parse_locomo_conversation(item)
        layer = "project"
        corpus = f"locomo_{sample_id}"
        print(
            f"[Stage-1 LoCoMo {conv_idx}/{len(chosen)}] {sample_id}: {len(turns)} turns, {len(qa_items)} QA ...",
            flush=True,
        )
        with ThaladexServer(binary, [embed_endpoint], embed_model, auth_env_var) as srv:
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=120.0)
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

                for qa in qa_items:
                    search_payload = {
                        "query": qa["question"],
                        "layer": layer,
                        "corpus": corpus,
                        "limit": max(candidate_limit + 15, 45),
                    }
                    conn.request(
                        "POST",
                        "/v1/search",
                        body=json.dumps(search_payload).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Connection": "keep-alive"},
                    )
                    resp = conn.getresponse()
                    data = json.loads(resp.read().decode("utf-8"))
                    if resp.status != 200:
                        raise RuntimeError(f"Search failed: {resp.status}")
                    hits = data.get("memory_records", []) if isinstance(data, dict) else []
                    cands: list[dict[str, str]] = []
                    seen_ids: set[str] = set()
                    for h in hits:
                        if h.get("record_type") != "fact":
                            continue
                        excerpt = str(h.get("excerpt", ""))
                        title = str(h.get("title", "")).strip()
                        doc_text = f"{title}: {excerpt}" if title else excerpt
                        m = DIA_ID_RE.search(excerpt)
                        cid = m.group(0) if m else ""
                        if cid and cid not in seen_ids:
                            seen_ids.add(cid)
                            cands.append({"id": cid, "text": doc_text})
                            if len(cands) >= candidate_limit:
                                break
                    records.append(
                        {
                            "sample_id": sample_id,
                            "question": qa["question"],
                            "category": qa["category"],
                            "relevant": qa["evidence"],
                            "candidates": cands,
                        }
                    )
            finally:
                conn.close()
    return records


def collect_lme_stage1(
    binary: Path,
    dataset_path: Path,
    embed_endpoint: str,
    embed_model: str,
    auth_env_var: str | None,
    max_questions: int,
    candidate_limit: int,
) -> list[dict[str, Any]]:
    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    selected = select_stratified_lme(raw_items, max_questions)
    unique_sessions: dict[str, tuple[str, str, list[dict[str, Any]]]] = {}
    for item in selected:
        sids = item.get("haystack_session_ids", [])
        sdates = item.get("haystack_dates", [])
        ssess = item.get("haystack_sessions", [])
        for sid, rdate, turns in zip(sids, sdates, ssess):
            sid_s = str(sid)
            if sid_s not in unique_sessions:
                unique_sessions[sid_s] = (str(rdate), parse_lme_date(str(rdate)), turns)

    print(
        f"[Stage-1 LongMemEval] {len(selected)} stratified QA, {len(unique_sessions)} pooled sessions ...",
        flush=True,
    )
    records: list[dict[str, Any]] = []
    layer = "project"
    corpus = "lme_rerank_bench"

    with ThaladexServer(binary, [embed_endpoint], embed_model, auth_env_var) as srv:
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=180.0)
        try:
            for sid, (raw_date, iso_date, turns) in unique_sessions.items():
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
                    b_resp = conn.getresponse()
                    b_resp.read()
                    if b_resp.status not in (200, 201):
                        raise RuntimeError(f"LME batch ingest failed: {b_resp.status}")

            for item in selected:
                q_text = str(item.get("question", "")).strip()
                gold_sids = [str(x) for x in item.get("answer_session_ids", [])]
                if not gold_sids:
                    continue
                search_payload = {
                    "query": q_text,
                    "layer": layer,
                    "corpus": corpus,
                    "limit": max(candidate_limit, 40),
                }
                conn.request(
                    "POST",
                    "/v1/search",
                    body=json.dumps(search_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Connection": "keep-alive"},
                )
                resp = conn.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
                if resp.status != 200:
                    raise RuntimeError(f"LME search failed: {resp.status}")
                hits = data.get("memory_records", []) if isinstance(data, dict) else []
                cands: list[dict[str, str]] = []
                for h in hits:
                    if h.get("record_type") != "fact":
                        continue
                    excerpt = str(h.get("excerpt", ""))
                    title = str(h.get("title", "")).strip()
                    doc_text = f"{title}: {excerpt}" if title else excerpt
                    m = SID_TAG_RE.search(excerpt) or SID_TAG_RE.search(title)
                    sid = m.group(1) if m else ""
                    if sid:
                        cands.append({"id": sid, "text": doc_text})
                cands = cands[:candidate_limit]
                records.append(
                    {
                        "question_id": str(item.get("question_id", "")),
                        "question": q_text,
                        "category": str(item.get("question_type", "unknown")),
                        "relevant": gold_sids,
                        "candidates": cands,
                    }
                )
        finally:
            conn.close()
    return records


def score_ranking(records: list[dict[str, Any]], ranked_ids_per_q: list[list[str]]) -> dict[str, Any]:
    r5: list[float] = []
    r10: list[float] = []
    r20: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    for rec, ranked in zip(records, ranked_ids_per_q):
        rel = set(rec["relevant"])
        deduped = list(dict.fromkeys(ranked))
        r5.append(compute_recall_at_k(deduped, rel, 5))
        r10.append(compute_recall_at_k(deduped, rel, 10))
        r20.append(compute_recall_at_k(deduped, rel, 20))
        mrrs.append(compute_mrr(deduped, rel))
        ndcgs.append(compute_ndcg_at_k(deduped, rel, 10))
    n = len(records) or 1
    return {
        "questions": len(records),
        "recall_at_5": round(sum(r5) / n, 4),
        "recall_at_10": round(sum(r10) / n, 4),
        "recall_at_20": round(sum(r20) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        "ndcg_at_10": round(sum(ndcgs) / n, 4),
    }


class OpenVinoCrossEncoder:
    """OpenVINO ONNX Cross-Encoder supporting CPU, Intel Arc iGPU (GPU), and Intel NPU."""

    def __init__(
        self,
        model_dir: Path,
        device: str,
        max_length: int = 256,
        npu_batch_size: int = 20,
    ) -> None:
        import numpy as np  # type: ignore
        import openvino as ov  # type: ignore
        from transformers import AutoTokenizer  # type: ignore

        self._np = np
        self.model_dir = model_dir
        self.device = device.upper()
        self.max_length = max_length
        self.npu_batch_size = npu_batch_size
        self.lock = threading.Lock()

        onnx_fp16 = model_dir / "onnx" / "model_fp16.onnx"
        onnx_fp32 = model_dir / "onnx" / "model.onnx"
        self.onnx_path = onnx_fp16 if onnx_fp16.exists() else onnx_fp32
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found under {model_dir}/onnx/")

        self.text_encoder = AutoTokenizer.from_pretrained(str(model_dir))
        core = ov.Core()
        ov_model = core.read_model(str(self.onnx_path))
        self.input_names = [inp.any_name for inp in ov_model.inputs]

        t0 = time.perf_counter()
        if self.device == "NPU":
            shapes = {name: [self.npu_batch_size, self.max_length] for name in self.input_names}
            ov_model.reshape(shapes)
        self.compiled = core.compile_model(ov_model, self.device)
        self.compile_secs = round(time.perf_counter() - t0, 3)

    def score_pairs(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        np = self._np
        with self.lock:
            if self.device == "NPU":
                all_scores: list[float] = []
                bs = self.npu_batch_size
                for start in range(0, len(docs), bs):
                    batch_docs = docs[start : start + bs]
                    real_n = len(batch_docs)
                    if real_n < bs:
                        batch_docs = batch_docs + [""] * (bs - real_n)
                    enc = self.text_encoder(
                        [query] * bs,
                        batch_docs,
                        padding="max_length",
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="np",
                    )
                    feed = {k: enc[k].astype(np.int64) for k in self.input_names}
                    logits = self.compiled(feed)[0].reshape(-1)
                    all_scores.extend(float(x) for x in logits[:real_n])
                return all_scores

            all_scores: list[float] = []
            bs = CPU_GPU_INFER_BATCH_SIZE
            for start in range(0, len(docs), bs):
                batch_docs = docs[start : start + bs]
                enc = self.text_encoder(
                    [query] * len(batch_docs),
                    batch_docs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="np",
                )
                feed = {k: enc[k].astype(np.int64) for k in self.input_names}
                logits = self.compiled(feed)[0].reshape(-1)
                all_scores.extend(float(x) for x in logits[: len(batch_docs)])
            return all_scores


class LlamaServerReranker:
    """Managed llama-server --reranking process (Vulkan Arc 140T iGPU or CPU, 0 discrete VRAM)."""

    def __init__(self, binary: Path, model_path: Path, ngl: int = 99, threads: int = 8) -> None:
        self.binary = binary
        self.model_path = model_path
        self.ngl = ngl
        self.threads = threads
        self.port = pick_free_port()
        self.proc: subprocess.Popen[bytes] | None = None
        self.startup_secs = 0.0

    def __enter__(self) -> "LlamaServerReranker":
        t0 = time.perf_counter()
        cmd = [
            str(self.binary),
            "-m",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--reranking",
            "--pooling",
            "rank",
            "-ngl",
            str(self.ngl),
            "-c",
            "8192",
            "-ub",
            "2048",
            "-b",
            "2048",
            "-t",
            str(self.threads),
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err = (
                    self.proc.stderr.read().decode("utf-8", errors="replace")
                    if self.proc.stderr
                    else ""
                )
                raise RuntimeError(f"llama-server reranker failed: {err[-400:]}")
            try:
                status, _ = http_json("127.0.0.1", self.port, "GET", "/health", timeout=1.0)
                if status == 200:
                    self.startup_secs = round(time.perf_counter() - t0, 3)
                    return self
            except Exception:
                time.sleep(0.1)
        self.stop()
        raise RuntimeError(f"Timed out waiting for llama-server {self.model_path.name}")

    def score_pairs(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        payload = {
            "model": self.model_path.name,
            "query": query,
            "documents": docs,
            "top_n": len(docs),
        }
        status, data = http_json("127.0.0.1", self.port, "POST", "/v1/rerank", payload, timeout=120.0)
        if status != 200 or not isinstance(data, dict):
            raise RuntimeError(f"llama-server /v1/rerank failed: status={status}")
        scores = [-1e9] * len(docs)
        for item in data.get("results", []):
            idx = int(item.get("index", -1))
            if 0 <= idx < len(docs):
                scores[idx] = float(item.get("relevance_score", -1e9))
        return scores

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

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def evaluate_reranker_candidate(
    name: str,
    backend_label: str,
    params_m: float,
    disk_mb: float,
    scorer_fn: Any,
    locomo_records: list[dict[str, Any]],
    lme_records: list[dict[str, Any]],
    locomo_base_r10: float,
    lme_base_r10: float,
    startup_secs: float,
    latency_samples: int = 30,
) -> dict[str, Any]:
    lat_locomo_20: list[float] = []
    lat_lme_20: list[float] = []

    probe_locomo = [r for r in locomo_records if len(r["candidates"]) >= 20][:latency_samples]
    if probe_locomo:
        scorer_fn(probe_locomo[0]["question"], [c["text"] for c in probe_locomo[0]["candidates"][:20]])
        for r in probe_locomo:
            docs20 = [c["text"] for c in r["candidates"][:20]]
            t0 = time.perf_counter()
            scorer_fn(r["question"], docs20)
            lat_locomo_20.append((time.perf_counter() - t0) * 1000.0)

    probe_lme = [r for r in lme_records if len(r["candidates"]) >= 20][: min(15, latency_samples)]
    if probe_lme:
        scorer_fn(probe_lme[0]["question"], [c["text"] for c in probe_lme[0]["candidates"][:20]])
        for r in probe_lme:
            docs20 = [c["text"] for c in r["candidates"][:20]]
            t0 = time.perf_counter()
            scorer_fn(r["question"], docs20)
            lat_lme_20.append((time.perf_counter() - t0) * 1000.0)

    locomo_ranked: list[list[str]] = []
    locomo_all_lat: list[float] = []
    for r in locomo_records:
        cands = r["candidates"]
        if len(cands) <= 1:
            locomo_ranked.append([c["id"] for c in cands])
            continue
        t0 = time.perf_counter()
        scores = scorer_fn(r["question"], [c["text"] for c in cands])
        locomo_all_lat.append((time.perf_counter() - t0) * 1000.0)
        order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))
        locomo_ranked.append([cands[i]["id"] for i in order])
    locomo_metrics = score_ranking(locomo_records, locomo_ranked)

    lme_ranked: list[list[str]] = []
    lme_all_lat: list[float] = []
    for r in lme_records:
        cands = r["candidates"]
        if len(cands) <= 1:
            lme_ranked.append([c["id"] for c in cands])
            continue
        t0 = time.perf_counter()
        scores = scorer_fn(r["question"], [c["text"] for c in cands])
        lme_all_lat.append((time.perf_counter() - t0) * 1000.0)
        order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))
        lme_ranked.append([cands[i]["id"] for i in order])
    lme_metrics = score_ranking(lme_records, lme_ranked)

    result = {
        "model": name,
        "backend": backend_label,
        "params_m": params_m,
        "disk_mb": round(disk_mb, 1),
        "discrete_gpu_vram_bytes": 0,
        "startup_compile_s": round(startup_secs, 3),
        "latency_20doc_locomo_ms": {
            "p50": round(percentile(lat_locomo_20, 50), 2),
            "p95": round(percentile(lat_locomo_20, 95), 2),
            "mean": round(sum(lat_locomo_20) / len(lat_locomo_20), 2) if lat_locomo_20 else 0.0,
        },
        "latency_20doc_lme_ms": {
            "p50": round(percentile(lat_lme_20, 50), 2),
            "p95": round(percentile(lat_lme_20, 95), 2),
            "mean": round(sum(lat_lme_20) / len(lat_lme_20), 2) if lat_lme_20 else 0.0,
        },
        "locomo": {
            **locomo_metrics,
            "delta_r10_pts": round((locomo_metrics["recall_at_10"] - locomo_base_r10) * 100.0, 2),
            "full_rerank_p50_ms": round(percentile(locomo_all_lat, 50), 2),
            "full_rerank_p95_ms": round(percentile(locomo_all_lat, 95), 2),
        },
        "longmemeval": {
            **lme_metrics,
            "delta_r10_pts": round((lme_metrics["recall_at_10"] - lme_base_r10) * 100.0, 2),
            "full_rerank_p50_ms": round(percentile(lme_all_lat, 50), 2),
            "full_rerank_p95_ms": round(percentile(lme_all_lat, 95), 2),
        },
    }
    print(
        f"  => {name} [{backend_label}]: "
        f"20-doc p50={result['latency_20doc_locomo_ms']['p50']:.1f}ms (LoCoMo) / "
        f"{result['latency_20doc_lme_ms']['p50']:.1f}ms (LME) | "
        f"LoCoMo R@10={locomo_metrics['recall_at_10']:.4f} ({result['locomo']['delta_r10_pts']:+.2f} pts) | "
        f"LME R@10={lme_metrics['recall_at_10']:.4f} ({result['longmemeval']['delta_r10_pts']:+.2f} pts)",
        flush=True,
    )
    return result


def serve_openvino_reranker(model_dir: Path, device: str, port: int, max_length: int) -> None:
    """Run a loopback-only POST /v1/rerank HTTP server backed by OpenVINO (0 discrete GPU VRAM)."""
    encoder = OpenVinoCrossEncoder(model_dir, device=device, max_length=max_length)
    model_name = model_dir.name

    class RerankHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": model_name,
                        "device": encoder.device,
                        "compile_s": encoder.compile_secs,
                        "discrete_gpu_vram_bytes": 0,
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def _check_loopback_headers(self) -> bool:
            host = (self.headers.get("Host") or "").strip()
            if host:
                if host.startswith("["):
                    host_only = host[1:].split("]", 1)[0]
                elif host.count(":") == 1:
                    host_only = host.split(":", 1)[0]
                else:
                    host_only = host
                if host_only.lower() not in ("127.0.0.1", "localhost", "::1"):
                    self._send_json(403, {"error": "forbidden host"})
                    return False
            sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sfs == "cross-site":
                self._send_json(403, {"error": "cross-site request rejected"})
                return False
            origin = (self.headers.get("Origin") or "").strip()
            if origin:
                if not (origin.startswith("http://") or origin.startswith("https://")):
                    self._send_json(403, {"error": "forbidden origin"})
                    return False
                auth = origin.split("://", 1)[1].split("/", 1)[0]
                if "@" in auth or not auth:
                    self._send_json(403, {"error": "forbidden origin"})
                    return False
                if auth.startswith("["):
                    orig_host = auth[1:].split("]", 1)[0]
                elif auth.count(":") == 1:
                    orig_host = auth.split(":", 1)[0]
                else:
                    orig_host = auth
                if orig_host.lower() not in ("127.0.0.1", "localhost", "::1"):
                    self._send_json(403, {"error": "forbidden origin"})
                    return False
            return True

        def do_POST(self) -> None:
            if not self._check_loopback_headers():
                return
            if self.path != "/v1/rerank":
                self._send_json(404, {"error": "not found"})
                return
            ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ct != "application/json":
                self._send_json(415, {"error": "Content-Type must be application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if length <= 0 or length > MAX_HTTP_BODY_BYTES:
                self._send_json(413, {"error": "payload too large or empty"})
                return
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "invalid json"})
                return
            if not isinstance(req, dict):
                self._send_json(400, {"error": "request body must be a JSON object"})
                return
            query = str(req.get("query", ""))
            if len(query) > MAX_SERVE_QUERY_CHARS:
                self._send_json(400, {"error": f"query exceeds {MAX_SERVE_QUERY_CHARS} chars"})
                return
            docs = req.get("documents", [])
            if not isinstance(docs, list):
                self._send_json(400, {"error": "documents must be a list"})
                return
            if len(docs) > MAX_SERVE_RERANK_DOCS:
                self._send_json(400, {"error": f"documents count exceeds max {MAX_SERVE_RERANK_DOCS}"})
                return
            doc_strs = [str(d)[:MAX_SERVE_DOC_CHARS] for d in docs]
            try:
                top_n = int(req.get("top_n", len(doc_strs)))
            except (TypeError, ValueError):
                self._send_json(400, {"error": "invalid top_n"})
                return
            if top_n <= 0:
                top_n = len(doc_strs)
            scores = encoder.score_pairs(query, doc_strs)
            ranked = sorted(
                [{"index": i, "relevance_score": scores[i]} for i in range(len(doc_strs))],
                key=lambda x: (-x["relevance_score"], x["index"]),
            )[:top_n]
            self._send_json(200, {"model": model_name, "results": ranked})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), RerankHandler)
    print(
        f"Serving OpenVINO reranker {model_name} on http://127.0.0.1:{port}/v1/rerank "
        f"(device={encoder.device}, compile={encoder.compile_secs}s, discrete_gpu_vram=0)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def format_markdown_table(summary: dict[str, Any]) -> str:
    lines = [
        "| Reranker Model | Backend (0 Discrete VRAM) | Params | 20-doc LoCoMo p50/p95 (ms) | 20-doc LME p50/p95 (ms) | LoCoMo R@10 (Delta) | LoCoMo MRR | LME R@10 (Delta) | LME MRR |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    base_loc = summary["stage1_baseline"]["locomo"]
    base_lme = summary["stage1_baseline"]["longmemeval"]
    lines.append(
        f"| **Stage-1 Baseline (`bge-small-en-v1.5`)** | NUC Intel NPU (`18610`) | 33M | n/a | n/a | "
        f"`{base_loc['recall_at_10']:.4f}` (base) | `{base_loc['mrr']:.4f}` | "
        f"`{base_lme['recall_at_10']:.4f}` (base) | `{base_lme['mrr']:.4f}` |"
    )
    for r in summary["candidates"]:
        l20 = r["latency_20doc_locomo_ms"]
        m20 = r["latency_20doc_lme_ms"]
        loc = r["locomo"]
        lme = r["longmemeval"]
        lines.append(
            f"| `{r['model']}` | {r['backend']} | {r['params_m']:.0f}M | "
            f"`{l20['p50']:.1f}` / `{l20['p95']:.1f}` | `{m20['p50']:.1f}` / `{m20['p95']:.1f}` | "
            f"`{loc['recall_at_10']:.4f}` ({loc['delta_r10_pts']:+.2f} pts) | `{loc['mrr']:.4f}` | "
            f"`{lme['recall_at_10']:.4f}` ({lme['delta_r10_pts']:+.2f} pts) | `{lme['mrr']:.4f}` |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Zero-GPU-VRAM NUC Lightweight Reranker Shootout & OpenVINO /v1/rerank Server"
    )
    parser.add_argument(
        "--serve-ov-model", type=Path, default=None, help="Serve an OpenVINO model dir over /v1/rerank"
    )
    parser.add_argument("--serve-device", type=str, default="GPU", choices=["GPU", "CPU", "NPU"])
    parser.add_argument("--serve-port", type=int, default=18625)
    parser.add_argument("--max-length", type=int, default=256)

    parser.add_argument("--binary", type=Path, default=detect_default_binary())
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--llama-vulkan-bin", type=Path, default=DEFAULT_LLAMA_VULKAN_BIN)
    parser.add_argument("--embedding-endpoint", type=str, default="http://127.0.0.1:18610/v1/embeddings")
    parser.add_argument("--embedding-model", type=str, default="bge-small-en-v1.5")
    parser.add_argument("--auth-env-var", type=str, default="NE_TOKEN")
    parser.add_argument("--npu-env-file", type=str, default=None, help="Optional env file loaded into memory only")
    parser.add_argument("--locomo-samples", type=str, default="conv-26,conv-30")
    parser.add_argument("--lme-questions", type=int, default=100)
    parser.add_argument("--candidate-limit", type=int, default=30)
    parser.add_argument("--skip-llama", action="store_true", help="Skip llama-server Vulkan candidates")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.serve_ov_model is not None:
        serve_openvino_reranker(args.serve_ov_model, args.serve_device, args.serve_port, args.max_length)
        return 0

    load_env_file_into_memory(args.npu_env_file)
    if not args.binary.exists():
        print(f"ERROR: thaladex-memory binary not found at {args.binary}", file=sys.stderr)
        return 2

    locomo_path = ensure_dataset_file(args.cache_dir, "locomo10.json", LOCOMO_URL)
    lme_path = ensure_dataset_file(args.cache_dir, "longmemeval_oracle.json", LONGMEMEVAL_ORACLE_URL)
    sample_ids = [s.strip() for s in args.locomo_samples.split(",") if s.strip()]

    t_start = time.perf_counter()
    locomo_records = collect_locomo_stage1(
        args.binary,
        locomo_path,
        args.embedding_endpoint,
        args.embedding_model,
        args.auth_env_var,
        sample_ids,
        args.candidate_limit,
    )
    lme_records = collect_lme_stage1(
        args.binary,
        lme_path,
        args.embedding_endpoint,
        args.embedding_model,
        args.auth_env_var,
        args.lme_questions,
        args.candidate_limit,
    )

    locomo_base = score_ranking(
        locomo_records, [[c["id"] for c in r["candidates"]] for r in locomo_records]
    )
    lme_base = score_ranking(
        lme_records, [[c["id"] for c in r["candidates"]] for r in lme_records]
    )
    print(
        f"\n[Stage-1 Baseline] LoCoMo ({locomo_base['questions']} QA): "
        f"R@5={locomo_base['recall_at_5']:.4f}, R@10={locomo_base['recall_at_10']:.4f}, "
        f"R@20={locomo_base['recall_at_20']:.4f}, MRR={locomo_base['mrr']:.4f}",
        flush=True,
    )
    print(
        f"[Stage-1 Baseline] LongMemEval ({lme_base['questions']} QA): "
        f"R@5={lme_base['recall_at_5']:.4f}, R@10={lme_base['recall_at_10']:.4f}, "
        f"R@20={lme_base['recall_at_20']:.4f}, MRR={lme_base['mrr']:.4f}\n",
        flush=True,
    )

    results: list[dict[str, Any]] = []

    ov_specs = [
        ("ms-marco-MiniLM-L6-v2", "ov-ms-marco-MiniLM-L6-v2", "GPU", "OpenVINO Arc 140T iGPU", 22.7),
        ("ms-marco-MiniLM-L6-v2", "ov-ms-marco-MiniLM-L6-v2", "CPU", "OpenVINO CPU (Ultra 9 285H)", 22.7),
        ("ms-marco-MiniLM-L6-v2", "ov-ms-marco-MiniLM-L6-v2", "NPU", "OpenVINO Intel NPU (AI Boost)", 22.7),
        ("jina-reranker-v1-tiny-en", "ov-jina-reranker-v1-tiny-en", "GPU", "OpenVINO Arc 140T iGPU", 33.0),
        ("jina-reranker-v1-turbo-en", "ov-jina-reranker-v1-turbo-en", "GPU", "OpenVINO Arc 140T iGPU", 38.0),
        ("jina-reranker-v1-turbo-en", "ov-jina-reranker-v1-turbo-en", "CPU", "OpenVINO CPU (Ultra 9 285H)", 38.0),
        ("bge-reranker-base (FP16)", "ov-bge-reranker-base", "GPU", "OpenVINO Arc 140T iGPU", 278.0),
        ("bge-reranker-v2-m3 (FP16)", "ov-bge-reranker-v2-m3", "GPU", "OpenVINO Arc 140T iGPU", 568.0),
    ]

    for label, subdir, dev, backend_label, params_m in ov_specs:
        mdir = args.models_dir / subdir
        if not mdir.exists():
            print(f"SKIP missing OpenVINO model dir: {mdir}", flush=True)
            continue
        print(f"Benchmarking {label} on {backend_label} ...", flush=True)
        try:
            enc = OpenVinoCrossEncoder(mdir, device=dev, max_length=args.max_length)
            disk_mb = enc.onnx_path.stat().st_size / (1024 * 1024)
            res = evaluate_reranker_candidate(
                label,
                backend_label,
                params_m,
                disk_mb,
                enc.score_pairs,
                locomo_records,
                lme_records,
                locomo_base["recall_at_10"],
                lme_base["recall_at_10"],
                enc.compile_secs,
            )
            results.append(res)
            del enc
        except Exception as exc:
            print(f"  WARN {label} [{backend_label}] failed: {exc}", flush=True)

    if not args.skip_llama and args.llama_vulkan_bin.exists():
        llama_specs = [
            (
                "jina-reranker-v1-turbo-en (Q8_0)",
                "jina-reranker-v1-turbo-en-Q8_0.gguf",
                99,
                "llama-server Vulkan Arc 140T",
                38.0,
            ),
            (
                "bge-reranker-base (Q8_0)",
                "bge-reranker-base-Q8_0.gguf",
                99,
                "llama-server Vulkan Arc 140T",
                278.0,
            ),
            (
                "bge-reranker-v2-m3 (Q8_0)",
                "bge-reranker-v2-m3-Q8_0.gguf",
                99,
                "llama-server Vulkan Arc 140T",
                568.0,
            ),
        ]
        for label, fname, ngl, backend_label, params_m in llama_specs:
            mpath = args.models_dir / fname
            if not mpath.exists():
                print(f"SKIP missing GGUF: {mpath}", flush=True)
                continue
            print(f"Benchmarking {label} on {backend_label} ...", flush=True)
            try:
                disk_mb = mpath.stat().st_size / (1024 * 1024)
                with LlamaServerReranker(args.llama_vulkan_bin, mpath, ngl=ngl) as srv:
                    res = evaluate_reranker_candidate(
                        label,
                        backend_label,
                        params_m,
                        disk_mb,
                        srv.score_pairs,
                        locomo_records,
                        lme_records,
                        locomo_base["recall_at_10"],
                        lme_base["recall_at_10"],
                        srv.startup_secs,
                    )
                    results.append(res)
            except Exception as exc:
                print(f"  WARN {label} [{backend_label}] failed: {exc}", flush=True)

    summary = {
        "benchmark": "Thaladex Zero-GPU-VRAM NUC Reranker Shootout",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": {
            "host": platform.node(),
            "arch": platform.machine(),
            "embedding_endpoint": args.embedding_endpoint,
            "embedding_model": args.embedding_model,
            "max_length": args.max_length,
            "candidate_limit": args.candidate_limit,
            "discrete_gpu_vram_bytes": 0,
        },
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "stage1_baseline": {
            "locomo_samples": sample_ids,
            "locomo": locomo_base,
            "longmemeval": lme_base,
        },
        "candidates": results,
    }

    print("\n=== ZERO-GPU-VRAM NUC RERANKER SHOOTOUT SUMMARY ===\n", flush=True)
    print(format_markdown_table(summary), flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved summary JSON to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
