#!/usr/bin/env python3
"""Public LongMemEval retrieval benchmark harness for Thaladex.

Uses Python 3 standard library only (zero external packages).
Auto-downloads xiaowu0162/longmemeval-cleaned (`longmemeval_oracle.json` or
`longmemeval_s_cleaned.json` with `--split s`) into a local cache directory
outside the repository (default: /tmp/thaladex-ext-datasets/).

Evaluates session-level retrieval across all 6 official LongMemEval categories:
  - single-session-user
  - single-session-assistant
  - single-session-preference
  - multi-session
  - temporal-reasoning
  - knowledge-update

Compares three fair ablations over identical turn-aligned session chunks:
  1. Lexical-only (SQLite FTS5 BM25)
  2. Vector-only (exact cosine similarity over same --embedding-endpoint)
  3. Thaladex Hybrid RRF + Entity-Graph PPR (via live POST /v1/search)
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import platform
import re
import secrets
import shutil
import stat
import socket
import sqlite3
import statistics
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
DEFAULT_CACHE_DIR = Path(tempfile.gettempdir()) / f"thaladex-ext-datasets-{os.getuid()}"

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

LONGMEMEVAL_CATEGORIES: list[str] = [
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
]

SID_TAG_RE = re.compile(r"\[SID:([^\]]+)\]")
FTS_SPLIT_RE = re.compile(r"[^0-9A-Za-z_.-]+")
LME_DATE_RE = re.compile(r"^(\d{4})/(\d{2})/(\d{2})\s*\([^)]*\)\s*(\d{2}):(\d{2})")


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


def cosine_sim(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    denom = na * nb
    return dot / denom if denom > 1e-12 else 0.0


def sanitize_fts5_query(query: str) -> str | None:
    """Matches Thaladex MemoryStore::sanitize_fts5_query token rules."""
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


def parse_lme_date(raw: str | None) -> str:
    """Parse LongMemEval date strings like '2023/04/10 (Mon) 17:50' to RFC 3339 UTC."""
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


MAX_DOWNLOAD_BYTES = 256 * 1024 * 1024


def _prepare_private_cache_dir(cache_dir: Path) -> Path:
    if cache_dir.is_symlink():
        raise ValueError(f"Refusing to use symlinked cache directory: {cache_dir}")
    resolved_cache = cache_dir.resolve()
    try:
        resolved_cache.relative_to(REPO_ROOT.resolve())
        raise ValueError(
            f"Refusing to download external dataset inside git repository: {resolved_cache}. "
            "Use a private cache directory outside the repo."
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
    if not stat.S_ISDIR(st_after.st_mode) or stat.S_ISLNK(st_after.st_mode):
        raise ValueError(f"Cache path changed or is not a regular directory: {resolved_cache}")
    if hasattr(os, "getuid") and st_after.st_uid != os.getuid():
        raise ValueError(f"Cache directory is not owned by current user: {resolved_cache}")
    if stat.S_IMODE(st_after.st_mode) & 0o077 != 0:
        raise ValueError(
            f"Refusing to use non-private cache directory (mode {oct(stat.S_IMODE(st_after.st_mode))}): {resolved_cache}"
        )
    return resolved_cache


def _safe_download_to(url: str, target: Path, user_agent: str, timeout: int) -> None:
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked dataset target: {target}")
    tmp_name = f".{target.name}.{os.getpid()}.{secrets.token_hex(12)}.tmp"
    tmp_path = target.parent / tmp_name
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Temporary download path is not a regular file: {tmp_path}")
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
            raise ValueError(f"Refusing to replace symlinked dataset target: {target}")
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


def ensure_dataset(cache_dir: Path, split: str) -> tuple[Path, str]:
    resolved_cache = _prepare_private_cache_dir(cache_dir)
    url, filename = LONGMEMEVAL_URLS[split]
    target = resolved_cache / filename
    if target.is_symlink():
        raise ValueError(f"Refusing to read symlinked dataset file: {target}")
    if target.exists():
        st = os.lstat(target)
        if stat.S_ISREG(st.st_mode) and st.st_size > 1024:
            return target, url

    print(f"Downloading LongMemEval ({split}) to {target} ...", flush=True)
    _safe_download_to(url, target, "thaladex-eval-longmemeval/1.0", 300)
    return target, url


def detect_default_binary() -> Path:
    for cand in (
        REPO_ROOT / "target" / "release" / "thaladex-memory",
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


def fetch_embeddings_batch(
    endpoint: str,
    model: str,
    texts: list[str],
    auth_env_var: str | None = None,
    batch_size: int = 32,
    timeout: float = 60.0,
) -> list[list[float]] | None:
    parsed = urllib.parse.urlparse(endpoint)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/v1/embeddings"
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection

    headers: dict[str, str] = {"Content-Type": "application/json", "Connection": "keep-alive"}
    if auth_env_var:
        auth_val = os.environ.get(auth_env_var, "").strip()
        if auth_val:
            headers["Authorization"] = f"Bearer {auth_val}"

    def _call(inp: Any) -> list[list[float]] | None:
        conn = conn_cls(host, port, timeout=timeout)
        try:
            body = json.dumps({"model": model, "input": inp}).encode("utf-8")
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                return None
            parsed_body = json.loads(raw.decode("utf-8"))
            data = parsed_body.get("data", [])
            if not isinstance(data, list) or not data:
                return None
            data_sorted = sorted(data, key=lambda d: int(d.get("index", 0)))
            vecs: list[list[float]] = []
            for item in data_sorted:
                v = item.get("embedding")
                if not isinstance(v, list) or not v:
                    return None
                vecs.append([float(x) for x in v])
            return vecs
        except Exception:
            return None
        finally:
            conn.close()

    results: list[list[float]] = []
    idx = 0
    while idx < len(texts):
        chunk = texts[idx : idx + batch_size]
        got = _call(chunk if len(chunk) > 1 else chunk[0])
        if got is not None and len(got) == len(chunk):
            results.extend(got)
            idx += len(chunk)
            continue
        for item_text in chunk:
            one = _call(item_text)
            if one is None or len(one) != 1:
                return None
            results.append(one[0])
        idx += len(chunk)
    return results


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
        self.workdir = Path(tempfile.mkdtemp(prefix="thaladex_lme_"))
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
                err_out = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"thaladex-memory exited early (rc={self.proc.returncode}): {err_out[-600:]}")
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


def chunk_session_turns(
    session_id: str,
    raw_date: str,
    iso_date: str,
    turns: list[dict[str, Any]],
    max_chunk_chars: int = 1600,
) -> list[dict[str, Any]]:
    """Group session turns into compact turn-aligned chunks carrying [SID:<id>]."""
    chunks: list[dict[str, Any]] = []
    prefix = f"[SID:{session_id}] ({raw_date})"
    buf_lines: list[str] = []
    buf_len = len(prefix) + 1

    def flush() -> None:
        if not buf_lines:
            return
        body = "\n".join(buf_lines)
        text = f"{prefix}\n{body}"
        if len(text) > 12000:
            text = text[:12000]
        chunks.append(
            {
                "session_id": session_id,
                "raw_date": raw_date,
                "iso_date": iso_date,
                "chunk_idx": len(chunks),
                "statement": text,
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
                "chunk_idx": 0,
                "statement": f"{prefix} (empty session)",
            }
        )
    return chunks


def select_stratified_questions(dataset: list[dict[str, Any]], max_q: int) -> list[dict[str, Any]]:
    """When max_q > 0, sample round-robin across all 6 official categories."""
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


def ingest_sessions_into_corpus(
    srv: ThaladexServer,
    sessions_map: list[tuple[str, str, str, list[dict[str, Any]]]],
    layer: str,
    corpus: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Ingest sessions + turn chunks into one Thaladex corpus; return chunks + stats."""
    all_chunks: list[dict[str, Any]] = []
    used_batch = False
    ingested_chunks = 0
    skipped_chunks = 0

    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=120.0)
    batch_supported: bool | None = None
    try:
        for sid, raw_date, iso_date, turns in sessions_map:
            ep_payload = {
                "layer": layer,
                "corpus": corpus,
                "title": f"[SID:{sid}] Session ({raw_date})",
                "content": f"LongMemEval session [SID:{sid}] recorded on {raw_date} ({len(turns)} turns).",
                "source": f"longmemeval:{sid}",
            }
            ep_body = json.dumps(ep_payload).encode("utf-8")
            conn.request(
                "POST",
                "/v1/memory/episodes",
                body=ep_body,
                headers={"Content-Type": "application/json", "Connection": "keep-alive"},
            )
            ep_resp = conn.getresponse()
            ep_raw = ep_resp.read()
            if ep_resp.status not in (200, 201):
                raise RuntimeError(f"Episode ingest failed for {sid}: status={ep_resp.status}")
            ep_id = int(json.loads(ep_raw.decode("utf-8"))["id"])

            s_chunks = chunk_session_turns(sid, raw_date, iso_date, turns)
            all_chunks.extend(s_chunks)

            if batch_supported is not False:
                fact_items = [
                    {
                        "episode_id": ep_id,
                        "statement": ch["statement"],
                        "confidence": 0.95,
                        "valid_from": ch["iso_date"],
                        "subject": "user",
                        "predicate": "session_chunk",
                        "object": sid,
                        "auto_supersede": False,
                    }
                    for ch in s_chunks
                ]
                b_body = json.dumps({"facts": fact_items}).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/memory/ingest/batch",
                    body=b_body,
                    headers={"Content-Type": "application/json", "Connection": "keep-alive"},
                )
                b_resp = conn.getresponse()
                b_resp.read()
                if b_resp.status in (200, 201):
                    batch_supported = True
                    used_batch = True
                    ingested_chunks += len(s_chunks)
                    continue
                if batch_supported is None:
                    batch_supported = False

            for ch in s_chunks:
                f_payload = {
                    "episode_id": ep_id,
                    "statement": ch["statement"],
                    "confidence": 0.95,
                    "valid_from": ch["iso_date"],
                    "subject": "user",
                    "predicate": "session_chunk",
                    "object": sid,
                    "auto_supersede": False,
                }
                f_body = json.dumps(f_payload).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/memory/facts",
                    body=f_body,
                    headers={"Content-Type": "application/json", "Connection": "keep-alive"},
                )
                f_resp = conn.getresponse()
                f_resp.read()
                if f_resp.status in (200, 201):
                    ingested_chunks += 1
                elif f_resp.status == 422:
                    skipped_chunks += 1
                else:
                    raise RuntimeError(f"Fact ingest failed for {sid}: status={f_resp.status}")
    finally:
        conn.close()

    return all_chunks, {
        "used_batch_endpoint": used_batch,
        "sessions_ingested": len(sessions_map),
        "chunks_ingested": ingested_chunks,
        "chunks_skipped_redaction": skipped_chunks,
    }


def build_fts5_chunk_db(chunks: list[dict[str, Any]]) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, statement TEXT NOT NULL)")
    conn.execute(
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(statement, content='chunks', content_rowid='id', tokenize='unicode61')"
    )
    rows = [(idx + 1, ch["session_id"], ch["statement"]) for idx, ch in enumerate(chunks)]
    conn.executemany("INSERT INTO chunks(id, session_id, statement) VALUES (?, ?, ?)", rows)
    conn.execute("INSERT INTO chunks_fts(rowid, statement) SELECT id, statement FROM chunks")
    return conn


def query_fts5_sessions(conn: sqlite3.Connection, query: str, limit: int = 10) -> list[str]:
    fts_q = sanitize_fts5_query(query)
    if not fts_q:
        return []
    rows = conn.execute(
        """
        SELECT c.session_id
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.rowid
        WHERE chunks_fts MATCH ?
        ORDER BY bm25(chunks_fts), c.id
        LIMIT ?
        """,
        (fts_q, limit * 8),
    ).fetchall()
    out: list[str] = []
    seen: set[str] = set()
    for (sid,) in rows:
        s = str(sid)
        if s not in seen:
            seen.add(s)
            out.append(s)
            if len(out) >= limit:
                break
    return out


def extract_sessions_from_memory_hits(mem_hits: list[dict[str, Any]], limit: int = 10) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for hit in mem_hits:
        text = str(hit.get("excerpt", "")) + " " + str(hit.get("title", ""))
        m = SID_TAG_RE.search(text)
        if m:
            sid = m.group(1)
            if sid not in seen:
                seen.add(sid)
                out.append(sid)
                if len(out) >= limit:
                    break
    return out


def init_metric_bucket() -> dict[str, list[float]]:
    return {"r5": [], "r10": [], "mrr": [], "ndcg10": [], "lat_ms": []}


def summarize_bucket(bucket: dict[str, list[float]]) -> dict[str, Any]:
    n = len(bucket["r5"])
    if n == 0:
        return {
            "questions": 0,
            "recall_at_5": 0.0,
            "recall_at_10": 0.0,
            "mrr": 0.0,
            "ndcg_at_10": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
        }
    return {
        "questions": n,
        "recall_at_5": round(statistics.mean(bucket["r5"]), 4),
        "recall_at_10": round(statistics.mean(bucket["r10"]), 4),
        "mrr": round(statistics.mean(bucket["mrr"]), 4),
        "ndcg_at_10": round(statistics.mean(bucket["ndcg10"]), 4),
        "p50_ms": round(percentile(bucket["lat_ms"], 50), 2),
        "p95_ms": round(percentile(bucket["lat_ms"], 95), 2),
    }


def record_metrics(
    overall: dict[str, list[float]],
    by_cat: dict[str, dict[str, list[float]]],
    cat: str,
    retrieved: list[str],
    relevant: set[str],
    elapsed_ms: float,
) -> None:
    r5 = compute_recall_at_k(retrieved, relevant, 5)
    r10 = compute_recall_at_k(retrieved, relevant, 10)
    mrr = compute_mrr(retrieved, relevant)
    ndcg10 = compute_ndcg_at_k(retrieved, relevant, 10)
    for target in (overall, by_cat.setdefault(cat, init_metric_bucket())):
        target["r5"].append(r5)
        target["r10"].append(r10)
        target["mrr"].append(mrr)
        target["ndcg10"].append(ndcg10)
        target["lat_ms"].append(elapsed_ms)


def rank_vector_sessions(
    q_vec: list[float],
    chunk_vecs: list[tuple[str, list[float]]],
    limit: int = 10,
) -> list[str]:
    best_by_sid: dict[str, float] = {}
    for sid, cvec in chunk_vecs:
        sim = cosine_sim(q_vec, cvec)
        prev = best_by_sid.get(sid)
        if prev is None or sim > prev:
            best_by_sid[sid] = sim
    ordered = sorted(best_by_sid.items(), key=lambda x: -x[1])
    return [sid for sid, _ in ordered[:limit]]


def format_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lines: list[str] = []
    lines.append(f"## LongMemEval ({meta['split']}) Public Benchmark Results (Thaladex)")
    lines.append("")
    lines.append(
        f"- Dataset: `xiaowu0162/longmemeval-cleaned` (`split={meta['split']}`) | "
        f"Protocol: `{meta['evaluation_protocol']}` | Questions: `{meta['questions_evaluated']}` | "
        f"Sessions indexed: `{meta['sessions_indexed']}`"
    )
    lines.append(
        f"- Binary: `{meta['binary']}` | Mode: `{meta['embedding_mode']}` (model: `{meta['embedding_model']}`)"
    )
    lines.append("")
    lines.append("### Overall Session Retrieval Quality")
    lines.append("| Pipeline | Session R@5 | Session R@10 | MRR | NDCG@10 | p50 (ms) | p95 (ms) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    pipelines = [
        ("Lexical-only (FTS5 BM25)", report["ablations"]["lexical_only"]),
        ("Vector-only (Exact Cosine)", report["ablations"]["vector_only"]),
        ("Thaladex Hybrid RRF + Entity-Graph PPR", report["ablations"]["thaladex_hybrid"]),
    ]
    for label, pdata in pipelines:
        if not pdata.get("available"):
            lines.append(f"| {label} | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        ov = pdata["overall"]
        lines.append(
            f"| {label} | {ov['recall_at_5']:.4f} | {ov['recall_at_10']:.4f} | "
            f"{ov['mrr']:.4f} | {ov['ndcg_at_10']:.4f} | {ov['p50_ms']:.2f} | {ov['p95_ms']:.2f} |"
        )
    lines.append("")

    lines.append("### Per-Category Breakdown (All 6 Official LongMemEval Categories)")
    lines.append("| Category | Questions | Lexical R@5 | Vector R@5 | Thaladex R@5 | Thaladex R@10 | Thaladex MRR | Thaladex NDCG@10 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    lex_cats = report["ablations"]["lexical_only"].get("by_category", {})
    vec_avail = report["ablations"]["vector_only"].get("available", False)
    vec_cats = report["ablations"]["vector_only"].get("by_category", {})
    thx_cats = report["ablations"]["thaladex_hybrid"].get("by_category", {})
    for cat in LONGMEMEVAL_CATEGORIES:
        t_row = thx_cats.get(cat)
        if not t_row or t_row["questions"] == 0:
            continue
        l_row = lex_cats.get(cat, {})
        v_row = vec_cats.get(cat, {})
        v_str = f"{v_row.get('recall_at_5', 0.0):.4f}" if vec_avail else "n/a"
        lines.append(
            f"| {cat} | {t_row['questions']} | {l_row.get('recall_at_5', 0.0):.4f} | {v_str} | "
            f"{t_row['recall_at_5']:.4f} | {t_row['recall_at_10']:.4f} | "
            f"{t_row['mrr']:.4f} | {t_row['ndcg_at_10']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Public LongMemEval session retrieval evaluator for Thaladex.")
    parser.add_argument("--binary", type=Path, default=None, help="Path to compiled thaladex-memory binary.")
    parser.add_argument(
        "--split",
        choices=("oracle", "s"),
        default="oracle",
        help="LongMemEval split: 'oracle' (pooled cross-question retrieval) or 's' (per-question ~40-session haystacks).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="External cache directory for downloaded LongMemEval JSON (never inside git repo).",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=0,
        help="Maximum questions to evaluate (0 = all; uses stratified round-robin across all 6 categories when > 0).",
    )
    parser.add_argument(
        "--embedding-endpoint",
        type=str,
        default=None,
        help="Optional OpenAI-compatible /v1/embeddings endpoint for Vector-only and Hybrid ablations.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="bge-small-en-v1.5",
        help="Embedding model name (default: bge-small-en-v1.5).",
    )
    parser.add_argument(
        "--api-key-env",
        dest="auth_env_var",
        type=str,
        default=None,
        help="Optional environment variable name holding bearer token for --embedding-endpoint.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_CACHE_DIR / "longmemeval_results.json",
        help="Path to write JSON benchmark report.",
    )
    args = parser.parse_args()

    binary = args.binary.resolve() if args.binary else detect_default_binary()
    if not binary.exists():
        print(f"ERROR: thaladex-memory binary not found at {binary}", file=sys.stderr)
        return 2

    dataset_path, dataset_url = ensure_dataset(args.cache_dir, args.split)
    raw_data = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list):
        raise RuntimeError("Unexpected LongMemEval JSON format (expected JSON array).")

    questions = select_stratified_questions(raw_data, args.max_questions)
    endpoints = [args.embedding_endpoint] if args.embedding_endpoint else []

    has_per_q_distractors = any(
        len(set(q.get("haystack_session_ids", []))) > len(set(q.get("answer_session_ids", [])))
        for q in questions
    )
    eval_protocol = "per_question_haystack" if has_per_q_distractors else "pooled_oracle_sessions"

    lex_overall = init_metric_bucket()
    lex_by_cat: dict[str, dict[str, list[float]]] = {}
    vec_overall = init_metric_bucket()
    vec_by_cat: dict[str, dict[str, list[float]]] = {}
    thx_overall = init_metric_bucket()
    thx_by_cat: dict[str, dict[str, list[float]]] = {}

    vec_available = bool(endpoints)
    vec_failure_reason: str | None = None if endpoints else "no_embedding_endpoint_configured"
    total_sessions_indexed = 0
    total_chunks_ingested = 0
    batch_endpoint_used = False

    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t_start = time.perf_counter()

    layer = "episodic"

    with ThaladexServer(
        binary=binary,
        endpoints=endpoints,
        model=args.embedding_model,
        auth_env_var=args.auth_env_var if endpoints else None,
    ) as srv:
        if eval_protocol == "pooled_oracle_sessions":
            unique_sessions: dict[str, tuple[str, str, str, list[dict[str, Any]]]] = {}
            for q in questions:
                h_ids = q.get("haystack_session_ids", [])
                h_dates = q.get("haystack_dates", [])
                h_sess = q.get("haystack_sessions", [])
                for sid, hdate, turns in zip(h_ids, h_dates, h_sess):
                    sid_s = str(sid)
                    if sid_s not in unique_sessions:
                        unique_sessions[sid_s] = (sid_s, str(hdate), parse_lme_date(hdate), turns)

            session_list = list(unique_sessions.values())
            corpus = "lme-oracle-pool"
            print(
                f"LongMemEval (oracle pooled): indexing {len(session_list)} unique sessions "
                f"for {len(questions)} questions ...",
                flush=True,
            )
            chunks, ingest_info = ingest_sessions_into_corpus(srv, session_list, layer, corpus)
            total_sessions_indexed = ingest_info["sessions_ingested"]
            total_chunks_ingested = ingest_info["chunks_ingested"]
            batch_endpoint_used = ingest_info["used_batch_endpoint"]

            if endpoints:
                for _ in range(15):
                    st_r, r_resp = srv.post("/v1/reindex", {}, timeout=180.0)
                    if st_r != 200 or not isinstance(r_resp, dict):
                        break
                    if int(r_resp.get("memory_embedded", 0)) == 0:
                        break

            fts_conn = build_fts5_chunk_db(chunks)
            chunk_vecs: list[tuple[str, list[float]]] = []
            if vec_available and endpoints:
                vecs = fetch_embeddings_batch(
                    endpoints[0],
                    args.embedding_model,
                    [ch["statement"] for ch in chunks],
                    auth_env_var=args.auth_env_var,
                )
                if vecs is None or len(vecs) != len(chunks):
                    vec_available = False
                    vec_failure_reason = "embedding_endpoint_failed_during_chunk_encode"
                else:
                    chunk_vecs = [(ch["session_id"], v) for ch, v in zip(chunks, vecs)]

            for q in questions:
                q_text = str(q.get("question", "")).strip()
                q_type = str(q.get("question_type", "unknown"))
                ans_set = {str(s) for s in q.get("answer_session_ids", [])}
                if not ans_set:
                    continue

                t0 = time.perf_counter()
                lex_sids = query_fts5_sessions(fts_conn, q_text, limit=10)
                record_metrics(lex_overall, lex_by_cat, q_type, lex_sids, ans_set, (time.perf_counter() - t0) * 1000.0)

                if vec_available and endpoints and chunk_vecs:
                    t0 = time.perf_counter()
                    q_vecs = fetch_embeddings_batch(
                        endpoints[0],
                        args.embedding_model,
                        [q_text],
                        auth_env_var=args.auth_env_var,
                        batch_size=1,
                    )
                    if q_vecs and len(q_vecs) == 1:
                        vec_sids = rank_vector_sessions(q_vecs[0], chunk_vecs, limit=10)
                        record_metrics(
                            vec_overall, vec_by_cat, q_type, vec_sids, ans_set, (time.perf_counter() - t0) * 1000.0
                        )
                    else:
                        vec_available = False
                        vec_failure_reason = "embedding_endpoint_failed_during_query_encode"

                t0 = time.perf_counter()
                st, resp = srv.post(
                    "/v1/search",
                    {"query": q_text, "layer": layer, "corpus": corpus, "limit": 40},
                )
                thx_ms = (time.perf_counter() - t0) * 1000.0
                if st != 200 or not isinstance(resp, dict):
                    raise RuntimeError(f"Thaladex search failed on {q.get('question_id')}: status={st}")
                thx_sids = extract_sessions_from_memory_hits(resp.get("memory_records", []), limit=10)
                record_metrics(thx_overall, thx_by_cat, q_type, thx_sids, ans_set, thx_ms)

            fts_conn.close()
        else:
            for q_idx, q in enumerate(questions, start=1):
                qid = str(q.get("question_id", f"q{q_idx}"))
                q_text = str(q.get("question", "")).strip()
                q_type = str(q.get("question_type", "unknown"))
                ans_set = {str(s) for s in q.get("answer_session_ids", [])}
                if not ans_set:
                    continue

                h_ids = q.get("haystack_session_ids", [])
                h_dates = q.get("haystack_dates", [])
                h_sess = q.get("haystack_sessions", [])
                session_list = [
                    (str(sid), str(hdate), parse_lme_date(hdate), turns)
                    for sid, hdate, turns in zip(h_ids, h_dates, h_sess)
                ]
                corpus = f"lme-s-{q_idx:04d}"
                if q_idx == 1 or q_idx % 10 == 0 or q_idx == len(questions):
                    print(
                        f"[{q_idx}/{len(questions)}] LongMemEval-S {qid} ({q_type}, {len(session_list)} sessions)",
                        flush=True,
                    )

                chunks, ingest_info = ingest_sessions_into_corpus(srv, session_list, layer, corpus)
                total_sessions_indexed += ingest_info["sessions_ingested"]
                total_chunks_ingested += ingest_info["chunks_ingested"]
                if ingest_info["used_batch_endpoint"]:
                    batch_endpoint_used = True

                fts_conn = build_fts5_chunk_db(chunks)
                t0 = time.perf_counter()
                lex_sids = query_fts5_sessions(fts_conn, q_text, limit=10)
                record_metrics(lex_overall, lex_by_cat, q_type, lex_sids, ans_set, (time.perf_counter() - t0) * 1000.0)
                fts_conn.close()

                if vec_available and endpoints:
                    vecs = fetch_embeddings_batch(
                        endpoints[0],
                        args.embedding_model,
                        [ch["statement"] for ch in chunks],
                        auth_env_var=args.auth_env_var,
                    )
                    if vecs is not None and len(vecs) == len(chunks):
                        chunk_vecs = [(ch["session_id"], v) for ch, v in zip(chunks, vecs)]
                        t0 = time.perf_counter()
                        q_vecs = fetch_embeddings_batch(
                            endpoints[0],
                            args.embedding_model,
                            [q_text],
                            auth_env_var=args.auth_env_var,
                            batch_size=1,
                        )
                        if q_vecs and len(q_vecs) == 1:
                            vec_sids = rank_vector_sessions(q_vecs[0], chunk_vecs, limit=10)
                            record_metrics(
                                vec_overall, vec_by_cat, q_type, vec_sids, ans_set, (time.perf_counter() - t0) * 1000.0
                            )
                        else:
                            vec_available = False
                            vec_failure_reason = "embedding_endpoint_failed_during_query_encode"
                    else:
                        vec_available = False
                        vec_failure_reason = "embedding_endpoint_failed_during_chunk_encode"

                t0 = time.perf_counter()
                st, resp = srv.post(
                    "/v1/search",
                    {"query": q_text, "layer": layer, "corpus": corpus, "limit": 40},
                )
                thx_ms = (time.perf_counter() - t0) * 1000.0
                if st != 200 or not isinstance(resp, dict):
                    raise RuntimeError(f"Thaladex search failed on {qid}: status={st}")
                thx_sids = extract_sessions_from_memory_hits(resp.get("memory_records", []), limit=10)
                record_metrics(thx_overall, thx_by_cat, q_type, thx_sids, ans_set, thx_ms)

    elapsed_s = round(time.perf_counter() - t_start, 2)

    def build_cat_map(by_cat: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for cat in LONGMEMEVAL_CATEGORIES:
            if cat in by_cat:
                out[cat] = summarize_bucket(by_cat[cat])
        for cat in sorted(by_cat.keys()):
            if cat not in out:
                out[cat] = summarize_bucket(by_cat[cat])
        return out

    report: dict[str, Any] = {
        "meta": {
            "benchmark": "LongMemEval",
            "split": args.split,
            "dataset_url": dataset_url,
            "evaluation_protocol": eval_protocol,
            "started_at_utc": started_at,
            "elapsed_seconds": elapsed_s,
            "binary": str(binary),
            "embedding_mode": "hybrid_plus_ablations" if endpoints else "lexical_plus_ppr_no_embedder",
            "embedding_model": args.embedding_model,
            "questions_evaluated": len(thx_overall["r5"]),
            "sessions_indexed": total_sessions_indexed,
            "chunks_ingested": total_chunks_ingested,
            "batch_ingest_endpoint_used": batch_endpoint_used,
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python_version": platform.python_version(),
        },
        "ablations": {
            "lexical_only": {
                "available": True,
                "overall": summarize_bucket(lex_overall),
                "by_category": build_cat_map(lex_by_cat),
            },
            "vector_only": (
                {
                    "available": True,
                    "overall": summarize_bucket(vec_overall),
                    "by_category": build_cat_map(vec_by_cat),
                }
                if vec_available and len(vec_overall["r5"]) > 0
                else {
                    "available": False,
                    "reason": vec_failure_reason or "no_embedding_endpoint_configured",
                }
            ),
            "thaladex_hybrid": {
                "available": True,
                "overall": summarize_bucket(thx_overall),
                "by_category": build_cat_map(thx_by_cat),
            },
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print("\n" + format_markdown(report))
    print(f"Wrote LongMemEval JSON report to {args.out} ({elapsed_s}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
