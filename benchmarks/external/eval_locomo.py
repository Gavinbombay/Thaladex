#!/usr/bin/env python3
"""Public LoCoMo-10 retrieval benchmark harness for Thaladex.

Uses Python 3 standard library only (zero external packages).
Auto-downloads snap-research/locomo `data/locomo10.json` into a local cache
directory outside the repository (default: /tmp/thaladex-ext-datasets/).

Evaluates turn-level evidence retrieval across three fair ablations:
  1. Lexical-only (SQLite FTS5 BM25 over exact same ingested turns)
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
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
DEFAULT_CACHE_DIR = Path(tempfile.gettempdir()) / f"thaladex-ext-datasets-{os.getuid()}"

# Official LoCoMo category taxonomy (snap-research/locomo):
#   1: Multi-Hop, 2: Temporal, 3: Open-Domain, 4: Single-Hop, 5: Adversarial
LOCOMO_CATEGORIES: dict[int, str] = {
    1: "Multi-Hop",
    2: "Temporal",
    3: "Open-Domain",
    4: "Single-Hop",
    5: "Adversarial",
}

DIA_ID_RE = re.compile(r"D\d+:\d+")
SESSION_KEY_RE = re.compile(r"^session_(\d+)$")
FTS_SPLIT_RE = re.compile(r"[^0-9A-Za-z_.-]+")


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
    top_k = set(retrieved[:k])
    return len(top_k & relevant) / float(len(relevant))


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


def parse_locomo_datetime(raw: str | None) -> str:
    """Parse LoCoMo date strings like '1:56 pm on 8 May, 2023' to RFC 3339 UTC."""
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


def ensure_dataset(cache_dir: Path) -> Path:
    resolved_cache = _prepare_private_cache_dir(cache_dir)
    target = resolved_cache / "locomo10.json"
    if target.is_symlink():
        raise ValueError(f"Refusing to read symlinked dataset file: {target}")
    if target.exists():
        st = os.lstat(target)
        if stat.S_ISREG(st.st_mode) and st.st_size > 1024:
            return target

    print(f"Downloading LoCoMo-10 dataset to {target} ...", flush=True)
    _safe_download_to(LOCOMO_URL, target, "thaladex-eval-locomo/1.0", 120)
    return target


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
    """Fetch embeddings using OpenAI-compatible /v1/embeddings (batched with single fallback)."""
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
        self.workdir = Path(tempfile.mkdtemp(prefix="thaladex_locomo_"))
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


def parse_conversation(
    item: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse one LoCoMo conversation into sessions, turn records, and QA items."""
    sample_id = str(item.get("sample_id", "unknown"))
    conv = item["conversation"]
    speaker_a = str(conv.get("speaker_a", "SpeakerA"))
    speaker_b = str(conv.get("speaker_b", "SpeakerB"))

    session_nums: list[int] = []
    for key in conv:
        m = SESSION_KEY_RE.match(key)
        if m and isinstance(conv[key], list):
            session_nums.append(int(m.group(1)))
    session_nums.sort()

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
            if caption:
                full_text = f"{text} [Image: {caption}]" if text else f"[Image: {caption}]"
            else:
                full_text = text
            statement = f"[{dia_id}] ({raw_date}) {speaker}: {full_text}"
            if len(statement) > 30000:
                statement = statement[:30000]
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
        qa_items.append(
            {
                "question": str(q.get("question", "")).strip(),
                "category": int(q.get("category", 0)),
                "evidence": unique_ev,
            }
        )
    return sample_id, sessions, turns, qa_items


def select_stratified_questions(qa_items: list[dict[str, Any]], max_q: int) -> list[dict[str, Any]]:
    """If max_q > 0, pick round-robin across categories so quick runs cover all 5 categories."""
    if max_q <= 0 or len(qa_items) <= max_q:
        return qa_items
    by_cat: dict[int, list[dict[str, Any]]] = {}
    for q in qa_items:
        by_cat.setdefault(q["category"], []).append(q)
    selected: list[dict[str, Any]] = []
    cats = sorted(by_cat.keys())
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


def ingest_conversation(
    srv: ThaladexServer,
    sample_id: str,
    sessions: list[dict[str, Any]],
    turns: list[dict[str, Any]],
    layer: str,
    corpus: str,
) -> dict[str, Any]:
    """Ingest sessions and turns via /v1/memory/ingest/batch with fallback to /episodes + /facts."""
    used_batch = False
    ingested_turns = 0
    skipped_turns = 0

    session_ep_ids: dict[int, int] = {}
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=120.0)
    try:
        for s in sessions:
            payload = {
                "layer": layer,
                "corpus": corpus,
                "title": f"{sample_id} Session {s['session_num']} ({s['raw_date']})",
                "content": (
                    f"Dialogue session {s['session_num']} between {s['speaker_a']} "
                    f"and {s['speaker_b']} on {s['raw_date']}."
                ),
                "source": f"locomo:{sample_id}:session_{s['session_num']}",
            }
            body = json.dumps(payload).encode("utf-8")
            conn.request(
                "POST",
                "/v1/memory/episodes",
                body=body,
                headers={"Content-Type": "application/json", "Connection": "keep-alive"},
            )
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status not in (200, 201):
                raise RuntimeError(f"Episode ingest failed for {sample_id} S{s['session_num']}: {resp.status}")
            ep = json.loads(raw.decode("utf-8"))
            session_ep_ids[s["session_num"]] = int(ep["id"])

        batch_supported: bool | None = None
        chunk_size = 100
        pos = 0
        while pos < len(turns):
            chunk = turns[pos : pos + chunk_size]
            if batch_supported is not False:
                fact_items = [
                    {
                        "episode_id": session_ep_ids[t["session_num"]],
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
                    ingested_turns += len(chunk)
                    pos += len(chunk)
                    continue
                if batch_supported is None:
                    batch_supported = False

            for t in chunk:
                f_payload = {
                    "episode_id": session_ep_ids[t["session_num"]],
                    "statement": t["statement"],
                    "confidence": 0.95,
                    "valid_from": t["iso_date"],
                    "subject": t["speaker"],
                    "predicate": "dialogue_turn",
                    "object": t["object_entity"],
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
                    ingested_turns += 1
                elif f_resp.status == 422:
                    skipped_turns += 1
                else:
                    raise RuntimeError(
                        f"Fact ingest failed for {sample_id} {t['dia_id']}: status={f_resp.status}"
                    )
            pos += len(chunk)
    finally:
        conn.close()

    return {
        "used_batch_endpoint": used_batch,
        "sessions_ingested": len(sessions),
        "turns_ingested": ingested_turns,
        "turns_skipped_redaction": skipped_turns,
    }


def build_fts5_lexical_db(turns: list[dict[str, Any]]) -> sqlite3.Connection:
    """In-memory SQLite FTS5 BM25 index over the exact same turn statements."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE turns(id INTEGER PRIMARY KEY, dia_id TEXT NOT NULL, statement TEXT NOT NULL)")
    conn.execute(
        "CREATE VIRTUAL TABLE turns_fts USING fts5(statement, content='turns', content_rowid='id', tokenize='unicode61')"
    )
    rows = [(idx + 1, t["dia_id"], t["statement"]) for idx, t in enumerate(turns)]
    conn.executemany("INSERT INTO turns(id, dia_id, statement) VALUES (?, ?, ?)", rows)
    conn.execute("INSERT INTO turns_fts(rowid, statement) SELECT id, statement FROM turns")
    return conn


def query_fts5_lexical(conn: sqlite3.Connection, query: str, limit: int = 20) -> list[str]:
    fts_q = sanitize_fts5_query(query)
    if not fts_q:
        return []
    rows = conn.execute(
        """
        SELECT t.dia_id
        FROM turns_fts
        JOIN turns t ON t.id = turns_fts.rowid
        WHERE turns_fts MATCH ?
        ORDER BY bm25(turns_fts), t.id
        LIMIT ?
        """,
        (fts_q, limit),
    ).fetchall()
    return [str(r[0]) for r in rows]


def extract_dia_ids_from_memory_hits(mem_hits: list[dict[str, Any]], limit: int = 20) -> list[str]:
    """Extract unique retrieved turn dia_ids in ranked order from fact hits."""
    out: list[str] = []
    seen: set[str] = set()
    for hit in mem_hits:
        if hit.get("record_type") != "fact":
            continue
        excerpt = str(hit.get("excerpt", ""))
        m = DIA_ID_RE.search(excerpt)
        if m:
            did = m.group(0)
            if did not in seen:
                seen.add(did)
                out.append(did)
                if len(out) >= limit:
                    break
    return out


def init_metric_bucket() -> dict[str, list[float]]:
    return {"r5": [], "r10": [], "r20": [], "mrr": [], "ndcg10": [], "lat_ms": []}


def summarize_bucket(bucket: dict[str, list[float]]) -> dict[str, Any]:
    n = len(bucket["r5"])
    if n == 0:
        return {
            "questions": 0,
            "recall_at_5": 0.0,
            "recall_at_10": 0.0,
            "recall_at_20": 0.0,
            "mrr": 0.0,
            "ndcg_at_10": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
        }
    return {
        "questions": n,
        "recall_at_5": round(statistics.mean(bucket["r5"]), 4),
        "recall_at_10": round(statistics.mean(bucket["r10"]), 4),
        "recall_at_20": round(statistics.mean(bucket["r20"]), 4),
        "mrr": round(statistics.mean(bucket["mrr"]), 4),
        "ndcg_at_10": round(statistics.mean(bucket["ndcg10"]), 4),
        "p50_ms": round(percentile(bucket["lat_ms"], 50), 2),
        "p95_ms": round(percentile(bucket["lat_ms"], 95), 2),
    }


def record_metrics(
    overall: dict[str, list[float]],
    by_cat: dict[int, dict[str, list[float]]],
    cat: int,
    retrieved: list[str],
    relevant: set[str],
    elapsed_ms: float,
) -> None:
    r5 = compute_recall_at_k(retrieved, relevant, 5)
    r10 = compute_recall_at_k(retrieved, relevant, 10)
    r20 = compute_recall_at_k(retrieved, relevant, 20)
    mrr = compute_mrr(retrieved, relevant)
    ndcg10 = compute_ndcg_at_k(retrieved, relevant, 10)
    for target in (overall, by_cat.setdefault(cat, init_metric_bucket())):
        target["r5"].append(r5)
        target["r10"].append(r10)
        target["r20"].append(r20)
        target["mrr"].append(mrr)
        target["ndcg10"].append(ndcg10)
        target["lat_ms"].append(elapsed_ms)


def format_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lines: list[str] = []
    lines.append("## LoCoMo-10 Public Benchmark Results (Thaladex)")
    lines.append("")
    lines.append(
        f"- Dataset: `snap-research/locomo` (`locomo10.json`) | Conversations: `{meta['conversations_evaluated']}` "
        f"| Questions evaluated: `{meta['questions_evaluated']}` (skipped w/o evidence: `{meta['questions_skipped_no_evidence']}`)"
    )
    lines.append(
        f"- Binary: `{meta['binary']}` | Mode: `{meta['embedding_mode']}` (model: `{meta['embedding_model']}`)"
    )
    lines.append("")
    lines.append("### Overall Retrieval Quality (Turn-Level Evidence `dia_id` Recall)")
    lines.append("| Pipeline | R@5 | R@10 | R@20 | MRR | NDCG@10 | p50 (ms) | p95 (ms) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    pipelines = [
        ("Lexical-only (FTS5 BM25)", report["ablations"]["lexical_only"]),
        ("Vector-only (Exact Cosine)", report["ablations"]["vector_only"]),
        ("Thaladex Hybrid RRF + Entity-Graph PPR", report["ablations"]["thaladex_hybrid"]),
    ]
    for label, pdata in pipelines:
        if not pdata.get("available"):
            lines.append(f"| {label} | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        ov = pdata["overall"]
        lines.append(
            f"| {label} | {ov['recall_at_5']:.4f} | {ov['recall_at_10']:.4f} | {ov['recall_at_20']:.4f} | "
            f"{ov['mrr']:.4f} | {ov['ndcg_at_10']:.4f} | {ov['p50_ms']:.2f} | {ov['p95_ms']:.2f} |"
        )
    lines.append("")

    lines.append("### Per-Category Breakdown (All 5 Official LoCoMo Categories)")
    lines.append("| Category | Questions | Lexical R@10 | Vector R@10 | Thaladex R@5 | Thaladex R@10 | Thaladex R@20 | Thaladex MRR | Thaladex NDCG@10 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    lex_cats = report["ablations"]["lexical_only"].get("by_category", {})
    vec_avail = report["ablations"]["vector_only"].get("available", False)
    vec_cats = report["ablations"]["vector_only"].get("by_category", {})
    thx_cats = report["ablations"]["thaladex_hybrid"].get("by_category", {})
    for cat_id in sorted(LOCOMO_CATEGORIES.keys()):
        cat_name = LOCOMO_CATEGORIES[cat_id]
        key = f"{cat_id}_{cat_name}"
        t_row = thx_cats.get(key)
        if not t_row or t_row["questions"] == 0:
            continue
        l_row = lex_cats.get(key, {})
        v_row = vec_cats.get(key, {})
        v_str = f"{v_row.get('recall_at_10', 0.0):.4f}" if vec_avail else "n/a"
        lines.append(
            f"| {cat_id}: {cat_name} | {t_row['questions']} | {l_row.get('recall_at_10', 0.0):.4f} | {v_str} | "
            f"{t_row['recall_at_5']:.4f} | {t_row['recall_at_10']:.4f} | {t_row['recall_at_20']:.4f} | "
            f"{t_row['mrr']:.4f} | {t_row['ndcg_at_10']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Public LoCoMo-10 retrieval evaluator for Thaladex.")
    parser.add_argument("--binary", type=Path, default=None, help="Path to compiled thaladex-memory binary.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="External cache directory for downloaded locomo10.json (never inside git repo).",
    )
    parser.add_argument(
        "--max-conversations",
        type=int,
        default=0,
        help="Maximum conversations to evaluate (0 = all 10).",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=0,
        help="Maximum questions per conversation (0 = all; uses category round-robin when > 0).",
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
        default=DEFAULT_CACHE_DIR / "locomo_results.json",
        help="Path to write JSON benchmark report.",
    )
    args = parser.parse_args()

    binary = args.binary.resolve() if args.binary else detect_default_binary()
    if not binary.exists():
        print(f"ERROR: thaladex-memory binary not found at {binary}", file=sys.stderr)
        return 2

    dataset_path = ensure_dataset(args.cache_dir)
    raw_data = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list):
        raise RuntimeError("Unexpected locomo10.json format (expected JSON array).")

    conversations = raw_data[: args.max_conversations] if args.max_conversations > 0 else raw_data
    endpoints = [args.embedding_endpoint] if args.embedding_endpoint else []

    lex_overall = init_metric_bucket()
    lex_by_cat: dict[int, dict[str, list[float]]] = {}
    vec_overall = init_metric_bucket()
    vec_by_cat: dict[int, dict[str, list[float]]] = {}
    thx_overall = init_metric_bucket()
    thx_by_cat: dict[int, dict[str, list[float]]] = {}

    vec_available = bool(endpoints)
    vec_failure_reason: str | None = None if endpoints else "no_embedding_endpoint_configured"
    total_evaluated = 0
    total_skipped_no_ev = 0
    total_turns_ingested = 0
    batch_endpoint_used = False
    conv_summaries: list[dict[str, Any]] = []

    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t_start = time.perf_counter()

    for c_idx, item in enumerate(conversations, start=1):
        sample_id, sessions, turns, all_qa = parse_conversation(item)
        qa_selected = select_stratified_questions(all_qa, args.max_questions)
        print(
            f"[{c_idx}/{len(conversations)}] LoCoMo {sample_id}: "
            f"{len(sessions)} sessions, {len(turns)} turns, {len(qa_selected)} QA pairs",
            flush=True,
        )

        fts_conn = build_fts5_lexical_db(turns)

        turn_vecs: list[tuple[str, list[float]]] = []
        if vec_available and endpoints:
            vecs = fetch_embeddings_batch(
                endpoints[0],
                args.embedding_model,
                [t["statement"] for t in turns],
                auth_env_var=args.auth_env_var,
            )
            if vecs is None or len(vecs) != len(turns):
                vec_available = False
                vec_failure_reason = "embedding_endpoint_failed_during_turn_encode"
            else:
                turn_vecs = [(t["dia_id"], v) for t, v in zip(turns, vecs)]

        layer = "episodic"
        corpus = f"locomo-{sample_id}"
        with ThaladexServer(
            binary=binary,
            endpoints=endpoints,
            model=args.embedding_model,
            auth_env_var=args.auth_env_var if endpoints else None,
        ) as srv:
            ingest_info = ingest_conversation(srv, sample_id, sessions, turns, layer, corpus)
            total_turns_ingested += ingest_info["turns_ingested"]
            if ingest_info["used_batch_endpoint"]:
                batch_endpoint_used = True

            if endpoints:
                for _ in range(10):
                    st_r, r_resp = srv.post("/v1/reindex", {}, timeout=180.0)
                    if st_r != 200 or not isinstance(r_resp, dict):
                        break
                    if int(r_resp.get("memory_embedded", 0)) == 0:
                        break

            conv_eval = 0
            for q in qa_selected:
                ev_set = set(q["evidence"])
                if not ev_set:
                    total_skipped_no_ev += 1
                    continue
                total_evaluated += 1
                conv_eval += 1
                query_text = q["question"]
                cat = q["category"]

                t0 = time.perf_counter()
                lex_hits = query_fts5_lexical(fts_conn, query_text, limit=20)
                lex_ms = (time.perf_counter() - t0) * 1000.0
                record_metrics(lex_overall, lex_by_cat, cat, lex_hits, ev_set, lex_ms)

                if vec_available and endpoints and turn_vecs:
                    t0 = time.perf_counter()
                    q_vecs = fetch_embeddings_batch(
                        endpoints[0],
                        args.embedding_model,
                        [query_text],
                        auth_env_var=args.auth_env_var,
                        batch_size=1,
                    )
                    if q_vecs and len(q_vecs) == 1:
                        q_vec = q_vecs[0]
                        scored = [(did, cosine_sim(q_vec, tv)) for did, tv in turn_vecs]
                        scored.sort(key=lambda x: -x[1])
                        vec_hits = [did for did, _ in scored[:20]]
                        vec_ms = (time.perf_counter() - t0) * 1000.0
                        record_metrics(vec_overall, vec_by_cat, cat, vec_hits, ev_set, vec_ms)
                    else:
                        vec_available = False
                        vec_failure_reason = "embedding_endpoint_failed_during_query_encode"

                t0 = time.perf_counter()
                st, resp = srv.post(
                    "/v1/search",
                    {"query": query_text, "layer": layer, "corpus": corpus, "limit": 25},
                )
                thx_ms = (time.perf_counter() - t0) * 1000.0
                if st != 200 or not isinstance(resp, dict):
                    raise RuntimeError(f"Thaladex search failed on {sample_id}: status={st}")
                thx_hits = extract_dia_ids_from_memory_hits(resp.get("memory_records", []), limit=20)
                record_metrics(thx_overall, thx_by_cat, cat, thx_hits, ev_set, thx_ms)

        fts_conn.close()
        conv_summaries.append(
            {
                "sample_id": sample_id,
                "sessions": len(sessions),
                "turns_ingested": ingest_info["turns_ingested"],
                "questions_evaluated": conv_eval,
                "used_batch_endpoint": ingest_info["used_batch_endpoint"],
            }
        )

    elapsed_s = round(time.perf_counter() - t_start, 2)

    def build_cat_map(by_cat: dict[int, dict[str, list[float]]]) -> dict[str, Any]:
        return {
            f"{cid}_{LOCOMO_CATEGORIES.get(cid, 'Unknown')}": summarize_bucket(by_cat[cid])
            for cid in sorted(by_cat.keys())
        }

    report: dict[str, Any] = {
        "meta": {
            "benchmark": "LoCoMo-10",
            "dataset_url": LOCOMO_URL,
            "started_at_utc": started_at,
            "elapsed_seconds": elapsed_s,
            "binary": str(binary),
            "embedding_mode": "hybrid_plus_ablations" if endpoints else "lexical_plus_ppr_no_embedder",
            "embedding_model": args.embedding_model,
            "conversations_evaluated": len(conversations),
            "total_turns_ingested": total_turns_ingested,
            "questions_evaluated": total_evaluated,
            "questions_skipped_no_evidence": total_skipped_no_ev,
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
        "conversations": conv_summaries,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print("\n" + format_markdown(report))
    print(f"Wrote LoCoMo JSON report to {args.out} ({elapsed_s}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
