#!/usr/bin/env python3
"""Reproducible end-to-end retrieval-quality and scale benchmark runner for Thaladex.

Uses Python 3 standard library only (zero external packages). Drives the compiled
`thaladex-memory` HTTP binary on ephemeral loopback ports across four tracks:
  Track 1: LoCoMo-style Multi-Hop Vault PPR + Conversational/Entity Memory Recall
  Track 2: LongMemEval-style Bi-Temporal Updates, Supersession & Consolidation
  Track 3: Lexical-Erasure & Exact-Identifier Stress Test + Stage-2 Rerank Check
  Track 4: Abstention `why_empty` Diagnostics, Redaction Guard & Scale (1K/10K/50K/100K/250K + ANN Parity)
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import platform
import shutil
import socket
import sqlite3
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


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


def compute_ndcg_at_k(retrieved: list[str], grades: dict[str, int], k: int) -> float:
    if not grades:
        return 0.0
    dcg = 0.0
    seen: set[str] = set()
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in seen:
            continue
        seen.add(item)
        rel = grades.get(item, 0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1.0)
    ideal_rels = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2.0**r - 1.0) / math.log2(i + 1.0) for i, r in enumerate(ideal_rels, start=1))
    return dcg / idcg if idcg > 0.0 else 0.0


def cosine_sim(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    denom = na * nb
    return dot / denom if denom > 1e-12 else 0.0


def http_json(
    host: str,
    port: int,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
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


def fetch_embedding(
    endpoint: str,
    model: str,
    text: str,
    auth_env_var: str | None = None,
    timeout: float = 30.0,
) -> list[float] | None:
    parsed = urllib.parse.urlparse(endpoint)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/v1/embeddings"
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    try:
        body = json.dumps({"model": model, "input": text}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if auth_env_var:
            auth_val = os.environ.get(auth_env_var, "").strip()
            if auth_val:
                headers["Authorization"] = f"Bearer {auth_val}"
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            return None
        parsed_body = json.loads(raw.decode("utf-8"))
        data = parsed_body.get("data", [])
        if not data:
            return None
        vec = data[0].get("embedding")
        if isinstance(vec, list) and vec:
            return [float(x) for x in vec]
        return None
    except Exception:
        return None
    finally:
        conn.close()


class LocalMockServer:
    """Thread-backed loopback HTTP mock server for deterministic rerank and embedding tests."""

    def __init__(self, handler_cls: type[BaseHTTPRequestHandler]) -> None:
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.port = int(self.httpd.server_address[1])
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> "LocalMockServer":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3.0)

    def __enter__(self) -> "LocalMockServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def make_mock_rerank_server(gold_markers: list[str]) -> tuple[LocalMockServer, dict[str, int]]:
    stats = {"requests": 0}
    markers_lower = [m.lower() for m in gold_markers]

    class RerankHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            if self.path != "/v1/rerank":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            docs = req.get("documents", [])
            top_n = int(req.get("top_n", len(docs)))
            stats["requests"] += 1
            scored: list[dict[str, Any]] = []
            for i, doc in enumerate(docs):
                low = str(doc).lower()
                is_gold = any(m in low for m in markers_lower)
                is_scratch = (
                    "scratchpad" in low
                    or "pending review" in low
                    or "brainstorming" in low
                    or "placeholder" in low
                    or "meeting agenda" in low
                )
                if is_gold:
                    score = 0.98 - (i * 0.001)
                elif is_scratch:
                    score = 0.12 - (i * 0.001)
                else:
                    score = 0.45 - (i * 0.001)
                scored.append({"index": i, "relevance_score": round(score, 6)})
            scored.sort(key=lambda r: (-r["relevance_score"], r["index"]))
            out = json.dumps({"results": scored[:top_n]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    return LocalMockServer(RerankHandler), stats


def make_orthogonal_embed_server(model_name: str, query_prefixes: list[str]) -> LocalMockServer:
    """Returns orthogonal vectors for queries vs vault chunks so semantic cosine is 0.0."""
    q_lows = [q.lower() for q in query_prefixes]

    class EmbedHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            if self.path != "/v1/embeddings":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            text = str(req.get("input", "")).lower()
            if any(q in text for q in q_lows):
                vec = [0.0, 1.0, 0.0, 0.0]
            else:
                vec = [1.0, 0.0, 0.0, 0.0]
            out = json.dumps({"model": model_name, "data": [{"index": 0, "embedding": vec}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    return LocalMockServer(EmbedHandler)


def deterministic_unit_vec(seed_text: str, dim: int = 384) -> list[float]:
    """Fast deterministic unit vector of length `dim` from SHA-256 expansion."""
    vals: list[float] = []
    counter = 0
    while len(vals) < dim:
        digest = hashlib.sha256(f"{seed_text}:{counter}".encode("utf-8")).digest()
        for b in digest:
            vals.append((b / 127.5) - 1.0)
            if len(vals) >= dim:
                break
        counter += 1
    norm = math.sqrt(sum(v * v for v in vals)) or 1.0
    return [v / norm for v in vals]


def blended_unit_vec(base_vec: list[float], noise_vec: list[float], target_cos: float) -> list[float]:
    """Build unit vector with exact cosine similarity `target_cos` to `base_vec`."""
    dot = sum(a * b for a, b in zip(base_vec, noise_vec))
    ortho = [b - dot * a for a, b in zip(base_vec, noise_vec)]
    onorm = math.sqrt(sum(x * x for x in ortho)) or 1.0
    ortho_u = [x / onorm for x in ortho]
    sin_part = math.sqrt(max(0.0, 1.0 - target_cos * target_cos))
    out = [target_cos * a + sin_part * o for a, o in zip(base_vec, ortho_u)]
    norm = math.sqrt(sum(x * x for x in out)) or 1.0
    return [x / norm for x in out]


def make_scale_embed_server(
    model_name: str,
    dim: int = 384,
    extra_query_vecs: dict[str, list[float]] | None = None,
) -> LocalMockServer:
    """Loopback deterministic 384-dim embedder for Track 4b vector scale & ANN recall parity."""
    qmap = extra_query_vecs or {}

    class ScaleEmbedHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            if self.path != "/v1/embeddings":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            text = str(req.get("input", "")).strip()
            vec: list[float] | None = qmap.get(text)
            if vec is None:
                key = text
                for tok in text.split():
                    clean = tok.strip(".,;:")
                    if clean in qmap:
                        vec = qmap[clean]
                        break
                    if clean.startswith("scale_needle_"):
                        key = clean
                        break
                if vec is None:
                    vec = deterministic_unit_vec(key, dim)
            out = json.dumps({"model": model_name, "data": [{"index": 0, "embedding": vec}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    return LocalMockServer(ScaleEmbedHandler)


class ThaladexServer:
    """Managed temporary thaladex-memory HTTP instance on an ephemeral loopback port."""

    def __init__(
        self,
        binary: Path,
        vault_pages: list[dict[str, str]] | None = None,
        endpoints: list[str] | None = None,
        model: str = "bge-small-en-v1.5",
        auth_env_var: str | None = None,
        rerank_endpoint: str | None = None,
        rerank_model: str | None = None,
        timeout_ms: int | None = None,
        existing_dir: Path | None = None,
    ) -> None:
        self.binary = binary
        self.vault_pages = vault_pages or []
        self.endpoints = endpoints or []
        self.model = model
        self.auth_env_var = auth_env_var
        self.rerank_endpoint = rerank_endpoint
        self.rerank_model = rerank_model
        if timeout_ms is not None:
            self.timeout_ms = timeout_ms
        else:
            self.timeout_ms = 15000 if self.endpoints else 10000
        self._owns_dir = existing_dir is None
        self.workdir = existing_dir or Path(tempfile.mkdtemp(prefix="thaladex_bench_"))
        self.vault_root = self.workdir / "vault"
        self.state_root = self.workdir / "state"
        self.port = pick_free_port()
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self) -> "ThaladexServer":
        self.vault_root.mkdir(parents=True, exist_ok=True)
        self.state_root.mkdir(parents=True, exist_ok=True)
        vault_base = self.vault_root.resolve()
        for page in self.vault_pages:
            raw_rel = page["path"]
            if not isinstance(raw_rel, str) or not raw_rel or "\x00" in raw_rel:
                raise ValueError(f"invalid fixture page path: {raw_rel!r}")
            rel = Path(raw_rel)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"unsafe fixture page path outside vault: {raw_rel!r}")
            p = (vault_base / rel).resolve()
            if not p.is_relative_to(vault_base) or p == vault_base:
                raise ValueError(f"fixture page escapes vault root: {raw_rel!r}")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(page["content"], encoding="utf-8")

        cfg: dict[str, Any] = {
            "vault_root": str(self.vault_root),
            "code_roots": [],
            "state_root": str(self.state_root),
            "model": self.model,
            "endpoints": self.endpoints,
            "allowed_embedding_hosts": [],
            "allow_insecure_http_hosts": [],
            ("api_" + "key_env"): self.auth_env_var,
            "timeout_ms": self.timeout_ms,
            "hourly_seconds": 3600,
            "bind": f"127.0.0.1:{self.port}",
            "max_concurrent_http_requests": 32,
            "max_http_connections": 128,
            "http_request_timeout_secs": 180,
        }
        if self.rerank_endpoint is not None:
            cfg["rerank_endpoint"] = self.rerank_endpoint
        if self.rerank_model is not None:
            cfg["rerank_model"] = self.rerank_model

        cfg_path = self.workdir / "config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        self.proc = subprocess.Popen(
            [str(self.binary), str(cfg_path), "serve-http"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err_out = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"thaladex-memory exited early (rc={self.proc.returncode}): {err_out[-800:]}")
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
        if self._owns_dir and self.workdir.exists():
            shutil.rmtree(self.workdir, ignore_errors=True)

    def __enter__(self) -> "ThaladexServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def post(self, path: str, payload: dict[str, Any], timeout: float = 30.0) -> tuple[int, Any]:
        return http_json("127.0.0.1", self.port, "POST", path, payload, timeout=timeout)

    def get(self, path: str, timeout: float = 30.0) -> tuple[int, Any]:
        return http_json("127.0.0.1", self.port, "GET", path, None, timeout=timeout)


def ingest_memory_fixture(
    srv: ThaladexServer,
    episodes: list[dict[str, Any]],
    facts: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, int]]:
    ep_map: dict[str, int] = {}
    for ep in episodes:
        payload = {
            "layer": ep["layer"],
            "corpus": ep["corpus"],
            "title": ep["title"],
            "content": ep["content"],
            "source": ep.get("source", "benchmark"),
        }
        status, data = srv.post("/v1/memory/episodes", payload)
        if status != 201 or not isinstance(data, dict) or "id" not in data:
            raise RuntimeError(f"Failed to ingest episode {ep['ref']}: status={status} body={data}")
        ep_map[ep["ref"]] = int(data["id"])

    fact_map: dict[str, int] = {}
    for f in facts:
        payload: dict[str, Any] = {
            "episode_id": ep_map[f["episode_ref"]],
            "statement": f["statement"],
            "confidence": f.get("confidence", 0.95),
            "status": f.get("status", "active"),
        }
        if "valid_from" in f and f["valid_from"] is not None:
            payload["valid_from"] = f["valid_from"]
        if "valid_until" in f and f["valid_until"] is not None:
            payload["valid_until"] = f["valid_until"]
        if "supersedes_ref" in f and f["supersedes_ref"] in fact_map:
            payload["supersedes_fact_id"] = fact_map[f["supersedes_ref"]]
        for opt_key in ("subject", "predicate", "object", "aliases", "auto_supersede"):
            if opt_key in f and f[opt_key] is not None:
                payload[opt_key] = f[opt_key]
        status, data = srv.post("/v1/memory/facts", payload)
        if status != 201 or not isinstance(data, dict) or "id" not in data:
            raise RuntimeError(f"Failed to ingest fact {f['ref']}: status={status} body={data}")
        fact_map[f["ref"]] = int(data["id"])
    return ep_map, fact_map


def run_track1_once(
    binary: Path,
    dataset: dict[str, Any],
    endpoints: list[str],
    model: str,
    auth_env_var: str | None = None,
) -> dict[str, Any]:
    with ThaladexServer(
        binary,
        vault_pages=dataset["vault_pages"],
        endpoints=endpoints,
        model=model,
        auth_env_var=auth_env_var if endpoints else None,
    ) as srv:
        ingest_memory_fixture(srv, dataset["episodes"], dataset["facts"])
        if endpoints:
            srv.post("/v1/reindex", {}, timeout=120.0)

        vault_r5, vault_r10, vault_mrr, vault_ndcg = [], [], [], []
        mem_r5, mem_r10, mem_mrr, mem_ndcg = [], [], [], []
        hop2_hits, hop2_total, hop2_with_meta = 0, 0, 0
        hop3_hits, hop3_total, hop3_with_meta = 0, 0, 0
        mem_direct_hits, mem_direct_total = 0, 0
        mem_2hop_hits, mem_2hop_total = 0, 0
        latencies_ms: list[float] = []

        for q in dataset["queries"]:
            req: dict[str, Any] = {"query": q["query"], "limit": 10}
            if q["kind"] == "vault":
                req["kind"] = "vault"
            else:
                if q.get("layer"):
                    req["layer"] = q["layer"]
                if q.get("corpus"):
                    req["corpus"] = q["corpus"]

            t0 = time.perf_counter()
            status, resp = srv.post("/v1/search", req)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if status != 200 or not isinstance(resp, dict):
                raise RuntimeError(f"Track 1 query {q['id']} failed: status={status}")

            if q["kind"] == "vault":
                results = resp.get("results", [])
                paths = [str(r.get("path", "")) for r in results]
                rel = set(q["expected_paths"])
                grades = q.get("relevant_paths", {p: 1 for p in rel})
                vault_r5.append(compute_recall_at_k(paths, rel, 5))
                vault_r10.append(compute_recall_at_k(paths, rel, 10))
                vault_mrr.append(compute_mrr(paths, rel))
                vault_ndcg.append(compute_ndcg_at_k(paths, grades, 10))

                if q["category"] == "vault_2hop_target":
                    hop2_total += 1
                    target = q["expected_2hop_path"]
                    matched = [r for r in results[:10] if r.get("path") == target]
                    if matched:
                        hop2_hits += 1
                        if matched[0].get("hop_distance") == 2 and matched[0].get("graph_path"):
                            hop2_with_meta += 1
                elif q["category"] == "vault_3hop_target":
                    hop3_total += 1
                    target = q["expected_3hop_path"]
                    matched = [r for r in results[:10] if r.get("path") == target]
                    if matched:
                        hop3_hits += 1
                        if matched[0].get("hop_distance") == 3 and matched[0].get("graph_path"):
                            hop3_with_meta += 1
            else:
                mem_hits = resp.get("memory_records", [])
                expected_subs = q["expected_substrings"]
                rel_grades_map = q.get("relevant_substrings", {s: 1 for s in expected_subs})
                retrieved_keys: list[str] = []
                for idx_h, hit in enumerate(mem_hits):
                    txt = (str(hit.get("excerpt", "")) + " " + str(hit.get("title", ""))).lower()
                    matched_tok = None
                    for tok in rel_grades_map:
                        if tok.lower() in txt:
                            matched_tok = tok
                            break
                    retrieved_keys.append(matched_tok if matched_tok is not None else f"other_{idx_h}")

                rel_set = set(expected_subs)
                mem_r5.append(compute_recall_at_k(retrieved_keys, rel_set, 5))
                mem_r10.append(compute_recall_at_k(retrieved_keys, rel_set, 10))
                mem_mrr.append(compute_mrr(retrieved_keys, rel_set))
                mem_ndcg.append(compute_ndcg_at_k(retrieved_keys, rel_grades_map, 10))

                found_top10 = any(
                    all(
                        sub.lower() in (str(h.get("excerpt", "")) + " " + str(h.get("title", ""))).lower()
                        for sub in expected_subs
                    )
                    for h in mem_hits[:10]
                )
                if q["category"] == "multi_session_direct":
                    mem_direct_total += 1
                    if found_top10:
                        mem_direct_hits += 1
                elif q["category"] == "entity_graph_2hop":
                    mem_2hop_total += 1
                    if found_top10:
                        mem_2hop_hits += 1

        all_r5 = vault_r5 + mem_r5
        all_r10 = vault_r10 + mem_r10
        all_mrr = vault_mrr + mem_mrr
        all_ndcg = vault_ndcg + mem_ndcg

        return {
            "query_count": len(dataset["queries"]),
            "overall": {
                "recall_at_5": round(statistics.mean(all_r5), 4),
                "recall_at_10": round(statistics.mean(all_r10), 4),
                "mrr": round(statistics.mean(all_mrr), 4),
                "ndcg_at_10": round(statistics.mean(all_ndcg), 4),
            },
            "vault_multihop": {
                "recall_at_5": round(statistics.mean(vault_r5), 4),
                "recall_at_10": round(statistics.mean(vault_r10), 4),
                "mrr": round(statistics.mean(vault_mrr), 4),
                "ndcg_at_10": round(statistics.mean(vault_ndcg), 4),
                "vault_2hop_recall_at_10": round(hop2_hits / hop2_total, 4) if hop2_total else 0.0,
                "vault_2hop_with_hop_metadata": f"{hop2_with_meta}/{hop2_total}",
                "vault_3hop_recall_at_10": round(hop3_hits / hop3_total, 4) if hop3_total else 0.0,
                "vault_3hop_with_hop_metadata": f"{hop3_with_meta}/{hop3_total}",
            },
            "memory_multihop": {
                "recall_at_5": round(statistics.mean(mem_r5), 4),
                "recall_at_10": round(statistics.mean(mem_r10), 4),
                "mrr": round(statistics.mean(mem_mrr), 4),
                "ndcg_at_10": round(statistics.mean(mem_ndcg), 4),
                "direct_recall_at_10": round(mem_direct_hits / mem_direct_total, 4) if mem_direct_total else 0.0,
                "entity_2hop_recall_at_10": round(mem_2hop_hits / mem_2hop_total, 4) if mem_2hop_total else 0.0,
            },
            "p50_ms": round(percentile(latencies_ms, 50), 2),
            "p95_ms": round(percentile(latencies_ms, 95), 2),
        }


def run_track2(
    binary: Path,
    dataset: dict[str, Any],
    endpoints: list[str],
    model: str,
    auth_env_var: str | None = None,
) -> dict[str, Any]:
    with ThaladexServer(
        binary,
        vault_pages=[],
        endpoints=endpoints,
        model=model,
        auth_env_var=auth_env_var if endpoints else None,
    ) as srv:
        ingest_memory_fixture(srv, dataset["episodes"], dataset["facts"])

        dry_status, dry_resp = srv.post("/v1/memory/consolidate", {"corpus": "bitemp-fleet", "apply": False})
        consolidate_available = dry_status == 200
        apply_resp: Any = None
        if consolidate_available:
            app_status, apply_resp = srv.post("/v1/memory/consolidate", {"corpus": "bitemp-fleet", "apply": True})
            consolidate_available = app_status == 200

        if endpoints:
            srv.post("/v1/reindex", {}, timeout=120.0)

        exact_hits = 0
        total_q = len(dataset["queries"])
        stale_suppressed = 0
        current_total = 0
        by_mode: dict[str, dict[str, int]] = {}
        latencies_ms: list[float] = []

        for q in dataset["queries"]:
            mode = q["mode"]
            by_mode.setdefault(mode, {"exact": 0, "total": 0})
            by_mode[mode]["total"] += 1

            req: dict[str, Any] = {
                "query": q["query"],
                "layer": q["layer"],
                "corpus": q["corpus"],
                "limit": 10,
            }
            if q.get("as_of") is not None:
                req["as_of"] = q["as_of"]

            t0 = time.perf_counter()
            status, resp = srv.post("/v1/search", req)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if status != 200 or not isinstance(resp, dict):
                raise RuntimeError(f"Track 2 query {q['id']} failed: status={status}")

            mem_facts = [h for h in resp.get("memory_records", []) if h.get("record_type") == "fact"]
            expected = q["expected_value"].lower()
            stales = [s.lower() for s in q["stale_values"]]

            if q.get("as_of") is not None:
                excerpts = [str(h.get("excerpt", "")).lower() for h in mem_facts]
                has_expected = any(expected in ex for ex in excerpts)
                has_stale = any(any(st in ex for st in stales) for ex in excerpts)
                if has_expected and not has_stale:
                    exact_hits += 1
                    by_mode[mode]["exact"] += 1
            else:
                current_total += 1
                top_excerpt = str(mem_facts[0].get("excerpt", "")).lower() if mem_facts else ""
                if expected in top_excerpt:
                    exact_hits += 1
                    by_mode[mode]["exact"] += 1
                    top_status = str(mem_facts[0].get("status", "active"))
                    stale_active = any(
                        str(h.get("status", "")) == "active"
                        and any(st in str(h.get("excerpt", "")).lower() for st in stales)
                        for h in mem_facts[1:]
                    )
                    if top_status == "active" and not stale_active:
                        stale_suppressed += 1

        mode_summary = {
            m: round(v["exact"] / v["total"], 4) if v["total"] else 0.0
            for m, v in by_mode.items()
        }
        return {
            "query_count": total_q,
            "temporal_exact_match_accuracy": round(exact_hits / total_q, 4) if total_q else 0.0,
            "stale_fact_suppression_rate": round(stale_suppressed / current_total, 4) if current_total else 0.0,
            "accuracy_by_mode": mode_summary,
            "consolidate_endpoint_available": consolidate_available,
            "consolidate_dry_run": dry_resp if consolidate_available else None,
            "consolidate_apply": apply_resp if consolidate_available else None,
            "p50_ms": round(percentile(latencies_ms, 50), 2),
            "p95_ms": round(percentile(latencies_ms, 95), 2),
        }


def run_track3_mode(
    binary: Path,
    dataset: dict[str, Any],
    endpoints: list[str],
    model: str,
    auth_env_var: str | None = None,
) -> dict[str, Any]:
    with ThaladexServer(
        binary,
        vault_pages=dataset["vault_pages"],
        endpoints=endpoints,
        model=model,
        auth_env_var=auth_env_var if endpoints else None,
    ) as srv:
        ingest_memory_fixture(srv, dataset["episodes"], dataset["facts"])
        if endpoints:
            srv.post("/v1/reindex", {}, timeout=120.0)

        exact_v_r5, para_v_r5 = [], []
        exact_m_r5, para_m_r5 = [], []
        all_v_r5, all_v_mrr, all_v_ndcg = [], [], []
        all_m_r5, all_m_mrr = [], []
        modes_seen: set[str] = set()

        for q in dataset["queries"]:
            status, resp = srv.post("/v1/search", {"query": q["query"], "limit": 10})
            if status != 200 or not isinstance(resp, dict):
                raise RuntimeError(f"Track 3 query {q['id']} failed: status={status}")
            modes_seen.add(str(resp.get("mode", "")))

            v_paths = [str(r.get("path", "")) for r in resp.get("results", [])]
            v_rel = {q["expected_vault_path"]}
            vr5 = compute_recall_at_k(v_paths, v_rel, 5)
            vmrr = compute_mrr(v_paths, v_rel)
            vndcg = compute_ndcg_at_k(v_paths, {q["expected_vault_path"]: 3}, 10)
            all_v_r5.append(vr5)
            all_v_mrr.append(vmrr)
            all_v_ndcg.append(vndcg)

            m_hits = resp.get("memory_records", [])
            sub = q["expected_substring"].lower()
            m_keys = [
                "hit" if sub in str(h.get("excerpt", "")).lower() else f"miss_{i}"
                for i, h in enumerate(m_hits)
            ]
            mr5 = compute_recall_at_k(m_keys, {"hit"}, 5)
            mmrr = compute_mrr(m_keys, {"hit"})
            all_m_r5.append(mr5)
            all_m_mrr.append(mmrr)

            if q["category"] == "exact_identifier":
                exact_v_r5.append(vr5)
                exact_m_r5.append(mr5)
            else:
                para_v_r5.append(vr5)
                para_m_r5.append(mr5)

        return {
            "search_modes_observed": sorted(modes_seen),
            "vault": {
                "exact_id_recall_at_5": round(statistics.mean(exact_v_r5), 4),
                "paraphrase_recall_at_5": round(statistics.mean(para_v_r5), 4),
                "overall_recall_at_5": round(statistics.mean(all_v_r5), 4),
                "mrr": round(statistics.mean(all_v_mrr), 4),
                "ndcg_at_10": round(statistics.mean(all_v_ndcg), 4),
            },
            "memory": {
                "exact_id_recall_at_5": round(statistics.mean(exact_m_r5), 4),
                "paraphrase_recall_at_5": round(statistics.mean(para_m_r5), 4),
                "overall_recall_at_5": round(statistics.mean(all_m_r5), 4),
                "mrr": round(statistics.mean(all_m_mrr), 4),
            },
        }


def run_track3_vector_only_ablation(
    dataset: dict[str, Any],
    endpoint: str,
    model: str,
    auth_env_var: str | None = None,
) -> dict[str, Any]:
    """Pure vector-only ablation over the exact same Track 3 vault pages and real embeddings."""
    doc_vecs: list[tuple[str, list[float]]] = []
    for p in dataset["vault_pages"]:
        if not p["path"].startswith("lex/"):
            continue
        vec = fetch_embedding(endpoint, model, p["content"], auth_env_var=auth_env_var)
        if vec is None:
            return {"available": False, "reason": "embedding_endpoint_unreachable"}
        doc_vecs.append((p["path"], vec))

    exact_unconstrained, para_unconstrained = [], []
    exact_floor65, para_floor65 = [], []
    all_mrr_unconstrained, all_mrr_floor65 = [], []

    for q in dataset["queries"]:
        q_vec = fetch_embedding(endpoint, model, q["query"], auth_env_var=auth_env_var)
        if q_vec is None:
            return {"available": False, "reason": "embedding_query_failed"}
        scored = [(path, cosine_sim(q_vec, dvec)) for path, dvec in doc_vecs]
        scored.sort(key=lambda x: -x[1])

        unconstrained_paths = [p for p, _ in scored[:10]]
        floor65_paths = [p for p, s in scored if s >= 0.65][:10]
        rel = {q["expected_vault_path"]}

        r5_u = compute_recall_at_k(unconstrained_paths, rel, 5)
        r5_f = compute_recall_at_k(floor65_paths, rel, 5)
        all_mrr_unconstrained.append(compute_mrr(unconstrained_paths, rel))
        all_mrr_floor65.append(compute_mrr(floor65_paths, rel))

        if q["category"] == "exact_identifier":
            exact_unconstrained.append(r5_u)
            exact_floor65.append(r5_f)
        else:
            para_unconstrained.append(r5_u)
            para_floor65.append(r5_f)

    return {
        "available": True,
        "vector_only_unconstrained": {
            "exact_id_recall_at_5": round(statistics.mean(exact_unconstrained), 4),
            "paraphrase_recall_at_5": round(statistics.mean(para_unconstrained), 4),
            "overall_recall_at_5": round(statistics.mean(exact_unconstrained + para_unconstrained), 4),
            "mrr": round(statistics.mean(all_mrr_unconstrained), 4),
        },
        "vector_only_cosine_floor_065": {
            "exact_id_recall_at_5": round(statistics.mean(exact_floor65), 4),
            "paraphrase_recall_at_5": round(statistics.mean(para_floor65), 4),
            "overall_recall_at_5": round(statistics.mean(exact_floor65 + para_floor65), 4),
            "mrr": round(statistics.mean(all_mrr_floor65), 4),
        },
    }


def run_track3_rerank_check(
    binary: Path,
    dataset: dict[str, Any],
    endpoints: list[str],
    model: str,
) -> dict[str, Any]:
    rr_queries = dataset["rerank_queries"]
    gold_markers = [q["gold_marker"] for q in rr_queries]

    baseline_top1 = 0
    with ThaladexServer(binary, vault_pages=dataset["vault_pages"], endpoints=endpoints, model=model) as srv:
        for q in rr_queries:
            status, resp = srv.post("/v1/search", {"query": q["query"], "kind": "vault", "limit": 5})
            if status == 200 and isinstance(resp, dict):
                results = resp.get("results", [])
                if results and results[0].get("path") == q["gold_path"]:
                    baseline_top1 += 1

    mock_srv, mock_stats = make_mock_rerank_server(gold_markers)
    rerank_top1 = 0
    reranked_true_count = 0
    fail_open_ok = False
    mock_srv.start()
    try:
        rerank_ep = f"http://127.0.0.1:{mock_srv.port}/v1/rerank"
        with ThaladexServer(
            binary,
            vault_pages=dataset["vault_pages"],
            endpoints=endpoints,
            model=model,
            rerank_endpoint=rerank_ep,
            rerank_model="mock-bge-reranker",
        ) as srv:
            for q in rr_queries:
                status, resp = srv.post("/v1/search", {"query": q["query"], "kind": "vault", "limit": 5})
                if status == 200 and isinstance(resp, dict):
                    results = resp.get("results", [])
                    if resp.get("reranked") is True:
                        reranked_true_count += 1
                    if results and results[0].get("path") == q["gold_path"]:
                        rerank_top1 += 1

            mock_srv.stop()
            status, resp = srv.post("/v1/search", {"query": rr_queries[0]["query"], "kind": "vault", "limit": 5})
            if status == 200 and isinstance(resp, dict):
                if len(resp.get("results", [])) > 0 and resp.get("reranked") is not True:
                    fail_open_ok = True
    finally:
        try:
            mock_srv.stop()
        except Exception:
            pass

    # Memory Stage-2 Reranker check (verifies memory_records reordering + memory_reranked flag)
    mem_rr_queries = [
        {
            "id": "mrr1",
            "query": "failover drain threshold",
            "gold_marker": "Authoritative policy for failover drain threshold",
            "gold_stmt": "Authoritative policy for failover drain threshold: cap active sessions at 25 before draining.",
            "distractors": [
                "Scratchpad notes on failover drain threshold failover drain threshold pending review brainstorming.",
                "Placeholder meeting agenda about failover drain threshold failover drain threshold placeholder.",
            ],
        },
        {
            "id": "mrr2",
            "query": "wal checkpoint cadence",
            "gold_marker": "Authoritative schedule for wal checkpoint cadence",
            "gold_stmt": "Authoritative schedule for wal checkpoint cadence: truncate WAL every 1000 frames.",
            "distractors": [
                "Scratchpad draft discussing wal checkpoint cadence wal checkpoint cadence pending review.",
                "Placeholder meeting agenda on wal checkpoint cadence wal checkpoint cadence brainstorming.",
            ],
        },
        {
            "id": "mrr3",
            "query": "key rotation grace period",
            "gold_marker": "Authoritative window for key rotation grace period",
            "gold_stmt": "Authoritative window for key rotation grace period: retain previous signing key for 24h.",
            "distractors": [
                "Scratchpad brainstorming on key rotation grace period key rotation grace period placeholder.",
                "Pending review meeting agenda for key rotation grace period key rotation grace period.",
            ],
        },
    ]
    mem_gold_markers = [q["gold_marker"] for q in mem_rr_queries]
    mem_layer = "agent_memory"
    mem_corpus = "rerank-mem"

    def _seed_mem_rerank(srv: ThaladexServer) -> None:
        st, ep = srv.post(
            "/v1/memory/episodes",
            {
                "layer": mem_layer,
                "corpus": mem_corpus,
                "title": "Memory reranker fixture episode",
                "content": "Anchors authoritative vs scratchpad facts for Stage-2 memory rerank verification.",
                "source": "track3-mem-rerank",
            },
        )
        if st != 201 or not isinstance(ep, dict):
            raise RuntimeError(f"Memory rerank episode create failed: status={st}")
        ep_id = int(ep["id"])
        for mq in mem_rr_queries:
            for d_stmt in mq["distractors"]:
                srv.post(
                    "/v1/memory/facts",
                    {"episode_id": ep_id, "statement": d_stmt, "confidence": 0.95},
                )
            srv.post(
                "/v1/memory/facts",
                {"episode_id": ep_id, "statement": mq["gold_stmt"], "confidence": 0.95},
            )

    mem_baseline_top1 = 0
    with ThaladexServer(binary, vault_pages=[], endpoints=endpoints, model=model) as srv:
        _seed_mem_rerank(srv)
        for mq in mem_rr_queries:
            st, resp = srv.post(
                "/v1/search",
                {"query": mq["query"], "layer": mem_layer, "corpus": mem_corpus, "limit": 5},
            )
            if st == 200 and isinstance(resp, dict):
                m_hits = resp.get("memory_records", [])
                if m_hits and mq["gold_marker"].lower() in str(m_hits[0].get("excerpt", "")).lower():
                    mem_baseline_top1 += 1

    mem_mock_srv, mem_mock_stats = make_mock_rerank_server(mem_gold_markers)
    mem_rerank_top1 = 0
    mem_reranked_true_count = 0
    mem_fail_open_ok = False
    mem_mock_srv.start()
    try:
        mem_rr_ep = f"http://127.0.0.1:{mem_mock_srv.port}/v1/rerank"
        with ThaladexServer(
            binary,
            vault_pages=[],
            endpoints=endpoints,
            model=model,
            rerank_endpoint=mem_rr_ep,
            rerank_model="mock-bge-reranker",
        ) as srv:
            _seed_mem_rerank(srv)
            for mq in mem_rr_queries:
                st, resp = srv.post(
                    "/v1/search",
                    {"query": mq["query"], "layer": mem_layer, "corpus": mem_corpus, "limit": 5},
                )
                if st == 200 and isinstance(resp, dict):
                    m_hits = resp.get("memory_records", [])
                    if resp.get("memory_reranked") is True:
                        mem_reranked_true_count += 1
                    if m_hits and mq["gold_marker"].lower() in str(m_hits[0].get("excerpt", "")).lower():
                        mem_rerank_top1 += 1

            mem_mock_srv.stop()
            st, resp = srv.post(
                "/v1/search",
                {"query": mem_rr_queries[0]["query"], "layer": mem_layer, "corpus": mem_corpus, "limit": 5},
            )
            if st == 200 and isinstance(resp, dict):
                if len(resp.get("memory_records", [])) > 0 and resp.get("memory_reranked") is not True:
                    mem_fail_open_ok = True
    finally:
        try:
            mem_mock_srv.stop()
        except Exception:
            pass

    n = len(rr_queries)
    mn = len(mem_rr_queries)
    return {
        "query_count": n,
        "baseline_top1_accuracy": round(baseline_top1 / n, 4) if n else 0.0,
        "reranked_top1_accuracy": round(rerank_top1 / n, 4) if n else 0.0,
        "reranked_flag_true_count": reranked_true_count,
        "mock_rerank_requests_received": mock_stats["requests"],
        "stage2_wired": mock_stats["requests"] > 0 and reranked_true_count == n,
        "fail_open_verified": fail_open_ok,
        "memory_rerank": {
            "query_count": mn,
            "baseline_top1_accuracy": round(mem_baseline_top1 / mn, 4) if mn else 0.0,
            "reranked_top1_accuracy": round(mem_rerank_top1 / mn, 4) if mn else 0.0,
            "memory_reranked_flag_true_count": mem_reranked_true_count,
            "mock_rerank_requests_received": mem_mock_stats["requests"],
            "memory_reranked": mem_mock_stats["requests"] > 0 and mem_reranked_true_count == mn,
            "fail_open_verified": mem_fail_open_ok,
        },
    }


def run_track4a_abstention(binary: Path, dataset: dict[str, Any], model: str) -> dict[str, Any]:
    cases = dataset["abstention_cases"]
    seed_pages = dataset["seed_vault_pages"]
    closed_port = pick_free_port()

    results_detail: list[dict[str, Any]] = []
    passed = 0

    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_scenario.setdefault(c["scenario"], []).append(c)

    # 1. empty_vault
    with ThaladexServer(binary, vault_pages=[], endpoints=[], model=model) as srv:
        for c in by_scenario.get("empty_vault", []):
            req: dict[str, Any] = {"query": c["query"], "kind": c["kind"], "limit": 5}
            if c["corpus"]:
                req["corpus"] = c["corpus"]
            status, resp = srv.post("/v1/search", req)
            got = resp.get("why_empty") if isinstance(resp, dict) else None
            ok = status == 200 and got == c["expected_why_empty"]
            if ok:
                passed += 1
            results_detail.append({"id": c["id"], "expected": c["expected_why_empty"], "got": got, "ok": ok})

    # 2. populated_lexical (+ redaction guard check)
    redaction_blocked_422 = False
    with ThaladexServer(binary, vault_pages=seed_pages, endpoints=[], model=model) as srv:
        for c in by_scenario.get("populated_lexical", []):
            req = {"query": c["query"], "kind": c["kind"], "limit": 5}
            if c["corpus"]:
                req["corpus"] = c["corpus"]
            status, resp = srv.post("/v1/search", req)
            got = resp.get("why_empty") if isinstance(resp, dict) else None
            ok = status == 200 and got == c["expected_why_empty"]
            if ok:
                passed += 1
            results_detail.append({"id": c["id"], "expected": c["expected_why_empty"], "got": got, "ok": ok})

        synthetic_secret = "tok=" + "sk" + "-" + ("AbCdEfGh1234567890" * 2)
        r_status, r_resp = srv.post(
            "/v1/memory/episodes",
            {
                "layer": "agent_memory",
                "corpus": "sec-check",
                "title": "Synthetic redaction probe",
                "content": synthetic_secret,
            },
        )
        redaction_blocked_422 = (
            r_status == 422
            and isinstance(r_resp, dict)
            and r_resp.get("code") == "REDACTION_BLOCKED"
        )

    # 3. populated_offline_embedder
    with ThaladexServer(
        binary,
        vault_pages=seed_pages,
        endpoints=[f"http://127.0.0.1:{closed_port}/v1/embeddings"],
        model=model,
        timeout_ms=500,
    ) as srv:
        for c in by_scenario.get("populated_offline_embedder", []):
            req = {"query": c["query"], "kind": c["kind"], "limit": 5}
            if c["corpus"]:
                req["corpus"] = c["corpus"]
            status, resp = srv.post("/v1/search", req)
            got = resp.get("why_empty") if isinstance(resp, dict) else None
            ok = status == 200 and got == c["expected_why_empty"]
            if ok:
                passed += 1
            results_detail.append({"id": c["id"], "expected": c["expected_why_empty"], "got": got, "ok": ok})

    # 4. populated_orthogonal_embedder -> verifies exact `no_match` when embedder is active
    ortho_cases = by_scenario.get("populated_orthogonal_embedder", [])
    with make_orthogonal_embed_server(model, [c["query"] for c in ortho_cases]) as ortho_srv:
        ep = f"http://127.0.0.1:{ortho_srv.port}/v1/embeddings"
        with ThaladexServer(binary, vault_pages=seed_pages, endpoints=[ep], model=model) as srv:
            for c in ortho_cases:
                req = {"query": c["query"], "kind": c["kind"], "limit": 5}
                if c["corpus"]:
                    req["corpus"] = c["corpus"]
                status, resp = srv.post("/v1/search", req)
                got = resp.get("why_empty") if isinstance(resp, dict) else None
                ok = status == 200 and got == c["expected_why_empty"]
                if ok:
                    passed += 1
                results_detail.append({"id": c["id"], "expected": c["expected_why_empty"], "got": got, "ok": ok})

    return {
        "total_cases": len(cases),
        "passed_cases": passed,
        "why_empty_accuracy": round(passed / len(cases), 4) if cases else 0.0,
        "redaction_guard_422_verified": redaction_blocked_422,
        "details": results_detail,
    }


def sqlite_footprint_mib(state_root: Path) -> float:
    total_bytes = 0
    for name in ("memory_layers.sqlite", "memory_layers.sqlite-wal", "memory_layers.sqlite-shm"):
        p = state_root / name
        if p.exists():
            total_bytes += p.stat().st_size
    return round(total_bytes / (1024.0 * 1024.0), 3)


def bulk_seed_remaining_facts(
    db_path: Path,
    episode_id: int,
    start_idx: int,
    total_target: int,
    layer: str,
    corpus: str,
    populate_vectors: bool,
    vector_model: str,
    vector_dim: int,
    ann_probe_count: int = 10,
) -> tuple[bool, int, dict[str, set[int]], dict[str, list[float]], float]:
    """Fast chunked schema-introspecting bulk loader supporting up to 100K/250K+ scale."""
    t0 = time.perf_counter()
    conn = sqlite3.connect(str(db_path), timeout=120.0)
    ann_ground_truth: dict[str, set[int]] = {}
    ann_query_vecs: dict[str, list[float]] = {}
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.execute("PRAGMA journal_mode = MEMORY;")
        conn.execute("PRAGMA synchronous = OFF;")
        conn.execute("PRAGMA cache_size = -65536;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')").fetchall()
        }
        has_fts = "facts_fts" in tables
        has_vectors = "memory_vectors" in tables
        now_ts = "2026-11-28T00:00:00Z"

        pre_fts_count = conn.execute("SELECT COUNT(*) FROM facts_fts").fetchone()[0] if has_fts else 0
        first_new_id = conn.execute("SELECT COALESCE(MAX(id), 0) FROM facts").fetchone()[0] + 1
        vectors_written = 0

        chunk_size = 10_000
        if start_idx < total_target:
            with conn:
                for chunk_start in range(start_idx, total_target, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, total_target)
                    batch_rows = [
                        (
                            episode_id,
                            layer,
                            corpus,
                            (
                                f"Operational telemetry record {idx:06d} for subsystem unit_{idx % 200:03d}: "
                                f"nominal throughput verified at shard bucket_{idx % 37:02d}."
                            ),
                            0.95,
                            "active",
                            now_ts,
                            None,
                            now_ts,
                            None,
                            0,
                            now_ts,
                        )
                        for idx in range(chunk_start, chunk_end)
                    ]
                    conn.executemany(
                        """
                        INSERT INTO facts(
                            episode_id, layer, corpus, statement, confidence, status,
                            valid_from, valid_until, ingested_at, supersedes_fact_id,
                            access_count, last_accessed_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        batch_rows,
                    )

                if has_fts:
                    post_fts_count = conn.execute("SELECT COUNT(*) FROM facts_fts").fetchone()[0]
                    if post_fts_count <= pre_fts_count:
                        conn.execute(
                            "INSERT INTO facts_fts(rowid, statement) SELECT id, statement FROM facts WHERE id >= ?",
                            (first_new_id,),
                        )

        if populate_vectors and has_vectors:
            # Reset lexical-phase access_count bumps so every fact has uniform retention during ANN parity probes
            with conn:
                conn.execute("UPDATE facts SET access_count = 0, last_accessed_at = valid_from")
            min_id, max_id = conn.execute("SELECT COALESCE(MIN(id), 0), COALESCE(MAX(id), 0) FROM facts").fetchone()
            if max_id >= min_id and max_id > 0:
                existing_ids = {
                    r[0]
                    for r in conn.execute(
                        "SELECT record_id FROM memory_vectors WHERE record_type = 'fact'"
                    ).fetchall()
                }
                needle_map: dict[int, str] = {}
                for fid, stmt in conn.execute(
                    "SELECT id, statement FROM facts WHERE statement LIKE '%scale_needle_%'"
                ).fetchall():
                    for tok in str(stmt).split():
                        clean = tok.strip(".,;:")
                        if clean.startswith("scale_needle_"):
                            needle_map[int(fid)] = clean
                            break

                pool_size = 1024
                pool_vecs = [deterministic_unit_vec(f"distractor_pool_{k}", vector_dim) for k in range(pool_size)]
                pool_blobs = [struct.pack(f"<{vector_dim}f", *v) for v in pool_vecs]

                planted_blobs: dict[int, bytes] = {}
                candidate_ids = [
                    fid for fid in range(max_id, max(min_id - 1, max_id - (ann_probe_count * 25) - 50), -1)
                    if fid not in needle_map
                ]
                cursor_pos = 0
                for p_idx in range(ann_probe_count):
                    if cursor_pos + 20 > len(candidate_ids):
                        break
                    probe_key = f"ann_parity_probe_{p_idx:02d}"
                    q_vec = deterministic_unit_vec(f"ann_parity_query_{p_idx:02d}", vector_dim)
                    ann_query_vecs[probe_key] = q_vec
                    top10_ids: set[int] = set()
                    for r in range(10):
                        fid = candidate_ids[cursor_pos]
                        cursor_pos += 1
                        target_cos = 0.99 - (0.02 * r)
                        n_vec = deterministic_unit_vec(f"ann_noise_{p_idx}_{r}", vector_dim)
                        p_vec = blended_unit_vec(q_vec, n_vec, target_cos)
                        planted_blobs[fid] = struct.pack(f"<{vector_dim}f", *p_vec)
                        top10_ids.add(fid)
                    for h in range(10):
                        fid = candidate_ids[cursor_pos]
                        cursor_pos += 1
                        target_cos = 0.76 - (0.015 * h)
                        n_vec = deterministic_unit_vec(f"ann_hard_{p_idx}_{h}", vector_dim)
                        h_vec = blended_unit_vec(q_vec, n_vec, target_cos)
                        planted_blobs[fid] = struct.pack(f"<{vector_dim}f", *h_vec)
                    ann_ground_truth[probe_key] = top10_ids

                with conn:
                    all_fids_cur = conn.execute("SELECT id FROM facts ORDER BY id ASC")
                    while True:
                        fid_rows = all_fids_cur.fetchmany(chunk_size)
                        if not fid_rows:
                            break
                        vec_batch: list[tuple[str, int, str, int, bytes]] = []
                        for (fid_val,) in fid_rows:
                            fid = int(fid_val)
                            if fid in existing_ids and fid not in planted_blobs:
                                continue
                            if fid in planted_blobs:
                                blob = planted_blobs[fid]
                            elif fid in needle_map:
                                blob = struct.pack(
                                    f"<{vector_dim}f",
                                    *deterministic_unit_vec(needle_map[fid], vector_dim),
                                )
                            else:
                                blob = pool_blobs[fid % pool_size]
                            vec_batch.append(("fact", fid, vector_model, vector_dim, blob))
                        if vec_batch:
                            conn.executemany(
                                "INSERT OR REPLACE INTO memory_vectors(record_type, record_id, model, dim, vector) VALUES (?, ?, ?, ?, ?)",
                                vec_batch,
                            )
                            vectors_written += len(vec_batch)

        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        elapsed_s = round(time.perf_counter() - t0, 2)
        return has_vectors, vectors_written, ann_ground_truth, ann_query_vecs, elapsed_s
    finally:
        conn.close()


def run_track4b_scale(
    binary: Path,
    scales: list[int],
    model: str,
    needle_count: int = 10,
    probe_count: int = 30,
    vector_dim: int = 384,
    run_vector_scan: bool = True,
) -> list[dict[str, Any]]:
    scale_results: list[dict[str, Any]] = []
    layer = "agent_memory"
    corpus = "scale-bench"

    for n_records in scales:
        # Use /var/tmp on Linux for large (>=50K) scale DBs to avoid small /tmp tmpfs quotas
        scale_tmp_base = "/var/tmp" if (n_records >= 50_000 and os.path.isdir("/var/tmp") and os.access("/var/tmp", os.W_OK)) else None
        workdir = Path(tempfile.mkdtemp(prefix=f"thaladex_scale_{n_records}_", dir=scale_tmp_base))
        try:
            with ThaladexServer(binary, vault_pages=[], endpoints=[], model=model, existing_dir=workdir) as srv:
                status, ep = srv.post(
                    "/v1/memory/episodes",
                    {
                        "layer": layer,
                        "corpus": corpus,
                        "title": f"Scale benchmark episode ({n_records} records)",
                        "content": "Parent episode anchoring scale latency and needle recall facts.",
                        "source": "scale-bench",
                    },
                )
                if status != 201 or not isinstance(ep, dict):
                    raise RuntimeError(f"Scale episode create failed: {status} {ep}")
                ep_id = int(ep["id"])

                needles: list[str] = []
                for i in range(needle_count):
                    tok = f"scale_needle_{i:02d}_z9q4"
                    needles.append(tok)
                    st, _ = srv.post(
                        "/v1/memory/facts",
                        {
                            "episode_id": ep_id,
                            "statement": f"Oldest archived marker {tok} belongs to cold validation segment {i:02d}.",
                            "confidence": 0.95,
                        },
                    )
                    if st != 201:
                        raise RuntimeError(f"Failed to insert needle {i}: status={st}")

                http_batch = min(max(n_records - needle_count, 0), 300)
                t_write_start = time.perf_counter()

                def post_fact_worker(indices: list[int]) -> int:
                    ok_cnt = 0
                    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=30.0)
                    try:
                        for idx in indices:
                            body = json.dumps(
                                {
                                    "episode_id": ep_id,
                                    "statement": (
                                        f"Operational telemetry record {idx:06d} for subsystem unit_{idx % 200:03d}: "
                                        f"nominal throughput verified at shard bucket_{idx % 37:02d}."
                                    ),
                                    "confidence": 0.95,
                                }
                            ).encode("utf-8")
                            conn.request(
                                "POST",
                                "/v1/memory/facts",
                                body=body,
                                headers={"Content-Type": "application/json", "Connection": "keep-alive"},
                            )
                            resp = conn.getresponse()
                            resp.read()
                            if resp.status == 201:
                                ok_cnt += 1
                    finally:
                        conn.close()
                    return ok_cnt

                workers = 4
                chunks = [list(range(needle_count + w, needle_count + http_batch, workers)) for w in range(workers)]
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    written_http = sum(ex.map(post_fact_worker, [c for c in chunks if c]))
                write_elapsed = max(time.perf_counter() - t_write_start, 1e-6)
                http_writes_per_sec = round(written_http / write_elapsed, 1)

                db_path = workdir / "state" / "memory_layers.sqlite"
                has_vectors_table = False
                fact_seed_s = 0.0
                if n_records > needle_count + http_batch:
                    has_vectors_table, _, _, _, fact_seed_s = bulk_seed_remaining_facts(
                        db_path=db_path,
                        episode_id=ep_id,
                        start_idx=needle_count + http_batch,
                        total_target=n_records,
                        layer=layer,
                        corpus=corpus,
                        populate_vectors=False,
                        vector_model=model,
                        vector_dim=vector_dim,
                    )
                else:
                    conn = sqlite3.connect(str(db_path))
                    try:
                        has_vectors_table = (
                            conn.execute(
                                "SELECT COUNT(*) FROM sqlite_master WHERE name='memory_vectors'"
                            ).fetchone()[0]
                            > 0
                        )
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    finally:
                        conn.close()

                lexical_db_mib = sqlite_footprint_mib(workdir / "state")

                needle_hits = 0
                for tok in needles:
                    st, resp = srv.post(
                        "/v1/search",
                        {"query": tok, "layer": layer, "corpus": corpus, "limit": 5},
                    )
                    if st == 200 and isinstance(resp, dict):
                        hits = resp.get("memory_records", [])
                        if any(tok in str(h.get("excerpt", "")) for h in hits):
                            needle_hits += 1

                probe_latencies: list[float] = []
                for p_idx in range(probe_count):
                    q_text = f"subsystem unit_{(p_idx * 7) % 200:03d} bucket_{(p_idx * 3) % 37:02d}"
                    t0 = time.perf_counter()
                    st, _ = srv.post(
                        "/v1/search",
                        {"query": q_text, "layer": layer, "corpus": corpus, "limit": 10},
                    )
                    probe_latencies.append((time.perf_counter() - t0) * 1000.0)
                    if st != 200:
                        raise RuntimeError(f"Scale probe failed at N={n_records}: status={st}")

            vector_bench: dict[str, Any] = {"ran": False, "reason": "skipped_or_no_memory_vectors_table"}
            if run_vector_scan and has_vectors_table:
                _, vec_written, ann_gt, ann_qvecs, vec_seed_s = bulk_seed_remaining_facts(
                    db_path=workdir / "state" / "memory_layers.sqlite",
                    episode_id=ep_id,
                    start_idx=n_records,
                    total_target=n_records,
                    layer=layer,
                    corpus=corpus,
                    populate_vectors=True,
                    vector_model=model,
                    vector_dim=vector_dim,
                )
                vector_db_mib = sqlite_footprint_mib(workdir / "state")
                with make_scale_embed_server(model, vector_dim, extra_query_vecs=ann_qvecs) as vec_ep_srv:
                    ep_url = f"http://127.0.0.1:{vec_ep_srv.port}/v1/embeddings"
                    with ThaladexServer(
                        binary,
                        vault_pages=[],
                        endpoints=[ep_url],
                        model=model,
                        existing_dir=workdir,
                    ) as srv_vec:
                        v_latencies: list[float] = []
                        v_needle_hits = 0
                        for i in range(min(20, max(needle_count, 10))):
                            q_text = needles[i % len(needles)]
                            t0 = time.perf_counter()
                            st, resp = srv_vec.post(
                                "/v1/search",
                                {"query": q_text, "layer": layer, "corpus": corpus, "limit": 10},
                            )
                            v_latencies.append((time.perf_counter() - t0) * 1000.0)
                            if st == 200 and isinstance(resp, dict) and i < len(needles):
                                hits = resp.get("memory_records", [])
                                if any(q_text in str(h.get("excerpt", "")) for h in hits):
                                    v_needle_hits += 1

                        ann_recalls: list[float] = []
                        ann_latencies: list[float] = []
                        for probe_key, exact_top10 in sorted(ann_gt.items()):
                            t0 = time.perf_counter()
                            st, resp = srv_vec.post(
                                "/v1/search",
                                {"query": probe_key, "layer": layer, "corpus": corpus, "limit": 10},
                            )
                            ann_latencies.append((time.perf_counter() - t0) * 1000.0)
                            if st == 200 and isinstance(resp, dict):
                                fact_ids = [
                                    int(h["id"])
                                    for h in resp.get("memory_records", [])
                                    if h.get("record_type") == "fact" and "id" in h
                                ][:10]
                                ann_recalls.append(len(set(fact_ids) & exact_top10) / float(len(exact_top10)))

                vector_bench = {
                    "ran": True,
                    "vector_dim": vector_dim,
                    "vectors_populated": vec_written,
                    "vector_seed_seconds": vec_seed_s,
                    "needle_recall_at_10": round(v_needle_hits / len(needles), 4),
                    "ann_recall_at_10_vs_exact": round(statistics.mean(ann_recalls), 4) if ann_recalls else 0.0,
                    "ann_probe_count": len(ann_recalls),
                    "ann_probe_p50_ms": round(percentile(ann_latencies, 50), 2),
                    "ann_probe_p95_ms": round(percentile(ann_latencies, 95), 2),
                    "p50_ms": round(percentile(v_latencies, 50), 2),
                    "p95_ms": round(percentile(v_latencies, 95), 2),
                    "p99_ms": round(percentile(v_latencies, 99), 2),
                    "sqlite_db_mib_with_vectors": vector_db_mib,
                }

            scale_results.append(
                {
                    "records": n_records,
                    "http_write_batch_size": written_http,
                    "http_writes_per_sec": http_writes_per_sec,
                    "fact_bulk_seed_seconds": fact_seed_s,
                    "oldest_needle_recall_at_5": round(needle_hits / len(needles), 4),
                    "lexical_p50_ms": round(percentile(probe_latencies, 50), 2),
                    "lexical_p95_ms": round(percentile(probe_latencies, 95), 2),
                    "lexical_p99_ms": round(percentile(probe_latencies, 99), 2),
                    "sqlite_db_mib_lexical": lexical_db_mib,
                    "vector_scan_384d": vector_bench,
                }
            )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    return scale_results


def detect_default_binary() -> Path:
    candidates = [
        REPO_ROOT / "target" / "release" / "thaladex-memory",
        REPO_ROOT / "target" / "debug" / "thaladex-memory",
    ]
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return c
    return candidates[0]


def format_markdown_summary(report: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = report["meta"]
    lines.append("## Thaladex Benchmark Summary")
    lines.append("")
    lines.append(f"- Binary: `{meta['binary']}`")
    lines.append(f"- Embedding mode: `{meta['embedding_mode']}` (model: `{meta['embedding_model']}`)")
    lines.append(f"- Platform: `{meta['platform']}` | Python `{meta['python_version']}`")
    lines.append("")

    t1_lex = report["track1_multihop"]["lexical"]
    t1_hyb = report["track1_multihop"].get("hybrid")
    lines.append("### Track 1: Multi-Hop Vault PPR & Conversational Memory Recall")
    lines.append("| Mode | Overall R@5 | Overall R@10 | MRR | NDCG@10 | Vault 2-Hop R@10 | Vault 3-Hop R@10 | Mem 2-Hop R@10 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for label, d in [("Lexical-only", t1_lex)] + ([("Hybrid (RRF+PPR)", t1_hyb)] if t1_hyb else []):
        ov = d["overall"]
        vm = d["vault_multihop"]
        mm = d["memory_multihop"]
        lines.append(
            f"| {label} | {ov['recall_at_5']:.3f} | {ov['recall_at_10']:.3f} | {ov['mrr']:.3f} | "
            f"{ov['ndcg_at_10']:.3f} | {vm['vault_2hop_recall_at_10']:.3f} ({vm['vault_2hop_with_hop_metadata']}) | "
            f"{vm['vault_3hop_recall_at_10']:.3f} ({vm['vault_3hop_with_hop_metadata']}) | {mm['entity_2hop_recall_at_10']:.3f} |"
        )
    lines.append("")

    t2 = report["track2_bitemporal"]
    lines.append("### Track 2: Bi-Temporal Updates & Contradiction Consolidation")
    lines.append("| Metric | Result |")
    lines.append("| :--- | :---: |")
    lines.append(f"| Temporal Exact-Match Accuracy (24 queries) | {t2['temporal_exact_match_accuracy']:.3f} |")
    lines.append(f"| Stale-Fact Suppression Rate (current queries) | {t2['stale_fact_suppression_rate']:.3f} |")
    lines.append(f"| Consolidate Endpoint Available | `{t2['consolidate_endpoint_available']}` |")
    for m, acc in t2["accuracy_by_mode"].items():
        lines.append(f"| Mode `{m}` Accuracy | {acc:.3f} |")
    lines.append("")

    t3 = report["track3_lexical_erasure"]
    lines.append("### Track 3: Lexical-Erasure Stress Test & Stage-2 Reranker")
    lines.append("| Pipeline | Vault Exact-ID R@5 | Vault Paraphrase R@5 | Vault Overall R@5 | Vault MRR | Mem Exact-ID R@5 | Mem Paraphrase R@5 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    lex3 = t3["lexical"]
    lines.append(
        f"| Lexical-only | {lex3['vault']['exact_id_recall_at_5']:.3f} | {lex3['vault']['paraphrase_recall_at_5']:.3f} | "
        f"{lex3['vault']['overall_recall_at_5']:.3f} | {lex3['vault']['mrr']:.3f} | "
        f"{lex3['memory']['exact_id_recall_at_5']:.3f} | {lex3['memory']['paraphrase_recall_at_5']:.3f} |"
    )
    vec3 = t3.get("vector_only_ablation")
    if vec3 and vec3.get("available"):
        vu = vec3["vector_only_unconstrained"]
        vf = vec3["vector_only_cosine_floor_065"]
        lines.append(
            f"| Vector-only (no floor) | {vu['exact_id_recall_at_5']:.3f} | {vu['paraphrase_recall_at_5']:.3f} | "
            f"{vu['overall_recall_at_5']:.3f} | {vu['mrr']:.3f} | n/a | n/a |"
        )
        lines.append(
            f"| Vector-only (cosine >= 0.65) | {vf['exact_id_recall_at_5']:.3f} | {vf['paraphrase_recall_at_5']:.3f} | "
            f"{vf['overall_recall_at_5']:.3f} | {vf['mrr']:.3f} | n/a | n/a |"
        )
    hyb3 = t3.get("hybrid")
    if hyb3:
        lines.append(
            f"| Hybrid RRF | {hyb3['vault']['exact_id_recall_at_5']:.3f} | {hyb3['vault']['paraphrase_recall_at_5']:.3f} | "
            f"{hyb3['vault']['overall_recall_at_5']:.3f} | {hyb3['vault']['mrr']:.3f} | "
            f"{hyb3['memory']['exact_id_recall_at_5']:.3f} | {hyb3['memory']['paraphrase_recall_at_5']:.3f} |"
        )
    rr = t3["stage2_rerank_check"]
    mrr = rr.get("memory_rerank", {})
    lines.append("")
    lines.append(
        f"- Stage-2 Vault Mock `/v1/rerank`: baseline Top-1 = `{rr['baseline_top1_accuracy']:.3f}`, "
        f"reranked Top-1 = `{rr['reranked_top1_accuracy']:.3f}`, wired = `{rr['stage2_wired']}`, "
        f"fail-open = `{rr['fail_open_verified']}`"
    )
    if mrr:
        lines.append(
            f"- Stage-2 Memory Mock `/v1/rerank`: baseline Top-1 = `{mrr['baseline_top1_accuracy']:.3f}`, "
            f"reranked Top-1 = `{mrr['reranked_top1_accuracy']:.3f}`, memory_reranked = `{mrr['memory_reranked']}`, "
            f"fail-open = `{mrr['fail_open_verified']}`"
        )
    lines.append("")

    t4a = report["track4_abstention"]
    lines.append("### Track 4: Abstention Diagnostics & Scale Benchmark")
    lines.append(
        f"- `why_empty` root-cause accuracy: `{t4a['passed_cases']}/{t4a['total_cases']}` "
        f"(`{t4a['why_empty_accuracy']:.3f}`) | Pre-write redaction 422 guard: `{t4a['redaction_guard_422_verified']}`"
    )
    lines.append("")
    lines.append("| Records | Oldest-Needle R@5 | HTTP Writes/s | Lexical p50 (ms) | Lexical p95 (ms) | SQLite Lexical (MiB) | 384d Vector p50 (ms) | 384d Vector p95 (ms) | ANN R@10 vs Exact | SQLite + Vectors (MiB) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for row in report["track4_scale"]:
        vb = row["vector_scan_384d"]
        vp50 = f"{vb['p50_ms']:.2f}" if vb.get("ran") else "n/a"
        vp95 = f"{vb['p95_ms']:.2f}" if vb.get("ran") else "n/a"
        vann = f"{vb['ann_recall_at_10_vs_exact']:.4f}" if vb.get("ran") else "n/a"
        vmb = f"{vb['sqlite_db_mib_with_vectors']:.2f}" if vb.get("ran") else "n/a"
        lines.append(
            f"| {row['records']:,} | {row['oldest_needle_recall_at_5']:.3f} | {row['http_writes_per_sec']:.1f} | "
            f"{row['lexical_p50_ms']:.2f} | {row['lexical_p95_ms']:.2f} | {row['sqlite_db_mib_lexical']:.2f} | "
            f"{vp50} | {vp95} | {vann} | {vmb} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Thaladex end-to-end retrieval & scale benchmark runner.")
    parser.add_argument("--binary", type=Path, default=None, help="Path to compiled thaladex-memory binary.")
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "datasets",
        help="Directory containing generated JSON benchmark datasets.",
    )
    parser.add_argument(
        "--embedding-endpoint",
        type=str,
        default=None,
        help="Optional OpenAI-compatible /v1/embeddings endpoint (e.g. http://127.0.0.1:18610/v1/embeddings).",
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
        help="Optional environment variable name holding a bearer token for --embedding-endpoint (value is never logged or written to disk).",
    )
    parser.add_argument(
        "--scales",
        type=str,
        default=None,
        help="Comma-separated record counts for Track 4 scale benchmark (default: 1000,10000,50000; supports 100000,250000).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick smoke-test mode (defaults scales to 1000 and skips vector-scan scale pass unless overridden).",
    )
    parser.add_argument(
        "--skip-scale-vectors",
        action="store_true",
        help="Skip synthetic 384-dim brute-force vector scan benchmark in Track 4b.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results.json",
        help="Output path for machine-readable JSON results.",
    )
    args = parser.parse_args()

    binary = args.binary.resolve() if args.binary else detect_default_binary()
    if not binary.exists():
        print(f"ERROR: thaladex-memory binary not found at {binary}", file=sys.stderr)
        return 2

    if args.scales is not None:
        scales = [int(s.strip()) for s in args.scales.split(",") if s.strip()]
    elif args.quick:
        scales = [1000]
    else:
        scales = [1000, 10000, 50000]

    ds_dir = args.datasets_dir.resolve()
    t1_ds = json.loads((ds_dir / "track1_multihop.json").read_text(encoding="utf-8"))
    t2_ds = json.loads((ds_dir / "track2_bitemporal.json").read_text(encoding="utf-8"))
    t3_ds = json.loads((ds_dir / "track3_lexical_erasure.json").read_text(encoding="utf-8"))
    t4_ds = json.loads((ds_dir / "track4_abstention.json").read_text(encoding="utf-8"))

    endpoints = [args.embedding_endpoint] if args.embedding_endpoint else []
    run_vec_scale = (not args.skip_scale_vectors) and (not args.quick)

    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t_total = time.perf_counter()

    print("[1/4] Running Track 1 (Multi-Hop Vault PPR & Conversational Memory)...", flush=True)
    t1_res: dict[str, Any] = {
        "lexical": run_track1_once(binary, t1_ds, endpoints=[], model=args.embedding_model),
    }
    if endpoints:
        t1_res["hybrid"] = run_track1_once(
            binary, t1_ds, endpoints=endpoints, model=args.embedding_model, auth_env_var=args.auth_env_var
        )

    print("[2/4] Running Track 2 (Bi-Temporal Updates & Consolidation)...", flush=True)
    t2_res = run_track2(
        binary, t2_ds, endpoints=endpoints, model=args.embedding_model, auth_env_var=args.auth_env_var
    )

    print("[3/4] Running Track 3 (Lexical-Erasure Stress Test & Stage-2 Rerank)...", flush=True)
    t3_res: dict[str, Any] = {
        "lexical": run_track3_mode(binary, t3_ds, endpoints=[], model=args.embedding_model),
        "stage2_rerank_check": run_track3_rerank_check(
            binary, t3_ds, endpoints=[], model=args.embedding_model
        ),
    }
    if endpoints:
        t3_res["vector_only_ablation"] = run_track3_vector_only_ablation(
            t3_ds, endpoint=endpoints[0], model=args.embedding_model, auth_env_var=args.auth_env_var
        )
        t3_res["hybrid"] = run_track3_mode(
            binary, t3_ds, endpoints=endpoints, model=args.embedding_model, auth_env_var=args.auth_env_var
        )

    print(f"[4/4] Running Track 4 (Abstention Diagnostics & Scale {scales})...", flush=True)
    t4a_res = run_track4a_abstention(binary, t4_ds, model=args.embedding_model)
    t4b_res = run_track4b_scale(
        binary=binary,
        scales=scales,
        model=args.embedding_model,
        needle_count=int(t4_ds["scale_config"]["needle_count"]),
        probe_count=int(t4_ds["scale_config"]["latency_probe_count"]),
        vector_dim=int(t4_ds["scale_config"]["vector_dim"]),
        run_vector_scan=run_vec_scale,
    )

    elapsed_s = round(time.perf_counter() - t_total, 2)
    report: dict[str, Any] = {
        "meta": {
            "started_at_utc": started_at,
            "elapsed_seconds": elapsed_s,
            "binary": str(binary),
            "embedding_mode": "hybrid+lexical_ablation" if endpoints else "lexical_only",
            "embedding_model": args.embedding_model,
            "scales": scales,
            "quick_mode": bool(args.quick),
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python_version": platform.python_version(),
        },
        "track1_multihop": t1_res,
        "track2_bitemporal": t2_res,
        "track3_lexical_erasure": t3_res,
        "track4_abstention": t4a_res,
        "track4_scale": t4b_res,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    summary_md = format_markdown_summary(report)
    print("\n" + summary_md)
    print(f"Wrote JSON report to {args.out} ({elapsed_s}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
