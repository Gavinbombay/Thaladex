#!/usr/bin/env python3
"""Standalone Live Binary Production Stress & SIGKILL Chaos Harness for Thaladex.

Uses Python 3 standard library only (zero external pip dependencies).
Executes four end-to-end production reliability gates against the real compiled
`thaladex-memory` HTTP binary:
  Gate 1: Sustained Concurrency Load (throughput, p50/p95/p99, error rate, peak RSS)
  Gate 2: SIGKILL Mid-Load Crash Recovery (kill -9 during active writes, 100% durability)
  Gate 3: Live Dual-Backend Embedding Failover & Offline Degradation
  Gate 4: Adversarial HTTP Chaos Sweep (413, 400, 422 redaction, FTS5 bombs, UI CSP/XSS)
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import shutil
import signal
import socket
import sqlite3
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


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[int(rank)]
    return ordered[low] * (high - rank) + ordered[high] * (rank - low)


def read_proc_rss_mib(pid: int) -> tuple[float | None, float | None]:
    """Read (VmRSS_MiB, VmHWM_MiB) from Linux /proc/<pid>/status when available."""
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.exists():
        return None, None
    vm_rss_kb: int | None = None
    vm_hwm_kb: int | None = None
    try:
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    vm_rss_kb = int(parts[1])
            elif line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    vm_hwm_kb = int(parts[1])
    except OSError:
        return None, None
    rss_mib = round(vm_rss_kb / 1024.0, 2) if vm_rss_kb is not None else None
    hwm_mib = round(vm_hwm_kb / 1024.0, 2) if vm_hwm_kb is not None else None
    return rss_mib, hwm_mib


def sqlite_integrity_check(state_root: Path) -> str:
    db_path = state_root / "memory_layers.sqlite"
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute("PRAGMA integrity_check").fetchone()
        return str(row[0]) if row else "missing"
    finally:
        conn.close()


def http_raw(
    host: str,
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        req_headers = dict(headers or {})
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    finally:
        conn.close()


def http_json(
    host: str,
    port: int,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 20.0,
) -> tuple[int, Any]:
    headers = {"Accept": "application/json"}
    body: bytes | None = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    status, _, raw = http_raw(host, port, method, path, body=body, headers=headers, timeout=timeout)
    try:
        data = json.loads(raw.decode("utf-8")) if raw else None
    except Exception:
        data = raw.decode("utf-8", errors="replace")
    return status, data


class ManagedServer:
    """Managed live `thaladex-memory` HTTP server process on a loopback port."""

    def __init__(
        self,
        binary: Path,
        workdir: Path,
        vault_pages: dict[str, str] | None = None,
        endpoints: list[str] | None = None,
        model: str = "chaos-embed-v1",
        auth_env_var: str | None = None,
        timeout_ms: int = 3000,
        max_concurrent_http_requests: int = 64,
        max_http_connections: int = 128,
        http_request_timeout_secs: int = 30,
    ) -> None:
        self.binary = binary
        self.workdir = workdir
        self.vault_root = workdir / "vault"
        self.state_root = workdir / "state"
        self.config_path = workdir / "config.json"
        self.vault_pages = vault_pages or {}
        self.endpoints = endpoints or []
        self.model = model
        self.auth_env_var = auth_env_var
        self.timeout_ms = timeout_ms
        self.max_concurrent_http_requests = max_concurrent_http_requests
        self.max_http_connections = max_http_connections
        self.http_request_timeout_secs = http_request_timeout_secs
        self.port = pick_free_port()
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self) -> "ManagedServer":
        self.vault_root.mkdir(parents=True, exist_ok=True)
        self.state_root.mkdir(parents=True, exist_ok=True)
        for rel_path, content in self.vault_pages.items():
            target = (self.vault_root / rel_path).resolve()
            if not target.is_relative_to(self.vault_root.resolve()):
                raise ValueError(f"unsafe vault page path: {rel_path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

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
            "max_concurrent_http_requests": self.max_concurrent_http_requests,
            "max_http_connections": self.max_http_connections,
            "http_request_timeout_secs": self.http_request_timeout_secs,
        }
        self.config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        self.proc = subprocess.Popen(
            [str(self.binary), str(self.config_path), "serve-http"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                stderr_out = (self.proc.stderr.read() if self.proc.stderr else b"").decode(
                    "utf-8", errors="replace"
                )
                raise RuntimeError(
                    f"thaladex-memory exited prematurely (code={self.proc.returncode}): {stderr_out}"
                )
            try:
                status, _ = http_json("127.0.0.1", self.port, "GET", "/health", timeout=1.0)
                if status == 200:
                    return self
            except Exception:
                pass
            time.sleep(0.03)
        self.stop()
        raise RuntimeError(f"thaladex-memory on port {self.port} failed to become healthy")

    def sigkill(self) -> int:
        if self.proc is None:
            return -9
        os.kill(self.proc.pid, signal.SIGKILL)
        code = self.proc.wait(timeout=10.0)
        if self.proc.stderr:
            self.proc.stderr.close()
        self.proc = None
        return code

    def stop(self) -> None:
        if self.proc is None:
            return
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


class LocalHTTPServer:
    """Thread-backed loopback HTTP server wrapper for mock embedders and proxies."""

    def __init__(self, handler_cls: type[BaseHTTPRequestHandler]) -> None:
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.port = int(self.httpd.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}/v1/embeddings"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._stopped = False

    def start(self) -> "LocalHTTPServer":
        self.thread.start()
        return self

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3.0)


def make_mock_embed_server(model_name: str, vector: list[float]) -> tuple[LocalHTTPServer, dict[str, int]]:
    stats = {"hits": 0}
    lock = threading.Lock()

    class MockEmbedHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            if self.path != "/v1/embeddings":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                _ = self.rfile.read(length)
            with lock:
                stats["hits"] += 1
            out = json.dumps(
                {"model": model_name, "data": [{"index": 0, "embedding": vector}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    return LocalHTTPServer(MockEmbedHandler).start(), stats


def make_forwarding_embed_proxy(
    upstream_url: str,
    auth_env_var: str | None = None,
) -> tuple[LocalHTTPServer, dict[str, int]]:
    """Loopback proxy to an upstream /v1/embeddings server so primary outage can be simulated safely."""
    parsed = urllib.parse.urlparse(upstream_url)
    up_host = parsed.hostname or "127.0.0.1"
    up_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    up_path = parsed.path or "/v1/embeddings"
    use_https = parsed.scheme == "https"
    stats = {"hits": 0, "errors": 0}
    lock = threading.Lock()

    class ProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            conn_cls = http.client.HTTPSConnection if use_https else http.client.HTTPConnection
            conn = conn_cls(up_host, up_port, timeout=15.0)
            try:
                headers = {"Content-Type": "application/json"}
                auth_header = self.headers.get("Authorization")
                if auth_header:
                    headers["Authorization"] = auth_header
                elif auth_env_var:
                    token_val = os.environ.get(auth_env_var, "").strip()
                    if token_val:
                        headers["Authorization"] = f"Bearer {token_val}"
                conn.request("POST", up_path, body=raw, headers=headers)
                resp = conn.getresponse()
                resp_body = resp.read()
                with lock:
                    if resp.status == 200:
                        stats["hits"] += 1
                    else:
                        stats["errors"] += 1
                self.send_response(resp.status)
                self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)
            except Exception:
                with lock:
                    stats["errors"] += 1
                self.send_response(502)
                self.end_headers()
            finally:
                conn.close()

    return LocalHTTPServer(ProxyHandler).start(), stats


def probe_endpoint_model(endpoint: str, auth_env_var: str | None) -> str | None:
    """Attempt to discover model id from a live OpenAI-compatible embedding server."""
    parsed = urllib.parse.urlparse(endpoint)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    headers: dict[str, str] = {"Accept": "application/json"}
    if auth_env_var:
        token_val = os.environ.get(auth_env_var, "").strip()
        if token_val:
            headers["Authorization"] = f"Bearer {token_val}"

    # 1. Try GET /v1/models
    conn = conn_cls(host, port, timeout=5.0)
    try:
        conn.request("GET", "/v1/models", headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status == 200 and raw:
            data = json.loads(raw.decode("utf-8"))
            items = data.get("data", [])
            if isinstance(items, list) and items and isinstance(items[0], dict):
                mid = items[0].get("id")
                if isinstance(mid, str) and mid.strip():
                    return mid.strip()
    except Exception:
        pass
    finally:
        conn.close()

    # 2. Fallback: probe /v1/embeddings with common local model names
    for candidate in ["bge-small-en-v1.5", "nomic-embed-text", "BAAI/bge-small-en-v1.5"]:
        conn = conn_cls(host, port, timeout=5.0)
        try:
            body = json.dumps({"model": candidate, "input": "health probe"}).encode("utf-8")
            post_headers = dict(headers)
            post_headers["Content-Type"] = "application/json"
            conn.request("POST", parsed.path or "/v1/embeddings", body=body, headers=post_headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status == 200 and raw:
                parsed_resp = json.loads(raw.decode("utf-8"))
                returned_model = parsed_resp.get("model")
                if isinstance(returned_model, str) and returned_model.strip():
                    return returned_model.strip()
                if parsed_resp.get("data"):
                    return candidate
        except Exception:
            pass
        finally:
            conn.close()
    return None


def gate_1_sustained_concurrency(
    binary: Path,
    concurrency: int,
    total_requests: int,
) -> dict[str, Any]:
    workdir = Path(tempfile.mkdtemp(prefix="thaladex_gate1_"))
    server = ManagedServer(
        binary=binary,
        workdir=workdir,
        vault_pages={
            "ops/topology.md": "# Topology\nLoopback control plane with WAL persistence and hybrid indexing.\n",
            "ops/runbook.md": "# Runbook\nVerify zero locked errors under concurrent mixed workloads.\n",
        },
        endpoints=[],
        max_concurrent_http_requests=max(64, concurrency * 2),
        max_http_connections=max(128, concurrency * 4),
    )
    try:
        server.start()
        assert server.proc is not None
        pid = server.proc.pid
        rss_before, _ = read_proc_rss_mib(pid)

        # Seed one episode per worker so fact writes succeed from step 0.
        worker_episodes: list[int] = []
        for wid in range(concurrency):
            st, body = http_json(
                "127.0.0.1",
                server.port,
                "POST",
                "/v1/memory/episodes",
                {
                    "layer": "agent_memory",
                    "corpus": f"stress_w{wid:02d}",
                    "title": f"Seed worker {wid}",
                    "content": f"Baseline workload seed for worker_{wid:02d} on loopback.",
                    "source": "prod_stress",
                },
            )
            if st != 201 or not isinstance(body, dict) or "id" not in body:
                raise RuntimeError(f"seed episode failed for worker {wid}: {st} {body}")
            worker_episodes.append(int(body["id"]))

        rss_samples: list[float] = []
        stop_sampler = threading.Event()

        def sample_rss() -> None:
            while not stop_sampler.is_set():
                cur, hwm = read_proc_rss_mib(pid)
                if cur is not None:
                    rss_samples.append(cur)
                if hwm is not None:
                    rss_samples.append(hwm)
                stop_sampler.wait(0.05)

        sampler_thread = threading.Thread(target=sample_rss, daemon=True)
        sampler_thread.start()

        per_worker_base = total_requests // concurrency
        remainder = total_requests % concurrency
        latencies_ms: list[float] = []
        errors: list[str] = []
        stats_lock = threading.Lock()

        def run_worker(wid: int, count: int) -> None:
            corpus = f"stress_w{wid:02d}"
            ep_id = worker_episodes[wid]
            local_lat: list[float] = []
            local_err: list[str] = []
            for step in range(count):
                op = step % 6
                t0 = time.perf_counter()
                try:
                    if op == 0:
                        st, body = http_json(
                            "127.0.0.1",
                            server.port,
                            "POST",
                            "/v1/memory/episodes",
                            {
                                "layer": "agent_memory",
                                "corpus": corpus,
                                "title": f"Load ep w{wid} s{step}",
                                "content": f"Sustained load episode worker_{wid}_step_{step}.",
                                "source": "prod_stress",
                            },
                        )
                        if st == 201 and isinstance(body, dict) and "id" in body:
                            ep_id = int(body["id"])
                        else:
                            local_err.append(f"ep status={st}")
                    elif op == 1:
                        day = 1 + ((wid + step) % 28)
                        auto_sup = (step % 12) == 7
                        subj = f"shared_svc_{wid % 4}" if auto_sup else f"svc_w{wid}_s{step}"
                        st, _ = http_json(
                            "127.0.0.1",
                            server.port,
                            "POST",
                            "/v1/memory/facts",
                            {
                                "episode_id": ep_id,
                                "statement": f"{subj} serves_version v{wid}_{step}",
                                "confidence": 0.93,
                                "valid_from": f"2026-04-{day:02d}T10:00:00Z",
                                "subject": subj,
                                "predicate": "serves_version",
                                "object": f"v{wid}_{step}",
                                "auto_supersede": auto_sup,
                            },
                        )
                        if st != 201:
                            local_err.append(f"fact status={st}")
                    elif op == 2:
                        st, _ = http_json(
                            "127.0.0.1",
                            server.port,
                            "POST",
                            "/v1/search",
                            {
                                "query": "loopback",
                                "layer": "agent_memory",
                                "corpus": corpus,
                                "limit": 10,
                            },
                        )
                        if st != 200:
                            local_err.append(f"search status={st}")
                    elif op == 3:
                        st, _ = http_json(
                            "127.0.0.1",
                            server.port,
                            "POST",
                            "/v1/memory/consolidate",
                            {
                                "layer": "agent_memory",
                                "corpus": corpus,
                                "apply": (step % 2) == 1,
                            },
                        )
                        if st != 200:
                            local_err.append(f"consolidate status={st}")
                    elif op == 4:
                        st, _ = http_json(
                            "127.0.0.1",
                            server.port,
                            "GET",
                            f"/v1/memory/graph?layer=agent_memory&corpus={corpus}",
                        )
                        if st != 200:
                            local_err.append(f"graph status={st}")
                    else:
                        st, _ = http_json(
                            "127.0.0.1",
                            server.port,
                            "GET",
                            "/v1/folio?limit=25",
                        )
                        if st != 200:
                            local_err.append(f"folio status={st}")
                except Exception as exc:
                    local_err.append(f"op={op} exc={type(exc).__name__}:{exc}")
                local_lat.append((time.perf_counter() - t0) * 1000.0)
            with stats_lock:
                latencies_ms.extend(local_lat)
                errors.extend(local_err)

        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(run_worker, wid, per_worker_base + (1 if wid < remainder else 0))
                for wid in range(concurrency)
            ]
            for fut in futures:
                fut.result()
        elapsed_s = max(time.perf_counter() - t_start, 1e-6)

        stop_sampler.set()
        sampler_thread.join(timeout=2.0)
        rss_after, rss_hwm = read_proc_rss_mib(pid)
        if rss_after is not None:
            rss_samples.append(rss_after)
        if rss_hwm is not None:
            rss_samples.append(rss_hwm)

        peak_rss_mib = round(max(rss_samples), 2) if rss_samples else None
        integrity = sqlite_integrity_check(server.state_root)
        error_count = len(errors)
        error_rate_pct = round((error_count / float(max(total_requests, 1))) * 100.0, 4)

        passed = (
            error_count == 0
            and integrity == "ok"
            and len(latencies_ms) == total_requests
            and (peak_rss_mib is None or peak_rss_mib < 512.0)
        )
        return {
            "gate": "sustained_concurrency_load",
            "passed": passed,
            "concurrency": concurrency,
            "requests": total_requests,
            "elapsed_secs": round(elapsed_s, 3),
            "throughput_rps": round(total_requests / elapsed_s, 2),
            "latency_ms": {
                "p50": round(percentile(latencies_ms, 50.0), 2),
                "p95": round(percentile(latencies_ms, 95.0), 2),
                "p99": round(percentile(latencies_ms, 99.0), 2),
            },
            "error_count": error_count,
            "error_rate_pct": error_rate_pct,
            "sample_errors": errors[:5],
            "rss_mib": {
                "before": rss_before,
                "after": rss_after,
                "peak": peak_rss_mib,
            },
            "sqlite_integrity": integrity,
        }
    finally:
        server.stop()
        shutil.rmtree(workdir, ignore_errors=True)


def gate_2_sigkill_crash_recovery(binary: Path) -> dict[str, Any]:
    workdir = Path(tempfile.mkdtemp(prefix="thaladex_gate2_"))
    server = ManagedServer(
        binary=binary,
        workdir=workdir,
        vault_pages={"crash.md": "# Crash Test\nWAL durability under abrupt SIGKILL.\n"},
        endpoints=[],
        max_concurrent_http_requests=64,
        max_http_connections=128,
    )
    recovered: ManagedServer | None = None
    try:
        server.start()
        writer_count = 8
        seed_eps: list[int] = []
        for wid in range(writer_count):
            st, body = http_json(
                "127.0.0.1",
                server.port,
                "POST",
                "/v1/memory/episodes",
                {
                    "layer": "agent_memory",
                    "corpus": "sigkill_chaos",
                    "title": f"SIGKILL seed {wid}",
                    "content": f"Active crash recovery writer seed {wid}.",
                    "source": "prod_stress",
                },
            )
            if st != 201 or not isinstance(body, dict) or "id" not in body:
                raise RuntimeError(f"failed to seed SIGKILL episode: {st} {body}")
            seed_eps.append(int(body["id"]))

        acked_ids: set[int] = set()
        acked_lock = threading.Lock()
        stop_writers = threading.Event()
        target_acks = 40

        def writer_loop(wid: int) -> None:
            seq = 0
            ep_id = seed_eps[wid]
            while not stop_writers.is_set() and seq < 200:
                seq += 1
                token = f"sigkill_durable_w{wid:02d}_n{seq:04d}"
                try:
                    st, body = http_json(
                        "127.0.0.1",
                        server.port,
                        "POST",
                        "/v1/memory/facts",
                        {
                            "episode_id": ep_id,
                            "statement": f"Writer {wid} committed crash_durable_fact {token}",
                            "confidence": 0.98,
                            "subject": f"crash_writer_{wid}",
                            "predicate": "committed",
                            "object": token,
                        },
                        timeout=3.0,
                    )
                    if st == 201 and isinstance(body, dict) and "id" in body:
                        with acked_lock:
                            acked_ids.add(int(body["id"]))
                except Exception:
                    # Expected once SIGKILL terminates the server mid-flight.
                    if stop_writers.is_set():
                        break
                    time.sleep(0.005)

        threads = [
            threading.Thread(target=writer_loop, args=(wid,), daemon=True)
            for wid in range(writer_count)
        ]
        for t in threads:
            t.start()

        # Wait until writers have acknowledged >= target_acks facts, then send SIGKILL mid-load.
        wait_deadline = time.monotonic() + 15.0
        while time.monotonic() < wait_deadline:
            with acked_lock:
                if len(acked_ids) >= target_acks:
                    break
            time.sleep(0.01)

        kill_exit_code = server.sigkill()
        stop_writers.set()
        for t in threads:
            t.join(timeout=5.0)

        with acked_lock:
            committed_before_kill = set(acked_ids)

        # Restart fresh binary on the exact same state_root and vault_root.
        recovered = ManagedServer(
            binary=binary,
            workdir=workdir,
            vault_pages={},
            endpoints=[],
            max_concurrent_http_requests=64,
            max_http_connections=128,
        )
        recovered.start()

        integrity = sqlite_integrity_check(recovered.state_root)
        st, body = http_json(
            "127.0.0.1",
            recovered.port,
            "GET",
            "/v1/memory/facts?layer=agent_memory&corpus=sigkill_chaos&limit=10000",
        )
        http_ids: set[int] = set()
        if st == 200 and isinstance(body, dict):
            for item in body.get("facts", []):
                if isinstance(item, dict) and "id" in item:
                    http_ids.add(int(item["id"]))

        # Also cross-check SQLite directly so pagination limits never hide rows.
        conn = sqlite3.connect(str(recovered.state_root / "memory_layers.sqlite"))
        try:
            db_ids = {
                int(r[0])
                for r in conn.execute(
                    "SELECT id FROM facts WHERE layer = 'agent_memory' AND corpus = 'sigkill_chaos'"
                ).fetchall()
            }
        finally:
            conn.close()

        missing_in_db = sorted(committed_before_kill - db_ids)
        missing_in_http = sorted(committed_before_kill - http_ids)

        # Verify post-recovery write + search health.
        post_st, _ = http_json(
            "127.0.0.1",
            recovered.port,
            "POST",
            "/v1/memory/facts",
            {
                "episode_id": seed_eps[0],
                "statement": "Post recovery verification fact after SIGKILL.",
                "confidence": 1.0,
            },
        )
        search_st, _ = http_json(
            "127.0.0.1",
            recovered.port,
            "POST",
            "/v1/search",
            {"query": "crash_durable_fact", "layer": "agent_memory", "corpus": "sigkill_chaos", "limit": 10},
        )

        passed = (
            len(committed_before_kill) >= 1
            and integrity == "ok"
            and len(missing_in_db) == 0
            and len(missing_in_http) == 0
            and post_st == 201
            and search_st == 200
        )
        return {
            "gate": "sigkill_mid_load_crash_recovery",
            "passed": passed,
            "kill_exit_code": kill_exit_code,
            "http_201_acked_before_kill": len(committed_before_kill),
            "survived_in_sqlite": len(committed_before_kill & db_ids),
            "survived_in_http": len(committed_before_kill & http_ids),
            "missing_in_sqlite": len(missing_in_db),
            "missing_in_http": len(missing_in_http),
            "durability_pct": 100.0
            if committed_before_kill and not missing_in_db and not missing_in_http
            else round(
                (len(committed_before_kill & db_ids) / float(max(len(committed_before_kill), 1))) * 100.0,
                2,
            ),
            "sqlite_integrity": integrity,
            "post_recovery_write_status": post_st,
            "post_recovery_search_status": search_st,
        }
    finally:
        server.stop()
        if recovered is not None:
            recovered.stop()
        shutil.rmtree(workdir, ignore_errors=True)


def gate_3_dual_backend_failover(
    binary: Path,
    primary_endpoint: str | None,
    secondary_endpoint: str | None,
    embed_model: str | None,
    auth_env_var: str | None,
) -> dict[str, Any]:
    workdir = Path(tempfile.mkdtemp(prefix="thaladex_gate3_"))
    offline_dir = Path(tempfile.mkdtemp(prefix="thaladex_gate3_off_"))
    local_servers: list[LocalHTTPServer] = []
    server: ManagedServer | None = None
    offline_server: ManagedServer | None = None

    try:
        using_live_primary = bool(primary_endpoint)
        using_live_secondary = bool(secondary_endpoint)

        if using_live_primary:
            assert primary_endpoint is not None
            model_name = embed_model or probe_endpoint_model(primary_endpoint, auth_env_var) or "bge-small-en-v1.5"
            primary_proxy, primary_stats = make_forwarding_embed_proxy(primary_endpoint, auth_env_var)
            local_servers.append(primary_proxy)
            effective_primary_url = primary_proxy.url
            if using_live_secondary:
                assert secondary_endpoint is not None
                secondary_proxy, secondary_stats = make_forwarding_embed_proxy(
                    secondary_endpoint, auth_env_var
                )
                local_servers.append(secondary_proxy)
                effective_secondary_url = secondary_proxy.url
            else:
                # Pair live primary with deterministic local fallback mock if secondary not supplied.
                sec_mock, secondary_stats = make_mock_embed_server(model_name, [1.0, 0.0, 0.0, 0.0])
                local_servers.append(sec_mock)
                effective_secondary_url = sec_mock.url
        else:
            model_name = embed_model or "chaos-embed-v1"
            pri_mock, primary_stats = make_mock_embed_server(model_name, [1.0, 0.0, 0.0, 0.0])
            sec_mock, secondary_stats = make_mock_embed_server(model_name, [1.0, 0.0, 0.0, 0.0])
            local_servers.extend([pri_mock, sec_mock])
            primary_proxy = pri_mock
            secondary_proxy = sec_mock
            effective_primary_url = pri_mock.url
            effective_secondary_url = sec_mock.url

        vault_pages = {
            "failover.md": "# Failover Runbook\nPrimary NPU and secondary CPU embeddings serve sapphire_failover_anchor.\n",
            "mesh.md": "# Mesh\nLocal loopback routing degrades gracefully to keyword-only mode.\n",
        }
        server = ManagedServer(
            binary=binary,
            workdir=workdir,
            vault_pages=vault_pages,
            endpoints=[effective_primary_url, effective_secondary_url],
            model=model_name,
            auth_env_var=auth_env_var,
            timeout_ms=5000,
        )
        server.start()

        # Phase A: Primary active -> hybrid mode via primary.
        pri_before = primary_stats["hits"]
        sec_before = secondary_stats["hits"]
        st_a, body_a = http_json(
            "127.0.0.1",
            server.port,
            "POST",
            "/v1/search",
            {"query": "sapphire_failover_anchor", "limit": 5},
        )
        phase_a_ok = (
            st_a == 200
            and isinstance(body_a, dict)
            and body_a.get("mode") == "hybrid"
            and primary_stats["hits"] > pri_before
            and secondary_stats["hits"] == sec_before
        )

        # Phase B: Stop primary proxy/mock (simulate primary unreachable) -> seamless failover to secondary.
        primary_proxy.stop()
        sec_before_b = secondary_stats["hits"]
        failover_statuses: list[int] = []
        failover_modes: list[str] = []
        for _ in range(3):
            st_b, body_b = http_json(
                "127.0.0.1",
                server.port,
                "POST",
                "/v1/search",
                {"query": "sapphire_failover_anchor", "limit": 5},
            )
            failover_statuses.append(st_b)
            failover_modes.append(str(body_b.get("mode")) if isinstance(body_b, dict) else "invalid")
        phase_b_ok = (
            all(s == 200 for s in failover_statuses)
            and all(m == "hybrid" for m in failover_modes)
            and secondary_stats["hits"] >= sec_before_b + 3
        )

        # Phase C: Stop secondary proxy/mock too -> keyword-only degradation + why_empty == embedding_backend_offline.
        for srv in local_servers:
            srv.stop()

        st_c_hit, body_c_hit = http_json(
            "127.0.0.1",
            server.port,
            "POST",
            "/v1/search",
            {"query": "sapphire_failover_anchor", "limit": 5},
        )
        st_c_miss, body_c_miss = http_json(
            "127.0.0.1",
            server.port,
            "POST",
            "/v1/search",
            {"query": "nonexistent_quartz_unmatched_884422", "limit": 5},
        )
        phase_c_ok = (
            st_c_hit == 200
            and isinstance(body_c_hit, dict)
            and body_c_hit.get("mode") == "keyword-only"
            and len(body_c_hit.get("results", [])) >= 1
            and st_c_miss == 200
            and isinstance(body_c_miss, dict)
            and body_c_miss.get("mode") == "keyword-only"
            and body_c_miss.get("why_empty") == "embedding_backend_offline"
        )

        return {
            "gate": "live_dual_backend_failover",
            "passed": phase_a_ok and phase_b_ok and phase_c_ok,
            "mode": "live_endpoints" if using_live_primary else "mock_loopback_endpoints",
            "model": model_name,
            "primary_hits": primary_stats["hits"],
            "secondary_hits": secondary_stats["hits"],
            "phase_a_primary_hybrid": phase_a_ok,
            "phase_b_secondary_failover_hybrid": phase_b_ok,
            "phase_c_offline_keyword_and_why_empty": phase_c_ok,
        }
    finally:
        if server is not None:
            server.stop()
        if offline_server is not None:
            offline_server.stop()
        for srv in local_servers:
            srv.stop()
        shutil.rmtree(workdir, ignore_errors=True)
        shutil.rmtree(offline_dir, ignore_errors=True)


def gate_4_adversarial_http_chaos(binary: Path) -> dict[str, Any]:
    workdir = Path(tempfile.mkdtemp(prefix="thaladex_gate4_"))
    server = ManagedServer(
        binary=binary,
        workdir=workdir,
        vault_pages={"sec.md": "# Security\nBaseline vault document for chaos sweep.\n"},
        endpoints=[],
    )
    try:
        server.start()

        # Seed one episode for fact testing.
        st_ep, ep_body = http_json(
            "127.0.0.1",
            server.port,
            "POST",
            "/v1/memory/episodes",
            {
                "layer": "agent_memory",
                "corpus": "chaos_http",
                "title": "Clean seed",
                "content": "Authorized content for adversarial sweep.",
            },
        )
        if st_ep != 201 or not isinstance(ep_body, dict) or "id" not in ep_body:
            raise RuntimeError(f"failed to seed gate 4 episode: {st_ep} {ep_body}")
        seed_ep_id = int(ep_body["id"])

        # 1. Oversized payloads (> 1 MiB) -> 413 PAYLOAD_TOO_LARGE
        big_str = "X" * 1_100_000
        oversized_checks = [
            ("/v1/memory/episodes", ('{"title":"big","content":"' + big_str + '"}').encode("utf-8")),
            (
                "/v1/memory/facts",
                ('{"episode_id":' + str(seed_ep_id) + ',"statement":"' + big_str + '"}').encode("utf-8"),
            ),
            ("/v1/search", ('{"query":"' + big_str + '"}').encode("utf-8")),
        ]
        oversized_statuses: list[int] = []
        for path, raw_body in oversized_checks:
            st, _, _ = http_raw(
                "127.0.0.1",
                server.port,
                "POST",
                path,
                body=raw_body,
                headers={"Content-Type": "application/json"},
            )
            oversized_statuses.append(st)
        oversized_ok = all(s == 413 for s in oversized_statuses)

        # 2. Malformed JSON -> 400 BAD_REQUEST
        malformed_statuses: list[int] = []
        for path in ["/v1/memory/episodes", "/v1/memory/facts", "/v1/search"]:
            st, _, _ = http_raw(
                "127.0.0.1",
                server.port,
                "POST",
                path,
                body=b'{"malformed": [1, 2, ',
                headers={"Content-Type": "application/json"},
            )
            malformed_statuses.append(st)
        malformed_ok = all(s == 400 for s in malformed_statuses)

        # 3. Secret injection -> 422 UNPROCESSABLE_ENTITY (dynamically assembled tokens)
        tok_sk = "sk" + "-" + "1234567890abcdefghijklmnop"
        tok_ghp = "ghp" + "_" + "1234567890abcdefghijklmnop"
        tok_hf = "hf" + "_" + "1234567890abcdefghijklmnop"
        tok_b64 = "AbCdEf+1234/5678" + "+9012/3456=="
        tok_pem = "-----" + "BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA0Z3VS5\n-----END RSA PRIVATE KEY-----"
        tok_gen = "supersecretvalue" + "9988776655"
        field_name = "api" + "_key"

        canaries = [tok_sk, tok_ghp, tok_hf, tok_b64, "MIIEpAIBAAKCAQEA0Z3VS5", tok_gen]
        secret_payloads = [
            ("/v1/memory/episodes", {"title": "s1", "content": f"key is {tok_sk}."}),
            ("/v1/memory/episodes", {"title": "s2", "content": f"token **{tok_ghp}**"}),
            ("/v1/memory/episodes", {"title": "s3", "content": f"pull <{tok_hf}>"}),
            ("/v1/memory/episodes", {"title": "s4", "content": f"Authorization: Bearer {tok_b64}"}),
            ("/v1/memory/episodes", {"title": "s5", "content": tok_pem}),
            ("/v1/memory/episodes", {"title": "s6", "content": json.dumps({field_name: tok_gen})}),
            (
                "/v1/memory/facts",
                {"episode_id": seed_ep_id, "statement": "clean", "object": f"https://svc.invalid/?k={tok_sk}"},
            ),
        ]
        secret_statuses: list[int] = []
        echoed_secret = False
        for path, payload in secret_payloads:
            st, body = http_json("127.0.0.1", server.port, "POST", path, payload)
            secret_statuses.append(st)
            serialized = json.dumps(body)
            if any(c in serialized for c in canaries):
                echoed_secret = True

        # Verify zero secret canaries persisted in SQLite.
        conn = sqlite3.connect(str(server.state_root / "memory_layers.sqlite"))
        leaked_in_db = False
        try:
            for query in [
                "SELECT title || ' ' || content FROM episodes",
                "SELECT statement FROM facts",
                "SELECT summary FROM folio_audit",
            ]:
                for (val,) in conn.execute(query).fetchall():
                    if any(c in str(val) for c in canaries):
                        leaked_in_db = True
        finally:
            conn.close()
        redaction_ok = all(s == 422 for s in secret_statuses) and not echoed_secret and not leaked_in_db

        # 4. FTS5 syntax bombs -> 200 OK
        fts_bombs = [
            'AND OR NOT NEAR ( ) " "" * ^ : ; \' -- DROP TABLE',
            '"unclosed ((())) *** NEAR/0 OR NOT :title',
            "'; DROP TABLE episodes; --",
        ]
        fts_statuses: list[int] = []
        for bomb in fts_bombs:
            st, _ = http_json("127.0.0.1", server.port, "POST", "/v1/search", {"query": bomb, "limit": 5})
            fts_statuses.append(st)
        fts_ok = all(s == 200 for s in fts_statuses)

        # 5. UI CSP/XSS header verification on /, /viewer, /folio -> 200 OK
        ui_ok = True
        ui_details: dict[str, Any] = {}
        for ui_path in ["/", "/viewer", "/folio"]:
            st, headers, raw = http_raw("127.0.0.1", server.port, "GET", ui_path)
            html = raw.decode("utf-8", errors="replace")
            csp = headers.get("content-security-policy", "")
            xcto = headers.get("x-content-type-options", "")
            xfo = headers.get("x-frame-options", "")
            path_ok = (
                st == 200
                and "default-src 'self'" in csp
                and "object-src 'none'" in csp
                and "frame-ancestors 'none'" in csp
                and xcto.lower() == "nosniff"
                and xfo.upper() == "DENY"
                and "https://cdn." not in html
                and "unpkg.com" not in html
            )
            ui_details[ui_path] = {"status": st, "ok": path_ok}
            if not path_ok:
                ui_ok = False

        passed = oversized_ok and malformed_ok and redaction_ok and fts_ok and ui_ok
        return {
            "gate": "adversarial_http_chaos_sweep",
            "passed": passed,
            "oversized_413": {"ok": oversized_ok, "statuses": oversized_statuses},
            "malformed_400": {"ok": malformed_ok, "statuses": malformed_statuses},
            "redaction_422": {
                "ok": redaction_ok,
                "statuses": secret_statuses,
                "echoed_secret": echoed_secret,
                "leaked_in_db": leaked_in_db,
            },
            "fts5_bombs_200": {"ok": fts_ok, "statuses": fts_statuses},
            "ui_csp_xss_headers": {"ok": ui_ok, "routes": ui_details},
        }
    finally:
        server.stop()
        shutil.rmtree(workdir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live binary production stress, SIGKILL crash recovery, failover, and adversarial chaos harness."
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("target/release/thaladex-memory"),
        help="Path to compiled thaladex-memory binary.",
    )
    parser.add_argument(
        "--primary-embed-endpoint",
        default=None,
        help="Optional live primary /v1/embeddings endpoint URL.",
    )
    parser.add_argument(
        "--secondary-embed-endpoint",
        default=None,
        help="Optional live secondary /v1/embeddings endpoint URL.",
    )
    parser.add_argument(
        "--embed-model",
        default=None,
        help="Optional embedding model name (auto-probed when live endpoints are provided).",
    )
    parser.add_argument(
        "--api-key-env",
        dest="auth_env_var",
        default=None,
        help="Optional environment variable name holding the embedding bearer credential.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="Number of concurrent worker threads for Gate 1 load test (default: 16).",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=1000,
        help="Total mixed requests to execute in Gate 1 (default: 1000).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path to write the structured JSON report.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    binary = args.binary.resolve()
    if not binary.exists():
        print(f"ERROR: binary not found at {binary}", file=sys.stderr)
        return 2
    if args.concurrency < 1 or args.requests < 1:
        print("ERROR: --concurrency and --requests must be >= 1", file=sys.stderr)
        return 2

    started = time.monotonic()
    gates = [
        gate_1_sustained_concurrency(binary, args.concurrency, args.requests),
        gate_2_sigkill_crash_recovery(binary),
        gate_3_dual_backend_failover(
            binary,
            args.primary_embed_endpoint,
            args.secondary_embed_endpoint,
            args.embed_model,
            args.auth_env_var,
        ),
        gate_4_adversarial_http_chaos(binary),
    ]
    all_passed = all(g["passed"] for g in gates)
    report = {
        "binary": str(binary),
        "all_passed": all_passed,
        "total_elapsed_secs": round(time.monotonic() - started, 3),
        "gates": gates,
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
