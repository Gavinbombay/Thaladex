"""Security hardening regression tests for CAND-005 (thaladex_proxy.py)."""

from __future__ import annotations

import http.client
import json
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thaladex_proxy as tp


class _StubUpstream(BaseHTTPRequestHandler):
    received_headers: list[dict[str, str]] = []

    def log_message(self, fmt: str, *args: object) -> None:
        pass

    def _reply(self, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        self.__class__.received_headers.append({k.lower(): v for k, v in self.headers.items()})
        self._reply({"ok": True, "path": self.path})

    def do_POST(self) -> None:
        clen = int(self.headers.get("Content-Length", "0"))
        if clen > 0:
            self.rfile.read(clen)
        self.__class__.received_headers.append({k.lower(): v for k, v in self.headers.items()})
        self._reply(
            {
                "id": "stub-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }
        )


def _start_upstream() -> tuple[ThreadingHTTPServer, int]:
    _StubUpstream.received_headers = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubUpstream)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, srv.server_address[1]


def _start_proxy(up_port: int, *, auth_token: str | None = None) -> tuple[ThreadingHTTPServer, int, tp.ProxyState, Path]:
    tmpdir = Path(tempfile.mkdtemp(prefix='px_sec_'))
    state = tp.ProxyState(
        mode="passthru",
        ctx_size=4096,
        disable_thinking=True,
        clamp_max_tokens=None,
        log_path=tmpdir / 'proxy.jsonl',
        binary="/bin/false",
        tail_msgs=4,
        compile_budget=512,
        chunk_size=1000,
        max_ingest_chars=2000,
        query_max_chars=500,
        upstream_host="127.0.0.1",
        upstream_port=up_port,
        auth_token=auth_token,
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), tp.make_handler(state, "127.0.0.1", up_port))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, srv.server_address[1], state, tmpdir


class ProxySecurityHardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.up_srv, self.up_port = _start_upstream()
        self.px_srv, self.px_port, self.state, self.tmpdir = _start_proxy(self.up_port, auth_token=None)

    def tearDown(self) -> None:
        self.px_srv.shutdown()
        self.px_srv.server_close()
        self.state.shutdown()
        self.up_srv.shutdown()
        self.up_srv.server_close()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _raw_req(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        port: int | None = None,
    ) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", port or self.px_port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    def test_loopback_host_helper(self) -> None:
        self.assertTrue(tp._is_loopback_host("127.0.0.1"))
        self.assertTrue(tp._is_loopback_host("127.0.0.1:8080"))
        self.assertTrue(tp._is_loopback_host("localhost:1234"))
        self.assertTrue(tp._is_loopback_host("[::1]:8080"))
        self.assertTrue(tp._is_loopback_host("[::1]"))
        self.assertFalse(tp._is_loopback_host("evil.example:8080"))
        self.assertFalse(tp._is_loopback_host("127.0.0.1.evil.example"))
        self.assertFalse(tp._is_loopback_host("localhost:99999"))
        self.assertFalse(tp._is_loopback_host("localhost bad"))
        self.assertFalse(tp._is_loopback_host("[::1]:notaport"))

    def test_rejects_foreign_host_origin_and_fetch_site(self) -> None:
        sc, body = self._raw_req("GET", "/health", headers={"Host": "evil.example:1234"})
        self.assertEqual(sc, 403)
        self.assertEqual(body["error"]["code"], "forbidden_host")

        sc, body = self._raw_req("POST", "/v1/chat/completions", b"{}", headers={"Origin": "https://evil.example", "Content-Type": "application/json"})
        self.assertEqual(sc, 403)
        self.assertEqual(body["error"]["code"], "forbidden_origin")

        sc, body = self._raw_req("GET", "/health", headers={"Origin": "http://127.0.0.1:3000"})
        self.assertEqual(sc, 403)
        self.assertEqual(body["error"]["code"], "forbidden_origin")

        sc, body = self._raw_req("GET", "/health", headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(sc, 403)
        self.assertEqual(body["error"]["code"], "forbidden_fetch_site")

        self.assertEqual(len(_StubUpstream.received_headers), 0)

    def test_rejects_bad_content_type_length_transfer_encoding_and_methods(self) -> None:
        for bad_ct in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=abc"):
            sc, body = self._raw_req(
                "POST",
                "/v1/chat/completions",
                b'{"model":"m","messages":[{"role":"user","content":"hi"}]}',
                headers={"Content-Type": bad_ct},
            )
            self.assertEqual(sc, 415, bad_ct)
            self.assertEqual(body["error"]["code"], "unsupported_media_type")

        sc, body = self._raw_req(
            "POST",
            "/v1/chat/completions",
            b"",
            headers={"Content-Length": "abc", "Content-Type": "application/json"},
        )
        self.assertEqual(sc, 400)
        self.assertEqual(body["error"]["code"], "invalid_content_length")

        sc, body = self._raw_req(
            "POST",
            "/v1/chat/completions",
            b"",
            headers={"Content-Length": "-5", "Content-Type": "application/json"},
        )
        self.assertEqual(sc, 400)
        self.assertEqual(body["error"]["code"], "invalid_content_length")

        # Write raw headers with oversized Content-Length without sending 65 MiB.
        import socket
        with socket.create_connection(("127.0.0.1", self.px_port), timeout=5) as sock:
            req = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{self.px_port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {tp.MAX_HTTP_BODY_BYTES + 1}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            sock.sendall(req)
            data = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        status_line = data.split(b"\r\n", 1)[0].decode("ascii")
        self.assertIn("413", status_line)

        sc, body = self._raw_req(
            "POST",
            "/v1/chat/completions",
            b"0\r\n\r\n",
            headers={"Transfer-Encoding": "chunked", "Content-Type": "application/json"},
        )
        self.assertEqual(sc, 400)
        self.assertEqual(body["error"]["code"], "unsupported_transfer_encoding")

        for method in ("OPTIONS", "PUT", "DELETE"):
            sc, body = self._raw_req(method, "/v1/chat/completions")
            self.assertEqual(sc, 405, method)
            self.assertEqual(body["error"]["code"], "method_not_allowed")

    def test_default_loopback_json_post_succeeds(self) -> None:
        payload = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
        sc, body = self._raw_req(
            "POST",
            "/v1/chat/completions",
            payload,
            headers={"Content-Type": "application/json; charset=utf-8"},
        )
        self.assertEqual(sc, 200)
        self.assertEqual(body["id"], "stub-1")

    def test_auth_token_enforced_and_stripped_upstream(self) -> None:
        secret = "unit-test-proxy-auth-token-9f8e7d"
        auth_srv, auth_port, auth_state, auth_tmpdir = _start_proxy(self.up_port, auth_token=secret)
        try:
            sc, body = self._raw_req("GET", "/health", port=auth_port)
            self.assertEqual(sc, 401)
            self.assertEqual(body["error"]["code"], "unauthorized")

            sc, body = self._raw_req(
                "GET", "/health", headers={"Authorization": "Bearer wrong-token"}, port=auth_port
            )
            self.assertEqual(sc, 401)

            sc, body = self._raw_req(
                "GET", "/health", headers={"Authorization": f"Bearer {secret}"}, port=auth_port
            )
            self.assertEqual(sc, 200)
            self.assertTrue(body["ok"])
            self.assertNotIn("authorization", _StubUpstream.received_headers[-1])
        finally:
            auth_srv.shutdown()
            auth_srv.server_close()
            auth_state.shutdown()
            shutil.rmtree(auth_tmpdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
