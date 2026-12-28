#!/usr/bin/env python3
"""Stdlib unit and loopback integration tests for proxy.py."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROXY_DIR = Path(__file__).resolve().parent
if str(PROXY_DIR) not in sys.path:
    sys.path.insert(0, str(PROXY_DIR))

import thaladex_proxy as proxy


class FakeThaladex:
    """In-memory mock backend recording episodes, memory_blocks, and compile calls."""

    def __init__(self, compiled_reply: str = "Compiled memory summary alpha.", supplement_reply: str = "Fresh error note.") -> None:
        self.compiled_reply = compiled_reply
        self.supplement_reply = supplement_reply
        self.episodes: list[tuple[str, str]] = []
        self.blocks: list[tuple[str, str, str]] = []
        self.compile_calls: list[dict[str, Any]] = []
        self.closed = False

    def add_episode(self, title: str, content: str) -> float:
        self.episodes.append((title, content))
        return 0.5

    def set_memory_block(self, namespace: str, block_key: str, content: str) -> float:
        self.blocks.append((namespace, block_key, content))
        return 0.2

    def compile(
        self,
        query: str,
        token_budget: int = proxy.DEFAULT_COMPILE_BUDGET,
        exclude_texts: list[str] | None = None,
        include_core_blocks: bool = False,
        max_core_block_tokens: int | None = None,
    ) -> tuple[str, dict[str, Any], float]:
        self.compile_calls.append(
            {
                "query": query,
                "token_budget": token_budget,
                "exclude_texts": exclude_texts,
                "include_core_blocks": include_core_blocks,
                "max_core_block_tokens": max_core_block_tokens,
            }
        )
        reply = self.compiled_reply if len(self.compile_calls) == 1 else self.supplement_reply
        return reply, {"corpus_tokens_est": 2000, "tokens_used": 250, "tokens_saved_pct": 87.5}, 1.2

    def close(self) -> None:
        self.closed = True


def make_conversation(n_pairs: int, body_len: int = 80) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": "You are a helpful engineering assistant."}]
    for i in range(n_pairs):
        msgs.append({"role": "assistant", "content": f"Step {i} plan: " + ("a" * body_len)})
        msgs.append({"role": "user", "content": f"Step {i} output: " + ("b" * body_len)})
    return msgs


class TestProxyV3(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.tmpdir.name) / "proxy-telemetry.jsonl"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_cli_defaults_match_v2_behavior(self) -> None:
        ap = proxy.build_arg_parser()
        args = ap.parse_args(["--log-path", str(self.log_path), "--mode", "passthrough"])
        self.assertEqual(args.trigger, "turn")
        self.assertAlmostEqual(args.pressure_ratio, 0.65)
        self.assertEqual(args.token_estimator, "heuristic")
        self.assertAlmostEqual(args.gen_headroom_ratio, 0.25)
        self.assertFalse(args.dynamic_tail)
        self.assertEqual(args.spillover_chars, 2400)
        self.assertFalse(args.exclude_tail)
        self.assertEqual(args.bloat_gate, "none")
        self.assertFalse(args.adaptive_budget)
        self.assertEqual(args.reader_profile, "standard")
        self.assertFalse(args.transparent_bypass)
        self.assertEqual(args.sticky_epoch, "off")
        self.assertFalse(args.working_state_slots)
        self.assertEqual(args.compile_cache_entries, 0)
        self.assertEqual(args.chunk_size, 3500)
        self.assertIsNone(args.rerank_mode)
        self.assertIsNone(args.rerank_candidates)
        self.assertIsNone(args.length_penalty_mode)
        self.assertIsNone(args.pack_format)

    def test_a1a_turn_vs_pressure_trigger(self) -> None:
        fake_turn = FakeThaladex()
        st_turn = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=8,
            trigger="turn",
            td_factory=lambda _: fake_turn,
        )
        short_msgs = make_conversation(4, body_len=20)  # 9 msgs (<= 1 + 8)
        _, info_no = st_turn.process_messages(short_msgs)
        self.assertFalse(info_no["compacted"])

        long_turn_msgs = make_conversation(5, body_len=20)  # 11 msgs (> 1 + 8)
        _, info_yes = st_turn.process_messages(long_turn_msgs)
        self.assertTrue(info_yes["compacted"])

        # Pressure trigger ignores turn count when small, triggers when > ctx_size * pressure_ratio.
        fake_press = FakeThaladex()
        st_press = proxy.ProxyState(
            mode="thaladex",
            ctx_size=1000,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=4,
            trigger="pressure",
            pressure_ratio=0.65,
            td_factory=lambda _: fake_press,
        )
        small_many_turns = make_conversation(6, body_len=10)  # ~13 msgs, small tokens
        _, info_small = st_press.process_messages(small_many_turns)
        self.assertFalse(info_small["compacted"])

        heavy_few_turns = make_conversation(4, body_len=500)  # > 650 tokens
        _, info_heavy = st_press.process_messages(heavy_few_turns)
        self.assertTrue(info_heavy["compacted"])

    def test_a1b_token_estimators_ema_floor_and_tokenize_fallback(self) -> None:
        # Heuristic: ceil(chars / 4)
        est_h = proxy.TokenEstimator(mode="heuristic")
        self.assertEqual(est_h.estimate_text("a" * 400), 100)

        # EMA conservative running-min floor min(ema_cpt, 3.6)
        est_e = proxy.TokenEstimator(mode="ema")
        est_e.observe_actual(4400, 1000)  # Turn 1 prose = 4.4 chars/tok
        self.assertAlmostEqual(est_e.effective_ema_cpt(), 3.6)
        self.assertEqual(est_e.estimate_text("x" * 3600), 1000)
        # Denser code/JSON pulls EMA below 3.6
        for _ in range(5):
            est_e.observe_actual(2800, 1000)
        self.assertLess(est_e.effective_ema_cpt(), 3.6)

        # Upstream /tokenize live server + clean fallback on error
        class TokHandler(BaseHTTPRequestHandler):
            allow_ok = True

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(clen)
                if self.path == "/tokenize" and TokHandler.allow_ok:
                    body = json.dumps({"tokens": [1, 2, 3, 4, 5, 6, 7]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

        port = proxy.find_free_port()
        srv = ThreadingHTTPServer(("127.0.0.1", port), TokHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            est_t = proxy.TokenEstimator(mode="tokenize", upstream_host="127.0.0.1", upstream_port=port)
            self.assertEqual(est_t.estimate_text("hello world"), 7)
            TokHandler.allow_ok = False
            fallback_val = est_t.estimate_text("x" * 360)
            self.assertEqual(fallback_val, 100)  # conservative EMA floor 3.6
            self.assertGreaterEqual(est_t.tokenize_failures, 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_a1c_error_preserving_spillover_stub_and_dynamic_tail(self) -> None:
        head = "HEADER_START: running integration suite\n" + ("normal log line\n" * 80)
        middle_err = (
            "Traceback (most recent call last):\n"
            "  File \"/workspace/app/worker.py\", line 42, in execute\n"
            "ValueError: invalid checksum digest on block 19\n"
            "Command exited with code 2\n"
        )
        tail = ("trailing output line\n" * 80) + "TAIL_END: summary complete"
        big = head + middle_err + tail
        self.assertGreater(len(big), 2400)

        stub = proxy.build_error_preserving_stub(big, max_chars=900)
        self.assertLessEqual(len(stub), 900)
        self.assertIn("HEADER_START", stub)
        self.assertIn("TAIL_END", stub)
        self.assertIn("ValueError: invalid checksum digest", stub)
        self.assertIn("spilled", stub)

        # Dynamic tail shrinks when tail + bridge + headroom exceeds ctx_size
        fake = FakeThaladex(compiled_reply="Relevant memory.")
        st = proxy.ProxyState(
            mode="thaladex",
            ctx_size=900,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=8,
            dynamic_tail=True,
            spillover_chars=400,
            gen_headroom_ratio=0.25,
            td_factory=lambda _: fake,
        )
        msgs = make_conversation(6, body_len=420)
        msgs[-1]["content"] = big
        out_msgs, info = st.process_messages(msgs)
        self.assertTrue(info["compacted"])
        self.assertGreaterEqual(info["spillovers"], 1)
        # Tail shrank below 8 messages while retaining >= 2 tail messages + sys + 2 bridge msgs
        self.assertLess(len(out_msgs), 1 + 2 + 8)
        self.assertGreaterEqual(len(out_msgs), 5)
        self.assertIn("ValueError: invalid checksum digest", out_msgs[-1]["content"])

    def test_a2a_exclude_tail_passes_active_tail_texts(self) -> None:
        fake = FakeThaladex()
        st = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=4,
            exclude_tail=True,
            td_factory=lambda _: fake,
        )
        msgs = make_conversation(5, body_len=30)
        _, info = st.process_messages(msgs)
        self.assertTrue(info["compacted"])
        self.assertEqual(len(fake.compile_calls), 1)
        excl = fake.compile_calls[0]["exclude_texts"]
        self.assertIsNotNone(excl)
        self.assertGreaterEqual(len(excl), 4)
        self.assertTrue(any("Step 4 output" in x for x in excl))

    def test_a2b_bloat_gates_none_strict115_and_capacity_aware(self) -> None:
        # Large compiled text that bloats a short conversation (orig_chars < new_chars)
        huge_compiled = "Expanded context evidence. " * 120
        msgs = make_conversation(5, body_len=15)  # 11 short messages

        # none (v2 default): keeps compiled block -> bloat_turn=True
        st_none = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=8,
            bloat_gate="none",
            td_factory=lambda _: FakeThaladex(compiled_reply=huge_compiled),
        )
        out_none, info_none = st_none.process_messages(msgs)
        self.assertTrue(info_none["compacted"])
        self.assertTrue(info_none["bloat_turn"])
        self.assertGreater(len(json.dumps(out_none)), len(json.dumps(msgs)))

        # strict_115: rejects bloat when orig/new < 1.15
        st_strict = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=8,
            bloat_gate="strict_115",
            td_factory=lambda _: FakeThaladex(compiled_reply=huge_compiled),
        )
        out_strict, info_strict = st_strict.process_messages(msgs)
        self.assertFalse(info_strict["compacted"])
        self.assertEqual(out_strict, msgs)

        # capacity_aware: allows non-duplicate evidence when prompt + headroom fits ctx_size
        st_cap_fit = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=8,
            bloat_gate="capacity_aware",
            td_factory=lambda _: FakeThaladex(compiled_reply=huge_compiled),
        )
        _, info_cap_fit = st_cap_fit.process_messages(msgs)
        self.assertTrue(info_cap_fit["compacted"])

        # capacity_aware: drops bridge when prompt + headroom would exceed tight ctx_size
        st_cap_tight = proxy.ProxyState(
            mode="thaladex",
            ctx_size=700,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=8,
            bloat_gate="capacity_aware",
            td_factory=lambda _: FakeThaladex(compiled_reply=huge_compiled),
        )
        out_tight, info_tight = st_cap_tight.process_messages(msgs)
        self.assertTrue(info_tight["compacted"])
        self.assertFalse(any("Thaladex Compiled" in m["content"] for m in out_tight))

    def test_a2c_adaptive_budget_reader_profile_and_transparent_bypass(self) -> None:
        fake = FakeThaladex()
        st = proxy.ProxyState(
            mode="thaladex",
            ctx_size=2400,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=4,
            adaptive_budget=True,
            reader_profile="small",
            td_factory=lambda _: fake,
        )
        msgs = make_conversation(5, body_len=200)
        _, info = st.process_messages(msgs)
        self.assertTrue(info["compacted"])
        budget = info["effective_compile_budget"]
        self.assertGreaterEqual(budget, 300)
        self.assertLessEqual(budget, 1600)
        self.assertEqual(fake.compile_calls[0]["token_budget"], budget)

        # Transparent bypass skips compaction when full chat + headroom fits ctx_size
        fake_bp = FakeThaladex()
        st_bp = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=4,
            transparent_bypass=True,
            td_factory=lambda _: fake_bp,
        )
        small_msgs = make_conversation(6, body_len=20)
        out_bp, info_bp = st_bp.process_messages(small_msgs)
        self.assertTrue(info_bp["bypassed"])
        self.assertEqual(info_bp["bypassed_turns"], 1)
        self.assertFalse(info_bp["compacted"])
        self.assertEqual(len(fake_bp.compile_calls), 0)
        self.assertEqual(out_bp, small_msgs)

    def test_a3a_and_a3b_sticky_epoch_prefix_stability_and_freshness_guard(self) -> None:
        # Pure sticky epoch freezes [0, bridge_a, bridge_u] across turns
        fake_pure = FakeThaladex(compiled_reply="Epoch memory about service_alpha_v1.")
        st_pure = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=4,
            sticky_epoch="pure",
            td_factory=lambda _: fake_pure,
        )
        msgs1 = make_conversation(5, body_len=30)
        out1, info1 = st_pure.process_messages(msgs1)
        self.assertTrue(info1["compacted"])
        self.assertFalse(info1["epoch_reused"])
        self.assertEqual(len(fake_pure.compile_calls), 1)

        msgs2 = msgs1 + [
            {"role": "assistant", "content": "Checking status now."},
            {"role": "user", "content": "Status is clean and nominal."},
        ]
        out2, info2 = st_pure.process_messages(msgs2)
        self.assertTrue(info2["epoch_reused"])
        self.assertFalse(info2["freshness_supplement"])
        # Byte-for-byte frozen prefix [messages[0], bridge_a, bridge_u]
        self.assertEqual(out1[:3], out2[:3])
        self.assertEqual(len(fake_pure.compile_calls), 1)

        # Freshness-guarded keeps frozen prefix intact AND appends tail-side supplement on error/novel entity
        fake_fg = FakeThaladex(
            compiled_reply="Epoch memory about service_alpha_v1.",
            supplement_reply="Recovered prior fix for ConnectionRefusedError on port 5432.",
        )
        st_fg = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=4,
            sticky_epoch="freshness_guarded",
            exclude_tail=True,
            td_factory=lambda _: fake_fg,
        )
        fg_out1, _ = st_fg.process_messages(msgs1)
        # Routine next turn: epoch reused, NO supplement
        fg_msgs2 = msgs1 + [
            {"role": "assistant", "content": "Running check."},
            {"role": "user", "content": "All good."},
        ]
        fg_out2, fg_info2 = st_fg.process_messages(fg_msgs2)
        self.assertTrue(fg_info2["epoch_reused"])
        self.assertFalse(fg_info2["freshness_supplement"])
        self.assertEqual(fg_out1[:3], fg_out2[:3])

        # Error / novel entity turn: prefix STILL frozen, supplement appended to tail!
        fg_msgs3 = fg_msgs2 + [
            {"role": "assistant", "content": "Restarting daemon."},
            {
                "role": "user",
                "content": "Traceback: ConnectionRefusedError in /var/run/worker_pool_v9.sock (exit code 1)",
            },
        ]
        fg_out3, fg_info3 = st_fg.process_messages(fg_msgs3)
        self.assertTrue(fg_info3["epoch_reused"])
        self.assertTrue(fg_info3["freshness_supplement"])
        self.assertEqual(fg_out1[:3], fg_out3[:3])  # KV prefix 100% preserved!
        self.assertIn("[Supplemental Memory Refresh]", fg_out3[-1]["content"])
        self.assertIn("ConnectionRefusedError", fg_out3[-1]["content"])

    def test_a4_working_state_slots_deterministic_and_generic(self) -> None:
        fake = FakeThaladex()
        st = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=4,
            working_state_slots=True,
            td_factory=lambda _: fake,
        )
        msgs = make_conversation(5, body_len=25)
        msgs[3]["content"] = "cd /srv/work/project_x && touch /srv/work/project_x/config.toml"
        msgs[4]["content"] = "Command exited with code 1\nRuntimeError: missing header in config.toml"
        msgs[7]["content"] = 'Edited {"file_path": "/srv/work/project_x/src/handler.rs"}'
        _, info = st.process_messages(msgs)
        self.assertTrue(info["compacted"])
        self.assertGreaterEqual(len(fake.blocks), 1)
        ns, key, content = fake.blocks[-1]
        self.assertEqual((ns, key), ("task", "working_state"))
        self.assertLessEqual(len(content), proxy.DEFAULT_WORKING_STATE_MAX_CHARS)
        self.assertIn("cwd: /srv/work/project_x", content)
        self.assertIn("last_exit: 1", content)
        self.assertIn("RuntimeError: missing header", content)
        self.assertIn("/srv/work/project_x/src/handler.rs", content)
        # Compile called with include_core_blocks=True and max_core_block_tokens=500
        self.assertTrue(fake.compile_calls[0]["include_core_blocks"])
        self.assertEqual(fake.compile_calls[0]["max_core_block_tokens"], 500)

    def test_a5_isolated_thaladex_config_and_env_wiring(self) -> None:
        td = proxy.IsolatedThaladex(
            tag="unit",
            binary="/bin/true",
            rerank_mode="rust_heuristic",
            rerank_candidates=24,
            length_penalty_mode="legacy_v032",
            pack_format="markdown",
            compile_cache_entries=64,
            chunk_size=1200,
        )
        try:
            cfg, env = td.build_config_dict()
            self.assertNotIn("rerank_endpoint", cfg)  # rust_heuristic omits external rerank endpoint
            self.assertEqual(cfg["rerank_candidates"], 24)
            self.assertEqual(env["THALADEX_RERANK_MODE"], "rust_heuristic")
            self.assertEqual(env["THALADEX_LENGTH_PENALTY_MODE"], "legacy_v032")
            self.assertEqual(env["THALADEX_DEFAULT_PACK_FORMAT"], "markdown")
            self.assertEqual(env["THALADEX_COMPILE_CACHE_ENTRIES"], "64")
        finally:
            td.close()

    def test_failure_classification_and_passthrough_byte_parity(self) -> None:
        self.assertEqual(
            proxy.classify_failure(400, None, "request exceeds the available context size", 9000, 8192),
            "context_overflow",
        )
        self.assertEqual(
            proxy.classify_failure(500, None, "CUDA error: out of memory", 2000, 8192),
            "gpu_oom",
        )
        self.assertEqual(
            proxy.classify_failure(200, "length", None, 4000, 8192),
            "generation_limit",
        )
        self.assertEqual(
            proxy.classify_failure(422, None, "invalid tool schema", 1000, 8192),
            "harness_incompatibility",
        )
        self.assertIsNone(proxy.classify_failure(200, "stop", None, 1000, 8192))

        # Live loopback passthrough byte-for-byte parity + full telemetry log check
        received_bodies: list[bytes] = []

        class MockUpstream(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(clen)
                received_bodies.append(body)
                resp = json.dumps(
                    {
                        "id": "chatcmpl-test",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 120,
                            "completion_tokens": 18,
                            "total_tokens": 138,
                            "prompt_tokens_details": {"cached_tokens": 90},
                        },
                        "timings": {"prompt_ms": 14.5, "predicted_ms": 22.0, "prompt_per_second": 2000.0, "predicted_per_second": 80.0},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        up_port = proxy.find_free_port()
        px_port = proxy.find_free_port()
        up_srv = ThreadingHTTPServer(("127.0.0.1", up_port), MockUpstream)
        st = proxy.ProxyState(
            mode="passthrough",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            upstream_host="127.0.0.1",
            upstream_port=up_port,
        )
        px_srv = ThreadingHTTPServer(("127.0.0.1", px_port), proxy.make_handler(st, "127.0.0.1", up_port))
        threading.Thread(target=up_srv.serve_forever, daemon=True).start()
        threading.Thread(target=px_srv.serve_forever, daemon=True).start()
        try:
            # Deliberately non-canonical whitespace & key order to assert strict byte-for-byte parity!
            raw_req = b'{  "model": "test-model",  "messages": [{"role": "user", "content": "ping"}]  }'
            req = urllib.request.Request(
                f"http://127.0.0.1:{px_port}/v1/chat/completions",
                data=raw_req,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                _ = resp.read()
            self.assertEqual(len(received_bodies), 1)
            self.assertEqual(received_bodies[0], raw_req)
            self.assertTrue(st.wait_logs(1, timeout=2.0), "timed out waiting for telemetry log write")

            lines = [json.loads(l) for l in self.log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 1)
            row = lines[0]
            for req_key in (
                "cached_tokens",
                "uncached_tokens",
                "output_tokens",
                "gpu_prompt_ms",
                "proxy_overhead_ms",
                "e2e_ttft_ms",
                "bloat_turn",
                "spillovers",
                "epoch_reused",
                "freshness_supplement",
                "bypassed",
                "failure_class",
            ):
                self.assertIn(req_key, row)
            self.assertEqual(row["cached_tokens"], 90)
            self.assertEqual(row["uncached_tokens"], 30)
            self.assertEqual(row["output_tokens"], 18)
            self.assertIsNone(row["failure_class"])
        finally:
            px_srv.shutdown()
            px_srv.server_close()
            up_srv.shutdown()
            up_srv.server_close()

    def _assert_valid_jinja_role_alternation(self, msgs: list[dict[str, Any]]) -> None:
        self.assertGreaterEqual(len(msgs), 3)
        self.assertEqual(msgs[0].get("role"), "system")
        # After [system, bridge_a(assistant), bridge_u(user)], next message MUST be assistant.
        if len(msgs) >= 4 and "Thaladex Compiled" in proxy.msg_text(msgs[2]):
            self.assertEqual(msgs[1].get("role"), "assistant")
            self.assertEqual(msgs[2].get("role"), "user")
            self.assertEqual(msgs[3].get("role"), "assistant")
        for idx in range(1, len(msgs)):
            prev_r = msgs[idx - 1].get("role")
            cur_r = msgs[idx].get("role")
            if prev_r in ("user", "assistant") and cur_r in ("user", "assistant"):
                self.assertNotEqual(
                    prev_r,
                    cur_r,
                    f"invalid consecutive role {cur_r!r} at index {idx}: {[m.get('role') for m in msgs]}",
                )

    def test_a1a_a1c_early_turn_pressure_compaction_m5_m7_m9_and_m3_spillover(self) -> None:
        # Arm 07 scenario: tail_msgs=8, early turns m=5, 7, 9 exceed pressure threshold
        for n_pairs in (2, 3, 4):  # m = 5, 7, 9
            fake = FakeThaladex(compiled_reply="Archived earlier tool traces.")
            st = proxy.ProxyState(
                mode="thaladex",
                ctx_size=2000,
                disable_thinking=False,
                log_path=self.log_path,
                tail_msgs=8,
                trigger="pressure",
                pressure_ratio=0.65,
                dynamic_tail=True,
                spillover_chars=600,
                gen_headroom_ratio=0.25,
                td_factory=lambda _: fake,
            )
            msgs = make_conversation(n_pairs, body_len=1400)
            msgs[-1]["content"] = (
                "START_OUT\n"
                + ("filler line\n" * 120)
                + "Traceback: RuntimeError: socket closed\nCommand exited with code 1\n"
                + ("tail line\n" * 60)
                + "END_OUT"
            )
            out_msgs, info = st.process_messages(msgs)
            self.assertTrue(info["compacted"], f"expected compaction at m={len(msgs)}")
            self.assertGreaterEqual(info["spillovers"], 1, f"expected spillover at m={len(msgs)}")
            self.assertIn("RuntimeError: socket closed", out_msgs[-1]["content"])
            self._assert_valid_jinja_role_alternation(out_msgs)

        # m=3 early turn with massive oversized tool output still spills cleanly under --dynamic-tail
        fake3 = FakeThaladex()
        st3 = proxy.ProxyState(
            mode="thaladex",
            ctx_size=2000,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=8,
            trigger="pressure",
            dynamic_tail=True,
            spillover_chars=500,
            td_factory=lambda _: fake3,
        )
        m3 = [
            {"role": "system", "content": "System prompt."},
            {"role": "assistant", "content": "Running diagnostic command."},
            {
                "role": "user",
                "content": "HEAD_M3\n" + ("output\n" * 200) + "AssertionError: check failed\n" + ("end\n" * 50) + "TAIL_M3",
            },
        ]
        out3, info3 = st3.process_messages(m3)
        self.assertEqual(info3["spillovers"], 1)
        self.assertLessEqual(len(out3[-1]["content"]), 500)
        self.assertIn("AssertionError: check failed", out3[-1]["content"])
        self._assert_valid_jinja_role_alternation(out3)

    def test_a1c_shrink_tail_preserves_assistant_first_jinja_alternation(self) -> None:
        fake = FakeThaladex(compiled_reply="Compact memory.")
        st = proxy.ProxyState(
            mode="thaladex",
            ctx_size=900,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=8,
            trigger="pressure",
            dynamic_tail=True,
            spillover_chars=400,
            gen_headroom_ratio=0.25,
            td_factory=lambda _: fake,
        )
        msgs = make_conversation(6, body_len=500)
        out_msgs, info = st.process_messages(msgs)
        self.assertTrue(info["compacted"])
        self._assert_valid_jinja_role_alternation(out_msgs)
        # Verify tail[0] right after bridge_u is assistant and total length shrank cleanly
        self.assertEqual(out_msgs[3]["role"], "assistant")
        self.assertGreaterEqual(len(out_msgs) - 3, 2)

    def test_hygiene_zero_hardcoded_benchmark_names_and_zero_em_en_dashes(self) -> None:
        src = (PROXY_DIR / "thaladex_proxy.py").read_text(encoding="utf-8")
        self.assertEqual(src.count("\u2014"), 0, "em dash found in proxy.py")
        self.assertEqual(src.count("\u2013"), 0, "en dash found in proxy.py")
        for forbidden in ("solution.py", "schema.sql", "SHOW DOWN", "/usr/local/bin/thaladex-memory"):
            self.assertNotIn(forbidden, src, f"forbidden hardcoded string {forbidden!r} found")


    def test_fix4_extract_candidate_facts_filters_noise_and_caps(self) -> None:
        text = (
            "[user] Alice works at Acme Corp. Bob lives in Lisbon.\n"
            "```python\n"
            "x = 1 + 2\n"
            "```\n"
            "- Alice works at Acme Corp.\n"
            "ok\n"
            "The server runs on port 5820."
        )
        facts = proxy.extract_candidate_facts(text, max_facts=16)
        stmts = [f["statement"] for f in facts]
        self.assertEqual(
            stmts,
            [
                "Alice works at Acme Corp.",
                "Bob lives in Lisbon.",
                "The server runs on port 5820.",
            ],
        )
        # Verify cap is respected
        many = "\n".join(f"Service worker {i} is active on node {i}." for i in range(30))
        self.assertEqual(len(proxy.extract_candidate_facts(many, max_facts=5, role="user")), 5)

    def test_fix4_batch_ingest_packs_messages_splits_large_batches_and_never_consolidates(self) -> None:
        recorded: list[tuple[str, dict[str, Any]]] = []

        class MockHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                recorded.append((self.path, body))
                self.send_response(201)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok": true}')

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            td = proxy.IsolatedThaladex(tag="t1", binary="/bin/false", chunk_size=3500)
            td.base = f"http://127.0.0.1:{srv.server_address[1]}"
            items = [
                ("msg-1-user", "[user] Alice works at Acme Corp. She leads the compiler team."),
                ("msg-2-assistant", "[assistant] Noted that Alice leads the compiler team at Acme Corp."),
            ]
            td.ingest_episodes_batch(items)
            self.assertEqual(len(recorded), 1)
            self.assertEqual(recorded[0][0], "/v1/memory/ingest/batch")
            eps = recorded[0][1]["episodes"]
            self.assertEqual(len(eps), 2)
            self.assertGreaterEqual(len(eps[0]["facts"]), 2)
            # Verify automatic consolidation is never called
            self.assertTrue(all("consolidate" not in p for p, _ in recorded))

            # Large batch splits cleanly under DEFAULT_BATCH_MAX_ITEMS
            recorded.clear()
            big_items = [
                (f"msg-{i}-user", f"[user] Node {i} runs worker alpha. Node {i} reports status green. Node {i} uses port {6000 + i}.")
                for i in range(60)
            ]
            td.ingest_episodes_batch(big_items)
            self.assertGreaterEqual(len(recorded), 2)
            for path, payload in recorded:
                self.assertEqual(path, "/v1/memory/ingest/batch")
                total_cost = sum(1 + len(e["facts"]) for e in payload["episodes"])
                self.assertLessEqual(total_cost, proxy.DEFAULT_BATCH_MAX_ITEMS)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_fix4_batch_ingest_redaction_fallback_preserves_healthy_siblings(self) -> None:
        persisted_titles: list[str] = []

        class MockRedactionHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/v1/memory/ingest/batch":
                    eps = body.get("episodes", [])
                    if any("SECRET_TOKEN" in e.get("content", "") for e in eps):
                        self.send_response(422)
                        self.end_headers()
                        self.wfile.write(b'{"error": "REDACTION_BLOCKED"}')
                        return
                    for e in eps:
                        persisted_titles.append(e["title"])
                    self.send_response(201)
                    self.end_headers()
                    self.wfile.write(b'{"ok": true}')
                else:
                    if "SECRET_TOKEN" in body.get("content", ""):
                        self.send_response(422)
                        self.end_headers()
                        return
                    persisted_titles.append(body["title"])
                    self.send_response(201)
                    self.end_headers()
                    self.wfile.write(b'{"ok": true}')

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockRedactionHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            td = proxy.IsolatedThaladex(tag="t2", binary="/bin/false", chunk_size=3500)
            td.base = f"http://127.0.0.1:{srv.server_address[1]}"
            td.ingest_episodes_batch(
                [
                    ("msg-1-ok", "[user] Alice deployed service alpha on port 8080."),
                    ("msg-2-secret", "[user] Export SECRET_TOKEN=abc1234567890 for staging."),
                    ("msg-3-ok", "[assistant] Service alpha passed health checks cleanly."),
                ]
            )
            self.assertEqual(persisted_titles, ["msg-1-ok", "msg-3-ok"])
        finally:
            srv.shutdown()
            srv.server_close()


    def test_fix4_role_filtering_timestamps_autosupersede_and_retry_dedup(self) -> None:
        # 1. Role filtering: system and tool messages produce zero extracted facts; user/assistant do.
        self.assertEqual(
            proxy.extract_candidate_facts("[system] You are a helpful assistant on port 8080."),
            [],
        )
        self.assertEqual(
            proxy.extract_candidate_facts("[tool] Traceback: ValueError in module alpha line 42."),
            [],
        )
        user_facts = proxy.extract_candidate_facts(
            "[user] Alice works at Acme Corp.",
            valid_from="2026-12-13T09:00:00Z",
        )
        self.assertEqual(len(user_facts), 1)
        self.assertEqual(user_facts[0]["valid_from"], "2026-12-13T09:00:00Z")
        self.assertIs(user_facts[0]["auto_supersede"], False)

        # 2. Retry deduplication + source timestamps + role filtering in ingest_episodes_batch
        recorded: list[dict[str, Any]] = []
        fail_first = {"remaining": 1}

        class RetryHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/v1/memory/ingest/batch" and fail_first["remaining"] > 0:
                    fail_first["remaining"] -= 1
                    self.send_response(503)
                    self.end_headers()
                    return
                recorded.append({"path": self.path, "body": body})
                self.send_response(201)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok": true}')

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), RetryHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            td = proxy.IsolatedThaladex(tag="t3", binary="/bin/false", chunk_size=3500)
            td.base = f"http://127.0.0.1:{srv.server_address[1]}"
            batch_items = [
                ("task-init", "[system] System instructions for coding agent.", "system", "2026-12-13T08:00:00Z"),
                ("msg-1-user", "[user] Atlas deploys to Warp host.", "user", "2026-12-13T08:05:00Z"),
                ("msg-2-tool", "[tool] exit code 0 stdout summary line.", "tool", "2026-12-13T08:06:00Z"),
            ]
            # First call hits 503 on whole batch -> falls back per episode -> all 3 succeed once
            td.ingest_episodes_batch(batch_items)
            self.assertEqual(len(recorded), 3)
            ep_by_title = {r["body"]["episodes"][0]["title"]: r["body"]["episodes"][0] for r in recorded}
            self.assertEqual(ep_by_title["task-init"]["facts"], [])
            self.assertEqual(ep_by_title["msg-2-tool"]["facts"], [])
            self.assertEqual(len(ep_by_title["msg-1-user"]["facts"]), 1)
            self.assertEqual(ep_by_title["msg-1-user"]["facts"][0]["valid_from"], "2026-12-13T08:05:00Z")
            self.assertIs(ep_by_title["msg-1-user"]["facts"][0]["auto_supersede"], False)

            # Re-submitting the exact same batch is deduplicated to 0 HTTP requests
            recorded.clear()
            td.ingest_episodes_batch(batch_items)
            self.assertEqual(len(recorded), 0)
        finally:
            srv.shutdown()
            srv.server_close()




class TestWholeItemReaderBudget(unittest.TestCase):
    def test_fit_whole_items_rebuilds_citations_and_discloses_omissions_with_tokenize(self) -> None:
        class MockEstimator(proxy.TokenEstimator):
            def __init__(self) -> None:
                super().__init__(mode="tokenize", upstream_host="127.0.0.1", upstream_port=9999)

            def _try_upstream_tokenize(self, text: str) -> int | None:
                # 1 token per 2 chars to simulate dense BPE tokenization
                return max(1, (len(text) + 1) // 2)

        comp_meta = {
            "selected": [
                {"id": "fact:1", "citation": "ep:1#f1", "text": "Alpha telemetry sensor reading 10.1V."},
                {"id": "fact:2", "citation": "ep:2#f2", "text": "Beta telemetry sensor reading 10.2V."},
                {"id": "fact:3", "citation": "ep:3#f3", "text": "Gamma telemetry sensor reading 10.3V."},
            ],
            "joined_refs": {"fact:1": ["ep:1"], "fact:3": ["ep:3"]},
            "omitted_support": {"count": 0, "omitted_ids": [], "reason": "none"},
        }
        est = MockEstimator()
        # Allow 2 whole items (~44 tokens) but not 3 (~66 tokens)
        fitted_text, cites, omitted = proxy.fit_whole_items_for_reader(
            "",
            comp_meta,
            max_reader_tokens=100,
            reserved_tokens=50,
            estimator=est,
        )
        self.assertIn("[1] Alpha telemetry sensor reading 10.1V.", fitted_text)
        self.assertIn("[2] Beta telemetry sensor reading 10.2V.", fitted_text)
        self.assertNotIn("Gamma", fitted_text)
        self.assertEqual(len(cites), 2)
        self.assertEqual([c["id"] for c in cites], ["fact:1", "fact:2"])
        self.assertEqual(omitted["count"], 1)
        self.assertEqual(omitted["omitted_ids"], ["fact:3"])
        self.assertEqual(omitted["reason"], "budget_exceeded")
        self.assertEqual(omitted["tokenizer_source"], "upstream_tokenize")
        self.assertLessEqual(omitted["measured_tokens"], 50)

    def test_fit_whole_items_falls_back_to_calibrated_bpe_and_reports_insufficient_capacity(self) -> None:
        comp_meta = {
            "selected": [
                {"id": "fact:1", "citation": "ep:1#f1", "text": "[Session 14 | 1:56 pm on 8 May, 2023] Elena (D14:23): Flight #4821."},
            ],
            "omitted_support": {"count": 0, "omitted_ids": [], "reason": "none"},
        }
        # Available budget = 10 -> top item (~40 BPE tokens) cannot fit -> insufficient_capacity, never mid-cut
        fitted_text, cites, omitted = proxy.fit_whole_items_for_reader(
            "",
            comp_meta,
            max_reader_tokens=50,
            reserved_tokens=40,
            estimator=None,
        )
        self.assertEqual(fitted_text, "")
        self.assertEqual(cites, [])
        self.assertEqual(omitted["count"], 1)
        self.assertEqual(omitted["reason"], "insufficient_capacity")
        self.assertEqual(omitted["tokenizer_source"], "calibrated_bpe")


if __name__ == "__main__":
    unittest.main()


class TestV051Compat(unittest.TestCase):
    def test_extract_metrics_vulkan_tf_top_level_usage(self) -> None:
        raw = json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {
                "prompt_tokens": 1589,
                "completion_tokens": 482,
                "total_tokens": 2071,
                "cached_tokens": 1378,
                "prefill_ms": 6578.03,
                "decode_ms": 35765.38,
                "tok_per_sec": 13.4,
            },
        }).encode()
        m = proxy.extract_metrics_from_response(raw, is_sse=False)
        self.assertEqual(m["prompt_tokens"], 1589)
        self.assertEqual(m["cached_tokens"], 1378)
        self.assertAlmostEqual(m["prompt_ms"], 6578.03, places=2)
        self.assertAlmostEqual(m["predicted_ms"], 35765.38, places=2)
        self.assertAlmostEqual(m["decode_tps"], 13.4, places=2)

    def test_extract_metrics_tensorfold_native_object(self) -> None:
        raw = json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {
                "prompt_tokens": 4096,
                "completion_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 4096},
            },
            "tensorfold": {
                "prefill_seconds": 0.25,
                "seconds": 1.80,
                "tokens_per_second": 66.7,
            },
        }).encode()
        m = proxy.extract_metrics_from_response(raw, is_sse=False)
        self.assertEqual(m["cached_tokens"], 4096)
        self.assertAlmostEqual(m["prompt_ms"], 250.0, places=2)
        self.assertAlmostEqual(m["predicted_ms"], 1800.0, places=2)
        self.assertAlmostEqual(m["decode_tps"], 66.7, places=2)

    def test_clamp_request_max_tokens_strict_openai(self) -> None:
        msgs = [{"role": "user", "content": "a" * 3000}]
        payload = {"model": "m", "messages": msgs, "max_tokens": 16384, "max_completion_tokens": 16384}
        changed = proxy.clamp_request_max_tokens(payload, msgs, ctx_size=8192)
        self.assertTrue(changed)
        self.assertLess(payload["max_tokens"], 8192)
        self.assertEqual(payload["max_tokens"], payload["max_completion_tokens"])
        self.assertGreaterEqual(payload["max_tokens"], 256)

        small = {"model": "m", "messages": msgs, "max_tokens": 512}
        self.assertFalse(proxy.clamp_request_max_tokens(small, msgs, ctx_size=8192))
        self.assertEqual(small["max_tokens"], 512)
        self.assertFalse(proxy.clamp_request_max_tokens(payload, msgs, ctx_size=0))


class TestM1ProxyIntegrity(unittest.TestCase):
    """M1 failure-injection fixtures, recovery checks, and adverse controls."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.tmpdir.name) / "m1-telemetry.jsonl"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_v06_truncated_items_remain_visible_across_calls(self) -> None:
        from unittest import mock

        td = proxy.IsolatedThaladex(tag="cap", binary="/bin/false", max_ingest_chars=173, chunk_size=128)
        self.addCleanup(td.close)
        st = proxy.ProxyState("thaladex", 8192, False, self.log_path, tail_msgs=2, td_factory=lambda _: td)
        messages = [
            {"role": "system", "content": "scope"},
            {"role": "user", "content": "⛵" * 234},
            {"role": "assistant", "content": "Copy."},
            {"role": "user", "content": "Continue."},
        ]
        posted = []

        def accept(url, body, **kwargs):
            posted.extend(body["episodes"])
            return {"ok": True}

        with mock.patch.object(proxy, "http_json", side_effect=accept):
            for _ in range(2):
                output, info = st.process_messages(messages)
                self.assertEqual(output, messages)
                self.assertTrue(info["ingest_incomplete"])
                self.assertTrue(info["unacked_history_preserved"])
                self.assertEqual(info["ingest_acked"], 3)
                self.assertEqual(info["truncation_diagnostics"], [
                    {"item_index": 1, "truncated_chars": 68, "omitted_range": [173, 241]}
                ])
            st.ctx_size = 20
            _, blocked = st.process_messages(messages)
            self.assertTrue(blocked["ingest_blocked"])
        self.assertEqual([e["event_order"] for e in posted], [0, 1, 1, 2, 3])
        self.assertEqual(posted[1]["event_id"], posted[2]["event_id"])
        self.assertEqual([posted[1]["chunk_pos"], posted[2]["chunk_pos"]], [0, 1])
        self.assertEqual(posted[1]["content"] + posted[2]["content"], "[user] " + "⛵" * 166)

    def test_v06_incremental_order_and_full_initial_message(self) -> None:
        from unittest import mock

        td = proxy.IsolatedThaladex(tag="pos", binary="/bin/false")
        self.addCleanup(td.close)
        st = proxy.ProxyState("thaladex", 8192, False, self.log_path, td_factory=lambda _: td)
        messages = [{"role": "system", "content": "A" * 6001}]
        posted = []

        def accept(url, body, **kwargs):
            posted.extend(body["episodes"])
            return {"ok": True}

        with mock.patch.object(proxy, "http_json", side_effect=accept):
            for role in ("user", "assistant", "user"):
                messages.append({"role": role, "content": "Repeat."})
                st.process_messages(messages)
        self.assertEqual([e["event_order"] for e in posted], [0, 0, 1, 2, 3])
        self.assertEqual(posted[0]["content"] + posted[1]["content"], messages[0]["content"])
        self.assertNotEqual(posted[2]["event_id"], posted[4]["event_id"])

    def test_m1_1a_failed_and_timeout_writes_never_advance_cursor_and_recover(self) -> None:
        from unittest import mock

        msgs = [
            {"role": "system", "content": "You are a helpful engineering assistant."},
            {"role": "user", "content": "Atlas deploys to Warp host on port 8080."},
            {"role": "assistant", "content": "Confirmed, Atlas deploys to Warp host on port 8080."},
        ]

        # 1. Task-init transient failure (ConnectionRefusedError) keeps cursor at 0 and recovers.
        td_init = proxy.IsolatedThaladex(tag="m1-init-fail", binary="/bin/false")
        td_init.base = "http://127.0.0.1:1"
        st_init = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            transparent_bypass=True,
            td_factory=lambda _: td_init,
        )
        with mock.patch.object(proxy, "http_json", side_effect=ConnectionRefusedError("down")):
            _, info_down = st_init.process_messages(msgs)
        self.assertEqual(st_init.ingested_count, 0)
        self.assertEqual(info_down["ingest_cursor"], 0)
        self.assertEqual(info_down["ingest_acked"], 0)
        self.assertEqual(info_down["ingest_failed"], 3)
        self.assertTrue(info_down["ingest_incomplete"])

        # Restore transport: all 3 messages (including task-init) persist with 0 lost events.
        persisted: list[dict[str, Any]] = []
        def ok_post(url: str, body: Any = None, timeout: float = 15.0, method: str | None = None) -> dict[str, Any]:
            if isinstance(body, dict) and "episodes" in body:
                persisted.extend(body["episodes"])
            return {"ok": True}

        with mock.patch.object(proxy, "http_json", side_effect=ok_post):
            _, info_up = st_init.process_messages(msgs)
        self.assertEqual(st_init.ingested_count, 3)
        self.assertEqual(info_up["ingest_cursor"], 3)
        self.assertEqual(info_up["ingest_acked"], 3)
        self.assertEqual(info_up["ingest_failed"], 0)
        self.assertFalse(info_up["ingest_incomplete"])
        self.assertEqual(len(persisted), 3)

        # 2. Total timeout on seeded session: 1 attempt (not 5), 0 acked, cursor stays 1, repeat makes 0 duplicate writes.
        td_to = proxy.IsolatedThaladex(tag="m1-timeout", binary="/bin/false")
        td_to.base = "http://127.0.0.1:1"
        st_to = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            transparent_bypass=True,
            td_factory=lambda _: td_to,
        )
        with mock.patch.object(proxy, "http_json", side_effect=ok_post):
            st_to.process_messages(msgs[:1])
        self.assertEqual(st_to.ingested_count, 1)

        timeout_calls: list[str] = []
        def fail_timeout(url: str, body: Any = None, timeout: float = 15.0, method: str | None = None) -> dict[str, Any]:
            timeout_calls.append(url)
            raise TimeoutError("simulated read timeout")

        with mock.patch.object(proxy, "http_json", side_effect=fail_timeout):
            _, info_to1 = st_to.process_messages(msgs)
            self.assertEqual(len(timeout_calls), 1)
            self.assertEqual(st_to.ingested_count, 1)
            self.assertEqual(info_to1["ingest_uncertain"], 2)
            # Repeat without reconciliation must not blindly retry uncertain writes.
            _, info_to2 = st_to.process_messages(msgs)
            self.assertEqual(len(timeout_calls), 1)
            self.assertEqual(st_to.ingested_count, 1)
            self.assertEqual(info_to2["ingest_uncertain"], 2)

        # Explicit reconciliation confirming not committed -> safe recovery on transport restore.
        reconciled = st_to.reconcile_uncertain(mark_acked=False)
        self.assertEqual(reconciled, 2)
        recovered_eps: list[dict[str, Any]] = []
        def ok_recover(url: str, body: Any = None, timeout: float = 15.0, method: str | None = None) -> dict[str, Any]:
            recovered_eps.extend(body.get("episodes", []))
            return {"ok": True}

        with mock.patch.object(proxy, "http_json", side_effect=ok_recover):
            _, info_rec = st_to.process_messages(msgs)
        self.assertEqual(st_to.ingested_count, 3)
        self.assertEqual(info_rec["ingest_acked"], 3)
        self.assertEqual(info_rec["ingest_uncertain"], 0)
        self.assertEqual(len(recovered_eps), 2)

    def test_m1_1b_commit_then_drop_never_duplicates_unkeyed_write(self) -> None:
        from unittest import mock

        td = proxy.IsolatedThaladex(tag="m1-drop", binary="/bin/false")
        td.base = "http://127.0.0.1:1"
        server_commits: list[dict[str, Any]] = []

        def commit_then_drop(url: str, body: Any = None, timeout: float = 15.0, method: str | None = None) -> dict[str, Any]:
            server_commits.append({"url": url, "body": body})
            raise TimeoutError("reply dropped after commit")

        item = [("msg-1-user", "[user] Atlas deploys to Warp host on port 8080.", "user", "2026-12-13T08:00:00Z")]
        with mock.patch.object(proxy, "http_json", side_effect=commit_then_drop):
            td.ingest_episodes_batch(item)
            # Re-submitting while uncertain must produce zero duplicate commits.
            td.ingest_episodes_batch(item)

        self.assertEqual(len(server_commits), 1)
        self.assertEqual(len(td._ingested_chunk_keys), 0)
        self.assertEqual(len(td._uncertain_chunk_keys), 1)
        self.assertEqual(td.last_ingest_report["uncertain_keys"], 1)

        # Reconcile as committed: key moves to acked, zero further commits.
        self.assertEqual(td.reconcile_uncertain(mark_acked=True), 1)
        self.assertEqual(len(td._ingested_chunk_keys), 1)
        self.assertEqual(len(td._uncertain_chunk_keys), 0)

    def test_m1_1c_legacy_fallback_discloses_missing_facts_and_never_marks_complete(self) -> None:
        from unittest import mock
        import urllib.error

        td = proxy.IsolatedThaladex(tag="m1-legacy", binary="/bin/false")
        td.base = "http://127.0.0.1:1"
        legacy_posts: list[dict[str, Any]] = []

        def unsupported_batch(url: str, body: Any = None, timeout: float = 15.0, method: str | None = None) -> dict[str, Any]:
            if url.endswith("/v1/memory/ingest/batch"):
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            legacy_posts.append(body)
            return {"ok": True}

        with mock.patch.object(proxy, "http_json", side_effect=unsupported_batch):
            td.ingest_episodes_batch(
                [
                    ("msg-1-user", "[user] Alice deployed service alpha on port 8080.", "user", "2026-12-13T08:00:00Z"),
                    ("msg-2-tool", "[tool] exit code 0 ok.", "tool", "2026-12-13T08:01:00Z"),
                ]
            )

        self.assertEqual(len(legacy_posts), 2)
        # Tool turn had 0 facts so it is acked; user turn lost 1 fact so it is degraded, NOT acked.
        self.assertEqual(len(td._ingested_chunk_keys), 1)
        self.assertEqual(len(td._degraded_chunk_keys), 1)
        self.assertTrue(td.last_ingest_report["legacy_fallback_degraded"])
        self.assertEqual(td.last_ingest_report["missing_facts_count"], 1)
        self.assertEqual(td.last_ingest_report["item_statuses"][0], "degraded")
        self.assertEqual(td.last_ingest_report["item_statuses"][1], "acked")

    def test_m1_1d_unacked_history_never_silently_discarded(self) -> None:
        from unittest import mock

        msgs = make_conversation(6, body_len=80)
        td_fit = proxy.IsolatedThaladex(tag="m1-unacked-fit", binary="/bin/false")
        td_fit.base = "http://127.0.0.1:1"
        st_fit = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=4,
            td_factory=lambda _: td_fit,
        )
        with mock.patch.object(proxy, "http_json", side_effect=ConnectionRefusedError("down")):
            out_fit, info_fit = st_fit.process_messages(msgs)
        self.assertFalse(info_fit["compacted"])
        self.assertTrue(info_fit["unacked_history_preserved"])
        self.assertFalse(info_fit["ingest_blocked"])
        self.assertEqual(out_fit, msgs)

        # When intact request does not fit ctx_size, return explicit failure rather than silently dropping turns.
        td_over = proxy.IsolatedThaladex(tag="m1-unacked-over", binary="/bin/false")
        td_over.base = "http://127.0.0.1:1"
        st_over = proxy.ProxyState(
            mode="thaladex",
            ctx_size=256,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=4,
            td_factory=lambda _: td_over,
        )
        with mock.patch.object(proxy, "http_json", side_effect=ConnectionRefusedError("down")):
            out_over, info_over = st_over.process_messages(msgs)
        self.assertFalse(info_over["compacted"])
        self.assertTrue(info_over["ingest_blocked"])
        self.assertEqual(info_over["ingest_error"], "unacknowledged_history_cannot_be_discarded")
        self.assertEqual(out_over, msgs)

    def test_m1_1e_chunk_key_preserves_distinct_timestamps_and_roles(self) -> None:
        from unittest import mock

        td = proxy.IsolatedThaladex(tag="m1-key", binary="/bin/false")
        td.base = "http://127.0.0.1:1"
        posted: list[dict[str, Any]] = []

        def ok_post(url: str, body: Any = None, timeout: float = 15.0, method: str | None = None) -> dict[str, Any]:
            posted.extend(body.get("episodes", []))
            return {"ok": True}

        with mock.patch.object(proxy, "http_json", side_effect=ok_post):
            td.ingest_episodes_batch(
                [
                    ("ev-1", "[user] Service alpha restarted cleanly.", "user", "2026-12-01T10:00:00Z"),
                    ("ev-1", "[user] Service alpha restarted cleanly.", "user", "2026-12-02T10:00:00Z"),
                ]
            )
        self.assertEqual(len(posted), 2)
        self.assertEqual(len(td._ingested_chunk_keys), 2)

    def test_m1_2_task_identity_prefix_validation_session_isolation_and_no_transcript_logging(self) -> None:
        import copy

        fakes: list[FakeThaladex] = []
        def mk_fake(_h: str) -> FakeThaladex:
            f = FakeThaladex()
            fakes.append(f)
            return f

        st = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=2,
            sticky_epoch="pure",
            td_factory=mk_fake,
        )
        sys_msg = {"role": "system", "content": "You are a helpful engineering assistant."}
        msgs_v1 = [
            sys_msg,
            {"role": "user", "content": "Project Alpha uses port 8080."},
            {"role": "assistant", "content": "Understood, configuration recorded."},
            {"role": "user", "content": "Run health check now."},
            {"role": "assistant", "content": "Health check ok."},
        ]
        _, info1 = st.process_messages(msgs_v1)
        self.assertEqual(len(fakes), 1)
        self.assertTrue(info1["task_rebuilt"])

        # 1. Same-length transcript edit of earlier turn must invalidate stale reuse and rebuild.
        msgs_edit = copy.deepcopy(msgs_v1)
        msgs_edit[1]["content"] = "Project Alpha uses port 9090."
        _, info_edit = st.process_messages(msgs_edit)
        self.assertTrue(info_edit["prefix_diverged"])
        self.assertTrue(info_edit["task_rebuilt"])
        self.assertEqual(len(fakes), 2)
        self.assertTrue(any("9090" in c for _, c in fakes[-1].episodes))
        self.assertFalse(any("8080" in c for _, c in fakes[-1].episodes))

        # 2. Shortened history must rebuild and contain zero stale future turns.
        msgs_short = copy.deepcopy(msgs_edit[:3])
        _, info_short = st.process_messages(msgs_short)
        self.assertTrue(info_short["prefix_diverged"])
        self.assertTrue(info_short["task_rebuilt"])
        self.assertEqual(len(fakes), 3)
        self.assertEqual(len(fakes[-1].episodes), 3)
        self.assertFalse(any("Health check" in c for _, c in fakes[-1].episodes))

        # 3. Alternating two tasks with identical system text must isolate completely.
        task_b = [
            sys_msg,
            {"role": "user", "content": "Project Beta uses port 7070."},
            {"role": "assistant", "content": "Understood, port 7070."},
            {"role": "user", "content": "Check Beta."},
        ]
        _, info_b = st.process_messages(task_b)
        self.assertTrue(info_b["prefix_diverged"])
        self.assertTrue(info_b["task_rebuilt"])
        self.assertEqual(len(fakes), 4)
        self.assertTrue(any("Beta" in c for _, c in fakes[-1].episodes))
        self.assertFalse(any("Alpha" in c for _, c in fakes[-1].episodes))

        # 4. Caller-provided session_id isolates even identical message lists.
        _, info_s1 = st.process_messages(task_b, session_id="sess-1")
        self.assertTrue(info_s1["session_id_present"])
        self.assertEqual(len(fakes), 5)
        _, info_s2 = st.process_messages(task_b, session_id="sess-2")
        self.assertTrue(info_s2["prefix_diverged"])
        self.assertTrue(info_s2["task_rebuilt"])
        self.assertEqual(len(fakes), 6)

        # 5. Adverse control: telemetry contains no raw transcript content.
        st.append_log(info_edit)
        log_text = self.log_path.read_text(encoding="utf-8")
        self.assertNotIn("Project Alpha", log_text)
        self.assertNotIn("9090", log_text)

    def test_m1_3_source_time_never_manufactured_from_proxy_wall_clock(self) -> None:
        import time
        from unittest import mock

        t_day1 = time.struct_time((2026, 12, 10, 12, 0, 0, 3, 344, 0))
        t_day2 = time.struct_time((2026, 12, 25, 12, 0, 0, 4, 359, 0))

        with mock.patch.object(time, "gmtime", return_value=t_day1):
            absent_d1 = proxy.extract_candidate_facts("[user] The release ships tomorrow morning.", valid_from=None)
            inline_d1 = proxy.extract_candidate_facts("[user] On 2026-12-01 the release ships tomorrow morning.", valid_from=None)
            explicit_d1 = proxy.extract_candidate_facts("[user] The release ships tomorrow morning.", valid_from="2026-12-01T10:00:00+02:00")

        with mock.patch.object(time, "gmtime", return_value=t_day2):
            absent_d2 = proxy.extract_candidate_facts("[user] The release ships tomorrow morning.", valid_from=None)
            inline_d2 = proxy.extract_candidate_facts("[user] On 2026-12-01 the release ships tomorrow morning.", valid_from=None)
            explicit_d2 = proxy.extract_candidate_facts("[user] The release ships tomorrow morning.", valid_from="2026-12-01T10:00:00+02:00")

        # Absent and inline anchors stay undated and byte-identical across wall-clock dates.
        self.assertEqual(absent_d1, absent_d2)
        self.assertNotIn("valid_from", absent_d1[0])
        self.assertEqual(inline_d1, inline_d2)
        self.assertNotIn("valid_from", inline_d1[0])
        # Explicit anchor preserves valid date and timezone offset across wall-clock dates.
        self.assertEqual(explicit_d1, explicit_d2)
        self.assertEqual(explicit_d1[0]["valid_from"], "2026-12-01T10:00:00+02:00")

        # Malformed explicit time is rejected in extract_candidate_facts.
        with self.assertRaises(ValueError):
            proxy.extract_candidate_facts("[user] The release ships tomorrow morning.", valid_from="not-a-date")
        with self.assertRaises(ValueError):
            proxy.extract_candidate_facts("[user] The release ships tomorrow morning.", valid_from="2026-13-45T00:00:00Z")

        # Batch ingest emits explicit diagnostic and keeps ingested_at separate from valid_from.
        td = proxy.IsolatedThaladex(tag="m1-ts", binary="/bin/false")
        td.base = "http://127.0.0.1:1"
        posted: list[dict[str, Any]] = []
        def ok_post(url: str, body: Any = None, timeout: float = 15.0, method: str | None = None) -> dict[str, Any]:
            posted.extend(body.get("episodes", []))
            return {"ok": True}

        with mock.patch.object(proxy, "http_json", side_effect=ok_post):
            td.ingest_episodes_batch([("msg-1-user", "[user] The release ships tomorrow morning.", "user", "not-a-date")])
        self.assertEqual(len(td.last_ingest_report["timestamp_diagnostics"]), 1)
        self.assertIn("ingested_at", td.last_ingest_report)
        self.assertNotIn("valid_from", posted[0]["facts"][0])

    def test_m1_4_transparent_bypass_preserves_messages_byte_for_byte_with_zero_spill(self) -> None:
        fake = FakeThaladex()
        st = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            trigger="pressure",
            transparent_bypass=True,
            dynamic_tail=True,
            spillover_chars=2400,
            td_factory=lambda _: fake,
        )
        msgs = [
            {"role": "system", "content": "You are a helpful engineering assistant."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_diag_01",
                        "type": "function",
                        "function": {"name": "run_diag", "arguments": "{\"host\": \"warp\", \"verbose\": true}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_diag_01",
                "name": "run_diag",
                "content": "LOG_LINE " * 334,  # 3006 chars (> 2400 spillover threshold)
            },
        ]
        out_msgs, info = st.process_messages(msgs)
        self.assertTrue(info["bypassed"])
        self.assertFalse(info["compacted"])
        self.assertFalse(info["transformed"])
        self.assertEqual(info["spillovers"], 0)
        self.assertEqual(len(fake.compile_calls), 0)
        self.assertEqual(out_msgs, msgs)
        self.assertEqual(info["chars_in"], info["chars_out"])
        self.assertEqual(info["ingest_acked"], 3)
        self.assertEqual(info["ingest_cursor"], 3)

        # Safety truncation outside transparent bypass must explicitly disclose transformation/loss.
        fake_nb = FakeThaladex()
        st_nb = proxy.ProxyState(
            mode="thaladex",
            ctx_size=8192,
            disable_thinking=False,
            log_path=self.log_path,
            trigger="pressure",
            transparent_bypass=False,
            dynamic_tail=True,
            spillover_chars=2400,
            td_factory=lambda _: fake_nb,
        )
        out_nb, info_nb = st_nb.process_messages(msgs)
        self.assertFalse(info_nb["bypassed"])
        self.assertTrue(info_nb["transformed"])
        self.assertTrue(info_nb["loss_disclosed"])
        self.assertEqual(info_nb["transformation_reason"], "spillover_truncation")
        self.assertEqual(info_nb["spillovers"], 1)
        self.assertLess(len(out_nb[2]["content"]), len(msgs[2]["content"]))

    def test_m1_5_reply_clamp_never_exceeds_remaining_and_strict_server_rejection(self) -> None:
        # Exercise remaining = 0, 1, 191, 192, 255, 256 at ctx_size=4096 for both output fields.
        for remaining in (0, 1, 191, 192, 255, 256):
            target_est = 4096 - remaining
            chars = max(0, (target_est - 144) * 3)
            msgs = [{"role": "user", "content": "x" * chars}]
            payload = {"model": "m", "messages": msgs, "max_tokens": 1024, "max_completion_tokens": 1024}
            changed = proxy.clamp_request_max_tokens(payload, msgs, ctx_size=4096)
            self.assertTrue(changed)
            self.assertEqual(payload["max_tokens"], remaining)
            self.assertEqual(payload["max_completion_tokens"], remaining)
            self.assertLessEqual(payload["max_tokens"], remaining)

            payload_strict = {"model": "m", "messages": msgs, "max_tokens": 1024}
            if remaining < 256:
                with self.assertRaises(proxy.InsufficientContextSpaceError):
                    proxy.clamp_request_max_tokens(
                        payload_strict, msgs, ctx_size=4096, raise_on_insufficient=True
                    )
            else:
                proxy.clamp_request_max_tokens(
                    payload_strict, msgs, ctx_size=4096, raise_on_insufficient=True
                )
                self.assertEqual(payload_strict["max_tokens"], 256)

        # Loopback strict OpenAI server test: remaining=192 succeeds (clamped to 192), remaining=0 returns HTTP 400.
        seen_upstream: list[dict[str, Any]] = []

        class StrictUpstreamHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_upstream.append(body)
                est = proxy.evaluate_reply_token_budget(body["messages"], ctx_size=4096)["est_prompt"]
                req_max = max(int(body.get("max_tokens") or 0), int(body.get("max_completion_tokens") or 0))
                if est + req_max > 4096:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"error": "exceeds the available context"}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}], "usage": {"prompt_tokens": est, "completion_tokens": 8}}).encode("utf-8"))

            def log_message(self, fmt: str, *args: Any) -> None:
                return

        up_srv = ThreadingHTTPServer(("127.0.0.1", 0), StrictUpstreamHandler)
        up_t = threading.Thread(target=up_srv.serve_forever, daemon=True)
        up_t.start()

        st = proxy.ProxyState(
            mode="passthrough",
            ctx_size=4096,
            disable_thinking=False,
            clamp_max_tokens=True,
            log_path=self.log_path,
        )
        px_srv = ThreadingHTTPServer(("127.0.0.1", 0), proxy.make_handler(st, "127.0.0.1", up_srv.server_address[1]))
        px_t = threading.Thread(target=px_srv.serve_forever, daemon=True)
        px_t.start()
        try:
            px_url = f"http://127.0.0.1:{px_srv.server_address[1]}/v1/chat/completions"

            # Case 1: remaining = 192 -> clamped to 192, strict upstream returns 200.
            msgs_192 = [{"role": "user", "content": "x" * ((3904 - 144) * 3)}]
            req1 = urllib.request.Request(
                px_url,
                data=json.dumps({"model": "m", "messages": msgs_192, "max_tokens": 512, "max_completion_tokens": 512}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req1, timeout=5) as resp1:
                self.assertEqual(resp1.status, 200)
            self.assertEqual(len(seen_upstream), 1)
            self.assertEqual(seen_upstream[0]["max_tokens"], 192)
            self.assertEqual(seen_upstream[0]["max_completion_tokens"], 192)

            # Case 2: remaining = 0 -> proxy rejects locally with HTTP 400 insufficient_context_space.
            msgs_0 = [{"role": "user", "content": "x" * ((4096 - 144) * 3)}]
            req2 = urllib.request.Request(
                px_url,
                data=json.dumps({"model": "m", "messages": msgs_0, "max_tokens": 256}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                urllib.request.urlopen(req2, timeout=5)
            self.assertEqual(ctx_err.exception.code, 400)
            err_payload = json.loads(ctx_err.exception.read().decode("utf-8"))
            ctx_err.exception.close()
            self.assertEqual(err_payload["error"]["code"], "insufficient_context_space")
            # Upstream was never hit with an overflowing request.
            self.assertEqual(len(seen_upstream), 1)
        finally:
            px_srv.shutdown()
            px_srv.server_close()
            up_srv.shutdown()
            up_srv.server_close()

    def test_plan_exact_commit_compiles_counts_the_executed_commit(self) -> None:
        """commit_compiles counts real commit compiles, not speculative probes.

        A commit that Thaladex already executed still counts when later
        validation rejects the payload.
        """

        class TokenizerHandler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if self.path == "/apply-template":
                    parts = [proxy.msg_text(m) for m in body.get("messages") or []]
                    payload = {"prompt": "\n".join(parts) or " "}
                elif self.path == "/tokenize":
                    text = str(body.get("content") or "")
                    n = max(1, (len(text) + 3) // 4)
                    payload = {"tokens": list(range(n))}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), TokenizerHandler)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        class SpecCompile:
            def __init__(self, *, fail_commit: bool) -> None:
                self.fail_commit = fail_commit
                self.calls: list[dict[str, Any]] = []

            def add_episode(self, title: str, content: str) -> float:
                return 0.1

            def compile(
                self,
                query: str,
                token_budget: int = 0,
                speculative: bool = False,
                **_kwargs: Any,
            ):
                self.calls.append(
                    {"query": query, "token_budget": token_budget, "speculative": speculative}
                )
                if speculative:
                    return "probe pack", {"selected": [{"id": "src-1"}], "tokens_used": 8}, 0.4
                if self.fail_commit:
                    return (
                        "",
                        {"error": "downstream validation rejected", "selected": [{"id": "src-1"}]},
                        0.5,
                    )
                return "commit pack", {"selected": [{"id": "src-1"}], "tokens_used": 9}, 0.5

        def run(fail_commit: bool) -> tuple[SpecCompile, dict[str, Any]]:
            fake = SpecCompile(fail_commit=fail_commit)
            state = proxy.ProxyState(
                mode="thaladex",
                ctx_size=500,
                disable_thinking=False,
                log_path=self.log_path,
                tail_msgs=1,
                compile_budget=128,
                trigger="exact",
                gen_headroom_ratio=0.2,
                upstream_host="127.0.0.1",
                upstream_port=port,
                td_factory=lambda _tag: fake,
            )
            messages = [{"role": "system", "content": "You are a helpful assistant."}]
            for i in range(3):
                messages.append({"role": "user", "content": f"archive user {i} " + ("u" * 1800)})
                messages.append({"role": "assistant", "content": f"archive assistant {i} " + ("a" * 1800)})
            messages.append({"role": "user", "content": "Continue the short tail."})
            _out, info = state.process_messages(messages, session_id="commit-count")
            return fake, info

        failed, failed_info = run(True)
        commit_calls = [call for call in failed.calls if call["speculative"] is False]
        probe_calls = [call for call in failed.calls if call["speculative"] is True]
        self.assertEqual(len(commit_calls), 1, failed_info)
        self.assertGreaterEqual(len(probe_calls), 1, failed.calls)
        self.assertEqual(failed_info.get("commit_compiles"), 1)
        self.assertEqual(failed_info.get("refusal"), "no_compiled_evidence")
        self.assertEqual(failed_info.get("speculative_probes"), len(probe_calls))

        ok, ok_info = run(False)
        ok_commits = [call for call in ok.calls if call["speculative"] is False]
        self.assertEqual(len(ok_commits), 1, ok_info)
        self.assertEqual(ok_info.get("commit_compiles"), 1)
        self.assertEqual(ok_info.get("engagement"), "compiled")
        self.assertIsNone(ok_info.get("refusal"))

    def test_plan_exact_commit_compiles_without_speculative_parameter(self) -> None:
        """Non-speculative compile path must still count the single compile as a commit."""

        class TokenizerHandler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if self.path == "/apply-template":
                    parts = [proxy.msg_text(m) for m in body.get("messages") or []]
                    payload = {"prompt": "\n".join(parts) or " "}
                elif self.path == "/tokenize":
                    text = str(body.get("content") or "")
                    n = max(1, (len(text) + 3) // 4)
                    payload = {"tokens": list(range(n))}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), TokenizerHandler)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        class PlainCompile:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []

            def add_episode(self, title: str, content: str) -> float:
                return 0.1

            def compile(self, query: str, token_budget: int = 0, **_kwargs: Any):
                self.calls.append({"query": query, "token_budget": token_budget})
                return "commit pack", {"selected": [{"id": "src-1"}], "tokens_used": 9}, 0.5

        fake = PlainCompile()
        state = proxy.ProxyState(
            mode="thaladex",
            ctx_size=500,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=1,
            compile_budget=128,
            trigger="exact",
            gen_headroom_ratio=0.2,
            upstream_host="127.0.0.1",
            upstream_port=port,
            td_factory=lambda _tag: fake,
        )
        messages = [{"role": "system", "content": "You are a helpful assistant."}]
        for i in range(3):
            messages.append({"role": "user", "content": f"archive user {i} " + ("u" * 1800)})
            messages.append({"role": "assistant", "content": f"archive assistant {i} " + ("a" * 1800)})
        messages.append({"role": "user", "content": "Continue the short tail."})
        _out, info = state.process_messages(messages, session_id="commit-no-spec")
        self.assertEqual(len(fake.calls), 1, fake.calls)
        self.assertEqual(info.get("commit_compiles"), 1)
        self.assertEqual(info.get("speculative_probes"), 0)
        self.assertEqual(info.get("engagement"), "compiled")

    def test_plan_exact_commit_compiles_non_spec_before_validation_or_sizing_failure(self) -> None:
        """Non-speculative commit_compiles increment runs right after compile returns."""

        class TokenizerHandler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if self.path == "/apply-template":
                    parts = [proxy.msg_text(m) for m in body.get("messages") or []]
                    payload = {"prompt": "\n".join(parts) or " "}
                elif self.path == "/tokenize":
                    text = str(body.get("content") or "")
                    n = max(1, (len(text) + 3) // 4)
                    payload = {"tokens": list(range(n))}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), TokenizerHandler)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)

        base_messages = [{"role": "system", "content": "You are a helpful assistant."}]
        for i in range(3):
            base_messages.append(
                {"role": "user", "content": f"archive user {i} " + ("u" * 1800)}
            )
            base_messages.append(
                {"role": "assistant", "content": f"archive assistant {i} " + ("a" * 1800)}
            )
        base_messages.append({"role": "user", "content": "Continue the short tail."})

        class PlainCompileReject:
            def add_episode(self, title: str, content: str) -> float:
                return 0.1

            def compile(self, query: str, token_budget: int = 0, **_kwargs: Any):
                return (
                    "",
                    {"error": "downstream validation rejected", "selected": [{"id": "src-1"}]},
                    0.5,
                )

        reject_state = proxy.ProxyState(
            mode="thaladex",
            ctx_size=500,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=1,
            compile_budget=128,
            trigger="exact",
            gen_headroom_ratio=0.2,
            upstream_host="127.0.0.1",
            upstream_port=port,
            td_factory=lambda _tag: PlainCompileReject(),
        )
        _out, reject_info = reject_state.process_messages(
            list(base_messages), session_id="commit-no-spec-reject"
        )
        self.assertEqual(reject_info.get("commit_compiles"), 1)
        self.assertEqual(reject_info.get("refusal"), "no_compiled_evidence")
        self.assertEqual(reject_info.get("speculative_probes"), 0)

        class PlainCompileOversized:
            def add_episode(self, title: str, content: str) -> float:
                return 0.1

            def compile(self, query: str, token_budget: int = 0, **_kwargs: Any):
                return (
                    "oversized evidence pack " + ("x" * 5000),
                    {"selected": [{"id": "src-1"}], "tokens_used": 4000},
                    0.5,
                )

        oversized_state = proxy.ProxyState(
            mode="thaladex",
            ctx_size=500,
            disable_thinking=False,
            log_path=self.log_path,
            tail_msgs=1,
            compile_budget=128,
            trigger="exact",
            gen_headroom_ratio=0.2,
            upstream_host="127.0.0.1",
            upstream_port=port,
            td_factory=lambda _tag: PlainCompileOversized(),
        )
        _out, oversized_info = oversized_state.process_messages(
            list(base_messages), session_id="commit-no-spec-oversized"
        )
        self.assertGreaterEqual(int(oversized_info.get("commit_compiles") or 0), 1)
        self.assertEqual(oversized_info.get("speculative_probes"), 0)
        self.assertEqual(oversized_info.get("refusal"), "insufficient_memory_budget")
