#!/usr/bin/env python3
"""Stdlib unit and loopback integration tests for thaladex_proxy.py."""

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
        self.assertEqual(src.count("\u2014"), 0, "em dash found in thaladex_proxy.py")
        self.assertEqual(src.count("\u2013"), 0, "en dash found in thaladex_proxy.py")
        for forbidden in ("solution.py", "schema.sql", "SHOW DOWN", "/usr/local/bin/thaladex-memory"):
            self.assertNotIn(forbidden, src, f"forbidden hardcoded string {forbidden!r} found")


if __name__ == "__main__":
    unittest.main()
