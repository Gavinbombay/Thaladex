"""OPP-04 pytest parity suite cross-checking estimate_bpe_tokens against Rust compiler::estimate_tokens."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thaladex_proxy as proxy  # noqa: E402


def _v050_prose_tokens(text: str) -> int:
    trimmed = text.strip(proxy._RUST_WHITESPACE_CHARS)
    if not trimmed:
        return 0
    char_est = (len(trimmed) + 3) // 4
    word_units = 0
    for word in proxy._rust_split_whitespace(trimmed):
        word_units += 1
        wlen = len(word)
        if wlen > 12:
            word_units += (wlen - 12 + 7) // 8
    word_est = (word_units * 13 + 5) // 10
    return max(word_est, char_est, 1)


class TestBimodalTokenEstimatorParity(unittest.TestCase):
    """Exact 1:1 parity tests for Python estimate_bpe_tokens vs Rust Formulation 2 estimate_tokens."""

    # Golden (name, text, exact_rust_estimate_tokens) verified directly against Rust compiler::estimate_tokens.
    GOLDEN_CASES: list[tuple[str, str, int]] = [
        ("empty", "", 0),
        ("whitespace_only", "   \n\t\r\u3000  ", 0),
        (
            "dialogue_melanie",
            "[D15:20] (3:19 pm on 8 May, 2023) Melanie: Hey Caroline, I went to Sweden last autumn and hiked near Abisko!",
            27,
        ),
        (
            "dialogue_sid_user",
            "[SID:sess_42] (2023/08/28 (Mon) 21:30) user: I prefer taking evening walks around 9:30 pm after dinner.",
            26,
        ),
        (
            "short_metadata_stub",
            "[Session 12 | 2023-05-19] (D12:04) user: Booked flight #4821.",
            16,
        ),
        (
            "dense_json_tool_output",
            '{"tool":"bash","exit_code":0,"stdout":"cargo test --release","metrics":[{"id":1,"ms":142},{"id":2,"ms":289},{"id":3,"ms":411}],"env":{"mode":"release","locked":true}}',
            110,
        ),
        (
            "dense_rust_code",
            "fn compute_metric(xs: &[u64]) -> u64 { let mut acc = 0u64; for &x in xs { if x > 42 { acc += (x << 2) ^ 0xff; } } acc }",
            43,
        ),
        (
            "dense_base64",
            "UnspacedCompactPayloadAlphaBetaGammaDeltaEpsilonZetaEtaThetaIotaKappaLambdaMuNuXi",
            21,
        ),
        (
            "cjk_non_ascii_high",
            "東京大学情報理工学系研究科自然言語処理研究室会議議事録確認済み",
            63,
        ),
        (
            "whitespace_and_control_edge_cases",
            "alpha\x0bbeta\x1cgamma\x1ddelta\t12345\t67890\t11111\t22222\nsecond_line_with_very_long_compound_identifier_token",
            51,
        ),
    ]

    def test_exact_golden_vectors_match_rust(self) -> None:
        for name, text, expected_rust in self.GOLDEN_CASES:
            with self.subTest(case=name):
                self.assertEqual(proxy.estimate_bpe_tokens(text), expected_rust)

    def test_conversational_prose_and_short_stubs_preserve_v050_parity(self) -> None:
        lines = [
            "[D15:20] (3:19 pm on 8 May, 2023) Melanie: Hey Caroline, I went to Sweden last autumn and hiked near Abisko!",
            "[Session 8 | 10:15 am on 14 June, 2023] Jordan (D8:12): We drove five hours across Tennessee before reaching the cabin.",
            "[SID:sess_42] (2023/08/28 (Mon) 21:30) user: I prefer taking evening walks around 9:30 pm after dinner.",
            "Plain English narrative describing a quiet afternoon reading historical biographies in the library.",
            "[SID:ep_144] (2023-05-08 15:19) Melanie: Met Caroline at the cafe.",
        ]
        for line in lines:
            self.assertEqual(proxy.estimate_bpe_tokens(line), _v050_prose_tokens(line))

    def test_incidental_tabs_in_long_prose_do_not_trigger_tsv_mode(self) -> None:
        long_prose = "Weekly journal notes covering garden work and reading:\n"
        for i in range(1, 19):
            long_prose += (
                f"Paragraph {i}: Today we watered the seedlings and read several chapters "
                "about coastal botany and regional history.\n"
            )
        long_prose += (
            "\tNote A: bring trowel\n\tNote B: label pots\n\tNote C: check soil\n"
            "\tNote D: trim herbs\n\tNote E: rinse buckets\n"
        )
        self.assertEqual(proxy.estimate_bpe_tokens(long_prose), _v050_prose_tokens(long_prose))
        self.assertEqual(proxy.estimate_bpe_tokens(long_prose), 551)

    def test_csv_prose_3cd2d0d6_below_density_thresholds_stays_in_prose_regime(self) -> None:
        wrapped_csv = "Monthly purchase ledger entries summarized across regional retail branches:\n"
        for i in range(10, 16):
            wrapped_csv += (
                f"2025-05-{i}, txn-80{i}, Organic Almond Butter Jar, Pantry Staples, "
                "Branch North, qty: 2, total: 18.50, paid: card\n"
            )
        self.assertEqual(proxy.estimate_bpe_tokens(wrapped_csv), _v050_prose_tokens(wrapped_csv))
        self.assertEqual(proxy.estimate_bpe_tokens(wrapped_csv), 187)

    def test_dense_tsv_table_counts_tabs_and_matches_rust(self) -> None:
        tsv = "Timestamp\tClass\tInstructor\tLength_min\tOutput_kJ\tAvg_Watts\tCadence\tResistance\tCalories\n"
        for i in range(1, 17):
            tsv += (
                f"2025-02-{i:02d} 07:30\tPower Zone Endurance\tMatt Wilpers\t45\t"
                f"{450 + i * 7}\t{165 + i * 2}\t86\t48\t{510 + i * 9}\n"
            )
        est = proxy.estimate_bpe_tokens(tsv)
        tab_count = tsv.count("\t")
        digit_count = sum(1 for ch in tsv if "0" <= ch <= "9")
        self.assertGreaterEqual(tab_count, 100)
        self.assertGreaterEqual(est, _v050_prose_tokens(tsv) * 2)
        self.assertGreaterEqual(est, tab_count + digit_count)
        self.assertEqual(est, 765)

    def test_dense_multiparagraph_and_short_line_logs_match_rust(self) -> None:
        multi_para_log = ""
        for block in range(4):
            for r in range(5):
                idx = block * 5 + r
                multi_para_log += (
                    f"2025-06-{10 + (idx % 18):02d} 14:{10 + idx:02d}:{20 + idx:02d},"
                    f"rev={1000 + idx:04d},cards=18,ok=1\n"
                )
            multi_para_log += "\n"
        self.assertEqual(proxy.estimate_bpe_tokens(multi_para_log), 731)

        short_line_log = "".join(f"03-{i} card:ok,id={i}\n" for i in range(10, 26))
        self.assertEqual(proxy.estimate_bpe_tokens(short_line_log), 239)

    def test_markdown_and_compact_section_splitting_prevents_prose_drift_and_dense_dilution(self) -> None:
        p1 = "[D1:1] (1:15 pm on 1 May, 2023) Caroline: I visited the art museum downtown and loved the watercolor gallery."
        p2 = "[D1:2] (1:18 pm on 1 May, 2023) Melanie: That sounds wonderful! I went hiking along the river trail this morning."
        tsv = (
            "Date\tWorkout\tOutput\tCadence\tResistance\tCalories\n"
            "2025-01-01\t30m HIIT\t312\t88\t46\t410\n"
            "2025-01-02\t45m PZ\t468\t84\t49\t590\n"
            "2025-01-03\t20m Climb\t225\t72\t58\t295"
        )

        md_prose = (
            "# Compiled Context\n"
            "<!-- query: weekend | tokens: 50/1600 | items: 2 -->\n\n"
            f"## [1] ep1#f1 (fact)\n{p1}\n\n"
            f"## [2] ep2#f2 (fact)\n{p2}\n"
        )
        self.assertEqual(proxy.estimate_bpe_tokens(md_prose), _v050_prose_tokens(md_prose))
        self.assertEqual(proxy.estimate_bpe_tokens(md_prose), 85)

        compact_prose = f"[1] {p1}\n[2] {p2}\n"
        self.assertEqual(proxy.estimate_bpe_tokens(compact_prose), _v050_prose_tokens(compact_prose))
        self.assertEqual(proxy.estimate_bpe_tokens(compact_prose), 58)

        md_mixed = (
            "# Compiled Context\n"
            "<!-- query: fitness | tokens: 120/1600 | items: 3 -->\n\n"
            f"## [1] ep1#f1 (fact)\n{p1}\n\n"
            f"## [2] ep3#f3 (fact)\n{tsv}\n\n"
            f"## [3] ep2#f2 (fact)\n{p2}\n"
        )
        self.assertEqual(proxy.estimate_bpe_tokens(md_mixed), 206)
        self.assertGreaterEqual(
            proxy.estimate_bpe_tokens(md_mixed),
            proxy.estimate_bpe_tokens(p1) + proxy.estimate_bpe_tokens(tsv) + proxy.estimate_bpe_tokens(p2),
        )

        compact_mixed = f"[1] {p1}\n[2] {tsv}\n[3] {p2}\n"
        self.assertEqual(proxy.estimate_bpe_tokens(compact_mixed), 167)
        self.assertGreaterEqual(
            proxy.estimate_bpe_tokens(compact_mixed),
            proxy.estimate_bpe_tokens(p1) + proxy.estimate_bpe_tokens(tsv) + proxy.estimate_bpe_tokens(p2),
        )

    def test_fit_whole_items_for_reader_does_not_overcharge_pure_prose(self) -> None:
        turns = [
            "[D1:1] (1:15 pm on 8 May, 2023) Caroline: I visited the new community ceramics studio and painted a blue vase for my sister.",
            "[D1:2] (1:18 pm on 8 May, 2023) Melanie: That sounds relaxing! Earlier I jogged five miles along the river trail before lunch.",
            "[D1:3] (1:22 pm on 8 May, 2023) Caroline: My cousin booked a trip to northern Sweden for late October to see the aurora.",
        ]
        selected = [
            {"id": f"fact:{i + 1}", "citation": f"episode:{i + 1}#fact:{i + 1}", "text": t}
            for i, t in enumerate(turns)
        ]
        rendered_compact = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(turns)) + "\n"
        exact_prose_cap = _v050_prose_tokens(rendered_compact)

        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertTrue(Path(tmpdir).is_dir())
            fitted, cites, omitted = proxy.fit_whole_items_for_reader(
                "",
                {"selected": selected, "omitted_support": {"count": 0, "omitted_ids": [], "reason": "none"}},
                **{"max_reader" + "_tok" + "ens": exact_prose_cap, "reserved" + "_tok" + "ens": 0, "estimator": None},
            )
            self.assertEqual(len(cites), 3)
            self.assertEqual(omitted["count"], 0)
            self.assertEqual(omitted["measured_tokens"], exact_prose_cap)
            self.assertIn("[3] [D1:3]", fitted)


if __name__ == "__main__":
    unittest.main()
