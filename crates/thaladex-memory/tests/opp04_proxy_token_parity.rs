use std::io::Write;
use std::process::{Command, Stdio};
use thaladex_memory::compiler::estimate_tokens;

fn build_parity_corpus() -> Vec<(&'static str, String)> {
    let mut cases: Vec<(&'static str, String)> = vec![
        ("empty", String::new()),
        ("whitespace_only", "   \n\t\r\u{3000}  ".to_string()),
        (
            "dialogue_melanie",
            "[D15:20] (3:19 pm on 8 May, 2023) Melanie: Hey Caroline, I went to Sweden last autumn and hiked near Abisko!".to_string(),
        ),
        (
            "dialogue_sid_user",
            "[SID:sess_42] (2023/08/28 (Mon) 21:30) user: I prefer taking evening walks around 9:30 pm after dinner.".to_string(),
        ),
        (
            "short_metadata_stub",
            "[Session 12 | 2023-05-19] (D12:04) user: Booked flight #4821.".to_string(),
        ),
    ];

    let mut long_prose_tabs = String::from("Weekly journal notes covering garden work and reading:\n");
    for i in 1..=18 {
        long_prose_tabs.push_str(&format!(
            "Paragraph {i}: Today we watered the seedlings and read several chapters about coastal botany and regional history.\n"
        ));
    }
    long_prose_tabs.push_str(
        "\tNote A: bring trowel\n\tNote B: label pots\n\tNote C: check soil\n\tNote D: trim herbs\n\tNote E: rinse buckets\n",
    );
    cases.push(("incidental_tabs_in_long_prose", long_prose_tabs));

    // 3cd2d0d6-class moderate-digit wrapped CSV prose (<21% digits, <4% newlines)
    let mut csv_prose_3cd2d0d6 = String::from(
        "Monthly purchase ledger entries summarized across regional retail branches:\n",
    );
    for i in 10..16 {
        csv_prose_3cd2d0d6.push_str(&format!(
            "2025-05-{i}, txn-80{i}, Organic Almond Butter Jar, Pantry Staples, Branch North, qty: 2, total: 18.50, paid: card\n"
        ));
    }
    cases.push(("csv_prose_3cd2d0d6", csv_prose_3cd2d0d6));

    // Dense TSV table (>=4 tabs and >=3% tabs)
    let mut dense_tsv = String::from(
        "Timestamp\tClass\tInstructor\tLength_min\tOutput_kJ\tAvg_Watts\tCadence\tResistance\tCalories\n",
    );
    for i in 1..=16 {
        dense_tsv.push_str(&format!(
            "2025-02-{i:02} 07:30\tPower Zone Endurance\tMatt Wilpers\t45\t{}\t{}\t86\t48\t{}\n",
            450 + i * 7,
            165 + i * 2,
            510 + i * 9
        ));
    }
    cases.push(("dense_tsv_table", dense_tsv));

    // Multi-paragraph timestamp CSV log
    let mut multi_para_log = String::new();
    for block in 0..4 {
        for r in 0..5 {
            let idx = block * 5 + r;
            multi_para_log.push_str(&format!(
                "2025-06-{:02} 14:{:02}:{:02},rev={:04},cards=18,ok=1\n",
                10 + (idx % 18),
                10 + idx,
                20 + idx,
                1000 + idx
            ));
        }
        multi_para_log.push('\n');
    }
    cases.push(("multi_para_timestamp_log", multi_para_log));

    // Short-line structured log (>=4% nl, >=22% digits+punct, <21% digits)
    let mut short_line_log = String::new();
    for i in 10..26 {
        short_line_log.push_str(&format!("03-{i} card:ok,id={i}\n"));
    }
    cases.push(("short_line_structured_log", short_line_log));

    // Dense JSON, code, base64, CJK, and Latin-1 non-ASCII
    cases.push((
        "dense_json_tool_output",
        r#"{"tool":"bash","exit_code":0,"stdout":"cargo test --release","metrics":[{"id":1,"ms":142},{"id":2,"ms":289},{"id":3,"ms":411}],"env":{"mode":"release","locked":true}}"#.to_string(),
    ));
    cases.push((
        "dense_rust_code",
        "fn compute_metric(xs: &[u64]) -> u64 { let mut acc = 0u64; for &x in xs { if x > 42 { acc += (x << 2) ^ 0xff; } } acc }".to_string(),
    ));
    cases.push((
        "dense_base64",
        "UnspacedCompactPayloadAlphaBetaGammaDeltaEpsilonZetaEtaThetaIotaKappaLambdaMuNuXi".to_string(),
    ));
    cases.push((
        "cjk_non_ascii_high",
        "東京大学情報理工学系研究科自然言語処理研究室会議議事録確認済み".to_string(),
    ));
    cases.push((
        "latin_accented_non_ascii_low",
        "Résumé café naïve façade coöperation über straße déjà vu".repeat(3),
    ));

    // Section-split Markdown and Compact packs (pure prose and mixed prose + dense TSV)
    let p1 = "[D1:1] (1:15 pm on 1 May, 2023) Caroline: I visited the art museum downtown and loved the watercolor gallery.";
    let p2 = "[D1:2] (1:18 pm on 1 May, 2023) Melanie: That sounds wonderful! I went hiking along the river trail this morning.";
    let small_tsv = "Date\tWorkout\tOutput\tCadence\tResistance\tCalories\n2025-01-01\t30m HIIT\t312\t88\t46\t410\n2025-01-02\t45m PZ\t468\t84\t49\t590\n2025-01-03\t20m Climb\t225\t72\t58\t295";

    cases.push((
        "markdown_pure_prose",
        format!(
            "# Compiled Context\n<!-- query: weekend | tokens: 50/1600 | items: 2 -->\n\n## [1] ep1#f1 (fact)\n{p1}\n\n## [2] ep2#f2 (fact)\n{p2}\n"
        ),
    ));
    cases.push((
        "markdown_mixed_prose_and_tsv",
        format!(
            "# Compiled Context\n<!-- query: fitness | tokens: 120/1600 | items: 3 -->\n\n## [1] ep1#f1 (fact)\n{p1}\n\n## [2] ep3#f3 (fact)\n{small_tsv}\n\n## [3] ep2#f2 (fact)\n{p2}\n"
        ),
    ));
    cases.push((
        "compact_single_item",
        format!("[1] {p1}\n"),
    ));
    cases.push((
        "compact_pure_prose",
        format!("[1] {p1}\n[2] {p2}\n"),
    ));
    cases.push((
        "compact_mixed_prose_and_tsv",
        format!("[1] {p1}\n[2] {small_tsv}\n[3] {p2}\n"),
    ));
    cases.push((
        "whitespace_and_control_edge_cases",
        "alpha\x0bbeta\x1cgamma\x1ddelta\t12345\t67890\t11111\t22222\nsecond_line_with_very_long_compound_identifier_token".to_string(),
    ));
    cases
}

#[test]
fn proxy_estimate_bpe_tokens_matches_rust_estimate_tokens_1_to_1() {
    assert_eq!(estimate_tokens(""), 0);
    assert_eq!(
        estimate_tokens(r#"{"tool":"bash","exit_code":0,"stdout":"cargo test --release","metrics":[{"id":1,"ms":142},{"id":2,"ms":289},{"id":3,"ms":411}],"env":{"mode":"release","locked":true}}"#),
        110
    );
    let mut corpus: Vec<(String, String)> = build_parity_corpus()
        .into_iter()
        .map(|(name, text)| (name.to_string(), text))
        .collect();

    // Deterministic LCG fuzz corpus covering prose, tabs, timestamps, code symbols, CJK, and headers.
    let atoms = [
        "hello",
        " ",
        "\t",
        "\n",
        "2025-05-19",
        ", ",
        "{id:42};",
        "[1] ",
        "\n## [2] cite\n",
        "supercalifragilisticexpialidocious",
        "東京",
        "é",
        "\x0b",
        "\x1c",
    ];
    let mut state = 0x5EED_0610_0004_u64;
    for idx in 0..120 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let len = ((state >> 32) as usize % 35) + 1;
        let mut s = String::new();
        for _ in 0..len {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let pick = (state >> 48) as usize % atoms.len();
            s.push_str(atoms[pick]);
        }
        corpus.push((format!("fuzz_{idx}"), s));
    }

    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let proxy_dir = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("integrations/context-proxy");

    let payload: Vec<serde_json::Value> = corpus
        .iter()
        .map(|(name, text)| {
            serde_json::json!({
                "name": name,
                "text": text,
                "rust_est": estimate_tokens(text),
            })
        })
        .collect();

    let py_script = r#"
import json, sys
sys.path.insert(0, sys.argv[1])
import thaladex_proxy as proxy

items = json.loads(sys.stdin.read())
mismatches = []
for it in items:
    got = proxy.estimate_bpe_tokens(it["text"])
    if got != it["rust_est"]:
        mismatches.append((it["name"], it["rust_est"], got))
if mismatches:
    for name, exp, got in mismatches[:10]:
        print(f"MISMATCH {name}: rust={exp} py={got}", file=sys.stderr)
    sys.exit(1)
print(f"PARITY_OK={len(items)}")
"#;

    let Ok(mut child) = Command::new("python3")
        .arg("-c")
        .arg(py_script)
        .arg(&proxy_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return;
    };

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(serde_json::to_string(&payload).unwrap().as_bytes())
            .expect("write payload to python3");
    }
    let output = child.wait_with_output().expect("wait for python3");
    assert!(
        output.status.success(),
        "Python/Rust estimate_tokens parity failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains(&format!("PARITY_OK={}", corpus.len())),
        "unexpected parity output: {stdout}"
    );
}
