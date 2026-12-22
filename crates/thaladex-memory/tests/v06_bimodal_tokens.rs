use thaladex_memory::compiler::{self, CandidateItem, PackFormat, estimate_tokens};

fn v050_prose_tokens(text: &str) -> usize {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let char_est = trimmed.chars().count().div_ceil(4);
    let mut word_units = 0usize;
    for word in trimmed.split_whitespace() {
        word_units += 1;
        let wlen = word.chars().count();
        if wlen > 12 {
            word_units += (wlen - 12).div_ceil(8);
        }
    }
    let word_est = (word_units.saturating_mul(13) + 5) / 10;
    word_est.max(char_est).max(1)
}

#[test]
fn conversational_prose_and_dialogue_stay_at_v050_parity() {
    let lines = [
        "[D15:20] (3:19 pm on 8 May, 2023) Melanie: Hey Caroline, I went to Sweden last autumn and hiked near Abisko!",
        "[Session 8 | 10:15 am on 14 June, 2023] Jordan (D8:12): We drove five hours across Tennessee before reaching the cabin.",
        "[SID:sess_42] (2023/08/28 (Mon) 21:30) user: I prefer taking evening walks around 9:30 pm after dinner.",
        "Plain English narrative describing a quiet afternoon reading historical biographies in the library.",
    ];
    for line in lines {
        assert_eq!(
            estimate_tokens(line),
            v050_prose_tokens(line),
            "prose/dialogue must match v0.5.0 without punctuation inflation: {line}"
        );
    }
}

#[test]
fn short_metadata_stubs_are_not_misclassified_as_dense_logs() {
    let stubs = [
        "[SID:ep_144] (2023-05-08 15:19) Melanie: Met Caroline at the cafe.",
        "[Session 12 | 2023-05-19] (D12:04) user: Booked flight #4821.",
    ];
    for stub in stubs {
        assert!(stub.chars().count() < 180);
        assert_eq!(
            estimate_tokens(stub),
            v050_prose_tokens(stub),
            "short <180 char stub must remain in prose regime: {stub}"
        );
    }
}

#[test]
fn incidental_markdown_tabs_in_long_prose_do_not_trigger_tsv_mode() {
    let mut long_prose = String::from("Weekly journal notes covering garden work and reading:\n");
    for i in 1..=18 {
        long_prose.push_str(&format!(
            "Paragraph {i}: Today we watered the seedlings and read several chapters about coastal botany and regional history.\n"
        ));
    }
    // Add 5 incidental tabs (< 0.5% of ~1900 chars, well below 3% TSV threshold).
    long_prose.push_str("\tNote A: bring trowel\n\tNote B: label pots\n\tNote C: check soil\n\tNote D: trim herbs\n\tNote E: rinse buckets\n");
    assert_eq!(
        estimate_tokens(&long_prose),
        v050_prose_tokens(&long_prose),
        "incidental markdown indentation tabs below 3% must not flip prose to dense mode"
    );
}

#[test]
fn dense_tsv_tabular_payload_counts_tabs_and_never_underestimates() {
    let mut tsv = String::from("Timestamp\tClass\tInstructor\tLength_min\tOutput_kJ\tAvg_Watts\tCadence\tResistance\tCalories\n");
    for i in 1..=16 {
        tsv.push_str(&format!(
            "2025-02-{i:02} 07:30\tPower Zone Endurance\tMatt Wilpers\t45\t{}\t{}\t86\t48\t{}\n",
            450 + i * 7,
            165 + i * 2,
            510 + i * 9
        ));
    }
    let est = estimate_tokens(&tsv);
    let v050 = v050_prose_tokens(&tsv);
    let tab_count = tsv.matches('\t').count();
    let digit_count = tsv.chars().filter(|c| c.is_ascii_digit()).count();
    assert!(tab_count >= 100);
    assert!(
        est >= v050 * 2 && est >= tab_count + digit_count,
        "dense TSV must account for every tab and digit safely: est={est}, v050={v050}, tabs={tab_count}, digits={digit_count}"
    );
}

#[test]
fn dense_csv_and_multiparagraph_timestamp_logs_remain_intact_and_safe() {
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
    let est = estimate_tokens(&multi_para_log);
    let digits = multi_para_log.chars().filter(|c| c.is_ascii_digit()).count();
    let v050 = v050_prose_tokens(&multi_para_log);
    assert!(
        est > v050 * 3 && est >= digits,
        "multi-paragraph timestamp log must not be split/diluted: est={est}, v050={v050}, digits={digits}"
    );
}

#[test]
fn dense_json_opencode_base64_and_cjk_payloads_trigger_dense_bpe() {
    let opencode_json = r#"{"tool":"bash","exit_code":0,"stdout":"cargo test --release","metrics":[{"id":1,"ms":142},{"id":2,"ms":289},{"id":3,"ms":411}],"env":{"mode":"release","locked":true}}"#;
    let json_est = estimate_tokens(opencode_json);
    assert!(
        json_est > v050_prose_tokens(opencode_json) && json_est >= 90,
        "JSON tool output must trigger dense BPE: {json_est}"
    );

    let b64 = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IlRoYWxhZGV4In0";
    let b64_est = estimate_tokens(b64);
    assert!(
        b64_est > v050_prose_tokens(b64) && b64_est >= 25,
        "unspaced base64 payload must trigger dense BPE: {b64_est}"
    );

    let cjk = "東京大学情報理工学系研究科自然言語処理研究室会議議事録確認済み";
    let cjk_est = estimate_tokens(cjk);
    assert!(
        cjk_est >= 60,
        "CJK payload must trigger dense BPE: {cjk_est}"
    );
}

#[test]
fn fit_whole_items_pure_prose_compact_and_markdown_non_eviction() {
    let turns = [
        "[D1:1] (1:15 pm on 8 May, 2023) Caroline: I visited the new community ceramics studio and painted a blue vase for my sister.",
        "[D1:2] (1:18 pm on 8 May, 2023) Melanie: That sounds relaxing! Earlier I jogged five miles along the river trail before lunch.",
        "[D1:3] (1:22 pm on 8 May, 2023) Caroline: My cousin booked a trip to northern Sweden for late October to see the aurora.",
        "[D1:4] (1:27 pm on 8 May, 2023) Melanie: Let us plan a weekend hike at Pine Ridge Trail once the autumn leaves change color.",
        "[D1:5] (1:33 pm on 8 May, 2023) Caroline: Sounds great, I prefer starting around 9:30 am so we beat the afternoon heat.",
    ];
    let cands: Vec<CandidateItem> = turns
        .iter()
        .enumerate()
        .map(|(idx, text)| CandidateItem {
            id: format!("fact:{}", idx + 1),
            kind: "fact".into(),
            citation: format!("episode:{}#fact:{}", idx + 1, idx + 1),
            text: (*text).into(),
            raw_score: 0.99 - (idx as f64) * 0.03,
            source_group: "memory",
            pinned: false,
            superseded: false,
        })
        .collect();

    for pack_format in [PackFormat::Compact, PackFormat::Markdown] {
        let mut resp = compiler::compile_candidates(
            "weekend plans Sweden hike",
            cands.clone(),
            512,
            0.85,
            pack_format,
        );
        assert_eq!(resp.selected.len(), turns.len());
        let expected_v050_rendered = v050_prose_tokens(&resp.compiled_text);
        assert_eq!(
            estimate_tokens(&resp.compiled_text),
            expected_v050_rendered,
            "pure prose rendered context must match v0.5.0 tokens identically for {pack_format:?}"
        );

        // Set exact budget equal to v0.5.0 rendered tokens: under old unconditional 1.25x-1.35x
        // punctuation overcharging, trailing prose items would have been evicted.
        compiler::fit_whole_items(
            &mut resp,
            Some(expected_v050_rendered),
            Some(0),
            None,
        );
        assert_eq!(
            resp.selected.len(),
            turns.len(),
            "bimodal fit_whole_items must NOT evict trailing prose items for {pack_format:?}"
        );
        assert_eq!(resp.omitted_support.count, 0);
        assert_eq!(resp.citation_map.len(), turns.len());
        assert_eq!(resp.omitted_support.rendered_tokens_est, expected_v050_rendered);
    }
}

#[test]
fn fit_whole_items_mixed_prose_and_dense_non_dilution() {
    let prose_1 = "[D4:2] (10:05 am on 12 May, 2023) Elena: I started tracking my indoor cycling sessions to build aerobic endurance.";
    let prose_2 = "[D4:8] (10:12 am on 12 May, 2023) Marcus: Keeping weekly resistance and cadence notes makes recovery blocks much clearer.";
    let dense_tsv = "Date\tWorkout\tOutput\tCadence\tResistance\tCalories\n\
                     2025-01-01\t30m HIIT\t312\t88\t46\t410\n\
                     2025-01-02\t45m PZ\t468\t84\t49\t590\n\
                     2025-01-03\t20m Climb\t225\t72\t58\t295\n\
                     2025-01-04\t60m PZE\t594\t85\t44\t712\n\
                     2025-01-05\t30m Tabata\t340\t94\t50\t438";

    let cands = vec![
        CandidateItem {
            id: "fact:prose_1".into(),
            kind: "fact".into(),
            citation: "episode:1#fact:1".into(),
            text: prose_1.into(),
            raw_score: 0.99,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
        CandidateItem {
            id: "fact:dense_tsv".into(),
            kind: "fact".into(),
            citation: "episode:2#fact:2".into(),
            text: dense_tsv.into(),
            raw_score: 0.95,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
        CandidateItem {
            id: "fact:prose_2".into(),
            kind: "fact".into(),
            citation: "episode:3#fact:3".into(),
            text: prose_2.into(),
            raw_score: 0.90,
            source_group: "memory",
            pinned: false,
            superseded: false,
        },
    ];

    let dense_only_est = estimate_tokens(dense_tsv);
    let prose_1_est = estimate_tokens(prose_1);
    let prose_2_est = estimate_tokens(prose_2);
    assert!(dense_only_est > v050_prose_tokens(dense_tsv) * 2);

    for pack_format in [PackFormat::Compact, PackFormat::Markdown] {
        let mut resp = compiler::compile_candidates(
            "indoor cycling workout metrics",
            cands.clone(),
            1024,
            0.85,
            pack_format,
        );
        assert_eq!(resp.selected.len(), 3);

        // Verify no dilution when all 3 items are rendered together:
        // rendered tokens must remain >= prose_1 + prose_2 + dense_tsv.
        let full_rendered_est = estimate_tokens(&resp.compiled_text);
        assert!(
            full_rendered_est >= prose_1_est + prose_2_est + dense_only_est,
            "mixed {pack_format:?} rendered document must not dilute dense TSV item: full={full_rendered_est}, sum={}",
            prose_1_est + prose_2_est + dense_only_est
        );

        // Now enforce a tight reader budget below full_rendered_est so fit_whole_items
        // must evict the lowest-priority whole item (fact:prose_2) cleanly and keep rendered_tokens_est <= budget.
        let tight_budget = full_rendered_est.saturating_sub(10);
        compiler::fit_whole_items(&mut resp, Some(tight_budget), Some(0), None);
        assert!(
            resp.omitted_support.rendered_tokens_est <= tight_budget,
            "rendered tokens {} exceeded tight budget {tight_budget} for {pack_format:?}",
            resp.omitted_support.rendered_tokens_est
        );
        assert!(resp.omitted_support.count >= 1);
        assert_eq!(resp.omitted_support.reason, "budget_exceeded");
        assert_eq!(resp.citation_map.len(), resp.selected.len());
    }
}

#[test]
fn short_line_structured_log_below_21pct_digits_still_triggers_dense_bpe() {
    // Each line ~19 chars => > 5% newlines (>= 4%), ~16% digits (< 21%), ~37% (digits + punct) (>= 22%).
    let mut short_line_log = String::new();
    for i in 10..26 {
        short_line_log.push_str(&format!("03-{i} card:ok,id={i}\n"));
    }
    let est = estimate_tokens(&short_line_log);
    let v050 = v050_prose_tokens(&short_line_log);
    assert!(
        est >= v050 * 2,
        "short-line structured log (>=4% nl, >=22% digits+punct) must trigger dense BPE: est={est}, v050={v050}"
    );
}

#[test]
fn moderate_digit_wrapped_csv_prose_below_21pct_digits_and_4pct_newlines_stays_in_prose_capacity() {
    // Long wrapped purchase-record rows: ~15-17% digits (< 21%), ~1% newlines (< 4%), < 6% code symbols.
    let mut wrapped_csv = String::from(
        "Monthly purchase ledger entries summarized across regional retail branches:\n",
    );
    for i in 10..16 {
        wrapped_csv.push_str(&format!(
            "2025-05-{i}, txn-80{i}, Organic Almond Butter Jar, Pantry Staples, Branch North, qty: 2, total: 18.50, paid: card\n"
        ));
    }
    let n = wrapped_csv.trim().chars().count();
    let digits = wrapped_csv.trim().chars().filter(|c| c.is_ascii_digit()).count();
    let newlines = wrapped_csv.trim().chars().filter(|c| *c == '\n').count();
    assert!(digits * 100 < n * 21, "expected <21% digits, got {digits}/{n}");
    assert!(newlines * 100 < n * 4, "expected <4% newlines, got {newlines}/{n}");

    assert_eq!(
        estimate_tokens(&wrapped_csv),
        v050_prose_tokens(&wrapped_csv),
        "moderate-digit wrapped CSV prose (<21% digits, <4% newlines) must remain in v0.5.0 prose mode"
    );
}
