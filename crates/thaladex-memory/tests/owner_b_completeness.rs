//! Owner B regression tests: bounded consistent paging, mandatory warning
//! retention under tight budgets, and honest per-metric numeric cell reporting.

use std::path::Path;
use tempfile::tempdir;
use thaladex_memory::{
    compiler::{self, CompileRequest, PackFormat},
    config::Config,
    memory::{MemoryStore, NewEpisode, NewFact},
    structured_agg::{MAX_AGG_BYTES, MAX_AGG_FACTS_TOTAL, MAX_AGG_PAGE_SIZE},
};

const HDR4: &str = "Order,Region,Hours,Cost (USD)";

fn test_config(root: &Path) -> Config {
    let vault = root.join("vault");
    let state = root.join("state");
    std::fs::create_dir_all(&vault).unwrap();
    std::fs::create_dir_all(&state).unwrap();
    Config {
        vault_root: vault,
        state_root: state,
        endpoints: Vec::new(),
        compile_cache_entries: Some(64),
        ..Default::default()
    }
}

fn ep(store: &MemoryStore, layer: &str, corpus: &str, title: &str, source: &str) -> i64 {
    store
        .add_episode(&NewEpisode {
            layer: layer.to_string(),
            corpus: corpus.to_string(),
            title: title.to_string(),
            content: title.to_string(),
            source: source.to_string(),
        })
        .unwrap()
        .id
}

fn fact(store: &MemoryStore, episode_id: i64, statement: &str) -> i64 {
    store
        .add_fact(&NewFact {
            episode_id,
            statement: statement.to_string(),
            ..Default::default()
        })
        .unwrap()
        .id
}

fn agg_of(resp: &compiler::CompileResponse) -> Option<String> {
    resp.selected
        .iter()
        .find(|s| s.kind == "computed_aggregate")
        .map(|s| s.text.clone())
}

#[test]
fn unnumbered_2000_2001_2002_all_complete_exact_sums() {
    let cases = [
        (2000usize, "101999.00", "rows=2000"),
        (2001usize, "102000.00", "rows=2001"),
        (2002usize, "102001.00", "rows=2002"),
    ];
    for (count, expected_sum, expected_rows) in cases {
        let dir = tempdir().unwrap();
        let cfg = test_config(dir.path());
        let store = MemoryStore::open(&cfg.state_root).unwrap();
        let corpus = format!("c{count}");
        let e = ep(&store, "ops", &corpus, "orders", "batch");
        fact(&store, e, &format!("{HDR4}\nord-1,us-east,1,1"));
        for i in 2..count {
            fact(&store, e, &format!("ord-{i},us-east,1,1"));
        }
        fact(&store, e, &format!("ord-{count},us-east,1,100000"));

        let req = CompileRequest {
            query: "Calculate the total Cost (USD) and the average Cost (USD).".to_string(),
            layer: Some("ops".to_string()),
            corpus: Some(corpus),
            token_budget: 4096,
            pack_format: PackFormat::Markdown,
            ..Default::default()
        };
        let resp = compiler::compile_context(&cfg, &req).unwrap();
        let txt = agg_of(&resp).expect("expected aggregate");
        assert!(
            txt.contains(&format!("sum={expected_sum}")),
            "count={count} wrong sum:\n{txt}"
        );
        assert!(
            txt.contains(expected_rows),
            "count={count} wrong rows:\n{txt}"
        );
        assert!(
            !txt.contains("WARNING:"),
            "count={count} unexpected truncation warning:\n{txt}"
        );
    }
}

#[test]
fn numbered_2500_chunks_complete_no_false_truncation() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let e = ep(&store, "ops", "num2500", "num-orders", "batch");
    fact(&store, e, &format!("[Chunk 1/2500] {HDR4}\nord-1,us-east,1,1"));
    for i in 2..=2500 {
        fact(&store, e, &format!("[Chunk {i}/2500] ord-{i},us-east,1,1"));
    }
    let req = CompileRequest {
        query: "Calculate the total Cost (USD) and the average Cost (USD).".to_string(),
        layer: Some("ops".to_string()),
        corpus: Some("num2500".to_string()),
        token_budget: 4096,
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    let txt = agg_of(&resp).expect("expected aggregate");
    assert!(txt.contains("2500/2500 chunks"), "missing 2500/2500 chunks:\n{txt}");
    assert!(txt.contains("rows=2500"), "missing rows=2500:\n{txt}");
    assert!(txt.contains("sum=2500.00"), "missing sum=2500.00:\n{txt}");
    assert!(!txt.contains("WARNING:"), "unexpected warning on complete 2500 chunks:\n{txt}");
}

#[test]
fn paged_scope_fetch_count_byte_cap_and_filters() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let e_a = ep(&store, "ops", "alpha", "a", "src-a");
    let e_b = ep(&store, "ops", "beta", "b", "src-b");

    let f1 = fact(&store, e_a, "row-1-aaaaaaaaaa");
    let f2 = fact(&store, e_a, "row-2-bbbbbbbbbb");
    let f3 = fact(&store, e_a, "row-3-cccccccccc");
    let f4 = fact(&store, e_a, "row-4-dddddddddd");
    let f5 = fact(&store, e_a, "row-5-eeeeeeeeee");
    // Superseded row should not appear in current-only scan.
    store
        .add_fact(&NewFact {
            episode_id: e_a,
            statement: "row-3-superseded".to_string(),
            supersedes_fact_id: Some(f3),
            ..Default::default()
        })
        .unwrap();
    // Other corpus row must never leak into alpha.
    fact(&store, e_b, "row-beta-9999999");

    let full_legacy = store
        .list_active_facts_in_scope(Some("ops"), Some("alpha"), None, None, false, 100)
        .unwrap();
    let full_paged = store
        .list_active_facts_in_scope_paged(Some("ops"), Some("alpha"), None, None, false, 2, 100, 1024 * 1024)
        .unwrap();
    assert!(!full_paged.truncated);
    assert_eq!(full_paged.total_scanned, full_legacy.len());
    assert_eq!(
        full_paged.facts.iter().map(|f| f.id).collect::<Vec<_>>(),
        full_legacy.iter().map(|f| f.id).collect::<Vec<_>>()
    );
    assert!(full_paged.facts.iter().all(|f| f.corpus == "alpha"));
    assert!(full_paged.facts.iter().any(|f| f.id == f1));
    assert!(full_paged.facts.iter().any(|f| f.id == f2));
    assert!(full_paged.facts.iter().any(|f| f.id == f4));
    assert!(full_paged.facts.iter().any(|f| f.id == f5));
    assert!(full_paged.facts.iter().all(|f| f.id != f3));

    // Exact count cap => truncated=false.
    let exact = store
        .list_active_facts_in_scope_paged(Some("ops"), Some("alpha"), None, None, false, 2, 5, 1024 * 1024)
        .unwrap();
    assert!(!exact.truncated);
    assert_eq!(exact.facts.len(), 5);
    assert_eq!(exact.total_scanned, 5);

    // Over count cap => truncated=true.
    let capped = store
        .list_active_facts_in_scope_paged(Some("ops"), Some("alpha"), None, None, false, 2, 4, 1024 * 1024)
        .unwrap();
    assert!(capped.truncated);
    assert_eq!(capped.facts.len(), 4);
    assert_eq!(capped.total_scanned, 4);

    // Zero count cap with matching rows => truncated=true; empty corpus => false.
    let zero_nonempty = store
        .list_active_facts_in_scope_paged(Some("ops"), Some("alpha"), None, None, false, 2, 0, 1024 * 1024)
        .unwrap();
    assert!(zero_nonempty.truncated);
    assert!(zero_nonempty.facts.is_empty());

    let zero_empty = store
        .list_active_facts_in_scope_paged(Some("ops"), Some("missing"), None, None, false, 2, 0, 1024 * 1024)
        .unwrap();
    assert!(!zero_empty.truncated);
    assert!(zero_empty.facts.is_empty());

    // Byte cap stops cleanly before exceeding max_bytes.
    let two_len = full_paged.facts[0].statement.len() + full_paged.facts[1].statement.len();
    let byte_capped = store
        .list_active_facts_in_scope_paged(Some("ops"), Some("alpha"), None, None, false, 10, 100, two_len)
        .unwrap();
    assert!(byte_capped.truncated);
    assert_eq!(byte_capped.facts.len(), 2);
    assert_eq!(byte_capped.total_scanned, 2);

    // Single row exceeding max_bytes => empty + truncated=true.
    let tiny_byte = store
        .list_active_facts_in_scope_paged(Some("ops"), Some("alpha"), None, None, false, 10, 100, 4)
        .unwrap();
    assert!(tiny_byte.truncated);
    assert!(tiny_byte.facts.is_empty());
    assert_eq!(tiny_byte.total_scanned, 0);
}

#[test]
fn over_count_resource_cap_warns_and_tight_budget_fails_closed() {
    assert_eq!(MAX_AGG_FACTS_TOTAL, 10_000);
    assert_eq!(MAX_AGG_PAGE_SIZE, 1_000);

    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let e = ep(&store, "ops", "huge", "huge-orders", "batch");
    fact(&store, e, &format!("{HDR4}\nord-1,us-east,1,1"));
    for i in 2..=10_001 {
        fact(&store, e, &format!("ord-{i},us-east,1,1"));
    }
    fact(&store, e, "ord-10002,us-east,1,999999");

    let q = "Calculate the total Cost (USD) and the average Cost (USD).".to_string();
    let req = CompileRequest {
        query: q.clone(),
        layer: Some("ops".to_string()),
        corpus: Some("huge".to_string()),
        token_budget: 4096,
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    let txt = agg_of(&resp).expect("expected aggregate with partial warning");
    assert!(
        txt.contains("WARNING: Partial series (resource cap reached after 10000 facts; additional authorized facts exist beyond cap); aggregates reflect scanned rows only and are incomplete."),
        "missing resource cap warning:\n{txt}"
    );
    assert!(txt.contains("rows=10000"), "expected 10000 rows:\n{txt}");
    assert!(txt.contains("sum=10000.00"), "expected scanned sum=10000.00:\n{txt}");

    // Under tight budgets, never emit sum=10000.00 without the WARNING line.
    let mut saw_closed = false;
    for b in (80..=400).step_by(8) {
        let r = compiler::compile_context(
            &cfg,
            &CompileRequest {
                query: q.clone(),
                layer: Some("ops".to_string()),
                corpus: Some("huge".to_string()),
                token_budget: b,
                pack_format: PackFormat::Markdown,
                ..Default::default()
            },
        )
        .unwrap();
        match agg_of(&r) {
            None => saw_closed = true,
            Some(t) => assert!(
                t.contains("WARNING: Partial series"),
                "budget={b} dropped resource-cap warning:\n{t}"
            ),
        }
    }
    assert!(saw_closed, "expected tight budgets to fail closed");
}

#[test]
fn over_byte_resource_cap_warns() {
    assert_eq!(MAX_AGG_BYTES, 16 * 1024 * 1024);

    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let e = ep(&store, "ops", "bigbytes", "big-bytes", "batch");
    // Respect MemoryStore max statement size (4096 chars) while crossing
    // MAX_AGG_BYTES (16 MiB) well below MAX_AGG_FACTS_TOTAL (10_000).
    let big_note = format!("p{}", "a".repeat(3_950));
    fact(
        &store,
        e,
        &format!("Order,Region,Cost (USD),Notes\nord-1,us-east,10,{big_note}"),
    );
    let mut row_count = 1usize;
    for i in 2..=4_300 {
        fact(&store, e, &format!("ord-{i},us-east,10,{big_note}"));
        row_count += 1;
    }
    assert!(row_count < MAX_AGG_FACTS_TOTAL);

    let req = CompileRequest {
        query: "Calculate the total Cost (USD) and the average Cost (USD).".to_string(),
        layer: Some("ops".to_string()),
        corpus: Some("bigbytes".to_string()),
        token_budget: 4096,
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    let txt = agg_of(&resp).expect("expected aggregate with byte-cap warning");
    assert!(
        txt.contains("WARNING: Partial series (resource cap reached after "),
        "expected byte-cap warning:\n{txt}"
    );
    assert!(
        txt.contains("additional authorized facts exist beyond cap); aggregates reflect scanned rows only and are incomplete."),
        "incomplete byte-cap warning:\n{txt}"
    );
    assert!(
        !txt.contains(&format!("rows={row_count}")),
        "byte cap failed to truncate before all {row_count} rows:\n{txt}"
    );
}

#[test]
fn malformed_and_incomplete_numeric_disclosures_never_dropped_under_tight_budget() {
    let cases = [
        (
            "mal",
            format!("{HDR4}\nord-1,us-east,1,100\nord-2,us-east,1,200\nord-3,us-west,1,300\nord-BAD,us-east,1,not_a_number,EXTRA"),
            "Note: 1 malformed/partial line(s) skipped during parsing.",
        ),
        (
            "short",
            format!("{HDR4}\nord-1,us-east,1,100\nord-2,us-east,1,200\nord-3,us-west,1,300\nord-4,us-east,1"),
            "Note: Incomplete numeric cells in scoped rows (n=4): Cost (USD) missing/padded=1, invalid=0 (valid n=3).",
        ),
        (
            "badnum",
            format!("{HDR4}\nord-1,us-east,1,100\nord-2,us-east,1,200\nord-3,us-west,1,300\nord-4,us-east,1,OOPS"),
            "Note: Incomplete numeric cells in scoped rows (n=4): Cost (USD) missing/padded=0, invalid=1 (valid n=3).",
        ),
    ];
    let q = "Calculate the total Cost (USD) and the average Cost (USD).".to_string();

    for (corpus, body, expected_note) in cases {
        let dir = tempdir().unwrap();
        let cfg = test_config(dir.path());
        let store = MemoryStore::open(&cfg.state_root).unwrap();
        let e = ep(&store, "ops", corpus, corpus, "batch");
        fact(&store, e, &body);

        let big = compiler::compile_context(
            &cfg,
            &CompileRequest {
                query: q.clone(),
                layer: Some("ops".to_string()),
                corpus: Some(corpus.to_string()),
                token_budget: 4096,
                pack_format: PackFormat::Markdown,
                ..Default::default()
            },
        )
        .unwrap();
        let t_big = agg_of(&big).expect("expected aggregate at large budget");
        assert!(t_big.contains("sum=600.00"), "{corpus} sum wrong:\n{t_big}");
        assert!(t_big.contains(expected_note), "{corpus} missing note:\n{t_big}");

        let mut silent = 0usize;
        let mut disclosed = 0usize;
        let mut closed = 0usize;
        for b in (140..=1400).step_by(4) {
            let r = compiler::compile_context(
                &cfg,
                &CompileRequest {
                    query: q.clone(),
                    layer: Some("ops".to_string()),
                    corpus: Some(corpus.to_string()),
                    token_budget: b,
                    pack_format: PackFormat::Markdown,
                    ..Default::default()
                },
            )
            .unwrap();
            match agg_of(&r) {
                None => closed += 1,
                Some(t) => {
                    if t.contains(expected_note) {
                        disclosed += 1;
                    } else {
                        silent += 1;
                    }
                }
            }
        }
        assert_eq!(silent, 0, "{corpus}: silent emission without disclosure");
        assert!(disclosed > 0, "{corpus}: expected disclosed budgets");
        assert!(closed > 0, "{corpus}: expected fail-closed tight budgets");
    }
}

#[test]
fn group_ratio_tod_incomplete_counts_and_unused_col_clean() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let e = ep(&store, "ops", "mix", "mix-orders", "batch");
    fact(
        &store,
        e,
        "Timestamp,Region,Hours,Cost (USD),Spare Metric,Notes\n\
         2026-02-01 09:00 (UTC),us-east,2,100,10,ok\n\
         2026-02-01 10:00 (UTC),us-east,2,,20,\n\
         2026-02-01 14:00 (UTC),us-west,3,300,,\n\
         2026-02-01 19:00 (UTC),us-west,4,N/A,40,ok",
    );

    let req = CompileRequest {
        query: "Analyze \"us-east\" to \"us-west\" Cost (USD) per Hours and compare morning, afternoon, or evening in UTC.".to_string(),
        layer: Some("ops".to_string()),
        corpus: Some("mix".to_string()),
        token_budget: 4096,
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    let txt = agg_of(&resp).expect("expected aggregate");
    assert!(
        txt.contains("Note: Incomplete numeric cells in scoped rows (n=4): Cost (USD) missing/padded=1, invalid=1 (valid n=2)."),
        "expected Cost incomplete disclosure without Spare Metric/Hours:\n{txt}"
    );
    assert!(!txt.contains("Spare Metric"), "unused column should not be flagged:\n{txt}");
    assert!(!txt.contains("Hours missing"), "complete Hours should not be flagged:\n{txt}");

    // Clean emitted metric with blank unused column must emit ZERO Incomplete note.
    let e_clean = ep(&store, "ops", "clean", "clean-orders", "batch");
    fact(
        &store,
        e_clean,
        "Order,Region,Cost (USD),Spare Metric\n\
         ord-1,us-east,100,\n\
         ord-2,us-west,200,\n\
         ord-3,us-west,300,50",
    );
    let resp_clean = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Calculate the total Cost (USD) and the average Cost (USD).".to_string(),
            layer: Some("ops".to_string()),
            corpus: Some("clean".to_string()),
            token_budget: 4096,
            pack_format: PackFormat::Markdown,
            ..Default::default()
        },
    )
    .unwrap();
    let txt_clean = agg_of(&resp_clean).expect("expected clean aggregate");
    assert!(txt_clean.contains("sum=600.00"), "wrong clean sum:\n{txt_clean}");
    assert!(
        !txt_clean.contains("Incomplete numeric cells"),
        "false incomplete warning when only unused column has blanks:\n{txt_clean}"
    );
}

#[test]
fn chunk_gap_supersession_withdrawal_reopen_isolation_and_duplicates() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // 1. Numbered chunk gap warning.
    let e_gap = ep(&store, "ops", "gap", "gap-orders", "src-gap");
    fact(&store, e_gap, &format!("[Chunk 1/3] {HDR4}\nord-1,us-east,1,100"));
    fact(&store, e_gap, "[Chunk 3/3] ord-3,us-west,1,300");
    let r_gap = compiler::compile_context(
        &cfg,
        &CompileRequest {
            query: "Calculate the total Cost (USD) and the average Cost (USD).".to_string(),
            layer: Some("ops".to_string()),
            corpus: Some("gap".to_string()),
            token_budget: 4096,
            pack_format: PackFormat::Markdown,
            ..Default::default()
        },
    )
    .unwrap();
    let t_gap = agg_of(&r_gap).expect("expected gap aggregate");
    assert!(t_gap.contains("WARNING: Partial series"), "missing gap warning:\n{t_gap}");
    assert!(t_gap.contains("2/3 chunks observed (missing: 2)"), "bad gap detail:\n{t_gap}");

    // 2. Duplicate identical rows, supersession, withdrawal, corpus isolation, reopen.
    let e1 = ep(&store, "ops", "alpha", "a1", "src-keep");
    let e2 = ep(&store, "ops", "alpha", "a2", "src-drop");
    let e_beta = ep(&store, "ops", "beta", "b1", "src-beta");

    fact(&store, e1, &format!("{HDR4}\nord-1,us-east,1,100"));
    fact(&store, e1, "ord-1,us-east,1,100"); // identical duplicate row must be kept
    let f_sup = fact(&store, e1, "ord-2,us-west,2,200");
    fact(&store, e2, "ord-3,us-west,3,500");
    fact(&store, e_beta, &format!("{HDR4}\nord-x,us-east,1,9999"));

    let req = CompileRequest {
        query: "Calculate the total Cost (USD) and the average Cost (USD).".to_string(),
        layer: Some("ops".to_string()),
        corpus: Some("alpha".to_string()),
        token_budget: 4096,
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let r1 = compiler::compile_context(&cfg, &req).unwrap();
    let t1 = agg_of(&r1).expect("baseline alpha");
    assert!(t1.contains("rows=4"), "duplicate lost:\n{t1}");
    assert!(t1.contains("sum=900.00"), "baseline sum wrong:\n{t1}");
    assert!(!t1.contains("9999"), "beta leaked:\n{t1}");

    // Supersede ord-2: 200 -> 350 => sum = 1050.00.
    store
        .add_fact(&NewFact {
            episode_id: e1,
            statement: "ord-2,us-west,2,350".to_string(),
            supersedes_fact_id: Some(f_sup),
            ..Default::default()
        })
        .unwrap();
    let r2 = compiler::compile_context(&cfg, &req).unwrap();
    assert!(!r2.cache_hit, "cache must invalidate after supersede");
    let t2 = agg_of(&r2).expect("superseded alpha");
    assert!(t2.contains("sum=1050.00"), "supersede sum wrong:\n{t2}");

    // Withdraw src-drop (500) => rows=3, sum=550.00.
    store
        .withdraw_source_scoped(
            Some("src-drop"),
            None,
            None,
            Some("retracted"),
            Some("ops"),
            Some("alpha"),
        )
        .unwrap();
    let r3 = compiler::compile_context(&cfg, &req).unwrap();
    assert!(!r3.cache_hit, "cache must invalidate after withdraw");
    let t3 = agg_of(&r3).expect("withdrawn alpha");
    assert!(t3.contains("rows=3"), "withdraw rows wrong:\n{t3}");
    assert!(t3.contains("sum=550.00"), "withdraw sum wrong:\n{t3}");
    assert!(!t3.contains("9999"), "beta leaked after withdraw:\n{t3}");

    // Unscoped corpus=None confined to alpha hits must still exclude beta.
    let req_unscoped = CompileRequest {
        query: "Calculate the total Cost (USD) and the average Cost (USD) for ord-1.".to_string(),
        layer: Some("ops".to_string()),
        corpus: None,
        token_budget: 4096,
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let r_un = compiler::compile_context(&cfg, &req_unscoped).unwrap();
    if let Some(t_un) = agg_of(&r_un) {
        assert!(!t_un.contains("9999"), "unscoped query leaked beta:\n{t_un}");
    }

    // Reopen store and confirm persistence and identical aggregate.
    drop(store);
    let _store2 = MemoryStore::open(&cfg.state_root).unwrap();
    let r4 = compiler::compile_context(&cfg, &req).unwrap();
    let t4 = agg_of(&r4).expect("reopened alpha");
    assert_eq!(t3, t4, "reopen changed aggregate output");
}
