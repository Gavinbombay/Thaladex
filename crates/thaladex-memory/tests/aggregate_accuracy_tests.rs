use std::path::Path;
use tempfile::tempdir;
use thaladex_memory::{
    compiler::{self, CompileRequest, PackFormat},
    config::Config,
    memory::{MemoryStore, NewEpisode, NewFact},
};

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

fn seed_table(
    store: &MemoryStore,
    corpus: &str,
    header: &str,
    rows: &[&str],
) {
    let ep = store
        .add_episode(&NewEpisode {
            layer: "ops".to_string(),
            corpus: corpus.to_string(),
            title: format!("{corpus}-table"),
            content: "structured table".to_string(),
            source: "unit-test".to_string(),
        })
        .unwrap();
    let mut lines = Vec::with_capacity(rows.len() + 1);
    lines.push(header.to_string());
    for r in rows {
        lines.push((*r).to_string());
    }
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: lines.join("\n"),
            ..Default::default()
        })
        .unwrap();
}

fn compile_agg(cfg: &Config, corpus: &str, query: &str) -> String {
    let req = CompileRequest {
        query: query.to_string(),
        layer: Some("ops".to_string()),
        corpus: Some(corpus.to_string()),
        token_budget: 4096,
        max_core_block_tokens: Some(0),
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let resp = compiler::compile_context(cfg, &req).unwrap();
    assert!(!resp.selected.is_empty(), "expected selected item");
    assert_eq!(
        resp.selected[0].kind, "computed_aggregate",
        "expected computed_aggregate first, got {}",
        resp.selected[0].kind
    );
    let txt = resp.selected[0].text.clone();
    assert!(!txt.contains('\u{2014}') && !txt.contains('\u{2013}'), "found em/en dash:\n{txt}");
    txt
}

const INDEPENDENT_HDR: &str = "Timestamp,Team,Mode,Duration (min),Latency (ms),Cost (USD),Total Load";

#[test]
fn unequal_groups_delta_direction_unrounded_and_third_metric_excluded() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Group 1 ("alpha-fast/alpha-slow", n=4):
    //   Latency (ms): [10.004, 10.004, 10.004, 10.004] -> sum=40.016, mean=10.004 (round2=10.00)
    //   Cost (USD):   [50, 50, 50, 50]                 -> sum=200.00, mean=50.00
    //   Duration:     [10, 10, 10, 10]                 -> sum=40.00, mean=10.00
    //   Total Load:   [999, 999, 999, 999]             -> independent 3rd metric (must NOT appear)
    // Group 2 ("beta-fast/beta-slow", n=9):
    //   Latency (ms): [20.006 x 9]                     -> sum=180.054, mean=20.006 (round2=20.01)
    //   Cost (USD):   [30 x 9]                         -> sum=270.00, mean=30.00
    //   Duration:     [10 x 9]                         -> sum=90.00, mean=10.00
    //   Total Load:   [111 x 9]
    // Unrounded delta: m0 - m1 = -10.002 -> G2 +10.00/rec
    // Rounded diff:    round2(m1) - round2(m0) = 20.01 - 10.00 = 10.01 != 10.00!
    let m0: f64 = 10.004;
    let m1: f64 = 20.006;
    let round2 = |v: f64| (v * 100.0).round() / 100.0;
    assert_ne!(
        round2(round2(m1) - round2(m0)),
        round2(m1 - m0),
        "test values must demonstrate rounding difference"
    );

    let rows = [
        // alpha (n=4)
        "2026-03-01 08:00 (UTC),alpha,alpha-fast,10,10.004,50,999",
        "2026-03-01 09:00 (UTC),alpha,alpha-fast,10,10.004,50,999",
        "2026-03-01 13:00 (UTC),alpha,alpha-slow,10,10.004,50,999",
        "2026-03-01 19:00 (UTC),alpha,alpha-slow,10,10.004,50,999",
        // beta (n=9)
        "2026-03-02 07:00 (UTC),beta,beta-fast,10,20.006,30,111",
        "2026-03-02 08:30 (UTC),beta,beta-fast,10,20.006,30,111",
        "2026-03-02 10:00 (UTC),beta,beta-fast,10,20.006,30,111",
        "2026-03-02 12:30 (UTC),beta,beta-slow,10,20.006,30,111",
        "2026-03-02 14:00 (UTC),beta,beta-slow,10,20.006,30,111",
        "2026-03-02 15:30 (UTC),beta,beta-slow,10,20.006,30,111",
        "2026-03-02 18:30 (UTC),beta,beta-slow,10,20.006,30,111",
        "2026-03-02 20:00 (UTC),beta,beta-slow,10,20.006,30,111",
        "2026-03-02 21:00 (UTC),beta,beta-slow,10,20.006,30,111",
    ];
    seed_table(&store, "ops_t1", INDEPENDENT_HDR, &rows);

    let query = "Compare \"alpha-fast/alpha-slow\" to \"beta-fast/beta-slow\". Compare cost per duration to total cost. Analyze system load (latency/cost) during morning, afternoon, or evening in UTC.";
    let txt = compile_agg(&cfg, "ops_t1", query);
    println!("=== TEST 1 RENDER ===\n{txt}\n=== END TEST 1 ===");

    assert!(txt.contains("rows=13"), "missing rows=13:\n{txt}");
    assert!(txt.contains("n=4;"), "missing G1 n=4:\n{txt}");
    assert!(txt.contains("n=9;"), "missing G2 n=9:\n{txt}");
    assert!(txt.contains("exact partition"), "missing exact partition:\n{txt}");
    assert!(txt.contains("mean=10.00 sum=40.02"), "bad G1 latency:\n{txt}");
    assert!(txt.contains("mean=20.01 sum=180.05"), "bad G2 latency:\n{txt}");
    assert!(txt.contains("Mean delta (G1-G2;"), "missing mean delta line:\n{txt}");
    assert!(txt.contains("n=4 vs 9, unequal"), "missing unequal size note:\n{txt}");
    assert!(txt.contains("Latency (ms): G2 +10.00/rec"), "expected unrounded delta 10.00/rec (not 10.01):\n{txt}");
    assert!(txt.contains("Cost (USD): G1 +20.00/rec"), "expected Cost delta G1 higher by 20.00/rec:\n{txt}");
    assert!(txt.contains("Duration (min): equal (0.00/rec)"), "expected Duration equal (0.00/rec):\n{txt}");
    assert!(txt.contains("total/total=5.000, mean_of_ratios=5.000 (n=4; sum/sum vs avg/rec)"), "missing G1 ratio note:\n{txt}");
    assert!(txt.contains("total/total=3.000, mean_of_ratios=3.000 (n=9)"), "missing G2 ratio note:\n{txt}");
    assert!(txt.contains("Ratio delta (G1-G2): total/total=+2.000, mean_of_ratios=+2.000"), "missing ratio delta clarification:\n{txt}");
    assert!(txt.contains("mean=per-rec):"), "expected compact mean-only ToD header on non-sum multi-metric ToD:\n{txt}");
    assert!(txt.contains("Highest mean:"), "missing Highest mean:\n{txt}");
    assert!(!txt.contains("Highest sum:"), "non-sum multi-metric ToD must exclude bloated 4-col Highest sum:\n{txt}");
    assert!(!txt.contains("sum=bucket total"), "non-sum multi-metric ToD must exclude bucket sum bloat:\n{txt}");
    assert!(!txt.contains("Total Load"), "independent 3rd metric Total Load must be excluded:\n{txt}");
    assert!(!txt.contains("999"), "Total Load values must not leak:\n{txt}");
    assert!(!txt.contains("kJ") && !txt.contains("watt") && !txt.contains("calor"), "must not invent units:\n{txt}");
}

#[test]
fn direct_request_preserves_independent_source_field() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let rows = [
        "2026-03-01 09:00 (UTC),alpha,alpha-fast,10,12,50,120",
        "2026-03-01 14:00 (UTC),alpha,alpha-fast,10,18,70,180",
        "2026-03-01 20:00 (UTC),beta,beta-slow,20,30,80,300",
    ];
    seed_table(&store, "ops_t2", INDEPENDENT_HDR, &rows);

    // (a) Direct request for "Total Load" alone.
    let txt_a = compile_agg(&cfg, "ops_t2", "What is the total and average Total Load?");
    println!("=== TEST 2A RENDER ===\n{txt_a}\n=== END TEST 2A ===");
    assert!(txt_a.contains("Total Load mean=200.00 sum=600.00 (n=3)"), "case (a) failed:\n{txt_a}");

    // (b) "Total Load" alongside "Latency (ms)" and "Cost (USD)".
    let txt_b = compile_agg(
        &cfg,
        "ops_t2",
        "Compute the average and total for Total Load, Latency (ms), and Cost (USD).",
    );
    println!("=== TEST 2B RENDER ===\n{txt_b}\n=== END TEST 2B ===");
    assert!(txt_b.contains("Total Load mean=200.00 sum=600.00 (n=3)"), "case (b) Total Load failed:\n{txt_b}");
    assert!(txt_b.contains("Latency (ms) mean=20.00 sum=60.00 (n=3)"), "case (b) Latency failed:\n{txt_b}");
    assert!(txt_b.contains("Cost (USD) mean=66.67 sum=200.00 (n=3)"), "case (b) Cost failed:\n{txt_b}");

    // (c) Self-referential umbrella parenthetical naming "Total Load" explicitly.
    let txt_c = compile_agg(
        &cfg,
        "ops_t2",
        "Analyze system load (Total Load/latency) during morning, afternoon, or evening in UTC.",
    );
    println!("=== TEST 2C RENDER ===\n{txt_c}\n=== END TEST 2C ===");
    assert!(txt_c.contains("Total Load mean=120.00 sum=120.00"), "case (c) morning Total Load failed:\n{txt_c}");
    assert!(txt_c.contains("Total Load mean=180.00 sum=180.00"), "case (c) afternoon Total Load failed:\n{txt_c}");
    assert!(txt_c.contains("Total Load mean=300.00 sum=300.00"), "case (c) evening Total Load failed:\n{txt_c}");
    assert!(txt_c.contains("Latency (ms) mean=12.00 sum=12.00"), "case (c) morning Latency failed:\n{txt_c}");
}

#[test]
fn unit_parentheticals_do_not_suppress_columns() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let hdr = "Timestamp,Region,Cost (USD),Duration (hours),Total Load (pts)";
    let rows = [
        "2026-03-01 09:00 (UTC),north,100,2,50",
        "2026-03-01 10:00 (UTC),north,200,4,100",
        "2026-03-01 15:00 (UTC),south,300,6,150",
    ];
    seed_table(&store, "ops_t3", hdr, &rows);

    let txt = compile_agg(
        &cfg,
        "ops_t3",
        "Compute the total and average Cost (USD), Duration (hours), and Total Load (pts).",
    );
    assert!(txt.contains("Cost (USD) mean=200.00 sum=600.00 (n=3)"), "Cost suppressed:\n{txt}");
    assert!(txt.contains("Duration (hours) mean=4.00 sum=12.00 (n=3)"), "Duration suppressed:\n{txt}");
    assert!(txt.contains("Total Load (pts) mean=100.00 sum=300.00 (n=3)"), "Total Load suppressed:\n{txt}");
}

#[test]
fn missing_and_invalid_cells_show_accurate_valid_denominators() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Group 1 ("g-a/g-a2", n=4): Latency valid cells = [10.004, 10.004] (valid n=2, 1 missing, 1 invalid)
    //   -> valid mean = 10.004, sum = 20.008
    // Group 2 ("g-b/g-b2", n=7): Latency valid cells = [20.006 x 6] (valid n=6, 1 missing)
    //   -> valid mean = 20.006, sum = 120.036
    // Unrounded delta = 20.006 - 10.004 = 10.002 -> G2 +10.00/rec
    let rows = [
        "2026-03-01 09:00 (UTC),g-a,10.004",
        "2026-03-01 10:00 (UTC),g-a,10.004",
        "2026-03-01 11:00 (UTC),g-a2,",
        "2026-03-01 12:00 (UTC),g-a2,bad",
        "2026-03-02 09:00 (UTC),g-b,20.006",
        "2026-03-02 10:00 (UTC),g-b,20.006",
        "2026-03-02 11:00 (UTC),g-b,20.006",
        "2026-03-02 12:00 (UTC),g-b2,20.006",
        "2026-03-02 13:00 (UTC),g-b2,20.006",
        "2026-03-02 14:00 (UTC),g-b2,20.006",
        "2026-03-02 15:00 (UTC),g-b2,",
    ];
    seed_table(&store, "ops_t4", "Timestamp,Cohort,Latency (ms)", &rows);

    let txt = compile_agg(
        &cfg,
        "ops_t4",
        "Compare average Latency (ms) for \"g-a/g-a2\" vs \"g-b/g-b2\".",
    );
    assert!(txt.contains("Note: Incomplete numeric cells in scoped rows (n=11): Latency (ms) missing/padded=2, invalid=1 (valid n=8)."), "missing incomplete note:\n{txt}");
    assert!(txt.contains("Latency (ms) mean=10.00 sum=20.01 (valid n=2)"), "bad G1 valid n:\n{txt}");
    assert!(txt.contains("Latency (ms) mean=20.01 sum=120.04 (valid n=6)"), "bad G2 valid n:\n{txt}");
    assert!(txt.contains("n=4 vs 7, unequal"), "missing unequal size note:\n{txt}");
    assert!(txt.contains("Latency (ms): G2 +10.00/rec [v=2/6]"), "missing valid n denominator in delta:\n{txt}");
}

#[test]
fn exact_multiword_umbrella_phrase_does_not_bypass_suppression() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let rows = [
        "2026-03-01 08:00 (UTC),alpha,alpha-fast,10,12,50,999",
        "2026-03-01 09:00 (UTC),alpha,alpha-fast,10,14,50,999",
        "2026-03-01 13:00 (UTC),alpha,alpha-slow,10,16,50,999",
        "2026-03-01 19:00 (UTC),alpha,alpha-slow,10,18,50,999",
        "2026-03-02 07:00 (UTC),beta,beta-fast,10,20,30,111",
        "2026-03-02 08:30 (UTC),beta,beta-fast,10,22,30,111",
        "2026-03-02 10:00 (UTC),beta,beta-fast,10,24,30,111",
        "2026-03-02 12:30 (UTC),beta,beta-slow,10,26,30,111",
        "2026-03-02 14:00 (UTC),beta,beta-slow,10,28,30,111",
        "2026-03-02 15:30 (UTC),beta,beta-slow,10,30,30,111",
        "2026-03-02 18:30 (UTC),beta,beta-slow,10,32,30,111",
        "2026-03-02 20:00 (UTC),beta,beta-slow,10,34,30,111",
        "2026-03-02 21:00 (UTC),beta,beta-slow,10,36,30,111",
    ];
    seed_table(&store, "ops_t5", INDEPENDENT_HDR, &rows);

    let query = "Compare \"alpha-fast/alpha-slow\" to \"beta-fast/beta-slow\". Compare cost per duration to total cost. Analyze total load (latency/cost) during morning, afternoon, or evening in UTC.";
    let txt = compile_agg(&cfg, "ops_t5", query);
    assert!(!txt.contains("Total Load"), "exact multiword umbrella bypassed suppression:\n{txt}");
    assert!(!txt.contains("999"), "Total Load value leaked:\n{txt}");
    assert!(txt.contains("Duration (min) mean=10.00 sum=40.00"), "Duration (min) evicted from Groups:\n{txt}");
    assert!(txt.contains("Latency (ms) mean="), "Latency missing:\n{txt}");
    assert!(txt.contains("Cost (USD) mean="), "Cost missing:\n{txt}");
}

#[test]
fn paren_without_head_word_does_not_boost_and_tight_budget_keeps_note() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Part A: headless parenthetical "(not duration)" must NOT boost Duration (min)
    // and evict bare requested Cost (USD), Latency (ms), or Total Load (limit=3 in Groups).
    let hdr_a = "Timestamp,Cohort,Cost (USD),Latency (ms),Total Load,Duration (min)";
    let rows_a = [
        "2026-03-01 09:00 (UTC),g-a,100,10,50,5",
        "2026-03-01 10:00 (UTC),g-a2,200,20,70,15",
        "2026-03-02 09:00 (UTC),g-b,300,30,90,25",
        "2026-03-02 10:00 (UTC),g-b2,400,40,110,35",
    ];
    seed_table(&store, "ops_t6a", hdr_a, &rows_a);

    let txt_a = compile_agg(
        &cfg,
        "ops_t6a",
        "Compare \"g-a/g-a2\" vs \"g-b/g-b2\" for cost, latency, and load. (not duration)",
    );
    assert!(txt_a.contains("Cost (USD) mean="), "Cost evicted:\n{txt_a}");
    assert!(txt_a.contains("Latency (ms) mean="), "Latency evicted:\n{txt_a}");
    assert!(txt_a.contains("Total Load mean="), "Total Load evicted by headless paren:\n{txt_a}");
    assert!(!txt_a.contains("Duration (min)"), "headless paren boosted Duration (min):\n{txt_a}");

    // Part B: under a tight budget sweep with ToD + incomplete numeric cells,
    // Highest sum: may be trimmed while Note: Incomplete numeric cells is NEVER dropped.
    let rows_b = [
        "2026-03-01 09:00 (UTC),north,10,20",
        "2026-03-01 10:00 (UTC),north,30,40",
        "2026-03-01 14:00 (UTC),south,50,bad",
        "2026-03-01 19:00 (UTC),south,70,",
    ];
    seed_table(&store, "ops_t6b", "Timestamp,Region,Cost (USD),Latency (ms)", &rows_b);

    let mut saw_trimmed_with_note = false;
    let mut saw_full = false;
    for budget in (300..=1600).step_by(10) {
        let req = CompileRequest {
            query: "Analyze total and average Cost (USD) and Latency (ms) sum during morning, afternoon, or evening in UTC.".to_string(),
            layer: Some("ops".to_string()),
            corpus: Some("ops_t6b".to_string()),
            token_budget: budget,
            max_core_block_tokens: Some(0),
            pack_format: PackFormat::Markdown,
            ..Default::default()
        };
        let resp = compiler::compile_context(&cfg, &req).unwrap();
        if let Some(agg) = resp.selected.iter().find(|it| it.kind == "computed_aggregate") {
            let t = &agg.text;
            assert!(
                t.contains("Note: Incomplete numeric cells"),
                "budget={budget} emitted aggregate without Note disclosure:\n{t}"
            );
            if t.contains("Highest mean:") && !t.contains("Highest sum:") {
                saw_trimmed_with_note = true;
            }
            if t.contains("Highest sum:") {
                saw_full = true;
            }
        }
    }
    assert!(saw_full, "expected full ToD block at larger budget");
    assert!(saw_trimmed_with_note, "expected trimmed Highest sum: window retaining Note disclosure");
}

#[test]
fn standalone_ratio_distinguishes_sum_over_sum_from_mean_of_ratios() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Ratios: 100/2=50, 200/4=50, 100/2=50, 100/2=50, 190/3=63.333...
    // total/total = 690/13 = 53.077 vs mean_of_ratios = (50*4 + 63.3333)/5 = 52.667
    let rows = [
        "2026-03-01 09:00 (UTC),svc,2,100",
        "2026-03-01 10:00 (UTC),svc,4,200",
        "2026-03-01 11:00 (UTC),svc,2,100",
        "2026-03-01 12:00 (UTC),svc,2,100",
        "2026-03-01 13:00 (UTC),svc,3,190",
    ];
    seed_table(&store, "ops_t7", "Timestamp,Service,Duration (hr),Cost (USD)", &rows);
    let txt = compile_agg(&cfg, "ops_t7", "What is the Cost (USD) per Duration (hr)?");
    assert!(txt.contains("total/total=53.077 (sum/sum)"), "missing sum/sum label:\n{txt}");
    assert!(txt.contains("mean_of_ratios=52.667 (avg/rec, valid n=5)"), "missing avg/rec label:\n{txt}");
    assert!(txt.contains("mean=per-rec, sum=total"), "missing scoped legend:\n{txt}");
}

#[test]
fn opp03_non_additive_avg_watts_excludes_bogus_sums_and_4col_tod_bloat_while_preserving_ratio_clarity() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let hdr = "Workout Timestamp,Cohort,Length (minutes),Calories Burned,Avg. Watts,Total Output";
    let rows = [
        "2026-03-01 07:30 (HST),Intense,20,100,60,95",
        "2026-03-01 08:30 (HST),Intense,20,96,58,91",
        "2026-03-02 14:00 (HST),Steady,40,150,56,105",
        "2026-03-02 15:00 (HST),Steady,30,140,54,101",
        "2026-03-03 19:00 (HST),Steady,35,145,55,103",
    ];
    seed_table(&store, "ops_opp03", hdr, &rows);

    let q = "Compare \"Intense/HIIT\" to \"Steady/Endurance\" rides. Compare calories burned per minute to total calories burned. Determine if cycling output (watts/calories) is generally higher during morning, afternoon, or evening workouts in HST.";
    let txt = compile_agg(&cfg, "ops_opp03", q);

    // 1. Umbrella `Total Output` suppressed (zero invalid Watts + Calories addition).
    assert!(!txt.contains("Total Output"), "Total Output must remain suppressed:\n{txt}");
    // 2. Non-additive `Avg. Watts` must emit `mean=` ONLY, never bogus `sum=`.
    assert!(txt.contains("Avg. Watts mean=59.00"), "missing G1 Avg. Watts mean:\n{txt}");
    assert!(!txt.contains("Avg. Watts mean=59.00 sum="), "Avg. Watts must not emit cross-ride sum:\n{txt}");
    // 3. Multi-metric ToD without sum intent must stay compact 2-metric mean-only (no 4-col bucket sum bloat).
    assert!(txt.contains("Time-of-day (Workout Timestamp in HST, n=5; mean=per-rec):"), "expected compact mean-only ToD:\n{txt}");
    assert!(!txt.contains("Highest sum:"), "must not emit bloated Highest sum on intensity ToD:\n{txt}");
    // 4. Unequal group delta explicitly warns sum diff reflects unequal n (preventing 'more calories on average' prose bug).
    assert!(txt.contains("sum diff 239.00 is total across n=2 vs 3, not avg"), "missing unequal-n sum-vs-avg guard:\n{txt}");
}
