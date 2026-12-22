//! Owner A tests: schema-compatible table identity, strict citations,
//! ambiguous headerless exclusion, tie fail-closed, and distinct session menu.

use std::collections::HashSet;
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

fn agg_refs(resp: &compiler::CompileResponse) -> Vec<String> {
    resp.joined_refs
        .iter()
        .find(|(k, _)| k.starts_with("aggregate:"))
        .map(|(_, v)| v.clone())
        .unwrap_or_default()
}

const HDR_A: &str = "Host,Region,Service,Hours,Cost (USD),Notes";
const HDR_B: &str = "Patient,Ward,Drug,Days,Dose (mg),Notes";

fn table_a() -> String {
    format!(
        "{HDR_A}\nsrv-a1,us-east,Compute,2,100,ok\nsrv-a2,us-east,Compute,3,150,ok\nsrv-a3,us-west,Compute,4,200,ok"
    )
}

fn table_b() -> String {
    format!(
        "{HDR_B}\npat-b1,icu,DrugX,2,10,ok\npat-b2,icu,DrugX,3,20,ok\npat-b3,er,DrugY,4,30,ok"
    )
}

#[test]
fn mixed_equal_width_tables_both_orders_isolate_table_a_and_citations() {
    for reverse in [false, true] {
        let dir = tempdir().unwrap();
        let cfg = test_config(dir.path());
        let store = MemoryStore::open(&cfg.state_root).unwrap();

        let (fa, fb) = if !reverse {
            let ea = ep(&store, "ops", "mixed", "server-cost-usd", "billing");
            let fa = fact(&store, ea, &table_a());
            let eb = ep(&store, "ops", "mixed", "patient-dose-mg", "clinical");
            let fb = fact(&store, eb, &table_b());
            (fa, fb)
        } else {
            let eb = ep(&store, "ops", "mixed", "patient-dose-mg", "clinical");
            let fb = fact(&store, eb, &table_b());
            let ea = ep(&store, "ops", "mixed", "server-cost-usd", "billing");
            let fa = fact(&store, ea, &table_a());
            (fa, fb)
        };

        let req = CompileRequest {
            query: "Calculate the total Cost (USD) and the average Cost (USD).".to_string(),
            layer: Some("ops".to_string()),
            corpus: Some("mixed".to_string()),
            token_budget: 4096,
            pack_format: PackFormat::Markdown,
            ..Default::default()
        };
        let resp = compiler::compile_context(&cfg, &req).unwrap();
        let txt = agg_of(&resp).expect("expected aggregate");
        assert!(txt.contains("rows=3"), "reverse={reverse}: bad rows:\n{txt}");
        assert!(txt.contains("sum=450.00"), "reverse={reverse}: bad sum:\n{txt}");
        assert!(txt.contains("mean=150.00"), "reverse={reverse}: bad mean:\n{txt}");
        assert!(!txt.contains("510.00"), "reverse={reverse}: leaked sum 510:\n{txt}");
        assert!(!txt.contains("Patient"), "reverse={reverse}: leaked Patient:\n{txt}");
        assert!(!txt.contains("Dose"), "reverse={reverse}: leaked Dose:\n{txt}");
        assert!(!txt.contains("WARNING:"), "reverse={reverse}: unexpected warning:\n{txt}");
        let refs = agg_refs(&resp);
        assert_eq!(refs, vec![format!("fact:{fa}")], "reverse={reverse}: wrong refs");
        assert!(!refs.contains(&format!("fact:{fb}")));

        // Scoped query ("for Compute") must still report rows=3 and 3/3.
        let req_scoped = CompileRequest {
            query: "Calculate the total Cost (USD) and the average Cost (USD) for Compute.".to_string(),
            layer: Some("ops".to_string()),
            corpus: Some("mixed".to_string()),
            token_budget: 4096,
            pack_format: PackFormat::Markdown,
            ..Default::default()
        };
        let resp_s = compiler::compile_context(&cfg, &req_scoped).unwrap();
        let txt_s = agg_of(&resp_s).expect("expected scoped aggregate");
        assert!(txt_s.contains("rows=3"), "reverse={reverse}: bad scoped rows:\n{txt_s}");
        assert!(txt_s.contains("Scoped totals/means (n=3)") && !txt_s.contains("/7"), "reverse={reverse}: bad scoped n:\n{txt_s}");
        assert!(txt_s.contains("sum=450.00"), "reverse={reverse}: bad scoped sum:\n{txt_s}");
        assert_eq!(agg_refs(&resp_s), vec![format!("fact:{fa}")]);
    }
}

#[test]
fn ambiguous_headerless_episode_is_excluded_when_two_equal_width_schemas_exist() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ea = ep(&store, "ops", "mixed", "server-cost-usd", "billing");
    let fa = fact(&store, ea, &table_a());
    let eb = ep(&store, "ops", "mixed", "patient-dose-mg", "clinical");
    let fb = fact(&store, eb, &table_b());
    let eu = ep(&store, "ops", "mixed", "unknown-extra", "misc");
    let fu = fact(&store, eu, "extra-1,zone,ItemX,5,999,ok");

    let req = CompileRequest {
        query: "Calculate the total Cost (USD) and the average Cost (USD).".to_string(),
        layer: Some("ops".to_string()),
        corpus: Some("mixed".to_string()),
        token_budget: 4096,
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    let txt = agg_of(&resp).expect("expected aggregate");
    assert!(txt.contains("rows=3"), "ambiguous headerless row leaked:\n{txt}");
    assert!(txt.contains("sum=450.00"), "ambiguous cost leaked:\n{txt}");
    assert!(txt.contains("mean=150.00"), "ambiguous mean leaked:\n{txt}");
    assert!(!txt.contains("WARNING:"), "unexpected warning:\n{txt}");
    let refs = agg_refs(&resp);
    assert_eq!(refs, vec![format!("fact:{fa}")]);
    assert!(!refs.contains(&format!("fact:{fb}")));
    assert!(!refs.contains(&format!("fact:{fu}")));
}

#[test]
fn unique_compatible_headed_and_headerless_episodes_merge_and_skip_dup_headers() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let e1 = ep(&store, "ops", "cloud", "part-1", "billing");
    let f1 = fact(&store, e1, &format!("{HDR_A}\nsrv-1,us-east,Compute,2,100,ok"));
    let e2 = ep(&store, "ops", "cloud", "part-2-headerless", "billing");
    let f2 = fact(&store, e2, "srv-2,us-east,Compute,3,150,ok");
    let e3 = ep(&store, "ops", "cloud", "part-3-dup-header", "billing");
    let f3 = fact(&store, e3, &format!("{HDR_A}\nsrv-3,us-west,Compute,4,200,ok"));

    let req = CompileRequest {
        query: "Calculate the total Cost (USD) and the average Cost (USD).".to_string(),
        layer: Some("ops".to_string()),
        corpus: Some("cloud".to_string()),
        token_budget: 4096,
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    let txt = agg_of(&resp).expect("expected aggregate");
    assert!(txt.contains("rows=3"), "dup header or merge error:\n{txt}");
    assert!(txt.contains("sum=450.00"), "sum mismatch:\n{txt}");
    assert!(txt.contains("mean=150.00"), "mean mismatch:\n{txt}");
    let refs: HashSet<String> = agg_refs(&resp).into_iter().collect();
    let expected: HashSet<String> = [f1, f2, f3].into_iter().map(|i| format!("fact:{i}")).collect();
    assert_eq!(refs, expected);
}

#[test]
fn ambiguous_query_tying_incompatible_tables_fails_closed() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let ea = ep(&store, "ops", "mixed", "server-cost-usd", "billing");
    fact(&store, ea, &table_a());
    let eb = ep(&store, "ops", "mixed", "patient-dose-mg", "clinical");
    fact(&store, eb, &table_b());

    for query in [
        "Calculate the total Cost (USD) and the average Dose (mg).",
        "Calculate the total Notes.",
        "Calculate the total Widgets.",
    ] {
        let req = CompileRequest {
            query: query.to_string(),
            layer: Some("ops".to_string()),
            corpus: Some("mixed".to_string()),
            token_budget: 4096,
            pack_format: PackFormat::Markdown,
            ..Default::default()
        };
        let resp = compiler::compile_context(&cfg, &req).unwrap();
        assert!(
            agg_of(&resp).is_none(),
            "expected fail-closed None for query={query:?}, got:\n{:?}",
            agg_of(&resp)
        );
    }
}

#[test]
fn distinct_sessions_same_title_retained_and_feasible_subset_present() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let header = "Session Date\tSpeaker\tLength (minutes)\tTrack\tTitle\tRelease Timestamp\tPoints\tIntensity (%)";
    let rows = [
        // Top 3 share the EXACT same Title but have different Speaker + Release Timestamp + Points!
        "2026-02-24 10:00 (UTC)\tAlice\t60\tCore\t60 min Deep Dive Session\t2025-04-19 08:00 (UTC)\t304\t35%",
        "2025-12-09 09:00 (UTC)\tBob\t60\tCore\t60 min Deep Dive Session\t2025-10-14 08:00 (UTC)\t282\t33%",
        "2026-01-11 11:00 (UTC)\tCarol\t60\tCore\t60 min Deep Dive Session\t2025-11-13 08:00 (UTC)\t275\t30%",
        // Extra duplicates for frequency so Alice/Bob/Carol/Dave are top entities.
        "2026-01-12 10:00 (UTC)\tAlice\t10\tCore\tExtra 10: Quick Lab\t2023-09-25 08:00 (UTC)\t44\t28%",
        "2026-01-13 10:00 (UTC)\tBob\t45\tCore\t45 min Systems Lab\t2025-11-21 08:00 (UTC)\t212\t33%",
        "2026-01-14 10:00 (UTC)\tCarol\t10\tCore\tExtra 10: Quick Lab\t2024-01-29 08:00 (UTC)\t57\t37%",
        "2026-01-15 10:00 (UTC)\tDave\t30\tCore\t30 min Sprint Lab\t2024-02-27 08:00 (UTC)\t138\t42%",
        "2026-01-16 10:00 (UTC)\tDave\t20\tCore\t20 min Fast Lab\t2025-10-03 08:00 (UTC)\t115\t38%",
        "2026-01-17 10:00 (UTC)\tDave\t15\tCore\t15 min Focus Lab\t2024-04-02 08:00 (UTC)\t77\t35%",
    ];
    let e = ep(&store, "project", "workshops", "workshop-log", "csv");
    fact(&store, e, &format!("{header}\n{}", rows.join("\n")));

    let req = CompileRequest {
        query: "Here is my session history. Calculate average Points for Core. Assuming I only have 90 minutes, recommend a combination of 3 past sessions that maximize my total Points without repeating the same session twice. Ensure none of the sessions share the same speaker, using my favorite speakers, in an order that ramps up in Intensity.".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("workshops".to_string()),
        token_budget: 2688,
        max_core_block_tokens: Some(0),
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let resp = compiler::compile_context(&cfg, &req).unwrap();
    let txt = agg_of(&resp).expect("expected aggregate");

    // Both Alice (304, 2025-04-19) and Bob (282, 2025-10-14) with identical title must survive.
    assert!(txt.contains("Alice") && txt.contains("304") && txt.contains("2025-04-19"), "missing Alice 304:\n{txt}");
    assert!(txt.contains("Bob") && txt.contains("282") && txt.contains("2025-10-14"), "missing Bob 282:\n{txt}");
    assert!(txt.contains("Carol") && txt.contains("275") && txt.contains("2025-11-13"), "missing Carol 275:\n{txt}");

    // Verify a valid 3-speaker, <= 90 min, strictly distinct Intensity subset exists in menu.
    let mut parsed: Vec<(String, f64, f64, f64)> = Vec::new();
    let mut in_menu = false;
    for line in txt.lines() {
        if line.starts_with("Top distinct rows by ") {
            in_menu = true;
            continue;
        }
        if in_menu && line.starts_with("- ") {
            let parts: Vec<&str> = line[2..].split(" | ").collect();
            let speaker = parts[0].to_string();
            let mut pts = 0.0;
            let mut dur = 0.0;
            let mut inten = 0.0;
            for p in &parts[2..] {
                if let Some(v) = p.strip_prefix("Points=") {
                    pts = v.parse().unwrap();
                } else if let Some(v) = p.strip_prefix("Length=") {
                    dur = v.parse().unwrap();
                } else if let Some(v) = p.strip_prefix("Intensity=") {
                    inten = v.trim_end_matches('%').parse().unwrap();
                }
            }
            parsed.push((speaker, pts, dur, inten));
        }
    }
    let mut found = false;
    for i in 0..parsed.len() {
        for j in (i + 1)..parsed.len() {
            for k in (j + 1)..parsed.len() {
                let (s1, _, d1, r1) = &parsed[i];
                let (s2, _, d2, r2) = &parsed[j];
                let (s3, _, d3, r3) = &parsed[k];
                if s1 != s2 && s1 != s3 && s2 != s3 && (d1 + d2 + d3) <= 90.0 && r1 != r2 && r1 != r3 && r2 != r3 {
                    found = true;
                }
            }
        }
    }
    assert!(found, "no feasible 3-speaker <=90 min ramping subset in menu:\n{txt}");
}
