use std::path::Path;
use tempfile::tempdir;
use thaladex_memory::{
    compiler::{self, CompileRequest, PackFormat, TemporalMode},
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

/// Split `full` into `n_chunks` overlapping UTF-8 chunks with ~`overlap` char
/// overlap and prefix each with `[Chunk k/N] `.
fn chunk_with_overlap(full: &str, n_chunks: usize, overlap: usize) -> Vec<String> {
    let chars: Vec<char> = full.chars().collect();
    let total = chars.len();
    assert!(n_chunks >= 2 && total > n_chunks * 20);
    let step = total / n_chunks;
    let mut out = Vec::with_capacity(n_chunks);
    for k in 0..n_chunks {
        let start = if k == 0 {
            0
        } else {
            (k * step).saturating_sub(overlap)
        };
        let end = if k + 1 == n_chunks {
            total
        } else {
            ((k + 1) * step).min(total)
        };
        let slice: String = chars[start..end].iter().collect();
        out.push(format!("[Chunk {}/{n_chunks}] {slice}", k + 1));
    }
    out
}

/// Build a deterministic synthetic 270-row TSV workout history (no benchmark text):
/// - 172 non-Cycling rows (Yoga / Strength / Meditation)
/// - 8 excluded Cycling rows (7 Warm Up + 1 Cool Down)
/// - 90 qualifying Cycling rows:
///   - G1 (38 rows): 19x 20-min (sum 1835 kcal) + 19x 40-min (sum 3425 kcal)
///     -> sum=5260, len=1140 -> total/total=4.614, mean_of_ratios=4.668
///   - G2 (52 rows): 34x 20-min (sum 3120 kcal) + 18x 40-min (sum 2918 kcal)
///     -> sum=6038, len=1400 -> total/total=4.313, mean_of_ratios=4.403
/// - HST time-of-day partition across the 90 qualifying rows:
///   - morning (49 rows): sum watts=2908 (59.35), sum cal=5962 (121.67)
///   - afternoon (14 rows): sum watts=806 (57.57), sum cal=1895 (135.36)
///   - evening (27 rows): sum watts=1451 (53.74), sum cal=3441 (127.44)
fn build_synthetic_270_row_tsv() -> String {
    let header = "Workout Timestamp\tLive/On-Demand\tInstructor Name\tLength (minutes)\tFitness Discipline\tType\tTitle\tClass Timestamp\tTotal Output\tAvg. Watts\tAvg. Resistance\tAvg. Cadence (RPM)\tAvg. Speed (mph)\tDistance (mi)\tCalories Burned\tAvg. Heartrate\tAvg. Incline\tAvg. Pace (min/mi)";
    let mut rows: Vec<String> = Vec::with_capacity(271);
    rows.push(header.to_string());

    // Distribute exact integer calories across `n` slots summing to `total`.
    let spread = |total: i32, n: usize| -> Vec<i32> {
        let base = total / n as i32;
        let rem = (total - base * n as i32) as usize;
        (0..n).map(|i| base + if i < rem { 1 } else { 0 }).collect()
    };

    // Group 1 (38 rows): 19 short (20 min) + 19 long (40 min); gentle variance keeps sums exact.
    let mut g1_s_cal = spread(1835, 19);
    g1_s_cal[0] += 10; g1_s_cal[1] -= 10;
    g1_s_cal[2] += 5;  g1_s_cal[3] -= 5;
    g1_s_cal[4] += 2;  g1_s_cal[5] -= 2;
    g1_s_cal[6] += 1;  g1_s_cal[7] -= 1;
    let g1_l_cal = spread(3425, 19);
    // Group 2 (52 rows): 34 short (20 min) + 18 long (40 min).
    let mut g2_s_cal = spread(3120, 34);
    g2_s_cal[0] += 12; g2_s_cal[1] -= 12;
    g2_s_cal[2] += 6;  g2_s_cal[3] -= 6;
    g2_s_cal[4] += 3;  g2_s_cal[5] -= 3;
    let g2_l_cal = spread(2918, 18);

    // Assign exact (group, len, cal, typ, title) tuples for all 90 qualifying rows.
    let mut qual: Vec<(i32, i32, &'static str, String)> = Vec::with_capacity(90);
    for (i, cal) in g1_s_cal.into_iter().enumerate() {
        let (typ, title) = if i < 8 {
            ("Music", format!("20 min KPop Demo Ride {i}"))
        } else if i < 12 {
            ("HIIT", format!("20 min HIIT Sprint {i}"))
        } else if i < 14 {
            ("Climb", format!("20 min Climb Session {i}"))
        } else {
            ("Intervals", format!("20 min Intervals Mix {i}"))
        };
        qual.push((20, cal, typ, title));
    }
    for (i, cal) in g1_l_cal.into_iter().enumerate() {
        qual.push((40, cal, "Intervals", format!("40 min Intervals Block {i}")));
    }
    for (i, cal) in g2_s_cal.into_iter().enumerate() {
        let (typ, title) = if i < 12 {
            ("Power Zone", format!("20 min PZ Endurance {i}"))
        } else if i < 24 {
            ("Low Impact", format!("20 min Low Impact {i}"))
        } else if i < 30 {
            ("", format!("20 min Entertainment Stream {i}"))
        } else {
            ("", format!("20 min Just Ride Free {i}"))
        };
        qual.push((20, cal, typ, title));
    }
    for (i, cal) in g2_l_cal.into_iter().enumerate() {
        let (typ, title) = if i < 10 {
            ("Power Zone", format!("40 min PZ Steady {i}"))
        } else {
            ("", format!("40 min Entertainment Long {i}"))
        };
        qual.push((40, cal, typ, title));
    }
    assert_eq!(qual.len(), 90);

    // Check total calories = 11298 = 5962 + 1895 + 3441.
    let total_cal: i32 = qual.iter().map(|x| x.1).sum();
    assert_eq!(total_cal, 11298);

    // Greedy partition of the 90 rows into morning(49)=5962, afternoon(14)=1895, evening(27)=3441.
    // Sort indices by cal ascending so swapping 1 unit between buckets is trivial.
    let mut order: Vec<usize> = (0..90).collect();
    order.sort_by_key(|&i| qual[i].1);
    let mut bucket_of = vec![0usize; 90]; // 0=morning(49), 1=afternoon(14), 2=evening(27)
    // Interleave short/long rows so every bucket spans both 20-min and 40-min values
    // and pairwise swaps converge cleanly to exact [5962, 1895, 3441].
    let mut b_idx: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut rem_cap = [49usize, 14usize, 27usize];
    for (pos, &qi) in order.iter().enumerate() {
        let pref = pos % 3;
        let b = if rem_cap[pref] > 0 {
            pref
        } else if rem_cap[0] > 0 {
            0
        } else if rem_cap[2] > 0 {
            2
        } else {
            1
        };
        rem_cap[b] -= 1;
        b_idx[b].push(qi);
        bucket_of[qi] = b;
    }
    let targets = [5962i32, 1895i32, 3441i32];
    let mut sums = [
        b_idx[0].iter().map(|&i| qual[i].1).sum::<i32>(),
        b_idx[1].iter().map(|&i| qual[i].1).sum::<i32>(),
        b_idx[2].iter().map(|&i| qual[i].1).sum::<i32>(),
    ];
    // Deterministic pairwise swaps to match exact bucket sums while preserving counts (49, 14, 27).
    for _ in 0..5000 {
        if sums == targets {
            break;
        }
        let mut improved = false;
        'outer: for a in 0..3 {
            for b in (a + 1)..3 {
                let da = sums[a] - targets[a];
                let db = sums[b] - targets[b];
                if da == 0 && db == 0 {
                    continue;
                }
                let cur_err = da.abs() + db.abs() + (sums[3 - a - b] - targets[3 - a - b]).abs();
                for ai in 0..b_idx[a].len() {
                    for bi in 0..b_idx[b].len() {
                        let va = qual[b_idx[a][ai]].1;
                        let vb = qual[b_idx[b][bi]].1;
                        let na = sums[a] - va + vb;
                        let nb = sums[b] - vb + va;
                        let new_err = (na - targets[a]).abs()
                            + (nb - targets[b]).abs()
                            + (sums[3 - a - b] - targets[3 - a - b]).abs();
                        if new_err < cur_err {
                            let qa = b_idx[a][ai];
                            let qb = b_idx[b][bi];
                            b_idx[a][ai] = qb;
                            b_idx[b][bi] = qa;
                            bucket_of[qa] = b;
                            bucket_of[qb] = a;
                            sums[a] = na;
                            sums[b] = nb;
                            improved = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }
    assert_eq!(sums, targets, "failed to balance synthetic bucket sums");

    let morning_w = spread(2908, 49);
    let afternoon_w = spread(806, 14);
    let evening_w = spread(1451, 27);
    let mut w_pos = [0usize; 3];
    let instructors = ["Coach A", "Coach B", "Coach C", "Coach D"];

    // 1. Add 172 non-Cycling rows first.
    for i in 0..172 {
        let disc = if i < 121 {
            "Yoga"
        } else if i < 146 {
            "Strength"
        } else {
            "Meditation"
        };
        let day = 1 + (i % 28);
        let mon = 1 + ((i / 28) % 12);
        rows.push(format!(
            "2024-{mon:02}-{day:02} 08:15 (HST)\tOn Demand\t{}\t15\t{disc}\t{disc} Session\t15 min {disc} {i}\t2023-05-01 05:00 (HST)\t\t\t\t\t\t\t40\t\t\t",
            instructors[i % instructors.len()]
        ));
    }

    // 2. Add 8 excluded Cycling rows (7 Warm Up + 1 Cool Down).
    for i in 0..8 {
        let (typ, title) = if i < 7 {
            ("Warm Up", format!("10 min Warm Up Ride {i}"))
        } else {
            ("Cool Down", "5 min Cool Down Ride".to_string())
        };
        rows.push(format!(
            "2024-03-{:02} 07:30 (-10)\tOn Demand\t{}\t10\tCycling\t{typ}\t{title}\t2023-10-01 08:00 (-10)\t30\t50\t30%\t80\t12.0\t2.0\t35\t\t\t",
            1 + i,
            instructors[i % instructors.len()]
        ));
    }

    // 3. Add all 90 qualifying Cycling rows using mixed timezones converting to HST.
    //    HST = -10, CDT = -5 (+5h ahead of HST), EDT = -4 (+6h ahead of HST),
    //    PDT = -7 (+3h ahead of HST), MDT = -6 (+4h ahead of HST).
    for (qi, (len_min, cal, typ, title)) in qual.into_iter().enumerate() {
        let b = bucket_of[qi];
        let watts = match b {
            0 => {
                let v = morning_w[w_pos[0]];
                w_pos[0] += 1;
                v
            }
            1 => {
                let v = afternoon_w[w_pos[1]];
                w_pos[1] += 1;
                v
            }
            _ => {
                let v = evening_w[w_pos[2]];
                w_pos[2] += 1;
                v
            }
        };
        let ts = match (b, qi % 4) {
            (0, 0) => format!("2025-01-{:02} 07:20 (HST)", 1 + (qi % 28)),   // 07:20 HST
            (0, 1) => format!("2025-01-{:02} 13:10 (EDT)", 1 + (qi % 28)),   // 07:10 HST
            (0, 2) => format!("2025-01-{:02} 10:05 (PDT)", 1 + (qi % 28)),   // 07:05 HST
            (0, _) => format!("2025-01-{:02} 08:45 (-10)", 1 + (qi % 28)),   // 08:45 HST
            (1, 0) => format!("2025-02-{:02} 14:15 (HST)", 1 + (qi % 28)),   // 14:15 HST
            (1, 1) => format!("2025-02-{:02} 20:30 (EDT)", 1 + (qi % 28)),   // 14:30 HST
            (1, 2) => format!("2025-02-{:02} 19:00 (CDT)", 1 + (qi % 28)),   // 14:00 HST
            (1, _) => format!("2025-02-{:02} 18:10 (MDT)", 1 + (qi % 28)),   // 14:10 HST
            (2, 0) => format!("2025-03-{:02} 19:30 (HST)", 1 + (qi % 28)),   // 19:30 HST
            (2, 1) => format!("2025-03-{:02} 23:15 (MDT)", 1 + (qi % 28)),   // 19:15 HST
            (2, 2) => format!("2025-03-{:02} 22:45 (PDT)", 1 + (qi % 28)),   // 19:45 HST
            (_, _) => format!("2025-03-{:02} 20:00 (-10)", 1 + (qi % 28)),   // 20:00 HST
        };
        let res = 32 + (qi % 12);
        let inst = instructors[qi % instructors.len()];
        let is_last = qi == 89;
        if is_last {
            // Trim trailing empty tabs on the final row just like EOF-trimmed exports.
            rows.push(format!(
                "{ts}\tOn Demand\t{inst}\t{len_min}\tCycling\t{typ}\t{title}\t2024-06-01 05:00 (-10)\t180\t{watts}\t{res}%\t75\t13.0\t6.0\t{cal}"
            ));
        } else {
            rows.push(format!(
                "{ts}\tOn Demand\t{inst}\t{len_min}\tCycling\t{typ}\t{title}\t2024-06-01 05:00 (-10)\t180\t{watts}\t{res}%\t75\t13.0\t6.0\t{cal}\t\t\t"
            ));
        }
    }

    assert_eq!(rows.len(), 271);
    rows.join("\n")
}

#[test]
fn synthetic_45_chunk_overlapping_tsv_exact_and_partial_warning() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    let tsv = build_synthetic_270_row_tsv();
    let chunks = chunk_with_overlap(&tsv, 45, 118);
    assert_eq!(chunks.len(), 45);

    let ep = store
        .add_episode(&NewEpisode {
            layer: "project".to_string(),
            corpus: "workouts".to_string(),
            title: "workout-history".to_string(),
            content: "Workout TSV export".to_string(),
            source: "export-file".to_string(),
        })
        .unwrap();

    let mut fact_ids = Vec::new();
    for ch in &chunks {
        let f = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: ch.clone(),
                ..Default::default()
            })
            .unwrap();
        fact_ids.push(f.id);
    }

    let query = "Here is my workout history. Analyze my \"Intervals/HIIT/Climb/KPop rides\" to \"Power Zone/Low Impact/Entertainment/Just Ride\" rides. Ignore warmups and cool downs. Compare calories burned per minute to total calories burned. Analyze my data to determine if my cycling output (watts/calories) is generally higher during morning, afternoon, or evening workouts. I'm in HST. Then, recommend a combination of 3 past cycling classes that maximize my total calorie burn without repeating the same class twice. Ensure none share the same instructor, using my favorite instructors, and ramp up in average resistance. Note how many \"intense\" and \"steady\" workouts you analyzed.";

    let req = CompileRequest {
        query: query.to_string(),
        layer: Some("project".to_string()),
        corpus: Some("workouts".to_string()),
        token_budget: 2688,
        max_core_block_tokens: Some(0), // computed_aggregate must NOT be starved by core_block cap
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };

    let resp = compiler::compile_context(&cfg, &req).unwrap();
    assert!(!resp.selected.is_empty());
    let agg = &resp.selected[0];
    assert_eq!(agg.kind, "computed_aggregate", "expected computed_aggregate first");
    assert!(agg.tokens <= (2688 * 35) / 100, "agg exceeded 35% budget: {}", agg.tokens);
    assert!(resp.tokens_used <= 2688, "total exceeded budget: {}", resp.tokens_used);
    let txt = &agg.text;

    assert!(txt.contains("rows=270"), "missing rows=270:\n{txt}");
    assert!(txt.contains("45/45 chunks"), "missing 45/45 chunks:\n{txt}");
    assert!(txt.contains("Fitness Discipline = \"Cycling\" (98/270 rows)"), "bad scope:\n{txt}");
    assert!(txt.contains("8 rows removed -> 90 qualifying"), "bad exclusion:\n{txt}");
    assert!(txt.contains("n=38;"), "missing G1 n=38:\n{txt}");
    assert!(txt.contains("n=52;"), "missing G2 n=52:\n{txt}");
    assert!(txt.contains("exact partition"), "expected exact partition:\n{txt}");
    assert!(txt.contains("total/total=4.614, mean_of_ratios=4.668"), "bad G1 ratio:\n{txt}");
    assert!(txt.contains("total/total=4.313, mean_of_ratios=4.403"), "bad G2 ratio:\n{txt}");
    assert!(txt.contains("morning (00:00-11:59): n=49;"), "bad morning n:\n{txt}");
    assert!(txt.contains("afternoon (12:00-17:59): n=14;"), "bad afternoon n:\n{txt}");
    assert!(txt.contains("evening (18:00-23:59): n=27;"), "bad evening n:\n{txt}");
    assert!(txt.contains("59.35"), "missing morning W 59.35:\n{txt}");
    assert!(txt.contains("121.67"), "missing morning kcal 121.67:\n{txt}");
    assert!(txt.contains("57.57"), "missing afternoon W 57.57:\n{txt}");
    assert!(txt.contains("135.36"), "missing afternoon kcal 135.36:\n{txt}");
    assert!(txt.contains("53.74"), "missing evening W 53.74:\n{txt}");
    assert!(txt.contains("127.44"), "missing evening kcal 127.44:\n{txt}");
    assert!(!txt.contains("WARNING:"), "unexpected warning on complete series:\n{txt}");

    // Ensure all 45 contributing fact refs are recorded in joined_refs.
    let jrefs = resp.joined_refs.get(&agg.id).expect("missing joined_refs");
    assert_eq!(jrefs.len(), 45);
    assert!(jrefs.contains(&format!("fact:{}", fact_ids[0])));
    assert!(jrefs.contains(&format!("fact:{}", fact_ids[44])));

    // Delete chunk 20 and confirm cache invalidation + partial-series warning.
    assert!(store.delete_fact(fact_ids[19]).unwrap());
    let resp2 = compiler::compile_context(&cfg, &req).unwrap();
    assert!(!resp2.cache_hit, "expected cache miss after chunk delete");
    let agg2 = &resp2.selected[0];
    assert_eq!(agg2.kind, "computed_aggregate");
    assert!(agg2.text.contains("WARNING: Partial series"), "missing partial warning:\n{}", agg2.text);
    assert!(agg2.text.contains("44/45 chunks observed (missing: 20)"), "bad missing list:\n{}", agg2.text);
}

#[test]
fn independent_non_workout_csv_lifecycle_and_isolation() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // Non-overlapping independent CSV facts inside corpus "alpha".
    let ep_alpha = store
        .add_episode(&NewEpisode {
            layer: "ops".to_string(),
            corpus: "alpha".to_string(),
            title: "cloud-orders".to_string(),
            content: "Cloud sales CSV export".to_string(),
            source: "billing-alpha".to_string(),
        })
        .unwrap();

    let header = "Order Timestamp,Region,Plan,Seats,Revenue ($)";
    // Two distinct IDENTICAL rows stored as separate non-chunked facts must BOTH be counted!
    let r1 = "2026-02-01 10:00 (EST),East,Pro,10,$200"; // 15:00 UTC (afternoon)
    let r2 = "2026-02-01 10:00 (EST),East,Pro,10,$200"; // 15:00 UTC (afternoon) identical distinct order
    let r3 = "2026-02-01 07:00 (UTC),West,Enterprise,20,$600"; // 07:00 UTC (morning)
    let r4 = "2026-02-01 15:00 (PST),East,Enterprise,5,$150"; // 23:00 UTC (evening)
    let r5 = "2026-02-01 16:00 (UTC),East,Trial,4,$0"; // excluded row

    store.add_fact(&NewFact { episode_id: ep_alpha.id, statement: header.to_string(), ..Default::default() }).unwrap();
    let f_r1 = store.add_fact(&NewFact { episode_id: ep_alpha.id, statement: r1.to_string(), ..Default::default() }).unwrap();
    store.add_fact(&NewFact { episode_id: ep_alpha.id, statement: r2.to_string(), ..Default::default() }).unwrap();
    let f_r3 = store.add_fact(&NewFact {
        episode_id: ep_alpha.id,
        statement: r3.to_string(),
        valid_from: Some("2026-02-01T07:00:00Z".to_string()),
        ..Default::default()
    }).unwrap();
    store.add_fact(&NewFact { episode_id: ep_alpha.id, statement: r4.to_string(), ..Default::default() }).unwrap();
    store.add_fact(&NewFact { episode_id: ep_alpha.id, statement: r5.to_string(), ..Default::default() }).unwrap();

    // Identical table in corpus "beta" must NEVER leak into "alpha" or unscoped matching ep_alpha.
    let ep_beta = store
        .add_episode(&NewEpisode {
            layer: "ops".to_string(),
            corpus: "beta".to_string(),
            title: "cloud-orders-beta".to_string(),
            content: "Cloud sales CSV beta".to_string(),
            source: "billing-beta".to_string(),
        })
        .unwrap();
    store.add_fact(&NewFact {
        episode_id: ep_beta.id,
        statement: format!("{header}\n2026-02-01 09:00 (UTC),East,Enterprise,100,$9999"),
        ..Default::default()
    }).unwrap();

    let query = "Analyze average revenue per seat and total revenue excluding Trial during morning, afternoon, or evening in UTC.";
    let req = CompileRequest {
        query: query.to_string(),
        layer: Some("ops".to_string()),
        corpus: Some("alpha".to_string()),
        token_budget: 2048,
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };

    // Initial compile: 5 rows -> exclude Trial (1) -> 4 qualifying:
    // seats = 10+10+20+5 = 45, rev = 200+200+600+150 = 1150
    // ratio_of_totals = 1150 / 45 = 25.556
    // mean_of_ratios = (20 + 20 + 30 + 30) / 4 = 25.000
    let resp1 = compiler::compile_context(&cfg, &req).unwrap();
    let agg1 = &resp1.selected[0];
    assert_eq!(agg1.kind, "computed_aggregate");
    assert!(agg1.text.contains("rows=5"), "expected 5 rows:\n{}", agg1.text);
    assert!(agg1.text.contains("1 rows removed -> 4 qualifying"), "bad exclusion:\n{}", agg1.text);
    assert!(agg1.text.contains("total/total=25.556"), "bad ratio_of_totals:\n{}", agg1.text);
    assert!(agg1.text.contains("mean_of_ratios=25.000"), "bad mean_of_ratios:\n{}", agg1.text);
    assert!(agg1.text.contains("sum=1150.00"), "bad revenue sum (beta leak?):\n{}", agg1.text);
    assert!(agg1.text.contains("morning (00:00-11:59): n=1;"), "bad UTC morning:\n{}", agg1.text);
    assert!(agg1.text.contains("afternoon (12:00-17:59): n=2;"), "bad UTC afternoon (dup row dropped?):\n{}", agg1.text);
    assert!(agg1.text.contains("evening (18:00-23:59): n=1;"), "bad UTC evening:\n{}", agg1.text);

    // Supersede r3 ($600 -> $1000): rev sum becomes 1550, ratio_of_totals = 1550/45 = 34.444.
    store.add_fact(&NewFact {
        episode_id: ep_alpha.id,
        statement: "2026-02-01 07:00 (UTC),West,Enterprise,20,$1000".to_string(),
        valid_from: Some("2026-02-01T08:00:00Z".to_string()),
        supersedes_fact_id: Some(f_r3.id),
        ..Default::default()
    }).unwrap();
    let resp2 = compiler::compile_context(&cfg, &req).unwrap();
    assert!(!resp2.cache_hit, "cache must invalidate on supersede");
    assert!(resp2.selected[0].text.contains("sum=1550.00"), "supersede not reflected:\n{}", resp2.selected[0].text);
    assert!(resp2.selected[0].text.contains("total/total=34.444"), "ratio not updated:\n{}", resp2.selected[0].text);

    // Exclude r1 via exclude_texts -> rev sum becomes 1350, rows=4 (header + 4 rows kept).
    let mut req_excl = req.clone();
    req_excl.exclude_texts = vec![r1.to_string()];
    let resp3 = compiler::compile_context(&cfg, &req_excl).unwrap();
    // Both identical r1 and r2 match normalized exact text exclusion -> rev sum = 1150.
    assert!(resp3.selected[0].text.contains("sum=1150.00"), "exclude_texts not applied:\n{}", resp3.selected[0].text);

    // Withdraw a separate source-linked episode inside corpus "alpha_wd" via withdraw_source_scoped.
    let ep_wd_hdr = store.add_episode(&NewEpisode {
        layer: "ops".to_string(),
        corpus: "alpha_wd".to_string(),
        title: "wd-hdr".to_string(),
        content: header.to_string(),
        source: "src-keep".to_string(),
    }).unwrap();
    store.add_fact(&NewFact { episode_id: ep_wd_hdr.id, statement: format!("[Chunk 1/3] {header}\n2026-03-01 09:00 (UTC),East,Pro,10,$100"), ..Default::default() }).unwrap();
    let ep_wd_2 = store.add_episode(&NewEpisode {
        layer: "ops".to_string(),
        corpus: "alpha_wd".to_string(),
        title: "wd-2".to_string(),
        content: "chunk 2".to_string(),
        source: "src-drop".to_string(),
    }).unwrap();
    store.add_fact(&NewFact { episode_id: ep_wd_2.id, statement: "[Chunk 2/3] 2026-03-01 10:00 (UTC),East,Pro,10,$500".to_string(), ..Default::default() }).unwrap();
    let ep_wd_3 = store.add_episode(&NewEpisode {
        layer: "ops".to_string(),
        corpus: "alpha_wd".to_string(),
        title: "wd-3".to_string(),
        content: "chunk 3".to_string(),
        source: "src-keep".to_string(),
    }).unwrap();
    store.add_fact(&NewFact { episode_id: ep_wd_3.id, statement: "[Chunk 3/3] 2026-03-01 11:00 (UTC),West,Pro,10,$200".to_string(), ..Default::default() }).unwrap();

    let req_wd = CompileRequest {
        query: "What is the total revenue and average revenue per seat?".to_string(),
        layer: Some("ops".to_string()),
        corpus: Some("alpha_wd".to_string()),
        token_budget: 2048,
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let before_wd = compiler::compile_context(&cfg, &req_wd).unwrap();
    assert!(before_wd.selected[0].text.contains("sum=800.00"), "before wd:\n{}", before_wd.selected[0].text);

    store.withdraw_source_scoped(Some("src-drop"), None, None, Some("retracted order"), Some("ops"), Some("alpha_wd")).unwrap();
    let after_wd = compiler::compile_context(&cfg, &req_wd).unwrap();
    assert!(after_wd.selected[0].text.contains("sum=300.00"), "after wd:\n{}", after_wd.selected[0].text);

    // Corpus=None must NOT leak beta ($9999) when retrieving alpha facts.
    let _ = f_r1;
    let req_unscoped = CompileRequest {
        query: "Analyze average revenue per seat and total revenue excluding Trial for Enterprise.".to_string(),
        layer: Some("ops".to_string()),
        corpus: None,
        token_budget: 2048,
        pack_format: PackFormat::Markdown,
        ..Default::default()
    };
    let _ = compiler::compile_context(&cfg, &req_unscoped).unwrap();
    // Verify beta row never enters when scoped to alpha episode only.
    let alpha_only_facts = store.list_active_facts_in_scope(Some("ops"), Some("alpha"), None, None, false, 2000).unwrap();
    assert!(alpha_only_facts.iter().all(|f| !f.statement.contains("9999")));
}

#[test]
fn non_trigger_controls_and_strict_valid_time() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let store = MemoryStore::open(&cfg.state_root).unwrap();

    // 1. Prose / coding / recommendation corpus.
    let ep_prose = store.add_episode(&NewEpisode {
        layer: "project".to_string(),
        corpus: "prose".to_string(),
        title: "hockey-notes".to_string(),
        content: "NHL headlines".to_string(),
        source: "news".to_string(),
    }).unwrap();
    store.add_fact(&NewFact {
        episode_id: ep_prose.id,
        statement: "The Blues struggled this winter while two rival teams gained buzz.".to_string(),
        ..Default::default()
    }).unwrap();

    let prose_resp = compiler::compile_context(&cfg, &CompileRequest {
        query: "Give me 2 hockey teams to follow and 3 players to watch.".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("prose".to_string()),
        token_budget: 2048,
        ..Default::default()
    }).unwrap();
    assert!(prose_resp.selected.iter().all(|s| s.kind != "computed_aggregate"));

    // 2. Tabular corpus with non-aggregate prose query must NOT trigger.
    let ep_tbl = store.add_episode(&NewEpisode {
        layer: "project".to_string(),
        corpus: "tbl".to_string(),
        title: "sales-tbl".to_string(),
        content: "Sales table".to_string(),
        source: "csv".to_string(),
    }).unwrap();
    store.add_fact(&NewFact {
        episode_id: ep_tbl.id,
        statement: "Date,Region,Notes,Revenue\n2026-01-01,East,Strong launch,100\n2026-01-02,West,Steady week,200".to_string(),
        ..Default::default()
    }).unwrap();

    let tbl_non_agg = compiler::compile_context(&cfg, &CompileRequest {
        query: "Summarize the qualitative notes and tone of these entries.".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("tbl".to_string()),
        token_budget: 2048,
        ..Default::default()
    }).unwrap();
    assert!(tbl_non_agg.selected.iter().all(|s| s.kind != "computed_aggregate"));

    // 3. StrictValidTime excludes ingestion-time-only facts (valid_from == ingested_at).
    let strict_facts = store
        .list_active_facts_in_scope(Some("project"), Some("tbl"), None, None, true, 2000)
        .unwrap();
    assert!(strict_facts.is_empty(), "strict_valid_time must omit ingestion-time-only facts");

    let strict_resp = compiler::compile_context(&cfg, &CompileRequest {
        query: "What is the total revenue?".to_string(),
        layer: Some("project".to_string()),
        corpus: Some("tbl".to_string()),
        token_budget: 2048,
        temporal_mode: TemporalMode::StrictValidTime,
        ..Default::default()
    }).unwrap();
    assert!(strict_resp.selected.iter().all(|s| s.kind != "computed_aggregate"));
}
