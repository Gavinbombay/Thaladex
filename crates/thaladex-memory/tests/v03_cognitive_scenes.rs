#![forbid(unsafe_code)]

use serde_json::{Value, json};
use std::{fs, net::TcpListener, thread, time::Duration};
use tempfile::TempDir;
use thaladex_memory::{
    config::Config,
    http, index, mcp,
    memory::{MemoryStore, NewEpisode, NewFact, is_redaction_blocked},
    scenes::{
        self, DEFAULT_TEMPORAL_WINDOW_SECS, NewForesightState, RecordTrajectoryRequest,
    },
};

fn spawn_server() -> (TempDir, Config, String) {
    let dir = TempDir::new().unwrap();
    let vault = dir.path().join("vault");
    let state = dir.path().join("state");
    fs::create_dir_all(&vault).unwrap();
    fs::create_dir_all(&state).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let cfg = Config {
        vault_root: vault,
        state_root: state,
        endpoints: vec![],
        bind: addr,
        ..Config::default()
    };
    index::build(&cfg).unwrap();
    let serve_cfg = cfg.clone();
    thread::spawn(move || {
        let _ = http::serve(serve_cfg);
    });
    let base = format!("http://{addr}");
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();
    for _ in 0..60 {
        if client.get(format!("{base}/health")).send().is_ok() {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    (dir, cfg, base)
}

fn mcp_call(cfg: &Config, name: &str, arguments: Value) -> (bool, Value) {
    let resp = mcp::dispatch(
        cfg,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments
            }
        }),
    )
    .expect("mcp response");
    let result = &resp["result"];
    let is_error = result["isError"].as_bool().unwrap_or(false);
    let text = result["content"][0]["text"].as_str().unwrap_or("");
    let parsed = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()));
    (is_error, parsed)
}

#[test]
fn scene_clustering_groups_threads_respects_time_window_and_replaces_stale() {
    let tmp = TempDir::new().unwrap();
    let store = MemoryStore::open(tmp.path()).unwrap();

    // Thread A: Echo GPU tuning across 2 days (Oct 1 - Oct 2, 2023)
    let ep_a1 = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "homelab".into(),
            title: "Echo GPU power tuning".into(),
            content: "Applied gpu_tune power cap on Echo RTX 3060 to 130W.".into(),
            source: "test".into(),
        })
        .unwrap();
    let f_a1 = store
        .add_fact(&NewFact {
            episode_id: ep_a1.id,
            statement: "Echo power cap is 130W.".into(),
            valid_from: Some("2023-10-01T10:00:00Z".into()),
            subject: Some("Echo".into()),
            predicate: Some("power_cap".into()),
            object: Some("130W".into()),
            ..Default::default()
        })
        .unwrap();

    let ep_a2 = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "homelab".into(),
            title: "Echo fan floor adjustment".into(),
            content: "Raised Echo RTX 3060 fan floor to 44 percent for stability.".into(),
            source: "test".into(),
        })
        .unwrap();
    let f_a2 = store
        .add_fact(&NewFact {
            episode_id: ep_a2.id,
            statement: "Echo fan floor is 44 percent.".into(),
            valid_from: Some("2023-10-02T15:30:00Z".into()),
            subject: Some("Echo".into()),
            predicate: Some("fan_floor".into()),
            object: Some("44 percent".into()),
            ..Default::default()
        })
        .unwrap();

    // Superseded fact should NOT appear in active scenes.
    let _f_superseded = store
        .add_fact(&NewFact {
            episode_id: ep_a1.id,
            statement: "Echo fan floor was 20 percent.".into(),
            status: "superseded".into(),
            valid_from: Some("2023-09-01T00:00:00Z".into()),
            ..Default::default()
        })
        .unwrap();

    // Thread B: Beacon TLS setup across 3 days (Oct 1 - Oct 3, 2023)
    let ep_b1 = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "homelab".into(),
            title: "Beacon ACME TLS setup".into(),
            content: "Configured Beacon reverse proxy TLS for thaladex.app.".into(),
            source: "test".into(),
        })
        .unwrap();
    let f_b1 = store
        .add_fact(&NewFact {
            episode_id: ep_b1.id,
            statement: "Beacon serves TLS on port 443 for thaladex.app.".into(),
            valid_from: Some("2023-10-01T12:00:00Z".into()),
            subject: Some("Beacon".into()),
            predicate: Some("serves_tls".into()),
            object: Some("thaladex.app".into()),
            ..Default::default()
        })
        .unwrap();

    let ep_b2 = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "homelab".into(),
            title: "Beacon certificate renewal check".into(),
            content: "Verified Beacon ACME renewal timer for thaladex.app.".into(),
            source: "test".into(),
        })
        .unwrap();
    let f_b2 = store
        .add_fact(&NewFact {
            episode_id: ep_b2.id,
            statement: "Beacon renews thaladex.app certificates automatically.".into(),
            valid_from: Some("2023-10-03T09:00:00Z".into()),
            subject: Some("Beacon".into()),
            predicate: Some("renews".into()),
            object: Some("thaladex.app".into()),
            ..Default::default()
        })
        .unwrap();

    // Thread C: Echo again, but 90 days later (outside 14-day temporal proximity window!)
    let ep_c1 = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "homelab".into(),
            title: "Echo CUDA driver migration".into(),
            content: "Migrated Echo RTX 3060 to fresh CUDA driver branch.".into(),
            source: "test".into(),
        })
        .unwrap();
    let _f_c1 = store
        .add_fact(&NewFact {
            episode_id: ep_c1.id,
            statement: "Echo runs CUDA driver 595.".into(),
            valid_from: Some("2024-01-15T08:00:00Z".into()),
            subject: Some("Echo".into()),
            predicate: Some("cuda_driver".into()),
            object: Some("595".into()),
            ..Default::default()
        })
        .unwrap();

    let report = scenes::rebuild_scenes(
        store.connection(),
        Some("homelab"),
        DEFAULT_TEMPORAL_WINDOW_SECS,
    )
    .unwrap();
    assert_eq!(report.corpora_processed, 1);
    assert_eq!(report.scenes_rebuilt, 3);
    assert_eq!(report.total_members, 9); // 4 eligible parents + 5 active facts

    // Verify Echo Oct scene omits the raw parent with a superseded child and exact time span
    let echo_oct = report
        .scenes
        .iter()
        .find(|s| {
            s.centroid_entities.iter().any(|e| e == "echo")
                && s.start_at.starts_with("2023-10-01T10:00:00")
        })
        .expect("Echo October scene");
    assert_eq!(echo_oct.member_count, 3);
    assert!(!echo_oct.members.iter().any(|m| m.record_kind=="episode" && m.record_id==ep_a1.id));
    assert!(echo_oct.end_at.starts_with("2023-10-02T15:30:00"));
    assert!(echo_oct
        .members
        .iter()
        .any(|m| m.record_kind == "fact" && m.record_id == f_a1.id));
    assert!(echo_oct
        .members
        .iter()
        .any(|m| m.record_kind == "fact" && m.record_id == f_a2.id));

    // Verify Beacon Oct scene has 4 members (ep_b1, ep_b2, f_b1, f_b2) and exact time span
    let beacon_oct = report
        .scenes
        .iter()
        .find(|s| s.centroid_entities.iter().any(|e| e == "beacon"))
        .expect("Beacon October scene");
    assert_eq!(beacon_oct.member_count, 4);
    assert!(beacon_oct.start_at.starts_with("2023-10-01T12:00:00"));
    assert!(beacon_oct.end_at.starts_with("2023-10-03T09:00:00"));
    assert!(beacon_oct
        .members
        .iter()
        .any(|m| m.record_kind == "fact" && m.record_id == f_b1.id));
    assert!(beacon_oct
        .members
        .iter()
        .any(|m| m.record_kind == "fact" && m.record_id == f_b2.id));

    // Verify Echo Jan 2024 scene is separate with 2 members
    let echo_jan = report
        .scenes
        .iter()
        .find(|s| s.start_at.starts_with("2024-01-15T08:00:00"))
        .expect("Echo January scene");
    assert_eq!(echo_jan.member_count, 2);

    // Rebuilding again replaces stale scenes transactionally without duplicating rows
    let report2 = scenes::rebuild_scenes(
        store.connection(),
        Some("homelab"),
        DEFAULT_TEMPORAL_WINDOW_SECS,
    )
    .unwrap();
    assert_eq!(report2.scenes_rebuilt, 3);
    let listed = scenes::list_scenes(store.connection(), Some("homelab"), 20).unwrap();
    assert_eq!(listed.len(), 3);

    // Schema helper is strictly idempotent across reopen
    scenes::ensure_scenes_schema(store.connection()).unwrap();
    drop(store);
    let reopened = MemoryStore::open(tmp.path()).unwrap();
    assert_eq!(
        scenes::list_scenes(reopened.connection(), Some("homelab"), 20)
            .unwrap()
            .len(),
        3
    );
}

#[test]
fn foresight_crud_secret_redaction_proactive_matching_expiration_and_resolution() {
    let tmp = TempDir::new().unwrap();
    let store = MemoryStore::open(tmp.path()).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "ops".into(),
            title: "Cert planning".into(),
            content: "Tracking certificate renewal deadlines.".into(),
            source: "test".into(),
        })
        .unwrap();

    // 1. Secret redaction rejects secrets in title, description, trigger_entities, and corpus
    let fake_sk = format!("{}{}", "sk-", "1234567890abcdefghijklmnop");
    let err_title = scenes::add_foresight(
        store.connection(),
        &NewForesightState {
            corpus: "ops".into(),
            title: format!("Rotate key {fake_sk}"),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(is_redaction_blocked(&err_title).is_some());

    let fake_gh = format!("{}{}", "ghp_", "1234567890abcdefghijklmnop");
    let err_desc = scenes::add_foresight(
        store.connection(),
        &NewForesightState {
            corpus: "ops".into(),
            title: "Check GitHub automation".into(),
            description: format!("Token {fake_gh} expires soon"),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(is_redaction_blocked(&err_desc).is_some());

    // Nothing persisted on rejected writes
    assert!(
        scenes::list_foresight(store.connection(), Some("ops"), None, 20)
            .unwrap()
            .is_empty()
    );

    // Cross-corpus source_episode_id is rejected
    assert!(
        scenes::add_foresight(
            store.connection(),
            &NewForesightState {
                corpus: "other".into(),
                title: "Cross corpus link".into(),
                source_episode_id: Some(ep.id),
                ..Default::default()
            }
        )
        .is_err()
    );

    // 2. Create three foresight items:
    //    (a) entity-triggered (far future due date)
    //    (b) upcoming due within 7-day horizon (unrelated query still surfaces it)
    //    (c) overdue item (past as_of)
    let f_entity = scenes::add_foresight(
        store.connection(),
        &NewForesightState {
            corpus: "ops".into(),
            title: "Audit Warp fan curve before summer heatwave".into(),
            description: "Ensure Warp RTX 2070 stays under 72C under sustained load.".into(),
            trigger_entities: vec!["Warp host".into(), "RTX 2070".into()],
            due_at: Some("2026-12-20T00:00:00+02:00".into()),
            priority: 4,
            source_episode_id: Some(ep.id),
        },
    )
    .unwrap();
    assert_eq!(f_entity.status, "open");
    assert!(f_entity.trigger_entities.contains(&"warp".to_string()));
    assert_eq!(
        f_entity.due_at.as_deref(),
        Some("2026-12-19T22:00:00.000000000Z")
    );

    let f_due_soon = scenes::add_foresight(
        store.connection(),
        &NewForesightState {
            corpus: "ops".into(),
            title: "Renew Porkbun DNS billing".into(),
            description: "Domain renewal window opens this week.".into(),
            trigger_entities: vec!["Porkbun".into()],
            due_at: Some("2026-11-12T12:00:00Z".into()),
            priority: 5,
            source_episode_id: None,
        },
    )
    .unwrap();

    let f_overdue = scenes::add_foresight(
        store.connection(),
        &NewForesightState {
            corpus: "ops".into(),
            title: "Back up October logs".into(),
            description: "Archive October telemetry.".into(),
            trigger_entities: vec!["telemetry".into()],
            due_at: Some("2026-11-01T00:00:00Z".into()),
            priority: 2,
            source_episode_id: None,
        },
    )
    .unwrap();

    // Query at as_of = 2026-11-10T00:00:00Z mentioning "Warp" with auto_expire = true
    let matches = scenes::query_active_foresight_with_options(
        store.connection(),
        "Check Warp GPU thermals",
        Some("2026-11-10T00:00:00Z"),
        Some("ops"),
        10,
        7 * 24 * 3600,
        true,
    )
    .unwrap();

    // Should match both f_entity (entity_overlap) and f_due_soon (due_within_horizon),
    // and NOT f_overdue (auto-expired!)
    let ids: Vec<i64> = matches.iter().map(|m| m.foresight.id).collect();
    assert!(ids.contains(&f_entity.id));
    assert!(ids.contains(&f_due_soon.id));
    assert!(!ids.contains(&f_overdue.id));

    let entity_match = matches
        .iter()
        .find(|m| m.foresight.id == f_entity.id)
        .unwrap();
    assert!(entity_match
        .match_reasons
        .contains(&"entity_overlap".to_string()));

    let due_match = matches
        .iter()
        .find(|m| m.foresight.id == f_due_soon.id)
        .unwrap();
    assert!(due_match
        .match_reasons
        .contains(&"due_within_horizon".to_string()));

    // Verify f_overdue was marked 'expired' in DB
    let expired_list =
        scenes::list_foresight(store.connection(), Some("ops"), Some("expired"), 10).unwrap();
    assert_eq!(expired_list.len(), 1);
    assert_eq!(expired_list[0].id, f_overdue.id);

    // 3. Resolve f_entity; secret in resolution note must be blocked
    let err_note =
        scenes::resolve_foresight(store.connection(), f_entity.id, Some(&format!("used {fake_sk}")))
            .unwrap_err();
    assert!(is_redaction_blocked(&err_note).is_some());

    let resolved = scenes::resolve_foresight(
        store.connection(),
        f_entity.id,
        Some("Confirmed 68C peak under stress test"),
    )
    .unwrap();
    assert_eq!(resolved.status, "resolved");
    assert!(resolved.description.contains("68C peak"));

    // Resolved item no longer returned by active query
    let after_resolve = scenes::query_active_foresight(
        store.connection(),
        "Warp GPU thermals",
        Some("2026-11-10T00:00:00Z"),
        Some("ops"),
        10,
    )
    .unwrap();
    assert!(!after_resolve.iter().any(|m| m.foresight.id == f_entity.id));
}

#[test]
fn trajectory_recording_bayesian_confidence_redaction_and_matching() {
    let tmp = TempDir::new().unwrap();
    let store = MemoryStore::open(tmp.path()).unwrap();

    // 1. Secret redaction blocks secrets in steps and lesson
    let fake_bearer = format!(
        "Authorization: Bearer {}",
        "aBcDeFgHiJkLmNoPqRsTuVwXyZ012345"
    );
    let err_step = scenes::record_trajectory(
        store.connection(),
        &RecordTrajectoryRequest {
            corpus: "infra".into(),
            task_pattern: "Deploy Beacon site".into(),
            steps: vec![format!("curl -H '{fake_bearer}' http://127.0.0.1:5900")],
            outcome: "success".into(),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(is_redaction_blocked(&err_step).is_some());

    let fake_hf = format!("{}{}", "hf_", "1234567890abcdefghijklmnop");
    let err_lesson = scenes::record_trajectory(
        store.connection(),
        &RecordTrajectoryRequest {
            corpus: "infra".into(),
            task_pattern: "Download weights".into(),
            steps: vec!["Run download script".into()],
            outcome: "success".into(),
            lesson: format!("Do not hardcode {fake_hf}"),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(is_redaction_blocked(&err_lesson).is_some());

    // 2. Repeated normalized task_pattern updates counts and Bayesian confidence
    let t1 = scenes::record_trajectory(
        store.connection(),
        &RecordTrajectoryRequest {
            corpus: "infra".into(),
            task_pattern: "Deploy Beacon TLS Site".into(),
            trigger_entities: vec!["Beacon".into()],
            steps: vec![
                "Bind service on loopback 127.0.0.1".into(),
                "Register site via POST /_beacon/sites".into(),
                "Restart beacon.service for ACME TLS".into(),
            ],
            outcome: "success".into(),
            lesson: "Always bind dashboards to loopback and route over Beacon.".into(),
        },
    )
    .unwrap();
    assert_eq!(t1.task_pattern, "deploy beacon tls site");
    assert_eq!(t1.success_count, 1);
    assert_eq!(t1.failure_count, 0);
    assert!((t1.confidence - (2.0 / 3.0)).abs() < 1e-6);

    // Same pattern with extra whitespace and different casing upserts the same row
    let t2 = scenes::record_trajectory(
        store.connection(),
        &RecordTrajectoryRequest {
            corpus: "infra".into(),
            task_pattern: "  deploy   BEACON tls   site ".into(),
            trigger_entities: vec!["ACME".into()],
            steps: vec![],
            outcome: "success".into(),
            lesson: String::new(),
        },
    )
    .unwrap();
    assert_eq!(t2.id, t1.id);
    assert_eq!(t2.success_count, 2);
    assert_eq!(t2.failure_count, 0);
    assert!(t2.confidence > t1.confidence);
    assert!(t2.trigger_entities.contains(&"beacon".to_string()));
    assert!(t2.trigger_entities.contains(&"acme".to_string()));

    let t3 = scenes::record_trajectory(
        store.connection(),
        &RecordTrajectoryRequest {
            corpus: "infra".into(),
            task_pattern: "deploy beacon tls site".into(),
            outcome: "success".into(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(t3.id, t1.id);
    assert_eq!(t3.success_count, 3);
    assert!(t3.confidence > t2.confidence);

    // Record a competing trajectory for Beacon with repeated failures
    let t_fail = scenes::record_trajectory(
        store.connection(),
        &RecordTrajectoryRequest {
            corpus: "infra".into(),
            task_pattern: "Expose raw Beacon port on LAN".into(),
            trigger_entities: vec!["Beacon".into()],
            steps: vec!["Bind 0.0.0.0 directly".into()],
            outcome: "failure".into(),
            lesson: "Blocked by firewall and bypasses TLS.".into(),
        },
    )
    .unwrap();
    let t_fail2 = scenes::record_trajectory(
        store.connection(),
        &RecordTrajectoryRequest {
            corpus: "infra".into(),
            task_pattern: "Expose raw Beacon port on LAN".into(),
            outcome: "failure".into(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(t_fail2.id, t_fail.id);
    assert_eq!(t_fail2.failure_count, 2);
    assert!(t_fail2.confidence < t_fail.confidence);

    // Record a failure against t1 and verify confidence drops cleanly
    let t4 = scenes::record_trajectory(
        store.connection(),
        &RecordTrajectoryRequest {
            corpus: "infra".into(),
            task_pattern: "deploy beacon tls site".into(),
            outcome: "failure".into(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(t4.success_count, 3);
    assert_eq!(t4.failure_count, 1);
    assert!(t4.confidence < t3.confidence);

    // Matching ranks high-confidence, high-success-rate workflow first
    let matched = scenes::match_trajectories(
        store.connection(),
        "How do I deploy Beacon TLS site?",
        Some("infra"),
        5,
    )
    .unwrap();
    assert!(matched.len() >= 2);
    assert_eq!(matched[0].trajectory.id, t1.id);
    assert!(matched[0].score > matched[1].score);
    assert!(matched[0].success_rate > matched[1].success_rate);
}

#[test]
fn proactive_context_signals_combines_foresight_scenes_and_trajectories() {
    let tmp = TempDir::new().unwrap();
    let store = MemoryStore::open(tmp.path()).unwrap();

    let ep = store
        .add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "fleet".into(),
            title: "Colab Blackwell job setup".into(),
            content: "Configured HF_HUB_DISABLE_XET=1 on Colab G4 Blackwell runner.".into(),
            source: "test".into(),
        })
        .unwrap();
    store
        .add_fact(&NewFact {
            episode_id: ep.id,
            statement: "Colab G4 jobs require HF_HUB_DISABLE_XET=1.".into(),
            valid_from: Some("2026-11-20T10:00:00Z".into()),
            subject: Some("Colab G4".into()),
            predicate: Some("requires".into()),
            object: Some("HF_HUB_DISABLE_XET=1".into()),
            ..Default::default()
        })
        .unwrap();

    scenes::rebuild_scenes(
        store.connection(),
        Some("fleet"),
        DEFAULT_TEMPORAL_WINDOW_SECS,
    )
    .unwrap();

    scenes::add_foresight(
        store.connection(),
        &NewForesightState {
            corpus: "fleet".into(),
            title: "Check Colab compute unit balance before Blackwell run".into(),
            description: "Keep at least 200 CU reserve on Colab.".into(),
            trigger_entities: vec!["Colab".into(), "Blackwell".into()],
            due_at: Some("2026-11-25T00:00:00Z".into()),
            priority: 5,
            source_episode_id: Some(ep.id),
        },
    )
    .unwrap();

    scenes::record_trajectory(
        store.connection(),
        &RecordTrajectoryRequest {
            corpus: "fleet".into(),
            task_pattern: "Run Colab G4 Blackwell inference job".into(),
            trigger_entities: vec!["Colab".into(), "Blackwell".into()],
            steps: vec![
                "Base64-encode remote bash script".into(),
                "Export HF_HUB_DISABLE_XET=1".into(),
                "Verify 0 leaked sessions after exit".into(),
            ],
            outcome: "success".into(),
            lesson: "Always use idle watchdog instead of tight walltime guesses.".into(),
        },
    )
    .unwrap();

    let signals = store
        .proactive_context_signals(
            "Launch Colab Blackwell G4 inference job",
            Some("fleet"),
            Some("2026-11-22T00:00:00Z"),
            5,
        )
        .unwrap();

    assert_eq!(signals.corpus.as_deref(), Some("fleet"));
    assert_eq!(signals.foresight.len(), 1);
    assert_eq!(signals.scenes.len(), 1);
    assert_eq!(signals.trajectories.len(), 1);
    assert!(signals.foresight[0].foresight.title.contains("Colab"));
    assert!(signals.scenes[0].scene.title.to_ascii_lowercase().contains("colab"));
    assert!(signals.trajectories[0]
        .trajectory
        .task_pattern
        .contains("colab"));
}

#[test]
fn http_and_mcp_end_to_end_roundtrip_and_sleep_integration() {
    let (_dir, cfg, base) = spawn_server();
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();

    // 1. Seed episodes & facts via HTTP
    let ep1: Value = client
        .post(format!("{base}/v1/memory/episodes"))
        .json(&json!({
            "layer": "episodic",
            "corpus": "e2e",
            "title": "NUC Beacon migration",
            "content": "Moved dashboard behind Beacon TLS on NUC."
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    let ep1_id = ep1["id"].as_i64().unwrap();

    let ep2: Value = client
        .post(format!("{base}/v1/memory/episodes"))
        .json(&json!({
            "layer": "episodic",
            "corpus": "e2e",
            "title": "NUC Beacon health check",
            "content": "Verified Beacon TLS certificate on NUC."
        }))
        .send()
        .unwrap()
        .json()
        .unwrap();
    let ep2_id = ep2["id"].as_i64().unwrap();

    client
        .post(format!("{base}/v1/memory/facts"))
        .json(&json!({
            "episode_id": ep1_id,
            "statement": "Beacon terminates TLS on NUC.",
            "valid_from": "2026-11-10T10:00:00Z",
            "subject": "Beacon",
            "predicate": "terminates_tls",
            "object": "NUC"
        }))
        .send()
        .unwrap();

    client
        .post(format!("{base}/v1/memory/facts"))
        .json(&json!({
            "episode_id": ep2_id,
            "statement": "Beacon serves diffuser.thaladex.app on NUC.",
            "valid_from": "2026-11-11T10:00:00Z",
            "subject": "Beacon",
            "predicate": "serves",
            "object": "diffuser.thaladex.app"
        }))
        .send()
        .unwrap();

    // 2. HTTP POST /v1/memory/scenes/rebuild & GET /v1/memory/scenes
    let rebuild_resp = client
        .post(format!("{base}/v1/memory/scenes/rebuild"))
        .json(&json!({"corpus": "e2e"}))
        .send()
        .unwrap();
    assert_eq!(rebuild_resp.status(), 200);
    let rebuild_json: Value = rebuild_resp.json().unwrap();
    assert_eq!(rebuild_json["scenes_rebuilt"], 1);
    assert_eq!(rebuild_json["total_members"], 4);

    let list_scenes_json: Value = client
        .get(format!("{base}/v1/memory/scenes?corpus=e2e"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(list_scenes_json["scenes"].as_array().unwrap().len(), 1);
    assert_eq!(list_scenes_json["scenes"][0]["member_count"], 4);

    let match_scenes_json: Value = client
        .get(format!("{base}/v1/memory/scenes?corpus=e2e&query=Beacon+TLS"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(match_scenes_json["matches"].as_array().unwrap().len(), 1);

    // 3. HTTP Foresight CRUD + 422 redaction + resolve + 404
    let fake_sk = format!("{}{}", "sk-", "1234567890abcdefghijklmnop");
    let blocked_fs = client
        .post(format!("{base}/v1/memory/foresight"))
        .json(&json!({
            "corpus": "e2e",
            "title": format!("Leak {fake_sk}")
        }))
        .send()
        .unwrap();
    assert_eq!(blocked_fs.status(), 422);
    let blocked_body: Value = blocked_fs.json().unwrap();
    assert_eq!(blocked_body["code"], "REDACTION_BLOCKED");

    let created_open_resp = client
        .post(format!("{base}/v1/memory/foresight"))
        .json(&json!({
            "corpus": "e2e",
            "title": "Verify Beacon renewal",
            "description": "Confirm ACME renewal before expiry.",
            "trigger_entities": ["Beacon"],
            "due_at": "2026-12-15T00:00:00Z",
            "priority": 4,
            "source_episode_id": ep1_id
        }))
        .send()
        .unwrap();
    assert_eq!(created_open_resp.status(), 201);
    let created_open: Value = created_open_resp.json().unwrap();
    let open_id = created_open["id"].as_i64().unwrap();

    // Add an already-overdue foresight item to test sleep auto-expiration
    let overdue_resp = client
        .post(format!("{base}/v1/memory/foresight"))
        .json(&json!({
            "corpus": "e2e",
            "title": "Past maintenance check",
            "due_at": "2020-01-01T00:00:00Z",
            "priority": 2
        }))
        .send()
        .unwrap();
    assert_eq!(overdue_resp.status(), 201);

    // Match foresight via GET /v1/memory/foresight?query=...
    let matched_fs: Value = client
        .get(format!("{base}/v1/memory/foresight?corpus=e2e&query=Beacon"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert!(matched_fs["matches"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["foresight"]["id"].as_i64() == Some(open_id)));

    // Resolve via POST /v1/memory/foresight/{id}/resolve
    let resolve_resp = client
        .post(format!("{base}/v1/memory/foresight/{open_id}/resolve"))
        .json(&json!({"note": "Verified valid for 90 days"}))
        .send()
        .unwrap();
    assert_eq!(resolve_resp.status(), 200);
    let resolved_json: Value = resolve_resp.json().unwrap();
    assert_eq!(resolved_json["status"], "resolved");

    let missing_resolve = client
        .post(format!("{base}/v1/memory/foresight/999999/resolve"))
        .json(&json!({}))
        .send()
        .unwrap();
    assert_eq!(missing_resolve.status(), 404);

    // 4. HTTP POST /v1/memory/sleep rebuilds scenes and expires overdue foresight
    let sleep_dry: Value = client
        .post(format!("{base}/v1/memory/sleep"))
        .json(&json!({"corpus": "e2e", "apply": false}))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(sleep_dry["scenes_rebuilt"], 0);
    assert_eq!(sleep_dry["expired_foresight_count"], 0);

    let sleep_apply: Value = client
        .post(format!("{base}/v1/memory/sleep"))
        .json(&json!({"corpus": "e2e", "apply": true}))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(sleep_apply["scenes_rebuilt"], 1);
    assert_eq!(sleep_apply["expired_foresight_count"], 1);

    // 5. HTTP Trajectories CRUD + 422 redaction + query matching
    let blocked_tr = client
        .post(format!("{base}/v1/memory/trajectories"))
        .json(&json!({
            "corpus": "e2e",
            "task_pattern": "Store key",
            "lesson": format!("key is {fake_sk}"),
            "outcome": "success"
        }))
        .send()
        .unwrap();
    assert_eq!(blocked_tr.status(), 422);

    let tr1_resp = client
        .post(format!("{base}/v1/memory/trajectories"))
        .json(&json!({
            "corpus": "e2e",
            "task_pattern": "Rotate Beacon TLS",
            "trigger_entities": ["Beacon"],
            "steps": ["Update /etc/beacon/config.json", "Restart beacon.service"],
            "outcome": "success",
            "lesson": "Verify ACME cert with curl after restart."
        }))
        .send()
        .unwrap();
    assert_eq!(tr1_resp.status(), 201);
    let tr1: Value = tr1_resp.json().unwrap();
    assert_eq!(tr1["success_count"], 1);

    let tr_match: Value = client
        .get(format!(
            "{base}/v1/memory/trajectories?corpus=e2e&query=rotate+beacon+tls"
        ))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(tr_match["matches"].as_array().unwrap().len(), 1);

    // 6. MCP tools/list exposes all 3 new tools and tools/call works end-to-end
    let list_tools_resp = mcp::dispatch(
        &cfg,
        &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
    )
    .unwrap();
    let tool_names: Vec<&str> = list_tools_resp["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(tool_names.contains(&"memory_scenes"));
    assert!(tool_names.contains(&"memory_foresight"));
    assert!(tool_names.contains(&"memory_trajectories"));

    // MCP memory_scenes rebuild & list
    let (err, sc_rebuild) = mcp_call(
        &cfg,
        "memory_scenes",
        json!({"action": "rebuild", "corpus": "e2e"}),
    );
    assert!(!err);
    assert_eq!(sc_rebuild["scenes_rebuilt"], 1);

    let (err, sc_list) = mcp_call(
        &cfg,
        "memory_scenes",
        json!({"action": "list", "corpus": "e2e", "query": "Beacon"}),
    );
    assert!(!err);
    assert_eq!(sc_list["scenes"].as_array().unwrap().len(), 1);

    // MCP memory_foresight add, match, resolve, and redaction block
    let (err, fs_blocked) = mcp_call(
        &cfg,
        "memory_foresight",
        json!({"action": "add", "corpus": "e2e", "title": format!("Secret {fake_sk}")}),
    );
    assert!(err);
    assert!(fs_blocked.as_str().unwrap().contains("REDACTION_BLOCKED"));

    let (err, fs_added) = mcp_call(
        &cfg,
        "memory_foresight",
        json!({
            "action": "add",
            "corpus": "e2e",
            "title": "Audit NUC NPU latency",
            "trigger_entities": ["NUC", "NPU"],
            "due_at": "2026-12-01T00:00:00Z",
            "priority": 4
        }),
    );
    assert!(!err);
    let mcp_fs_id = fs_added["id"].as_i64().unwrap();

    let (err, fs_matched) = mcp_call(
        &cfg,
        "memory_foresight",
        json!({
            "action": "match",
            "corpus": "e2e",
            "query": "NUC NPU embedding check",
            "as_of": "2026-11-28T00:00:00Z"
        }),
    );
    assert!(!err);
    assert_eq!(fs_matched["matches"].as_array().unwrap().len(), 1);

    let (err, fs_resolved) = mcp_call(
        &cfg,
        "memory_foresight",
        json!({"action": "resolve", "id": mcp_fs_id, "note": "Completed"}),
    );
    assert!(!err);
    assert_eq!(fs_resolved["status"], "resolved");

    // MCP memory_trajectories record & match & redaction block
    let (err, tr_blocked) = mcp_call(
        &cfg,
        "memory_trajectories",
        json!({
            "action": "record",
            "corpus": "e2e",
            "task_pattern": "Bad pattern",
            "steps": [format!("export TOKEN={fake_sk}")],
            "outcome": "failure"
        }),
    );
    assert!(err);
    assert!(tr_blocked.as_str().unwrap().contains("REDACTION_BLOCKED"));

    let (err, tr_rec) = mcp_call(
        &cfg,
        "memory_trajectories",
        json!({
            "action": "record",
            "corpus": "e2e",
            "task_pattern": "Rotate Beacon TLS",
            "outcome": "success"
        }),
    );
    assert!(!err);
    assert_eq!(tr_rec["success_count"], 2);

    let (err, tr_matched) = mcp_call(
        &cfg,
        "memory_trajectories",
        json!({
            "action": "match",
            "corpus": "e2e",
            "query": "Beacon TLS rotation"
        }),
    );
    assert!(!err);
    assert_eq!(tr_matched["matches"].as_array().unwrap().len(), 1);
    assert_eq!(tr_matched["matches"][0]["trajectory"]["success_count"], 2);
}

#[test]
fn v03_security_remediation_csrf_host_and_readonly_foresight_get() {
    let (_dir, cfg, base) = spawn_server();
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .unwrap();

    // Seed two future foresight items across two corpora
    for (corpus, title) in [("alpha", "Future item A"), ("beta", "Future item B")] {
        let resp = client
            .post(format!("{base}/v1/memory/foresight"))
            .header("content-type", "application/json")
            .json(&json!({
                "corpus": corpus,
                "title": title,
                "description": "Must stay open until actually overdue",
                "due_at": "2099-01-01T00:00:00Z",
                "priority": 4
            }))
            .send()
            .unwrap();
        assert_eq!(resp.status(), 201);
    }

    // Seed one genuinely past-due foresight item in corpus alpha
    let resp = client
        .post(format!("{base}/v1/memory/foresight"))
        .header("content-type", "application/json")
        .json(&json!({
            "corpus": "alpha",
            "title": "Past-due item A",
            "description": "Already past due in 2020",
            "due_at": "2020-01-01T00:00:00Z",
            "priority": 3
        }))
        .send()
        .unwrap();
    assert_eq!(resp.status(), 201);

    // 1. THX-V03-HTTP-LOOPBACK-CROSS-SITE-WRITE:
    //    (a) text/plain simple cross-origin POST rejected with 415
    let r_tp = client
        .post(format!("{base}/v1/memory/foresight"))
        .header("content-type", "text/plain")
        .body(r#"{"title":"csrf","corpus":"alpha"}"#)
        .send()
        .unwrap();
    assert_eq!(r_tp.status(), 415);

    //    (b) Foreign Origin header rejected with 403
    let r_orig = client
        .post(format!("{base}/v1/memory/foresight"))
        .header("content-type", "application/json")
        .header("origin", "http://evil.example")
        .body(r#"{"title":"csrf","corpus":"alpha"}"#)
        .send()
        .unwrap();
    assert_eq!(r_orig.status(), 403);

    //    (c) Sec-Fetch-Site: cross-site rejected with 403
    let r_sfs = client
        .post(format!("{base}/v1/memory/foresight"))
        .header("content-type", "application/json")
        .header("sec-fetch-site", "cross-site")
        .body(r#"{"title":"csrf","corpus":"alpha"}"#)
        .send()
        .unwrap();
    assert_eq!(r_sfs.status(), 403);

    //    (d) DNS rebinding Host header rejected with 403 on GET
    let r_host = client
        .get(format!("{base}/v1/memory/foresight"))
        .header("host", "rebind.example:5890")
        .send()
        .unwrap();
    assert_eq!(r_host.status(), 403);

    // 2. THX-V03-FORESIGHT-GET-AUTOEXPIRE-CALLER-CLOCK:
    //    (a) GET with auto_expire=true&as_of=9999-... is rejected (400) and mutates nothing
    let r_get_exp = client
        .get(format!(
            "{base}/v1/memory/foresight?auto_expire=true&as_of=9999-12-31T23:59:59Z"
        ))
        .send()
        .unwrap();
    assert_eq!(r_get_exp.status(), 400);

    //    (b) MCP match with auto_expire=true is rejected
    let mcp_bad = mcp::call(
        &cfg,
        "memory_foresight",
        &json!({
            "action": "match",
            "query": "Future",
            "as_of": "9999-12-31T23:59:59Z",
            "auto_expire": true
        }),
    );
    assert!(mcp_bad.is_err());

    //    (c) Future items remain open in both corpora
    let open_all: Value = client
        .get(format!("{base}/v1/memory/foresight?status=open"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(open_all["foresight"].as_array().unwrap().len(), 3);

    //    (d) Dedicated POST /v1/memory/foresight/expire requires explicit corpus
    let r_exp_no_corpus = client
        .post(format!("{base}/v1/memory/foresight/expire"))
        .header("content-type", "application/json")
        .json(&json!({"corpus": ""}))
        .send()
        .unwrap();
    assert_eq!(r_exp_no_corpus.status(), 400);

    //    (e) POST /v1/memory/foresight/expire expires only past-due items in corpus alpha
    //        using authoritative server clock and writes a folio_audit row
    let r_exp_ok: Value = client
        .post(format!("{base}/v1/memory/foresight/expire"))
        .header("content-type", "application/json")
        .json(&json!({"corpus": "alpha"}))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(r_exp_ok["expired_count"], json!(1));

    let store = MemoryStore::open(&cfg.state_root).unwrap();
    let audit_rows = store.folio_entries(20).unwrap();
    assert!(audit_rows.iter().any(|e| e.action == "foresight_expire" && e.corpus == "alpha"));

    //    (f) Even direct library call with future as_of clamps cutoff to server Utc::now()
    let future_attempt =
        scenes::expire_overdue_foresight(store.connection(), Some("9999-12-31T23:59:59Z"), None)
            .unwrap();
    assert_eq!(future_attempt, 0);
}
