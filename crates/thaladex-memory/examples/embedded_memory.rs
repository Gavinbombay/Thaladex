//! Direct library workflow: open a temp store, write memory, compile context, and checkpoint.
#![forbid(unsafe_code)]

use std::fs;

use thaladex_memory::{
    compiler::{CompileRequest, compile_context},
    index,
    memory::{
        BatchEpisodeInput, BatchIngestRequest, ExpandSpanRequest, MaintenancePassRequest,
        MemoryStore, NewEpisode, NewFact, OccurrenceRecallRequest, StorePayloadRequest,
    },
};

fn main() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let state_root = dir.path().join("state");
    let vault_root = dir.path().join("vault");
    fs::create_dir_all(&state_root)?;
    fs::create_dir_all(&vault_root)?;

    let cfg = thaladex_memory::config::Config {
        vault_root,
        state_root: state_root.clone(),
        endpoints: Vec::new(),
        compile_cache_entries: Some(0),
        ..Default::default()
    };

    let store = MemoryStore::open(&state_root)?;

    let episode = store.add_episode(&NewEpisode {
        layer: "agent_memory".into(),
        corpus: "demo".into(),
        title: "Standup note".into(),
        content: "Shipped the retrieval hardening patch before lunch.".into(),
        source: "embedded-example".into(),
    })?;
    println!("episode id={}", episode.id);

    let fact = store.add_fact(&NewFact {
        episode_id: episode.id,
        statement: "Retrieval hardening patch shipped before lunch.".into(),
        confidence: 0.9,
        valid_from: Some("2026-12-29T12:00:00Z".into()),
        ..Default::default()
    })?;
    println!("fact id={}", fact.id);

    let cold_body: String = (1..=200)
        .map(|n| format!("line-{n:04} dx-example-token\n"))
        .collect();
    let payload = store.store_payload(&StorePayloadRequest {
        title: "DX rotor log".into(),
        content: cold_body,
        layer: "project".into(),
        corpus: "manual".into(),
        ..Default::default()
    })?;
    println!(
        "cold payload source_ref={} chunks={}",
        payload.source_ref, payload.chunk_count
    );

    index::build(&cfg)?;
    let compiled = compile_context(
        &cfg,
        &CompileRequest {
            query: "dx-example-token rotor log".into(),
            layer: Some("project".into()),
            corpus: Some("manual".into()),
            token_budget: 1024,
            include_vault: false,
            ..Default::default()
        },
    )?;
    println!(
        "compile completeness_status={} is_complete={}",
        compiled.completeness.completeness_status, compiled.completeness.is_complete
    );
    let hint = compiled
        .completeness
        .recovery_hint
        .as_deref()
        .unwrap_or("(no recovery hint)");
    println!("recovery_hint: {hint}");

    let span = store.expand_span(&ExpandSpanRequest {
        source_ref: payload.source_ref.clone(),
        layer: Some("project".into()),
        corpus: Some("manual".into()),
        chunk_start: Some(0),
        chunk_end: Some(0),
        ..Default::default()
    })?;
    println!(
        "expand_span status={} chunks_returned={}",
        span.completeness_status,
        span.chunks.len()
    );

    store.ingest_batch(
        &BatchIngestRequest {
            episodes: vec![
                BatchEpisodeInput {
                    layer: "episodic".into(),
                    corpus: "demo".into(),
                    title: "Repeat migraine standup".into(),
                    content: "Weekly migraine pattern still tracked after meals.".into(),
                    source: "occ-a".into(),
                    event_time: Some("2026-01-05T00:00:00Z".into()),
                    ..Default::default()
                },
                BatchEpisodeInput {
                    layer: "episodic".into(),
                    corpus: "demo".into(),
                    title: "Repeat migraine standup".into(),
                    content: "Weekly migraine pattern still tracked after meals.".into(),
                    source: "occ-b".into(),
                    event_time: Some("2026-01-12T00:00:00Z".into()),
                    ..Default::default()
                },
            ],
            facts: vec![],
        },
        None,
        "none",
    )?;
    let occurrences = store.recall_occurrences(&OccurrenceRecallRequest {
        query: "migraine standup".into(),
        layer: Some("episodic".into()),
        corpus: Some("demo".into()),
        ..Default::default()
    })?;
    println!("occurrence recall total={}", occurrences.total_occurrences);

    let maintenance = store.run_maintenance_pass(&MaintenancePassRequest {
        layer: Some("agent_memory".into()),
        corpus: Some("demo".into()),
        max_items: Some(32),
        dry_run: Some(true),
        ..Default::default()
    })?;
    println!(
        "maintenance dry_run scanned_facts={} contradictions={}",
        maintenance.scanned_facts,
        maintenance.contradiction_pairs.len()
    );

    store
        .withdraw_source(Some("embedded-example"), None, None, Some("example cleanup"))?;
    let (busy, log_frames, checkpointed) = store.checkpoint_wal()?;
    println!("wal_checkpoint busy={busy} log={log_frames} checkpointed={checkpointed}");

    MemoryStore::close_and_checkpoint_pool(&state_root)?;
    Ok(())
}