use crate::{
    compiler::{self, CompileRequest},
    config::{Config, McpProfile},
    http, index,
    memory::{MemoryStore, NewEpisode, NewFact, UpsertMemoryBlock},
    scenes::{self, NewForesightState, RecordTrajectoryRequest},
};
use anyhow::{Context, Result, bail, ensure};
use chrono::{Duration, Utc};
use rustix::fs::{Mode, OFlags, open as rustix_open};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{self, Write},
    net::{Ipv4Addr, SocketAddr},
    os::unix::fs::{DirBuilderExt, PermissionsExt},
    path::{Path, PathBuf},
};

pub const DEFAULT_INIT_DIR: &str = "./thaladex-workspace";
pub const DEFAULT_DEMO_PORT: u16 = 15830;
pub const DEMO_HISTORICAL_AS_OF: &str = "2026-03-01T00:00:00Z";
const DEMO_CORPUS: &str = "default";
const DEMO_LAYER: &str = "agent_memory";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitOptions {
    pub dir: PathBuf,
    pub force: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InitSummary {
    pub workspace: PathBuf,
    pub config_path: PathBuf,
    pub vault_root: PathBuf,
    pub state_root: PathBuf,
    pub welcome_note: PathBuf,
    pub welcome_created: bool,
    pub overwritten: bool,
    pub next_steps: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DemoOptions {
    pub port: u16,
    pub seed_only: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoCompiledSummary {
    pub query: String,
    pub tokens_used: usize,
    pub token_budget: usize,
    pub selected_count: usize,
    pub selected_kinds: Vec<String>,
    pub dropped_count: usize,
    pub compiled_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoSeedSummary {
    pub mode: String,
    pub bind: String,
    pub vault_pages: usize,
    pub core_blocks: Vec<String>,
    pub episodes: usize,
    pub facts: usize,
    pub superseded_fact_id: i64,
    pub current_fact_id: i64,
    pub as_of_historical_ts: String,
    pub scenes: usize,
    pub foresight: usize,
    pub trajectories: usize,
    pub ledger_ok: bool,
    pub ledger_entries: usize,
    pub compiled_context: DemoCompiledSummary,
}

pub fn parse_init_args<I, S>(args: I) -> Result<InitOptions>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut dir: Option<PathBuf> = None;
    let mut force = false;
    for raw in args {
        let arg = raw.as_ref();
        match arg {
            "--force" => force = true,
            _ if arg.starts_with('-') => {
                bail!(
                    "unknown init option '{arg}'; usage: thaladex-memory init [DIR] [--force]"
                );
            }
            _ => {
                ensure!(
                    dir.is_none(),
                    "unexpected extra argument '{arg}'; usage: thaladex-memory init [DIR] [--force]"
                );
                ensure!(!arg.trim().is_empty(), "workspace directory cannot be empty");
                dir = Some(PathBuf::from(arg));
            }
        }
    }
    Ok(InitOptions {
        dir: dir.unwrap_or_else(|| PathBuf::from(DEFAULT_INIT_DIR)),
        force,
    })
}

pub fn parse_demo_args<I, S>(args: I) -> Result<DemoOptions>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut port = DEFAULT_DEMO_PORT;
    let mut seed_only = false;
    let mut iter = args.into_iter();
    while let Some(raw) = iter.next() {
        let arg = raw.as_ref();
        if arg == "--seed-only" {
            seed_only = true;
        } else if arg == "--port" {
            let val = iter
                .next()
                .context("missing value for --port; expected integer in 1..=65535")?;
            port = parse_demo_port(val.as_ref())?;
        } else if let Some(val) = arg.strip_prefix("--port=") {
            port = parse_demo_port(val)?;
        } else {
            bail!(
                "unknown demo argument '{arg}'; usage: thaladex-memory demo [--port PORT] [--seed-only]"
            );
        }
    }
    Ok(DemoOptions { port, seed_only })
}

fn parse_demo_port(raw: &str) -> Result<u16> {
    let trimmed = raw.trim();
    let parsed: u16 = trimmed.parse().with_context(|| {
        format!("invalid --port '{trimmed}': expected loopback port integer in 1..=65535")
    })?;
    ensure!(
        parsed > 0,
        "invalid --port '0': port must be in 1..=65535"
    );
    Ok(parsed)
}

fn ensure_not_symlink(path: &Path, label: &str) -> Result<Option<fs::Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            ensure!(
                !meta.file_type().is_symlink(),
                "refusing to follow symlink for {label}: {}",
                path.display()
            );
            Ok(Some(meta))
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err).with_context(|| format!("inspect {label}: {}", path.display())),
    }
}

fn ensure_dir_no_symlink(path: &Path, label: &str, mode: Option<u32>) -> Result<()> {
    if let Some(meta) = ensure_not_symlink(path, label)? {
        ensure!(
            meta.file_type().is_dir(),
            "{label} exists and is not a directory: {}",
            path.display()
        );
    } else {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        if let Some(m) = mode {
            builder.mode(m);
        }
        builder
            .create(path)
            .with_context(|| format!("create {label}: {}", path.display()))?;
    }
    if let Some(m) = mode {
        fs::set_permissions(path, fs::Permissions::from_mode(m))
            .with_context(|| format!("set permissions on {label}: {}", path.display()))?;
    }
    Ok(())
}

fn write_file_nofollow(path: &Path, content: &str, mode: u32, overwrite: bool) -> Result<()> {
    let mut flags = OFlags::WRONLY | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    if overwrite {
        flags |= OFlags::TRUNC;
    } else {
        flags |= OFlags::EXCL;
    }
    let fd = rustix_open(path, flags, Mode::from_raw_mode(mode))
        .with_context(|| format!("open {} for writing", path.display()))?;
    let mut file = File::from(fd);
    let meta = file.metadata()?;
    ensure!(
        meta.is_file(),
        "target path is not a regular file: {}",
        path.display()
    );
    file.set_permissions(fs::Permissions::from_mode(mode))?;
    file.write_all(content.as_bytes())?;
    file.sync_all()?;
    Ok(())
}

fn render_starter_config(vault_root: &Path, state_root: &Path) -> Result<String> {
    let vault_str = vault_root
        .to_str()
        .context("vault_root must be valid UTF-8")?;
    let state_str = state_root
        .to_str()
        .context("state_root must be valid UTF-8")?;
    let vault_toml = toml::Value::String(vault_str.to_string()).to_string();
    let state_toml = toml::Value::String(state_str.to_string()).to_string();

    Ok(format!(
        r#"# Thaladex Memory Engine configuration
# Generated by `thaladex-memory init`. Safe loopback-only defaults.

vault_root = {vault_toml}
state_root = {state_toml}

# Embedding model name recorded in index metadata.
model = "bge-small-en-v1.5"

# Empty endpoints = instant zero-dependency FTS5 BM25 lexical search.
# Add local OpenAI-compatible /v1/embeddings endpoints when ready:
#   - Local NPU / Diffuser router: "http://127.0.0.1:5820/v1/embeddings"
#   - Local Ollama server:         "http://127.0.0.1:11434/v1/embeddings"
endpoints = []

# Optional Stage-2 cross-encoder reranker (loopback by default):
# rerank_endpoint = "http://127.0.0.1:5820/v1/rerank"
# rerank_model = "bge-reranker-v2-m3"
# rerank_blend_weight = 0.65   # 0.65 * rerank_norm + 0.35 * rrf_norm

# Optional local chat endpoint for OpenIE fact extraction & sleep reflection:
# llm_endpoint = "http://127.0.0.1:11434/v1/chat/completions"
# llm_model = "qwen2.5:7b"

# MCP tool catalog profile:
#   "full" = all 18 tools (default)
#   "lean" = 5 essential tools for smaller local LLMs
mcp_profile = "full"

# Loopback HTTP bind for Viewer (/viewer), Folio (/folio), and REST API:
bind = "127.0.0.1:5890"

timeout_ms = 3000
hourly_seconds = 3600
max_chunk_tokens = 200
chunk_overlap_tokens = 20
"#
    ))
}

fn starter_welcome_note() -> &'static str {
    r#"---
title: Welcome to Thaladex
tags: [onboarding, guide]
---

# Welcome to Thaladex

This vault was initialized with `thaladex-memory init`. Add Markdown notes here
and link them with `[[wikilinks]]` or standard Markdown links.

## Suggested First Notes

- Create `[[architecture]]` to capture system boundaries and service invariants.
- Create `[[runbook]]` for deployment checklists, rollback steps, and diagnostics.

## Next Steps

1. Build or refresh the vault index (`thaladex-memory config.toml index`).
2. Start the local HTTP UI (`thaladex-memory config.toml serve-http`) and open
   `/viewer` or `/folio` on loopback.
3. Connect your MCP client over stdio (`thaladex-memory config.toml serve`).
"#
}

pub fn run_init(opts: &InitOptions) -> Result<InitSummary> {
    let target_dir = std::path::absolute(&opts.dir)?;
    ensure_dir_no_symlink(&target_dir, "workspace directory", None)?;

    let vault_dir = target_dir.join("vault");
    let state_dir = target_dir.join("state");
    ensure_dir_no_symlink(&vault_dir, "vault directory", None)?;
    ensure_dir_no_symlink(&state_dir, "state directory", Some(0o700))?;

    let config_path = target_dir.join("config.toml");
    let existing_config = ensure_not_symlink(&config_path, "config.toml")?;
    let overwritten = if let Some(meta) = existing_config {
        ensure!(
            meta.file_type().is_file(),
            "config path exists and is not a regular file: {}",
            config_path.display()
        );
        ensure!(
            opts.force,
            "refusing to overwrite existing {}: pass --force to overwrite",
            config_path.display()
        );
        true
    } else {
        false
    };

    let canonical_workspace = fs::canonicalize(&target_dir)?;
    let canonical_vault = fs::canonicalize(&vault_dir)?;
    let canonical_state = fs::canonicalize(&state_dir)?;
    fs::set_permissions(&canonical_state, fs::Permissions::from_mode(0o700))?;

    let config_toml = render_starter_config(&canonical_vault, &canonical_state)?;
    write_file_nofollow(&config_path, &config_toml, 0o600, opts.force)?;
    let canonical_config = fs::canonicalize(&config_path)?;

    let welcome_path = canonical_vault.join("welcome.md");
    let welcome_created = match ensure_not_symlink(&welcome_path, "vault/welcome.md")? {
        Some(meta) => {
            ensure!(
                meta.file_type().is_file(),
                "vault/welcome.md exists and is not a regular file: {}",
                welcome_path.display()
            );
            false
        }
        None => {
            write_file_nofollow(&welcome_path, starter_welcome_note(), 0o644, false)?;
            true
        }
    };

    let cfg_display = canonical_config.display();
    let next_steps = vec![
        format!("thaladex-memory {cfg_display} index"),
        format!("thaladex-memory {cfg_display} serve-http"),
        format!("thaladex-memory {cfg_display} serve"),
        format!("thaladex-memory {cfg_display} verify-ledger"),
    ];

    Ok(InitSummary {
        workspace: canonical_workspace,
        config_path: canonical_config,
        vault_root: canonical_vault,
        state_root: canonical_state,
        welcome_note: welcome_path,
        welcome_created,
        overwritten,
        next_steps,
    })
}

fn build_demo_config(vault_root: PathBuf, state_root: PathBuf, port: u16) -> Result<Config> {
    ensure!(port > 0, "demo port must be in 1..=65535");
    let bind = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let config = Config {
        vault_root,
        state_root,
        model: "bge-small-en-v1.5".into(),
        endpoints: Vec::new(),
        bind,
        mcp_profile: McpProfile::Full,
        ..Config::default()
    };
    config.validate()?;
    Ok(config)
}

fn write_demo_vault_docs(vault_root: &Path) -> Result<()> {
    let docs = [
        (
            "architecture.md",
            r#"---
title: Helios Router Architecture
tags: [architecture, helios-router, valkey-cache]
---

# Helios Router Architecture

`Helios Router` sits behind `Edge Gateway` and terminates internal RPC traffic on
loopback listeners before fanning out to read-through `Valkey Cache` replicas.

## Core Invariants

- All admin and telemetry sockets bind strictly to `127.0.0.1`.
- Cache reads flow through the replicated `Valkey Cache` cluster with a 64-slot
  connection pool and 2 GB memory cap.
- Upstream failures trip the `Edge Gateway` circuit breaker with a 30-second
  cooldown and half-open probe.

## Related Notes

- Operational rollout procedures live in [[runbook]].
- Latency postmortem and pool tuning history live in [[incident-notes]].
"#,
        ),
        (
            "runbook.md",
            r#"---
title: Helios Router Operations Runbook
tags: [runbook, deployment, valkey-cache]
---

# Helios Router Operations Runbook

Use this checklist before promoting configuration changes to `Helios Router` or
`Valkey Cache`.

## Pre-Flight Checklist

1. Verify `Helios Router` and `Valkey Cache` failover drill readiness with replica replication lag under 50 ms.
2. Confirm `Edge Gateway` p99 latency stays below 40 ms during canary traffic.
3. Run the ledger integrity check before archiving release notes.

## Rollback Path

If pool saturation exceeds 85 percent, drain canary weight on `Edge Gateway` and
re-check the architecture invariants in [[architecture]] and past triage steps in
[[incident-notes]].
"#,
        ),
        (
            "incident-notes.md",
            r#"---
title: Incident Notes - Cache Pool Saturation
tags: [incident, postmortem, latency]
---

# Incident Notes - Cache Pool Saturation

During peak traffic in June 2026, `Helios Router` experienced p99 latency spikes
on `Edge Gateway` because the legacy single-node 512 MB `Valkey Cache` exhausted
its connection pool two minutes before evictions became visible.

## Resolution

- Upgraded `Helios Router` to a replicated 2 GB `Valkey Cache` cluster with 64
  pooled connections (see [[architecture]]).
- Added pool saturation checks to [[runbook]] as the first diagnostic step.
- Configured a 30-second circuit breaker cooldown on `Edge Gateway`.
"#,
        ),
    ];

    for (name, body) in docs {
        let path = vault_root.join(name);
        write_file_nofollow(&path, body, 0o644, true)?;
    }
    Ok(())
}

pub fn seed_demo_workspace(config: &Config) -> Result<DemoSeedSummary> {
    config.validate()?;
    write_demo_vault_docs(&config.vault_root)?;

    let idx = index::build(config)?;
    let store = MemoryStore::open(&config.state_root)?;

    // 1. Pinned Core Memory Block
    let core_block = store.set_memory_block(&UpsertMemoryBlock {
        namespace: DEMO_CORPUS.into(),
        block_key: "operator_preferences".into(),
        content: "Operator preferences: always bind services to loopback (127.0.0.1), cite vault and memory sources inline, verify the folio ledger before release sign-off, and check Valkey Cache pool metrics before blaming upstream latency.".into(),
        max_chars: Some(2000),
        expected_version: None,
    })?;

    // 2. Episodes + bi-temporal superseded facts
    let ep1 = store.add_episode(&NewEpisode {
        layer: DEMO_LAYER.into(),
        corpus: DEMO_CORPUS.into(),
        title: "Helios Router initial cache topology".into(),
        content: "Deployed Helios Router behind Edge Gateway using a single-node Valkey Cache instance on 127.0.0.1:6379 with a 512 MB memory limit.".into(),
        source: "demo-seed".into(),
    })?;

    let fact_a = store.add_fact(&NewFact {
        episode_id: ep1.id,
        statement: "Helios Router uses single-node Valkey Cache on 127.0.0.1:6379 with 512 MB memory limit.".into(),
        confidence: 0.92,
        status: "active".into(),
        valid_from: Some("2026-01-10T09:00:00Z".into()),
        valid_until: None,
        supersedes_fact_id: None,
        subject: Some("Helios Router".into()),
        predicate: Some("cache_backend".into()),
        object: Some("single-node Valkey Cache (512 MB)".into()),
        aliases: vec!["Valkey Cache".into(), "Edge Gateway".into()],
        auto_supersede: false,
    })?;

    let ep2 = store.add_episode(&NewEpisode {
        layer: DEMO_LAYER.into(),
        corpus: DEMO_CORPUS.into(),
        title: "Helios Router replicated cache upgrade".into(),
        content: "Upgraded Helios Router and Edge Gateway to a replicated Valkey Cache cluster with 2 GB memory limit and 64 pooled connections after load testing.".into(),
        source: "demo-seed".into(),
    })?;

    let fact_b = store.add_fact(&NewFact {
        episode_id: ep2.id,
        statement: "Helios Router uses replicated Valkey Cache cluster with 2 GB memory limit and 64 pooled connections.".into(),
        confidence: 0.97,
        status: "active".into(),
        valid_from: Some("2026-06-15T14:00:00Z".into()),
        valid_until: None,
        supersedes_fact_id: Some(fact_a.id),
        subject: Some("Helios Router".into()),
        predicate: Some("cache_backend".into()),
        object: Some("replicated Valkey Cache cluster (2 GB)".into()),
        aliases: vec!["Valkey Cache".into(), "Edge Gateway".into()],
        auto_supersede: false,
    })?;

    let ep3 = store.add_episode(&NewEpisode {
        layer: DEMO_LAYER.into(),
        corpus: DEMO_CORPUS.into(),
        title: "Edge Gateway circuit breaker tuning".into(),
        content: "Tuned Edge Gateway circuit breaker protecting Helios Router and Valkey Cache to use a 30-second cooldown with half-open probe verification.".into(),
        source: "demo-seed".into(),
    })?;

    let _fact_c = store.add_fact(&NewFact {
        episode_id: ep3.id,
        statement: "Edge Gateway protects Helios Router with a 30-second circuit breaker cooldown and half-open probe.".into(),
        confidence: 0.95,
        status: "active".into(),
        valid_from: Some("2026-07-02T11:30:00Z".into()),
        valid_until: None,
        supersedes_fact_id: None,
        subject: Some("Edge Gateway".into()),
        predicate: Some("circuit_breaker_cooldown".into()),
        object: Some("30 seconds with half-open probe".into()),
        aliases: vec!["Helios Router".into(), "Valkey Cache".into()],
        auto_supersede: false,
    })?;

    // 3. Clustered Memory Scenes
    let scene_report =
        scenes::rebuild_scenes(store.connection(), Some(DEMO_CORPUS), 365 * 86_400)?;
    store.record_audit(
        "scenes_rebuild",
        "system",
        DEMO_CORPUS,
        &format!("scenes:{DEMO_CORPUS}"),
        &format!(
            "Demo rebuilt {} thematic memory scene(s) with {} member(s)",
            scene_report.scenes_rebuilt, scene_report.total_members
        ),
    )?;
    ensure!(
        scene_report.scenes_rebuilt > 0,
        "demo seed expected at least one clustered memory scene"
    );

    // 4. Two active Foresight States (1 upcoming reminder, 1 entity-triggered blocker)
    let upcoming_due = (Utc::now() + Duration::days(3)).to_rfc3339();
    let f1 = scenes::add_foresight(
        store.connection(),
        &NewForesightState {
            corpus: DEMO_CORPUS.into(),
            title: "Verify staging TLS certificate renewal".into(),
            description: "Confirm automated certificate rotation for Helios Router staging ingress completes cleanly before the renewal window closes.".into(),
            trigger_entities: vec!["Helios Router".into(), "Edge Gateway".into()],
            due_at: Some(upcoming_due),
            priority: 4,
            source_episode_id: Some(ep2.id),
        },
    )?;
    store.record_audit(
        "foresight_add",
        "foresight",
        &f1.corpus,
        &format!("foresight:{}", f1.id),
        &f1.title,
    )?;

    let f2 = scenes::add_foresight(
        store.connection(),
        &NewForesightState {
            corpus: DEMO_CORPUS.into(),
            title: "Valkey Cache failover drill required before schema v4 rollout".into(),
            description: "Blocker: do not promote schema v4 migration until replicated Valkey Cache failover stays under the 40 ms Edge Gateway latency budget.".into(),
            trigger_entities: vec![
                "Valkey Cache".into(),
                "Helios Router".into(),
                "Edge Gateway".into(),
            ],
            due_at: None,
            priority: 5,
            source_episode_id: Some(ep3.id),
        },
    )?;
    store.record_audit(
        "foresight_add",
        "foresight",
        &f2.corpus,
        &format!("foresight:{}", f2.id),
        &f2.title,
    )?;

    // 5. Two Procedural Agent Trajectories with realistic success/failure counts
    let traj_latency_steps = vec![
        "Inspect Edge Gateway p99 latency and upstream timeout counters".into(),
        "Check Valkey Cache pool saturation and eviction rate".into(),
        "Verify Helios Router circuit breaker half-open probes before shifting traffic".into(),
    ];
    for outcome in ["failure", "success", "success", "success"] {
        let t = scenes::record_trajectory(
            store.connection(),
            &RecordTrajectoryRequest {
                corpus: DEMO_CORPUS.into(),
                task_pattern: "Diagnose Helios Router latency spike".into(),
                trigger_entities: vec![
                    "Helios Router".into(),
                    "Valkey Cache".into(),
                    "Edge Gateway".into(),
                ],
                steps: traj_latency_steps.clone(),
                outcome: outcome.into(),
                lesson: "Pool saturation precedes cache evictions by two minutes; inspect pool metrics first.".into(),
            },
        )?;
        if outcome == "success" {
            store.record_audit(
                "trajectory_record",
                "procedural",
                &t.corpus,
                &format!("trajectory:{}", t.id),
                &t.task_pattern,
            )?;
        }
    }

    let traj_reload_steps = vec![
        "Validate Valkey Cache memory limit and pool cap in staging".into(),
        "Reload replica nodes first and verify replication lag stays below 50 ms".into(),
        "Promote replica and reload former primary under canary monitoring".into(),
    ];
    for _ in 0..3 {
        let t = scenes::record_trajectory(
            store.connection(),
            &RecordTrajectoryRequest {
                corpus: DEMO_CORPUS.into(),
                task_pattern: "Run zero-downtime Valkey Cache reload".into(),
                trigger_entities: vec!["Valkey Cache".into(), "Helios Router".into()],
                steps: traj_reload_steps.clone(),
                outcome: "success".into(),
                lesson: "Confirm replica replication lag stays below 50 ms before promoting failover.".into(),
            },
        )?;
        store.record_audit(
            "trajectory_record",
            "procedural",
            &t.corpus,
            &format!("trajectory:{}", t.id),
            &t.task_pattern,
        )?;
    }

    // 6. Verify tamper-evident SHA-256 hash chain
    let ledger = store.verify_ledger()?;
    ensure!(
        ledger.ok && ledger.chained_entries > 0,
        "demo ledger verification failed: {:?}",
        ledger.reason
    );

    // 7. Compile sample context pack across all layers
    let sample_query = "Helios Router Valkey Cache latency failover";
    let compiled = compiler::compile_context(
        config,
        &CompileRequest {
            query: sample_query.into(),
            ..CompileRequest::default()
        },
    )?;

    let selected_kinds: Vec<String> = compiled
        .selected
        .iter()
        .map(|item| item.kind.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let all_foresight =
        scenes::list_foresight(store.connection(), Some(DEMO_CORPUS), Some("open"), 50)?;
    let all_trajectories = scenes::list_trajectories(store.connection(), Some(DEMO_CORPUS), 50)?;

    Ok(DemoSeedSummary {
        mode: "serve".into(),
        bind: config.bind.to_string(),
        vault_pages: idx.pages.len(),
        core_blocks: vec![core_block.block_key],
        episodes: 3,
        facts: 3,
        superseded_fact_id: fact_a.id,
        current_fact_id: fact_b.id,
        as_of_historical_ts: DEMO_HISTORICAL_AS_OF.into(),
        scenes: scene_report.scenes_rebuilt,
        foresight: all_foresight.len(),
        trajectories: all_trajectories.len(),
        ledger_ok: ledger.ok,
        ledger_entries: ledger.total_entries,
        compiled_context: {
            let used = compiled.tokens_used;
            let budget = compiled.token_budget;
            DemoCompiledSummary {
                query: compiled.query,
                tokens_used: used,
                token_budget: budget,
            selected_count: compiled.selected.len(),
            selected_kinds,
                dropped_count: compiled.dropped.len(),
                compiled_text: compiled.compiled_text,
            }
        },
    })
}

pub fn run_demo(opts: &DemoOptions) -> Result<()> {
    ensure!(opts.port > 0, "demo port must be in 1..=65535");
    let temp = tempfile::Builder::new()
        .prefix("thaladex-demo-")
        .tempdir()
        .context("create temporary demo workspace")?;
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700))?;

    let vault_dir = temp.path().join("vault");
    let state_dir = temp.path().join("state");
    ensure_dir_no_symlink(&vault_dir, "demo vault directory", Some(0o700))?;
    ensure_dir_no_symlink(&state_dir, "demo state directory", Some(0o700))?;

    let canonical_vault = fs::canonicalize(&vault_dir)?;
    let canonical_state = fs::canonicalize(&state_dir)?;
    fs::set_permissions(&canonical_state, fs::Permissions::from_mode(0o700))?;

    let config = build_demo_config(canonical_vault, canonical_state, opts.port)?;
    let mut summary = seed_demo_workspace(&config)?;

    if opts.seed_only {
        summary.mode = "seed-only".into();
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }

    println!("Thaladex demo server ready (ephemeral workspace cleaned up on exit):");
    println!("  Viewer UI: http://{}/viewer", config.bind);
    println!("  Folio UI:  http://{}/folio", config.bind);
    println!("  Health:    http://{}/health", config.bind);
    println!(
        "  Seeded:    {} vault pages, {} episodes, {} facts, {} scene(s), {} foresight, {} trajectories (ledger ok: {})",
        summary.vault_pages,
        summary.episodes,
        summary.facts,
        summary.scenes,
        summary.foresight,
        summary.trajectories,
        summary.ledger_ok
    );
    println!("Press Ctrl-C to stop.");

    let result = http::serve(config);
    drop(temp);
    result
}
