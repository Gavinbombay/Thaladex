use crate::{
    memory::{
        MAX_LABEL_CHARS, canonical_utc_rfc3339, canonicalize_entity_name, validate_label,
        validate_timestamp,
    },
    redaction,
};
use anyhow::{Context, Result, bail, ensure};
use chrono::{DateTime, Duration, Utc};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt,
    sync::{Mutex, OnceLock},
};

pub const DEFAULT_TEMPORAL_WINDOW_SECS: i64 = 14 * 24 * 3600;
pub const MIN_TEMPORAL_WINDOW_SECS: i64 = 60;
pub const MAX_TEMPORAL_WINDOW_SECS: i64 = 365 * 24 * 3600;
pub const DEFAULT_FORESIGHT_HORIZON_SECS: i64 = 7 * 24 * 3600;
pub const MAX_FORESIGHT_TITLE_CHARS: usize = 256;
pub const MAX_FORESIGHT_DESC_CHARS: usize = 4_096;
pub const MAX_TRAJECTORY_PATTERN_CHARS: usize = 256;
pub const MAX_TRAJECTORY_LESSON_CHARS: usize = 2_048;
pub const MAX_TRAJECTORY_STEP_CHARS: usize = 1_024;
pub const MAX_TRAJECTORY_STEPS: usize = 64;
pub const MAX_TRIGGER_ENTITIES: usize = 32;
pub const MAX_SCENE_ITEMS_PER_CORPUS: i64 = 10_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotFoundError {
    pub entity: &'static str,
    pub id: i64,
}

impl fmt::Display for NotFoundError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NOT_FOUND: {} {} does not exist", self.entity, self.id)
    }
}

impl std::error::Error for NotFoundError {}

pub fn is_not_found(err: &anyhow::Error) -> Option<&NotFoundError> {
    err.downcast_ref::<NotFoundError>()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneMember {
    pub scene_id: i64,
    pub record_kind: String,
    pub record_id: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryScene {
    pub id: i64,
    pub corpus: String,
    pub title: String,
    pub summary: String,
    pub centroid_entities: Vec<String>,
    pub start_at: String,
    pub end_at: String,
    pub member_count: i64,
    pub updated_at: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub members: Vec<SceneMember>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RebuildScenesReport {
    pub scenes_rebuilt: usize,
    pub corpora_processed: usize,
    pub total_members: usize,
    pub scenes: Vec<MemoryScene>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneMatch {
    pub scene: MemoryScene,
    pub score: f64,
    pub matched_entities: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForesightState {
    pub id: i64,
    pub corpus: String,
    pub title: String,
    pub description: String,
    pub trigger_entities: Vec<String>,
    pub due_at: Option<String>,
    pub status: String,
    pub priority: i64,
    pub source_episode_id: Option<i64>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewForesightState {
    #[serde(default = "default_corpus")]
    pub corpus: String,
    pub title: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub trigger_entities: Vec<String>,
    #[serde(default)]
    pub due_at: Option<String>,
    #[serde(default = "default_priority")]
    pub priority: i64,
    #[serde(default)]
    pub source_episode_id: Option<i64>,
}

impl Default for NewForesightState {
    fn default() -> Self {
        Self {
            corpus: default_corpus(),
            title: String::new(),
            description: String::new(),
            trigger_entities: Vec::new(),
            due_at: None,
            priority: default_priority(),
            source_episode_id: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForesightMatch {
    pub foresight: ForesightState,
    pub score: f64,
    pub match_reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTrajectory {
    pub id: i64,
    pub corpus: String,
    pub task_pattern: String,
    pub trigger_entities: Vec<String>,
    pub steps: Vec<String>,
    pub outcome: String,
    pub lesson: String,
    pub success_count: i64,
    pub failure_count: i64,
    pub confidence: f64,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordTrajectoryRequest {
    #[serde(default = "default_corpus")]
    pub corpus: String,
    pub task_pattern: String,
    #[serde(default)]
    pub trigger_entities: Vec<String>,
    #[serde(default)]
    pub steps: Vec<String>,
    #[serde(default = "default_outcome")]
    pub outcome: String,
    #[serde(default)]
    pub lesson: String,
}

impl Default for RecordTrajectoryRequest {
    fn default() -> Self {
        Self {
            corpus: default_corpus(),
            task_pattern: String::new(),
            trigger_entities: Vec::new(),
            steps: Vec::new(),
            outcome: default_outcome(),
            lesson: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryMatch {
    pub trajectory: AgentTrajectory,
    pub score: f64,
    pub overlap: f64,
    pub success_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProactiveContextSignals {
    pub query: String,
    pub corpus: Option<String>,
    pub as_of: String,
    pub foresight: Vec<ForesightMatch>,
    pub scenes: Vec<SceneMatch>,
    pub trajectories: Vec<TrajectoryMatch>,
}

fn default_corpus() -> String {
    "default".to_string()
}

fn default_priority() -> i64 {
    3
}

fn default_outcome() -> String {
    "success".to_string()
}

struct ImmediateTx<'a> {
    conn: &'a Connection,
    active: bool,
}

impl<'a> ImmediateTx<'a> {
    fn begin(conn: &'a Connection) -> Result<Self> {
        if conn.is_autocommit() {
            conn.execute_batch("BEGIN IMMEDIATE;")?;
            Ok(Self { conn, active: true })
        } else {
            Ok(Self {
                conn,
                active: false,
            })
        }
    }

    fn commit(mut self) -> Result<()> {
        if self.active {
            self.conn.execute_batch("COMMIT;")?;
            self.active = false;
        }
        Ok(())
    }
}

impl Drop for ImmediateTx<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.conn.execute_batch("ROLLBACK;");
            self.active = false;
        }
    }
}

fn check_secret_text(text: &str) -> Result<()> {
    redaction::check_secrets(text).map_err(anyhow::Error::from)
}

fn validate_optional_corpus(corpus: Option<&str>) -> Result<Option<&str>> {
    if let Some(c) = corpus {
        let trimmed = c.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        check_secret_text(trimmed)?;
        validate_label(trimmed, "corpus")?;
        Ok(Some(trimmed))
    } else {
        Ok(None)
    }
}

/// Idempotently creates the cognitive scenes, foresight states, and agent
/// trajectories tables and indexes. Safe to call on every `MemoryStore::open`
/// with near-zero overhead once initialized.
pub fn ensure_scenes_schema(conn: &Connection) -> Result<()> {
    let existing: i64 = conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master
         WHERE type = 'table'
           AND name IN ('mem_scenes', 'scene_members', 'foresight_states', 'agent_trajectories')",
        [],
        |r| r.get(0),
    )?;
    if existing == 4 {
        return Ok(());
    }

    static SCENES_INIT_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let _guard = SCENES_INIT_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let recheck: i64 = conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master
         WHERE type = 'table'
           AND name IN ('mem_scenes', 'scene_members', 'foresight_states', 'agent_trajectories')",
        [],
        |r| r.get(0),
    )?;
    if recheck == 4 {
        return Ok(());
    }

    let tx = ImmediateTx::begin(conn)?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS mem_scenes (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             corpus TEXT NOT NULL,
             title TEXT NOT NULL,
             summary TEXT NOT NULL,
             centroid_entities_json TEXT NOT NULL,
             start_at TEXT NOT NULL,
             end_at TEXT NOT NULL,
             member_count INTEGER NOT NULL,
             updated_at TEXT NOT NULL
         );
         CREATE TABLE IF NOT EXISTS scene_members (
             scene_id INTEGER NOT NULL REFERENCES mem_scenes(id) ON DELETE CASCADE,
             record_kind TEXT NOT NULL CHECK(record_kind IN ('episode', 'fact')),
             record_id INTEGER NOT NULL,
             PRIMARY KEY (scene_id, record_kind, record_id)
         );
         CREATE TABLE IF NOT EXISTS foresight_states (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             corpus TEXT NOT NULL,
             title TEXT NOT NULL,
             description TEXT NOT NULL,
             trigger_entities_json TEXT NOT NULL,
             due_at TEXT,
             status TEXT NOT NULL CHECK(status IN ('open', 'resolved', 'expired')),
             priority INTEGER NOT NULL CHECK(priority BETWEEN 1 AND 5),
             source_episode_id INTEGER REFERENCES episodes(id) ON DELETE SET NULL,
             created_at TEXT NOT NULL,
             updated_at TEXT NOT NULL
         );
         CREATE TABLE IF NOT EXISTS agent_trajectories (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             corpus TEXT NOT NULL,
             task_pattern TEXT NOT NULL,
             trigger_entities_json TEXT NOT NULL,
             steps_json TEXT NOT NULL,
             outcome TEXT NOT NULL CHECK(outcome IN ('success', 'failure', 'partial')),
             lesson TEXT NOT NULL,
             success_count INTEGER NOT NULL DEFAULT 0,
             failure_count INTEGER NOT NULL DEFAULT 0,
             confidence REAL NOT NULL,
             created_at TEXT NOT NULL,
             updated_at TEXT NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_mem_scenes_corpus_updated
             ON mem_scenes(corpus, updated_at DESC);
         CREATE INDEX IF NOT EXISTS idx_mem_scenes_corpus_time
             ON mem_scenes(corpus, start_at, end_at);
         CREATE INDEX IF NOT EXISTS idx_scene_members_record
             ON scene_members(record_kind, record_id);
         CREATE INDEX IF NOT EXISTS idx_foresight_corpus_status_due
             ON foresight_states(corpus, status, due_at);
         CREATE INDEX IF NOT EXISTS idx_foresight_status_priority
             ON foresight_states(status, priority DESC, updated_at DESC);
         CREATE INDEX IF NOT EXISTS idx_trajectories_corpus_pattern
             ON agent_trajectories(corpus, task_pattern);
         CREATE INDEX IF NOT EXISTS idx_trajectories_corpus_conf
             ON agent_trajectories(corpus, confidence DESC, updated_at DESC);",
    )?;
    tx.commit()?;
    Ok(())
}

fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the"
            | "and"
            | "for"
            | "with"
            | "from"
            | "that"
            | "this"
            | "into"
            | "onto"
            | "over"
            | "under"
            | "have"
            | "has"
            | "had"
            | "were"
            | "was"
            | "are"
            | "been"
            | "being"
            | "will"
            | "would"
            | "could"
            | "should"
            | "about"
            | "after"
            | "before"
            | "when"
            | "where"
            | "what"
            | "which"
            | "who"
            | "whom"
            | "why"
            | "how"
            | "then"
            | "than"
            | "also"
            | "only"
            | "just"
            | "very"
            | "more"
            | "most"
            | "some"
            | "such"
            | "each"
            | "both"
            | "all"
            | "any"
            | "not"
            | "but"
            | "can"
            | "may"
            | "might"
            | "must"
            | "its"
            | "our"
            | "your"
            | "their"
            | "they"
            | "them"
            | "there"
            | "here"
            | "you"
            | "we"
            | "he"
            | "she"
            | "it"
            | "of"
            | "in"
            | "to"
            | "on"
            | "at"
            | "by"
            | "as"
            | "is"
            | "be"
            | "or"
            | "an"
            | "if"
            | "no"
            | "so"
            | "up"
            | "do"
            | "did"
            | "does"
            | "set"
            | "run"
            | "use"
            | "via"
            | "per"
    )
}

fn is_boilerplate_entity(ent: &str) -> bool {
    matches!(
        ent,
        "" | "default"
            | "system"
            | "agent"
            | "memory"
            | "user"
            | "note"
            | "notes"
            | "update"
            | "updated"
            | "config"
            | "issue"
            | "task"
            | "file"
            | "test"
            | "data"
            | "error"
            | "status"
            | "report"
            | "change"
            | "check"
            | "verified"
            | "configured"
            | "added"
            | "fixed"
            | "created"
            | "moved"
            | "changed"
            | "checked"
            | "running"
            | "enabled"
            | "disabled"
            | "active"
            | "inactive"
            | "true"
            | "false"
            | "none"
            | "null"
            | "episode"
            | "fact"
            | "scene"
            | "initial"
            | "final"
            | "next"
            | "first"
            | "second"
            | "third"
            | "ensure"
            | "verify"
            | "enable"
            | "disable"
            | "summary"
    )
}

fn extract_terms(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for raw in text.split(|c: char| !c.is_alphanumeric()) {
        if raw.len() < 2 {
            continue;
        }
        let lower = raw.to_ascii_lowercase();
        if !is_stopword(&lower) {
            out.insert(lower);
        }
    }
    out
}

fn clean_word_edges(raw: &str) -> &str {
    raw.trim_matches(|c: char| {
        matches!(
            c,
            '"' | '\'' | '`' | ',' | ';' | ':' | '!' | '?' | '(' | ')' | '[' | ']' | '{' | '}'
                | '<' | '>' | '.' | '/' | '\\'
        )
    })
}

fn is_sentence_lead_word(lower: &str) -> bool {
    is_stopword(lower)
        || is_boilerplate_entity(lower)
        || matches!(
            lower,
            "during"
                | "while"
                | "these"
                | "those"
                | "new"
                | "old"
                | "ran"
                | "deploy"
                | "deployed"
                | "upgrade"
                | "upgraded"
                | "install"
                | "installed"
                | "restart"
                | "restarted"
                | "renew"
                | "renewed"
                | "rotate"
                | "rotated"
                | "build"
                | "built"
                | "apply"
                | "applied"
                | "sync"
                | "synced"
        )
}

fn extract_salient_entities(text: &str) -> BTreeSet<String> {
    let mut entities = BTreeSet::new();

    // 1. Technical identifiers with dots, underscores, hyphens, or mixed alpha+digits.
    for raw in text.split_whitespace() {
        let cleaned = clean_word_edges(raw);
        if cleaned.len() < 2 || cleaned.len() > 64 {
            continue;
        }
        let has_alpha = cleaned.chars().any(|c| c.is_ascii_alphabetic());
        let has_digit = cleaned.chars().any(|c| c.is_ascii_digit());
        let has_tech_sep = cleaned.contains('.') || cleaned.contains('_') || cleaned.contains('-');
        if has_alpha && (has_tech_sep || has_digit) {
            let canon = canonicalize_entity_name(cleaned);
            if canon.len() >= 2 && !is_boilerplate_entity(&canon) && !is_stopword(&canon) {
                entities.insert(canon);
            }
        }
    }

    // 2. Proper-noun / capitalized token runs (1..=3 words, allowing trailing model numbers).
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut i = 0usize;
    while i < words.len() {
        let w = clean_word_edges(words[i]);
        let starts_upper = w.chars().next().is_some_and(|c| c.is_ascii_uppercase());
        let lower = w.to_ascii_lowercase();
        if starts_upper && w.len() >= 2 && !is_sentence_lead_word(&lower) {
            let mut phrase = vec![w];
            let mut j = i + 1;
            while j < words.len() && phrase.len() < 3 {
                if words[j - 1].ends_with(['.', ',', ';', ':', '!', '?']) {
                    break;
                }
                let next_w = clean_word_edges(words[j]);
                if next_w.is_empty() {
                    break;
                }
                let next_upper = next_w.chars().next().is_some_and(|c| c.is_ascii_uppercase());
                let next_digit = next_w.chars().next().is_some_and(|c| c.is_ascii_digit());
                let next_lower = next_w.to_ascii_lowercase();
                if (next_upper && !is_sentence_lead_word(&next_lower)) || next_digit {
                    phrase.push(next_w);
                    j += 1;
                } else {
                    break;
                }
            }

            let joined = phrase.join(" ");
            let canon_full = canonicalize_entity_name(&joined);
            if canon_full.len() >= 2
                && !is_boilerplate_entity(&canon_full)
                && !is_stopword(&canon_full)
            {
                entities.insert(canon_full);
            }
            for part in &phrase {
                if part.chars().any(|c| c.is_ascii_alphabetic()) {
                    let canon_part = canonicalize_entity_name(part);
                    if canon_part.len() >= 2
                        && !is_boilerplate_entity(&canon_part)
                        && !is_stopword(&canon_part)
                    {
                        entities.insert(canon_part);
                    }
                }
            }
            if phrase.len() == 3 {
                let tail = format!("{} {}", phrase[1], phrase[2]);
                let canon_tail = canonicalize_entity_name(&tail);
                if canon_tail.len() >= 2
                    && !is_boilerplate_entity(&canon_tail)
                    && !is_stopword(&canon_tail)
                {
                    entities.insert(canon_tail);
                }
            }

            i = j;
        } else {
            i += 1;
        }
    }

    // 3. Fallback when text has no capitalized or technical tokens: top 3 longest content tokens.
    if entities.is_empty() {
        let mut fallback: Vec<String> = extract_terms(text)
            .into_iter()
            .filter(|t| t.len() >= 4 && !is_boilerplate_entity(t))
            .collect();
        fallback.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        for tok in fallback.into_iter().take(3) {
            entities.insert(tok);
        }
    }

    if entities.len() > 16 {
        entities.into_iter().take(16).collect()
    } else {
        entities
    }
}

fn normalize_entity_list(raw: &[String], max_items: usize) -> Result<Vec<String>> {
    ensure!(
        raw.len() <= max_items,
        "trigger_entities cannot exceed {max_items} items"
    );
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for item in raw {
        ensure!(
            item.chars().count() <= MAX_LABEL_CHARS,
            "trigger_entity exceeds {MAX_LABEL_CHARS} chars"
        );
        check_secret_text(item)?;
        let canon = canonicalize_entity_name(item);
        if !canon.is_empty() && seen.insert(canon.clone()) {
            out.push(canon);
        }
    }
    Ok(out)
}

fn normalize_task_pattern(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let keep = max_chars.saturating_sub(3);
    let prefix: String = s.chars().take(keep).collect();
    format!("{prefix}...")
}

fn parse_ts_secs(ts: &str) -> i64 {
    DateTime::parse_from_rfc3339(ts)
        .map(|d| d.timestamp())
        .unwrap_or(0)
}

fn canonicalize_ts_or_keep(ts: &str) -> String {
    DateTime::parse_from_rfc3339(ts)
        .map(|d| canonical_utc_rfc3339(d.with_timezone(&Utc)))
        .unwrap_or_else(|_| ts.to_string())
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] = self.rank[ra].saturating_add(1);
        }
    }
}

struct ClusterItem {
    record_kind: &'static str,
    record_id: i64,
    episode_id: i64,
    ts_canonical: String,
    ts_secs: i64,
    title: String,
    snippet: String,
    entities: BTreeSet<String>,
}

/// Deterministically clusters active episodes and facts into thematic scenes
/// using shared normalized entities and temporal proximity, replacing stale
/// scenes transactionally for the requested corpus (or all corpora when None).
pub fn rebuild_scenes(
    conn: &Connection,
    corpus: Option<&str>,
    temporal_window_secs: i64,
) -> Result<RebuildScenesReport> {
    ensure_scenes_schema(conn)?;
    let corpus = validate_optional_corpus(corpus)?;
    let window = temporal_window_secs.clamp(MIN_TEMPORAL_WINDOW_SECS, MAX_TEMPORAL_WINDOW_SECS);

    let corpora: Vec<String> = if let Some(c) = corpus {
        vec![c.to_string()]
    } else {
        let mut set = BTreeSet::new();
        for sql in [
            "SELECT DISTINCT corpus FROM episodes",
            "SELECT DISTINCT corpus FROM facts WHERE status = 'active'",
            "SELECT DISTINCT corpus FROM mem_scenes",
        ] {
            let mut stmt = conn.prepare(sql)?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
            for row in rows {
                set.insert(row?);
            }
        }
        set.into_iter().collect()
    };

    let now = canonical_utc_rfc3339(Utc::now());
    let mut rebuilt_scenes = Vec::new();
    let mut total_members = 0usize;

    let tx = ImmediateTx::begin(conn)?;

    for target_corpus in &corpora {
        struct FactRow {
            id: i64,
            episode_id: i64,
            statement: String,
            valid_from: String,
        }
        let facts: Vec<FactRow> = {
            let mut stmt = conn.prepare(
                "SELECT id, episode_id, statement, valid_from
                 FROM facts
                 WHERE corpus = ?1 AND status = 'active'
                   AND valid_from <= ?3 AND (valid_until IS NULL OR valid_until > ?3)
                   AND NOT EXISTS(SELECT 1 FROM episodes e WHERE e.id=facts.episode_id AND e.event_time > ?3)
                 ORDER BY valid_from ASC, id ASC
                 LIMIT ?2",
            )?;
            stmt.query_map(params![target_corpus, MAX_SCENE_ITEMS_PER_CORPUS, now], |r| {
                Ok(FactRow {
                    id: r.get(0)?,
                    episode_id: r.get(1)?,
                    statement: r.get(2)?,
                    valid_from: r.get(3)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut fact_entities_map: HashMap<i64, BTreeSet<String>> = HashMap::new();
        {
            let mut stmt = conn.prepare(
                "SELECT fe.fact_id, e.canonical_name
                 FROM fact_entities fe
                 JOIN facts f ON f.id = fe.fact_id
                 JOIN entities e ON e.id = fe.entity_id
                 WHERE f.corpus = ?1 AND f.status = 'active'",
            )?;
            let rows = stmt.query_map(params![target_corpus], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
            })?;
            for row in rows {
                let (fid, ename) = row?;
                let canon = canonicalize_entity_name(&ename);
                if canon.len() >= 2 && !is_boilerplate_entity(&canon) {
                    fact_entities_map.entry(fid).or_default().insert(canon);
                }
            }
        }

        struct EpRow {
            id: i64,
            title: String,
            content: String,
            created_at: String,
        }
        let episodes: Vec<EpRow> = {
            let mut stmt = conn.prepare(
                "SELECT id, title, content, created_at
                 FROM v06_parents e
                 WHERE corpus = ?1 AND (event_time IS NULL OR event_time <= ?3)
                   AND NOT EXISTS(SELECT 1 FROM facts f WHERE f.episode_id=e.id
                      AND (f.valid_from > ?3 OR f.valid_until <= ?3))
                 ORDER BY created_at ASC, id ASC
                 LIMIT ?2",
            )?;
            stmt.query_map(params![target_corpus, MAX_SCENE_ITEMS_PER_CORPUS, now], |r| {
                Ok(EpRow {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    content: r.get(2)?,
                    created_at: r.get(3)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut ep_fact_entities: HashMap<i64, BTreeSet<String>> = HashMap::new();
        let mut ep_earliest_fact_ts: HashMap<i64, (i64, String)> = HashMap::new();
        let mut fact_items = Vec::with_capacity(facts.len());

        for f in facts {
            let mut ents = fact_entities_map.remove(&f.id).unwrap_or_default();
            for extracted in extract_salient_entities(&f.statement) {
                ents.insert(extracted);
            }
            let ts_canon = canonicalize_ts_or_keep(&f.valid_from);
            let ts_secs = parse_ts_secs(&ts_canon);

            let entry = ep_fact_entities.entry(f.episode_id).or_default();
            for e in &ents {
                entry.insert(e.clone());
            }
            ep_earliest_fact_ts
                .entry(f.episode_id)
                .and_modify(|cur| {
                    if ts_secs < cur.0 || (ts_secs == cur.0 && ts_canon < cur.1) {
                        *cur = (ts_secs, ts_canon.clone());
                    }
                })
                .or_insert((ts_secs, ts_canon.clone()));

            fact_items.push(ClusterItem {
                record_kind: "fact",
                record_id: f.id,
                episode_id: f.episode_id,
                ts_canonical: ts_canon,
                ts_secs,
                title: truncate_chars(&f.statement, 100),
                snippet: truncate_chars(&f.statement, 140),
                entities: ents,
            });
        }

        let mut items = Vec::with_capacity(episodes.len() + fact_items.len());
        for ep in episodes {
            let mut ents = extract_salient_entities(&format!("{} {}", ep.title, ep.content));
            if let Some(child_ents) = ep_fact_entities.remove(&ep.id) {
                for e in child_ents {
                    ents.insert(e);
                }
            }
            let (ts_secs, ts_canon) = if let Some((fts, fcanon)) = ep_earliest_fact_ts.get(&ep.id) {
                (*fts, fcanon.clone())
            } else {
                let canon = canonicalize_ts_or_keep(&ep.created_at);
                (parse_ts_secs(&canon), canon)
            };
            items.push(ClusterItem {
                record_kind: "episode",
                record_id: ep.id,
                episode_id: ep.id,
                ts_canonical: ts_canon,
                ts_secs,
                title: ep.title.clone(),
                snippet: truncate_chars(&ep.title, 120),
                entities: ents,
            });
        }
        items.extend(fact_items);

        conn.execute(
            "DELETE FROM scene_members
             WHERE scene_id IN (SELECT id FROM mem_scenes WHERE corpus = ?1)",
            params![target_corpus],
        )?;
        conn.execute(
            "DELETE FROM mem_scenes WHERE corpus = ?1",
            params![target_corpus],
        )?;

        if items.is_empty() {
            continue;
        }

        items.sort_by(|a, b| {
            a.ts_secs
                .cmp(&b.ts_secs)
                .then_with(|| a.ts_canonical.cmp(&b.ts_canonical))
                .then_with(|| a.record_kind.cmp(b.record_kind))
                .then_with(|| a.record_id.cmp(&b.record_id))
        });

        let mut uf = UnionFind::new(items.len());

        let mut by_episode: HashMap<i64, Vec<usize>> = HashMap::new();
        for (idx, item) in items.iter().enumerate() {
            by_episode.entry(item.episode_id).or_default().push(idx);
        }
        for indices in by_episode.values() {
            for pair in indices.windows(2) {
                let a = pair[0];
                let b = pair[1];
                if (items[b].ts_secs - items[a].ts_secs).abs() <= window {
                    uf.union(a, b);
                }
            }
        }

        let mut entity_postings: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, item) in items.iter().enumerate() {
            for ent in &item.entities {
                entity_postings.entry(ent.clone()).or_default().push(idx);
            }
        }
        for indices in entity_postings.values() {
            for pair in indices.windows(2) {
                let a = pair[0];
                let b = pair[1];
                if (items[b].ts_secs - items[a].ts_secs).abs() <= window {
                    uf.union(a, b);
                }
            }
        }

        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for idx in 0..items.len() {
            let root = uf.find(idx);
            groups.entry(root).or_default().push(idx);
        }

        struct BuiltScene {
            title: String,
            summary: String,
            centroid_entities: Vec<String>,
            start_at: String,
            end_at: String,
            members: Vec<(&'static str, i64)>,
        }

        let mut built: Vec<BuiltScene> = Vec::with_capacity(groups.len());
        for member_indices in groups.values() {
            let mut entity_counts: HashMap<&str, usize> = HashMap::new();
            let mut ep_count = 0usize;
            let mut fact_count = 0usize;
            let mut start_at = items[member_indices[0]].ts_canonical.clone();
            let mut start_secs = items[member_indices[0]].ts_secs;
            let mut end_at = start_at.clone();
            let mut end_secs = start_secs;
            let mut ep_titles = Vec::new();
            let mut snippets = Vec::new();
            let mut seen_snippets = BTreeSet::new();
            let mut members = Vec::with_capacity(member_indices.len());

            for &idx in member_indices {
                let it = &items[idx];
                members.push((it.record_kind, it.record_id));
                if it.record_kind == "episode" {
                    ep_count += 1;
                    ep_titles.push(it.title.as_str());
                } else {
                    fact_count += 1;
                }
                if it.ts_secs < start_secs
                    || (it.ts_secs == start_secs && it.ts_canonical < start_at)
                {
                    start_secs = it.ts_secs;
                    start_at = it.ts_canonical.clone();
                }
                if it.ts_secs > end_secs || (it.ts_secs == end_secs && it.ts_canonical > end_at) {
                    end_secs = it.ts_secs;
                    end_at = it.ts_canonical.clone();
                }
                for ent in &it.entities {
                    *entity_counts.entry(ent.as_str()).or_insert(0) += 1;
                }
                if seen_snippets.insert(it.snippet.clone()) && snippets.len() < 3 {
                    snippets.push(it.snippet.clone());
                }
            }

            let mut ranked_entities: Vec<(&str, usize)> = entity_counts.into_iter().collect();
            ranked_entities.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            let centroid_entities: Vec<String> = ranked_entities
                .into_iter()
                .take(8)
                .map(|(e, _)| e.to_string())
                .collect();

            let lead_title = ep_titles
                .first()
                .copied()
                .unwrap_or_else(|| snippets.first().map(String::as_str).unwrap_or("Memory scene"));
            let title = if centroid_entities.is_empty() {
                truncate_chars(lead_title, 120)
            } else {
                let top_ents: Vec<&str> = centroid_entities
                    .iter()
                    .take(3)
                    .map(String::as_str)
                    .collect();
                truncate_chars(&format!("{}: {}", top_ents.join(", "), lead_title), 120)
            };

            let entities_clause = if centroid_entities.is_empty() {
                String::new()
            } else {
                format!(
                    " Entities: {}.",
                    centroid_entities
                        .iter()
                        .take(5)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            let summary = truncate_chars(
                &format!(
                    "{} episode(s), {} fact(s).{} Highlights: {}",
                    ep_count,
                    fact_count,
                    entities_clause,
                    snippets.join("; ")
                ),
                512,
            );

            built.push(BuiltScene {
                title,
                summary,
                centroid_entities,
                start_at,
                end_at,
                members,
            });
        }

        built.sort_by(|a, b| {
            b.end_at
                .cmp(&a.end_at)
                .then_with(|| b.start_at.cmp(&a.start_at))
                .then_with(|| a.title.cmp(&b.title))
        });

        for sc in built {
            let centroid_json = serde_json::to_string(&sc.centroid_entities)?;
            let member_count = sc.members.len() as i64;
            conn.execute(
                "INSERT INTO mem_scenes(
                     corpus, title, summary, centroid_entities_json,
                     start_at, end_at, member_count, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    target_corpus,
                    sc.title,
                    sc.summary,
                    centroid_json,
                    sc.start_at,
                    sc.end_at,
                    member_count,
                    now
                ],
            )?;
            let scene_id = conn.last_insert_rowid();
            let mut scene_members = Vec::with_capacity(sc.members.len());
            for (kind, rid) in sc.members {
                conn.execute(
                    "INSERT INTO scene_members(scene_id, record_kind, record_id)
                     VALUES (?1, ?2, ?3)",
                    params![scene_id, kind, rid],
                )?;
                scene_members.push(SceneMember {
                    scene_id,
                    record_kind: kind.to_string(),
                    record_id: rid,
                });
            }
            total_members += scene_members.len();
            rebuilt_scenes.push(MemoryScene {
                id: scene_id,
                corpus: target_corpus.clone(),
                title: sc.title,
                summary: sc.summary,
                centroid_entities: sc.centroid_entities,
                start_at: sc.start_at,
                end_at: sc.end_at,
                member_count,
                updated_at: now.clone(),
                members: scene_members,
            });
        }
    }

    tx.commit()?;

    Ok(RebuildScenesReport {
        scenes_rebuilt: rebuilt_scenes.len(),
        corpora_processed: corpora.len(),
        total_members,
        scenes: rebuilt_scenes,
    })
}

fn load_scene_members(conn: &Connection, scene_id: i64) -> Result<Vec<SceneMember>> {
    let mut stmt = conn.prepare(
        "SELECT scene_id, record_kind, record_id
         FROM scene_members
         WHERE scene_id = ?1
         ORDER BY record_kind ASC, record_id ASC",
    )?;
    let rows = stmt
        .query_map(params![scene_id], |r| {
            Ok(SceneMember {
                scene_id: r.get(0)?,
                record_kind: r.get(1)?,
                record_id: r.get(2)?,
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(rows)
}

fn row_to_scene(row: &rusqlite::Row<'_>) -> rusqlite::Result<MemoryScene> {
    let centroid_json: String = row.get(4)?;
    let centroid_entities: Vec<String> = serde_json::from_str(&centroid_json).unwrap_or_default();
    Ok(MemoryScene {
        id: row.get(0)?,
        corpus: row.get(1)?,
        title: row.get(2)?,
        summary: row.get(3)?,
        centroid_entities,
        start_at: row.get(5)?,
        end_at: row.get(6)?,
        member_count: row.get(7)?,
        updated_at: row.get(8)?,
        members: Vec::new(),
    })
}

pub fn list_scenes(
    conn: &Connection,
    corpus: Option<&str>,
    limit: usize,
) -> Result<Vec<MemoryScene>> {
    ensure_scenes_schema(conn)?;
    let corpus = validate_optional_corpus(corpus)?;
    let capped = limit.clamp(1, 100) as i64;
    let mut stmt = conn.prepare(
        "SELECT id, corpus, title, summary, centroid_entities_json,
                start_at, end_at, member_count, updated_at
         FROM mem_scenes
         WHERE (?1 IS NULL OR corpus = ?1)
           AND NOT EXISTS (
             SELECT 1 FROM scene_members m
             LEFT JOIN facts f ON m.record_kind='fact' AND f.id=m.record_id
             LEFT JOIN v06_parents p ON m.record_kind='episode' AND p.id=m.record_id
             WHERE m.scene_id=mem_scenes.id AND (
                (m.record_kind='fact' AND (f.id IS NULL OR f.status!='active' OR f.valid_from>?3 OR f.valid_until<=?3
                  OR EXISTS(SELECT 1 FROM episodes e WHERE e.id=f.episode_id AND e.event_time>?3)))
                OR (m.record_kind='episode' AND (p.id IS NULL OR p.event_time>?3
                  OR EXISTS(SELECT 1 FROM facts c WHERE c.episode_id=p.id AND (c.valid_from>?3 OR c.valid_until<=?3))))
             )
           )
         ORDER BY end_at DESC, updated_at DESC, id DESC
         LIMIT ?2",
    )?;
    let mut scenes = stmt
        .query_map(params![corpus, capped,canonical_utc_rfc3339(Utc::now())], row_to_scene)?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    for sc in &mut scenes {
        sc.members = load_scene_members(conn, sc.id)?;
    }
    Ok(scenes)
}

fn entity_match_score(
    query_lower: &str,
    query_terms: &BTreeSet<String>,
    query_entities: &BTreeSet<String>,
    target_entities: &[String],
) -> (f64, Vec<String>) {
    if target_entities.is_empty() {
        return (0.0, Vec::new());
    }
    let mut matched = Vec::new();
    for ent in target_entities {
        let ent_terms = extract_terms(ent);
        let direct = query_entities.contains(ent) || query_terms.contains(ent);
        let phrase_hit = ent.len() >= 3 && query_lower.contains(ent.as_str());
        let all_parts = !ent_terms.is_empty() && ent_terms.is_subset(query_terms);
        if direct || phrase_hit || all_parts {
            matched.push(ent.clone());
        }
    }
    if matched.is_empty() {
        return (0.0, matched);
    }
    let coverage = matched.len() as f64 / target_entities.len().min(6) as f64;
    (coverage.min(1.0), matched)
}

fn term_overlap_score(query_terms: &BTreeSet<String>, doc_terms: &BTreeSet<String>) -> f64 {
    if query_terms.is_empty() || doc_terms.is_empty() {
        return 0.0;
    }
    let inter = query_terms.intersection(doc_terms).count();
    if inter == 0 {
        return 0.0;
    }
    let union = query_terms.len() + doc_terms.len() - inter;
    let query_cov = inter as f64 / query_terms.len() as f64;
    let jaccard = inter as f64 / union.max(1) as f64;
    0.65 * query_cov + 0.35 * jaccard
}

pub fn match_scenes(
    conn: &Connection,
    query: &str,
    corpus: Option<&str>,
    limit: usize,
) -> Result<Vec<SceneMatch>> {
    ensure_scenes_schema(conn)?;
    let corpus = validate_optional_corpus(corpus)?;
    let capped = limit.clamp(1, 100);
    let q_trim = query.trim();
    if q_trim.is_empty() {
        return Ok(Vec::new());
    }
    let query_lower = q_trim.to_ascii_lowercase();
    let query_terms = extract_terms(q_trim);
    let query_entities = extract_salient_entities(q_trim);

    let mut stmt = conn.prepare(
        "SELECT id, corpus, title, summary, centroid_entities_json,
                start_at, end_at, member_count, updated_at
         FROM mem_scenes
         WHERE (?1 IS NULL OR corpus = ?1)
           AND NOT EXISTS (
             SELECT 1 FROM scene_members m
             LEFT JOIN facts f ON m.record_kind='fact' AND f.id=m.record_id
             LEFT JOIN v06_parents p ON m.record_kind='episode' AND p.id=m.record_id
             WHERE m.scene_id=mem_scenes.id AND (
                (m.record_kind='fact' AND (f.id IS NULL OR f.status!='active' OR f.valid_from>?2 OR f.valid_until<=?2
                  OR EXISTS(SELECT 1 FROM episodes e WHERE e.id=f.episode_id AND e.event_time>?2)))
                OR (m.record_kind='episode' AND (p.id IS NULL OR p.event_time>?2
                  OR EXISTS(SELECT 1 FROM facts c WHERE c.episode_id=p.id AND (c.valid_from>?2 OR c.valid_until<=?2))))
             )
           )
         ORDER BY end_at DESC, id DESC
         LIMIT 500",
    )?;
    let candidates = stmt
        .query_map(params![corpus,canonical_utc_rfc3339(Utc::now())], row_to_scene)?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let mut scored = Vec::new();
    for mut scene in candidates {
        let (ent_score, matched_entities) = entity_match_score(
            &query_lower,
            &query_terms,
            &query_entities,
            &scene.centroid_entities,
        );
        let doc_text = format!(
            "{} {} {}",
            scene.title,
            scene.summary,
            scene.centroid_entities.join(" ")
        );
        let tok_score = term_overlap_score(&query_terms, &extract_terms(&doc_text));
        if ent_score <= 0.0 && tok_score <= 0.0 {
            continue;
        }
        let size_boost = 1.0 + ((scene.member_count.max(1) as f64).ln() * 0.12);
        let score = (ent_score * 1.8 + tok_score * 1.2) * size_boost;
        scene.members = load_scene_members(conn, scene.id)?;
        scored.push(SceneMatch {
            scene,
            score,
            matched_entities,
        });
    }

    scored.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.scene.end_at.cmp(&a.scene.end_at))
            .then_with(|| a.scene.id.cmp(&b.scene.id))
    });
    scored.truncate(capped);
    Ok(scored)
}

fn row_to_foresight(row: &rusqlite::Row<'_>) -> rusqlite::Result<ForesightState> {
    let trig_json: String = row.get(4)?;
    let trigger_entities: Vec<String> = serde_json::from_str(&trig_json).unwrap_or_default();
    Ok(ForesightState {
        id: row.get(0)?,
        corpus: row.get(1)?,
        title: row.get(2)?,
        description: row.get(3)?,
        trigger_entities,
        due_at: row.get(5)?,
        status: row.get(6)?,
        priority: row.get(7)?,
        source_episode_id: row.get(8)?,
        created_at: row.get(9)?,
        updated_at: row.get(10)?,
    })
}

pub fn add_foresight(conn: &Connection, req: &NewForesightState) -> Result<ForesightState> {
    ensure_scenes_schema(conn)?;

    let corpus = req.corpus.trim();
    check_secret_text(corpus)?;
    validate_label(corpus, "corpus")?;

    let title = req.title.trim();
    ensure!(
        !title.is_empty() && title.chars().count() <= MAX_FORESIGHT_TITLE_CHARS,
        "title must be 1..={MAX_FORESIGHT_TITLE_CHARS} chars"
    );
    check_secret_text(title)?;

    let description = req.description.trim();
    ensure!(
        description.chars().count() <= MAX_FORESIGHT_DESC_CHARS,
        "description exceeds {MAX_FORESIGHT_DESC_CHARS} chars"
    );
    check_secret_text(description)?;

    ensure!(
        (1..=5).contains(&req.priority),
        "priority must be within 1..=5"
    );

    let trigger_entities = normalize_entity_list(&req.trigger_entities, MAX_TRIGGER_ENTITIES)?;

    let due_at = if let Some(raw_due) = req.due_at.as_deref() {
        let trimmed = raw_due.trim();
        if trimmed.is_empty() {
            None
        } else {
            check_secret_text(trimmed)?;
            Some(validate_timestamp(trimmed, "due_at")?)
        }
    } else {
        None
    };

    if let Some(ep_id) = req.source_episode_id {
        ensure!(ep_id >= 1, "source_episode_id must be >= 1");
        let ep_corpus: Option<String> = conn
            .query_row(
                "SELECT corpus FROM episodes WHERE id = ?1",
                params![ep_id],
                |r| r.get(0),
            )
            .optional()?;
        match ep_corpus {
            Some(c) if c == corpus => {}
            Some(_) => bail!("source_episode_id belongs to a different corpus"),
            None => bail!("source_episode_id {ep_id} does not exist"),
        }
    }

    let now = canonical_utc_rfc3339(Utc::now());
    let trigger_json = serde_json::to_string(&trigger_entities)?;

    conn.execute(
        "INSERT INTO foresight_states(
             corpus, title, description, trigger_entities_json, due_at,
             status, priority, source_episode_id, created_at, updated_at
         ) VALUES (?1, ?2, ?3, ?4, ?5, 'open', ?6, ?7, ?8, ?9)",
        params![
            corpus,
            title,
            description,
            trigger_json,
            due_at,
            req.priority,
            req.source_episode_id,
            now,
            now
        ],
    )?;
    let id = conn.last_insert_rowid();

    Ok(ForesightState {
        id,
        corpus: corpus.to_string(),
        title: title.to_string(),
        description: description.to_string(),
        trigger_entities,
        due_at,
        status: "open".to_string(),
        priority: req.priority,
        source_episode_id: req.source_episode_id,
        created_at: now.clone(),
        updated_at: now,
    })
}

pub fn list_foresight(
    conn: &Connection,
    corpus: Option<&str>,
    status: Option<&str>,
    limit: usize,
) -> Result<Vec<ForesightState>> {
    ensure_scenes_schema(conn)?;
    let corpus = validate_optional_corpus(corpus)?;
    let status = if let Some(s) = status.map(str::trim).filter(|s| !s.is_empty()) {
        ensure!(
            matches!(s, "open" | "resolved" | "expired"),
            "status must be one of: open, resolved, expired"
        );
        Some(s)
    } else {
        None
    };
    let capped = limit.clamp(1, 100) as i64;
    let mut stmt = conn.prepare(
        "SELECT id, corpus, title, description, trigger_entities_json,
                due_at, status, priority, source_episode_id, created_at, updated_at
         FROM foresight_states
         WHERE (?1 IS NULL OR corpus = ?1)
           AND (?2 IS NULL OR status = ?2)
           AND NOT EXISTS(SELECT 1 FROM v06_sources s WHERE s.episode_id=source_episode_id)
         ORDER BY priority DESC,
                  COALESCE(due_at, '9999-12-31T23:59:59.999999999Z') ASC,
                  updated_at DESC,
                  id DESC
         LIMIT ?3",
    )?;
    let rows = stmt
        .query_map(params![corpus, status, capped], row_to_foresight)?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(rows)
}

pub fn resolve_foresight(
    conn: &Connection,
    id: i64,
    resolution_note: Option<&str>,
) -> Result<ForesightState> {
    ensure_scenes_schema(conn)?;
    ensure!(id >= 1, "foresight id must be >= 1");

    let clean_note = if let Some(note) = resolution_note {
        let trimmed = note.trim();
        if trimmed.is_empty() {
            None
        } else {
            ensure!(
                trimmed.chars().count() <= MAX_FORESIGHT_DESC_CHARS,
                "resolution note exceeds {MAX_FORESIGHT_DESC_CHARS} chars"
            );
            check_secret_text(trimmed)?;
            Some(trimmed.to_string())
        }
    } else {
        None
    };

    let tx = ImmediateTx::begin(conn)?;
    let existing: Option<ForesightState> = conn
        .query_row(
            "SELECT id, corpus, title, description, trigger_entities_json,
                    due_at, status, priority, source_episode_id, created_at, updated_at
             FROM foresight_states
             WHERE id = ?1",
            params![id],
            row_to_foresight,
        )
        .optional()?;
    let Some(mut item) = existing else {
        return Err(NotFoundError {
            entity: "foresight_state",
            id,
        }
        .into());
    };

    let now = canonical_utc_rfc3339(Utc::now());
    let new_desc = if let Some(note) = clean_note {
        if item.description.is_empty() {
            format!("Resolution: {note}")
        } else {
            truncate_chars(
                &format!("{} [Resolution: {}]", item.description, note),
                MAX_FORESIGHT_DESC_CHARS,
            )
        }
    } else {
        item.description.clone()
    };

    conn.execute(
        "UPDATE foresight_states
         SET status = 'resolved', description = ?1, updated_at = ?2
         WHERE id = ?3",
        params![new_desc, now, id],
    )?;
    tx.commit()?;

    item.status = "resolved".to_string();
    item.description = new_desc;
    item.updated_at = now;
    Ok(item)
}

pub fn expire_overdue_foresight(
    conn: &Connection,
    as_of: Option<&str>,
    corpus: Option<&str>,
) -> Result<usize> {
    ensure_scenes_schema(conn)?;
    let corpus = validate_optional_corpus(corpus)?;
    let server_now = Utc::now();
    let server_now_canon = canonical_utc_rfc3339(server_now);
    // Bound cutoff to real server UTC clock so callers can never forge future
    // timestamps to prematurely expire active foresight items, and always stamp
    // updated_at with the authoritative server clock.
    let cutoff_canon = match as_of.map(str::trim).filter(|s| !s.is_empty()) {
        Some(ts) => {
            let parsed_canon = validate_timestamp(ts, "as_of")?;
            let parsed_dt = DateTime::parse_from_rfc3339(&parsed_canon)
                .context("parse canonical as_of")?
                .with_timezone(&Utc);
            if parsed_dt > server_now {
                server_now_canon.clone()
            } else {
                parsed_canon
            }
        }
        None => server_now_canon.clone(),
    };

    let tx = ImmediateTx::begin(conn)?;
    let changed = conn.execute(
        "UPDATE foresight_states
         SET status = 'expired', updated_at = ?1
         WHERE status = 'open'
           AND due_at IS NOT NULL
           AND due_at < ?2
           AND (?3 IS NULL OR corpus = ?3)",
        params![server_now_canon, cutoff_canon, corpus],
    )?;
    tx.commit()?;
    Ok(changed)
}

pub fn query_active_foresight(
    conn: &Connection,
    query: &str,
    as_of: Option<&str>,
    corpus: Option<&str>,
    limit: usize,
) -> Result<Vec<ForesightMatch>> {
    query_active_foresight_with_options(
        conn,
        query,
        as_of,
        corpus,
        limit,
        DEFAULT_FORESIGHT_HORIZON_SECS,
        false,
    )
}

pub fn query_active_foresight_with_options(
    conn: &Connection,
    query: &str,
    as_of: Option<&str>,
    corpus: Option<&str>,
    limit: usize,
    horizon_secs: i64,
    auto_expire: bool,
) -> Result<Vec<ForesightMatch>> {
    ensure_scenes_schema(conn)?;
    let corpus = validate_optional_corpus(corpus)?;
    let as_of_canon = match as_of.map(str::trim).filter(|s| !s.is_empty()) {
        Some(ts) => validate_timestamp(ts, "as_of")?,
        None => canonical_utc_rfc3339(Utc::now()),
    };
    let as_of_dt = DateTime::parse_from_rfc3339(&as_of_canon)
        .context("parse canonical as_of")?
        .with_timezone(&Utc);
    let horizon = horizon_secs.clamp(0, 365 * 24 * 3600);
    let horizon_end = as_of_dt + Duration::seconds(horizon);

    if auto_expire {
        let _ = expire_overdue_foresight(conn, Some(&as_of_canon), corpus)?;
    }

    let capped = limit.clamp(1, 100);
    let q_trim = query.trim();
    let query_lower = q_trim.to_ascii_lowercase();
    let query_terms = extract_terms(q_trim);
    let query_entities = extract_salient_entities(q_trim);

    let mut stmt = conn.prepare(
        "SELECT id, corpus, title, description, trigger_entities_json,
                due_at, status, priority, source_episode_id, created_at, updated_at
         FROM foresight_states
         WHERE status = 'open'
           AND (?1 IS NULL OR corpus = ?1)
           AND (source_episode_id IS NULL OR EXISTS(
              SELECT 1 FROM v06_parents e WHERE e.id=source_episode_id
                AND (e.event_time IS NULL OR e.event_time<=?2)
                AND NOT EXISTS(SELECT 1 FROM facts f WHERE f.episode_id=e.id AND (f.valid_from>?2 OR f.valid_until<=?2))))
         ORDER BY priority DESC, updated_at DESC, id DESC
         LIMIT 500",
    )?;
    let candidates = stmt
        .query_map(params![corpus,as_of_canon], row_to_foresight)?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let mut matches = Vec::new();
    for item in candidates {
        let (ent_score, _matched_ents) = if q_trim.is_empty() {
            (0.0, Vec::new())
        } else {
            entity_match_score(
                &query_lower,
                &query_terms,
                &query_entities,
                &item.trigger_entities,
            )
        };

        let tok_score = if q_trim.is_empty() {
            0.0
        } else {
            let doc_text = format!(
                "{} {} {}",
                item.title,
                item.description,
                item.trigger_entities.join(" ")
            );
            term_overlap_score(&query_terms, &extract_terms(&doc_text))
        };

        let mut due_boost = 0.0;
        let mut is_due_soon = false;
        if let Some(ref due_str) = item.due_at
            && let Ok(due_parsed) = DateTime::parse_from_rfc3339(due_str)
        {
            let due_utc = due_parsed.with_timezone(&Utc);
            if due_utc >= as_of_dt && due_utc <= horizon_end {
                is_due_soon = true;
                let rem = (due_utc - as_of_dt).num_seconds().max(0) as f64;
                let denom = (horizon.max(1)) as f64;
                due_boost = 1.0 - (rem / denom) * 0.5;
            }
        }

        if ent_score <= 0.0 && tok_score <= 0.0 && !is_due_soon {
            continue;
        }

        let mut reasons = Vec::new();
        if ent_score > 0.0 {
            reasons.push("entity_overlap".to_string());
        }
        if tok_score > 0.0 {
            reasons.push("lexical_overlap".to_string());
        }
        if is_due_soon {
            reasons.push("due_within_horizon".to_string());
        }

        let priority_mult = 0.70 + 0.15 * (item.priority as f64);
        let score = (ent_score * 2.0 + tok_score * 1.2 + due_boost * 1.5) * priority_mult;

        matches.push(ForesightMatch {
            foresight: item,
            score,
            match_reasons: reasons,
        });
    }

    matches.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.foresight.priority.cmp(&a.foresight.priority))
            .then_with(|| a.foresight.id.cmp(&b.foresight.id))
    });
    matches.truncate(capped);
    Ok(matches)
}

fn bayesian_confidence(success_count: i64, failure_count: i64, latest_outcome: &str) -> f64 {
    let s = success_count.max(0) as f64;
    let f = failure_count.max(0) as f64;
    let partial_weight = if latest_outcome == "partial" {
        0.5
    } else {
        0.0
    };
    ((s + 1.0 + partial_weight) / (s + f + 2.0 + 2.0 * partial_weight)).clamp(0.01, 0.99)
}

fn row_to_trajectory(row: &rusqlite::Row<'_>) -> rusqlite::Result<AgentTrajectory> {
    let trig_json: String = row.get(3)?;
    let steps_json: String = row.get(4)?;
    let trigger_entities: Vec<String> = serde_json::from_str(&trig_json).unwrap_or_default();
    let steps: Vec<String> = serde_json::from_str(&steps_json).unwrap_or_default();
    Ok(AgentTrajectory {
        id: row.get(0)?,
        corpus: row.get(1)?,
        task_pattern: row.get(2)?,
        trigger_entities,
        steps,
        outcome: row.get(5)?,
        lesson: row.get(6)?,
        success_count: row.get(7)?,
        failure_count: row.get(8)?,
        confidence: row.get(9)?,
        created_at: row.get(10)?,
        updated_at: row.get(11)?,
    })
}

pub fn record_trajectory(
    conn: &Connection,
    req: &RecordTrajectoryRequest,
) -> Result<AgentTrajectory> {
    ensure_scenes_schema(conn)?;

    let corpus = req.corpus.trim();
    check_secret_text(corpus)?;
    validate_label(corpus, "corpus")?;

    let raw_pattern = req.task_pattern.trim();
    ensure!(
        !raw_pattern.is_empty() && raw_pattern.chars().count() <= MAX_TRAJECTORY_PATTERN_CHARS,
        "task_pattern must be 1..={MAX_TRAJECTORY_PATTERN_CHARS} chars"
    );
    check_secret_text(raw_pattern)?;
    let norm_pattern = normalize_task_pattern(raw_pattern);
    ensure!(!norm_pattern.is_empty(), "task_pattern cannot be blank");

    let outcome = req.outcome.trim();
    ensure!(
        matches!(outcome, "success" | "failure" | "partial"),
        "outcome must be one of: success, failure, partial"
    );

    let lesson = req.lesson.trim();
    ensure!(
        lesson.chars().count() <= MAX_TRAJECTORY_LESSON_CHARS,
        "lesson exceeds {MAX_TRAJECTORY_LESSON_CHARS} chars"
    );
    check_secret_text(lesson)?;

    ensure!(
        req.steps.len() <= MAX_TRAJECTORY_STEPS,
        "steps cannot exceed {MAX_TRAJECTORY_STEPS} items"
    );
    let mut clean_steps = Vec::with_capacity(req.steps.len());
    for step in &req.steps {
        let trimmed = step.trim();
        ensure!(
            !trimmed.is_empty() && trimmed.chars().count() <= MAX_TRAJECTORY_STEP_CHARS,
            "each step must be 1..={MAX_TRAJECTORY_STEP_CHARS} chars"
        );
        check_secret_text(trimmed)?;
        clean_steps.push(trimmed.to_string());
    }

    let trigger_entities = normalize_entity_list(&req.trigger_entities, MAX_TRIGGER_ENTITIES)?;

    let now = canonical_utc_rfc3339(Utc::now());
    let tx = ImmediateTx::begin(conn)?;

    let existing: Option<AgentTrajectory> = conn
        .query_row(
            "SELECT id, corpus, task_pattern, trigger_entities_json, steps_json,
                    outcome, lesson, success_count, failure_count, confidence,
                    created_at, updated_at
             FROM agent_trajectories
             WHERE corpus = ?1 AND task_pattern = ?2
             ORDER BY id ASC
             LIMIT 1",
            params![corpus, norm_pattern],
            row_to_trajectory,
        )
        .optional()?;

    let result = if let Some(mut cur) = existing {
        let mut merged_entities = cur.trigger_entities.clone();
        let mut seen: BTreeSet<String> = merged_entities.iter().cloned().collect();
        for ent in trigger_entities {
            if merged_entities.len() >= MAX_TRIGGER_ENTITIES {
                break;
            }
            if seen.insert(ent.clone()) {
                merged_entities.push(ent);
            }
        }

        let new_steps = if clean_steps.is_empty() {
            cur.steps.clone()
        } else {
            clean_steps
        };
        let new_lesson = if lesson.is_empty() {
            cur.lesson.clone()
        } else {
            lesson.to_string()
        };

        let new_success = cur.success_count + i64::from(outcome == "success");
        let new_failure = cur.failure_count + i64::from(outcome == "failure");
        let new_confidence = bayesian_confidence(new_success, new_failure, outcome);

        let trig_json = serde_json::to_string(&merged_entities)?;
        let steps_json = serde_json::to_string(&new_steps)?;

        conn.execute(
            "UPDATE agent_trajectories
             SET trigger_entities_json = ?1,
                 steps_json = ?2,
                 outcome = ?3,
                 lesson = ?4,
                 success_count = ?5,
                 failure_count = ?6,
                 confidence = ?7,
                 updated_at = ?8
             WHERE id = ?9",
            params![
                trig_json,
                steps_json,
                outcome,
                new_lesson,
                new_success,
                new_failure,
                new_confidence,
                now,
                cur.id
            ],
        )?;

        cur.trigger_entities = merged_entities;
        cur.steps = new_steps;
        cur.outcome = outcome.to_string();
        cur.lesson = new_lesson;
        cur.success_count = new_success;
        cur.failure_count = new_failure;
        cur.confidence = new_confidence;
        cur.updated_at = now;
        cur
    } else {
        let success_count = i64::from(outcome == "success");
        let failure_count = i64::from(outcome == "failure");
        let confidence = bayesian_confidence(success_count, failure_count, outcome);
        let trig_json = serde_json::to_string(&trigger_entities)?;
        let steps_json = serde_json::to_string(&clean_steps)?;

        conn.execute(
            "INSERT INTO agent_trajectories(
                 corpus, task_pattern, trigger_entities_json, steps_json,
                 outcome, lesson, success_count, failure_count, confidence,
                 created_at, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                corpus,
                norm_pattern,
                trig_json,
                steps_json,
                outcome,
                lesson,
                success_count,
                failure_count,
                confidence,
                now,
                now
            ],
        )?;
        let id = conn.last_insert_rowid();

        AgentTrajectory {
            id,
            corpus: corpus.to_string(),
            task_pattern: norm_pattern,
            trigger_entities,
            steps: clean_steps,
            outcome: outcome.to_string(),
            lesson: lesson.to_string(),
            success_count,
            failure_count,
            confidence,
            created_at: now.clone(),
            updated_at: now,
        }
    };

    tx.commit()?;
    Ok(result)
}

pub fn list_trajectories(
    conn: &Connection,
    corpus: Option<&str>,
    limit: usize,
) -> Result<Vec<AgentTrajectory>> {
    ensure_scenes_schema(conn)?;
    let corpus = validate_optional_corpus(corpus)?;
    let capped = limit.clamp(1, 100) as i64;
    let mut stmt = conn.prepare(
        "SELECT id, corpus, task_pattern, trigger_entities_json, steps_json,
                outcome, lesson, success_count, failure_count, confidence,
                created_at, updated_at
         FROM agent_trajectories
         WHERE (?1 IS NULL OR corpus = ?1)
         ORDER BY confidence DESC, updated_at DESC, id DESC
         LIMIT ?2",
    )?;
    let rows = stmt
        .query_map(params![corpus, capped], row_to_trajectory)?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(rows)
}

pub fn match_trajectories(
    conn: &Connection,
    query: &str,
    corpus: Option<&str>,
    limit: usize,
) -> Result<Vec<TrajectoryMatch>> {
    ensure_scenes_schema(conn)?;
    let corpus = validate_optional_corpus(corpus)?;
    let capped = limit.clamp(1, 100);
    let q_trim = query.trim();
    if q_trim.is_empty() {
        return Ok(Vec::new());
    }
    let query_lower = q_trim.to_ascii_lowercase();
    let query_terms = extract_terms(q_trim);
    let query_entities = extract_salient_entities(q_trim);

    let mut stmt = conn.prepare(
        "SELECT id, corpus, task_pattern, trigger_entities_json, steps_json,
                outcome, lesson, success_count, failure_count, confidence,
                created_at, updated_at
         FROM agent_trajectories
         WHERE (?1 IS NULL OR corpus = ?1)
         ORDER BY confidence DESC, updated_at DESC, id DESC
         LIMIT 500",
    )?;
    let candidates = stmt
        .query_map(params![corpus], row_to_trajectory)?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let mut matches = Vec::new();
    for traj in candidates {
        let (ent_score, _) = entity_match_score(
            &query_lower,
            &query_terms,
            &query_entities,
            &traj.trigger_entities,
        );
        let doc_text = format!(
            "{} {} {} {}",
            traj.task_pattern,
            traj.trigger_entities.join(" "),
            traj.steps.join(" "),
            traj.lesson
        );
        let tok_score = term_overlap_score(&query_terms, &extract_terms(&doc_text));
        let overlap = (ent_score * 0.6 + tok_score * 0.4).max(tok_score);
        if overlap <= 0.0 {
            continue;
        }

        let total_trials = traj.success_count.max(0) + traj.failure_count.max(0);
        let raw_success_rate = if total_trials > 0 {
            traj.success_count.max(0) as f64 / total_trials as f64
        } else {
            0.5
        };
        let smoothed_success =
            (traj.success_count.max(0) as f64 + 0.25) / (total_trials as f64 + 0.5);
        let score = overlap * traj.confidence.clamp(0.01, 1.0) * smoothed_success;

        matches.push(TrajectoryMatch {
            trajectory: traj,
            score,
            overlap,
            success_rate: raw_success_rate,
        });
    }

    matches.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.trajectory.confidence.total_cmp(&a.trajectory.confidence))
            .then_with(|| a.trajectory.id.cmp(&b.trajectory.id))
    });
    matches.truncate(capped);
    Ok(matches)
}

/// Returns proactive retrieval signals for a query: matched active foresight
/// states, top matching memory scenes, and matching procedural agent
/// trajectories. Designed for direct consumption by callers and the Context
/// Compiler.
pub fn proactive_context_signals(
    conn: &Connection,
    query: &str,
    corpus: Option<&str>,
    as_of: Option<&str>,
    limit: usize,
) -> Result<ProactiveContextSignals> {
    ensure_scenes_schema(conn)?;
    let corpus_clean = validate_optional_corpus(corpus)?;
    let as_of_canon = match as_of.map(str::trim).filter(|s| !s.is_empty()) {
        Some(ts) => validate_timestamp(ts, "as_of")?,
        None => canonical_utc_rfc3339(Utc::now()),
    };
    let capped = limit.clamp(1, 50);

    let foresight =
        query_active_foresight(conn, query, Some(&as_of_canon), corpus_clean, capped)?;
    let scenes = match_scenes(conn, query, corpus_clean, capped)?;
    let trajectories = match_trajectories(conn, query, corpus_clean, capped)?;

    Ok(ProactiveContextSignals {
        query: query.to_string(),
        corpus: corpus_clean.map(str::to_string),
        as_of: as_of_canon,
        foresight,
        scenes,
        trajectories,
    })
}
