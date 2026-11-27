use crate::redaction::{self, RedactionBlocked};
use anyhow::{Context, Result, ensure};
use chrono::{DateTime, Utc};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

pub const DEFAULT_LAYERS: [&str; 5] = [
    "agent_memory",
    "knowledge_base",
    "episodic",
    "semantic",
    "procedural",
];
pub const MAX_CONTENT_CHARS: usize = 32_768;
pub const MAX_LABEL_CHARS: usize = 128;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerSummary {
    pub name: String,
    pub episodes: i64,
    pub facts: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Episode {
    pub id: i64,
    pub layer: String,
    pub corpus: String,
    pub title: String,
    pub content: String,
    pub source: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewEpisode {
    #[serde(default = "default_layer")]
    pub layer: String,
    #[serde(default = "default_corpus")]
    pub corpus: String,
    pub title: String,
    pub content: String,
    #[serde(default = "default_source")]
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fact {
    pub id: i64,
    pub episode_id: i64,
    pub layer: String,
    pub corpus: String,
    pub statement: String,
    pub confidence: f64,
    pub status: String,
    pub citation: String,
    pub valid_from: String,
    pub valid_until: Option<String>,
    pub ingested_at: String,
    pub supersedes_fact_id: Option<i64>,
    pub access_count: i64,
    pub last_accessed_at: String,
    pub retention: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewFact {
    pub episode_id: i64,
    pub statement: String,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    #[serde(default = "default_status")]
    pub status: String,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
    #[serde(default)]
    pub supersedes_fact_id: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FolioEntry {
    pub id: i64,
    pub ts: String,
    pub action: String,
    pub layer: String,
    pub corpus: String,
    pub entity_id: String,
    pub summary: String,
}

fn default_layer() -> String {
    "agent_memory".to_string()
}
fn default_corpus() -> String {
    "default".to_string()
}
fn default_source() -> String {
    "api".to_string()
}
fn default_confidence() -> f64 {
    0.9
}
fn default_status() -> String {
    "active".to_string()
}

/// Adaptive Ebbinghaus retention: R(t) = exp(-t / S), where stability S grows
/// logarithmically with access_count. The `procedural` layer is exempt from decay.
pub fn ebbinghaus_retention(last_accessed_rfc3339: &str, access_count: i64, layer: &str) -> f64 {
    if layer == "procedural" {
        return 1.0;
    }
    let last = DateTime::parse_from_rfc3339(last_accessed_rfc3339)
        .map(|d| d.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now());
    let days = (Utc::now() - last).num_seconds().max(0) as f64 / 86_400.0;
    let base_half_life_days = match layer {
        "knowledge_base" | "semantic" => 180.0,
        _ => 45.0,
    };
    let stability = base_half_life_days * (1.0 + (1.0 + access_count.max(0) as f64).ln());
    (-days / stability).exp().clamp(0.15, 1.0)
}

fn validate_label(val: &str, field: &str) -> Result<()> {
    ensure!(
        !val.is_empty()
            && val.len() <= MAX_LABEL_CHARS
            && val
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')),
        "{field} must be 1..={MAX_LABEL_CHARS} safe ASCII characters"
    );
    Ok(())
}

pub struct MemoryStore {
    conn: Connection,
}

impl MemoryStore {
    pub fn db_path(state_root: &Path) -> PathBuf {
        state_root.join("memory_layers.sqlite")
    }

    pub fn open(state_root: &Path) -> Result<Self> {
        std::fs::create_dir_all(state_root)
            .with_context(|| format!("create state dir {}", state_root.display()))?;
        let conn = Connection::open(Self::db_path(state_root))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA foreign_keys = ON;
             CREATE TABLE IF NOT EXISTS layers (
                 name TEXT PRIMARY KEY,
                 created_at TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS episodes (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 layer TEXT NOT NULL REFERENCES layers(name),
                 corpus TEXT NOT NULL,
                 title TEXT NOT NULL,
                 content TEXT NOT NULL,
                 source TEXT NOT NULL,
                 created_at TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS facts (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 episode_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
                 layer TEXT NOT NULL REFERENCES layers(name),
                 corpus TEXT NOT NULL,
                 statement TEXT NOT NULL,
                 confidence REAL NOT NULL,
                 status TEXT NOT NULL,
                 valid_from TEXT NOT NULL,
                 valid_until TEXT,
                 ingested_at TEXT NOT NULL,
                 supersedes_fact_id INTEGER,
                 access_count INTEGER NOT NULL DEFAULT 0,
                 last_accessed_at TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS folio_audit (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 ts TEXT NOT NULL,
                 action TEXT NOT NULL,
                 layer TEXT NOT NULL,
                 corpus TEXT NOT NULL,
                 entity_id TEXT NOT NULL,
                 summary TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_episodes_layer_corpus ON episodes(layer, corpus);
             CREATE INDEX IF NOT EXISTS idx_facts_layer_corpus ON facts(layer, corpus);
             CREATE INDEX IF NOT EXISTS idx_facts_validity ON facts(valid_from, valid_until);",
        )?;
        let now = Utc::now().to_rfc3339();
        for layer in DEFAULT_LAYERS {
            conn.execute(
                "INSERT OR IGNORE INTO layers(name, created_at) VALUES (?1, ?2)",
                params![layer, now],
            )?;
        }
        Ok(Self { conn })
    }

    pub fn record_audit(
        &self,
        action: &str,
        layer: &str,
        corpus: &str,
        entity_id: &str,
        summary: &str,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let safe_summary: String = summary.chars().take(240).collect();
        self.conn.execute(
            "INSERT INTO folio_audit(ts, action, layer, corpus, entity_id, summary) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![now, action, layer, corpus, entity_id, safe_summary],
        )?;
        Ok(())
    }

    pub fn list_layers(&self) -> Result<Vec<LayerSummary>> {
        let mut stmt = self.conn.prepare(
            "SELECT l.name,
                    (SELECT COUNT(*) FROM episodes e WHERE e.layer = l.name),
                    (SELECT COUNT(*) FROM facts f WHERE f.layer = l.name)
             FROM layers l
             ORDER BY l.name ASC",
        )?;
        let rows = stmt
            .query_map([], |r| {
                Ok(LayerSummary {
                    name: r.get(0)?,
                    episodes: r.get(1)?,
                    facts: r.get(2)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn add_episode(&self, req: &NewEpisode) -> Result<Episode> {
        validate_label(&req.layer, "layer")?;
        validate_label(&req.corpus, "corpus")?;
        ensure!(
            !req.title.trim().is_empty() && req.title.chars().count() <= 256,
            "title must be 1..=256 chars"
        );
        ensure!(
            !req.content.trim().is_empty() && req.content.chars().count() <= MAX_CONTENT_CHARS,
            "content must be 1..={MAX_CONTENT_CHARS} chars"
        );

        if let Err(blocked) = redaction::check_secrets(&req.title)
            .and_then(|()| redaction::check_secrets(&req.content))
        {
            let _ = self.record_audit(
                "redaction_blocked",
                &req.layer,
                &req.corpus,
                "episode:blocked",
                &format!("Blocked episode write by rule {}", blocked.rule),
            );
            return Err(blocked.into());
        }

        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT OR IGNORE INTO layers(name, created_at) VALUES (?1, ?2)",
            params![req.layer, now],
        )?;
        self.conn.execute(
            "INSERT INTO episodes(layer, corpus, title, content, source, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![req.layer, req.corpus, req.title.trim(), req.content.trim(), req.source.trim(), now],
        )?;
        let id = self.conn.last_insert_rowid();
        self.record_audit(
            "episode_write",
            &req.layer,
            &req.corpus,
            &format!("episode:{id}"),
            &format!("Recorded episode '{}'", req.title.trim()),
        )?;
        Ok(Episode {
            id,
            layer: req.layer.clone(),
            corpus: req.corpus.clone(),
            title: req.title.trim().to_string(),
            content: req.content.trim().to_string(),
            source: req.source.trim().to_string(),
            created_at: now,
        })
    }

    pub fn list_episodes(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Episode>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, layer, corpus, title, content, source, created_at
             FROM episodes
             WHERE (?1 IS NULL OR layer = ?1)
               AND (?2 IS NULL OR corpus = ?2)
             ORDER BY id DESC
             LIMIT ?3",
        )?;
        let rows = stmt
            .query_map(params![layer, corpus, limit.min(200) as i64], |r| {
                Ok(Episode {
                    id: r.get(0)?,
                    layer: r.get(1)?,
                    corpus: r.get(2)?,
                    title: r.get(3)?,
                    content: r.get(4)?,
                    source: r.get(5)?,
                    created_at: r.get(6)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn add_fact(&self, req: &NewFact) -> Result<Fact> {
        ensure!(
            !req.statement.trim().is_empty() && req.statement.chars().count() <= 4096,
            "statement must be 1..=4096 chars"
        );
        ensure!(
            (0.0..=1.0).contains(&req.confidence),
            "confidence must be between 0.0 and 1.0"
        );
        ensure!(
            matches!(req.status.as_str(), "active" | "superseded" | "draft"),
            "status must be active, superseded, or draft"
        );

        let (layer, corpus): (String, String) = self
            .conn
            .query_row(
                "SELECT layer, corpus FROM episodes WHERE id = ?1",
                params![req.episode_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .with_context(|| format!("episode {} not found", req.episode_id))?;

        if let Err(blocked) = redaction::check_secrets(&req.statement) {
            let _ = self.record_audit(
                "redaction_blocked",
                &layer,
                &corpus,
                &format!("episode:{}", req.episode_id),
                &format!("Blocked fact write by rule {}", blocked.rule),
            );
            return Err(blocked.into());
        }

        let now = Utc::now().to_rfc3339();
        let valid_from = req.valid_from.clone().unwrap_or_else(|| now.clone());
        let valid_until = req.valid_until.clone();

        // Bi-temporal supersession: close old fact's validity window non-destructively
        if let Some(old_id) = req.supersedes_fact_id {
            self.conn.execute(
                "UPDATE facts SET status = 'superseded', valid_until = COALESCE(valid_until, ?1) WHERE id = ?2",
                params![valid_from, old_id],
            )?;
        }

        self.conn.execute(
            "INSERT INTO facts(episode_id, layer, corpus, statement, confidence, status, valid_from, valid_until, ingested_at, supersedes_fact_id, access_count, last_accessed_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0, ?9)",
            params![
                req.episode_id,
                layer,
                corpus,
                req.statement.trim(),
                req.confidence,
                req.status,
                valid_from,
                valid_until,
                now,
                req.supersedes_fact_id
            ],
        )?;
        let id = self.conn.last_insert_rowid();
        self.record_audit(
            "fact_write",
            &layer,
            &corpus,
            &format!("fact:{id}"),
            &format!("Linked bi-temporal fact to episode:{}", req.episode_id),
        )?;
        let retention = ebbinghaus_retention(&now, 0, &layer);
        Ok(Fact {
            id,
            episode_id: req.episode_id,
            layer,
            corpus,
            statement: req.statement.trim().to_string(),
            confidence: req.confidence,
            status: req.status.clone(),
            citation: format!("episode:{}#fact:{}", req.episode_id, id),
            valid_from,
            valid_until,
            ingested_at: now.clone(),
            supersedes_fact_id: req.supersedes_fact_id,
            access_count: 0,
            last_accessed_at: now,
            retention,
        })
    }

    pub fn list_facts(
        &self,
        layer: Option<&str>,
        corpus: Option<&str>,
        episode_id: Option<i64>,
        as_of: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Fact>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, episode_id, layer, corpus, statement, confidence, status,
                    valid_from, valid_until, ingested_at, supersedes_fact_id,
                    access_count, last_accessed_at
             FROM facts
             WHERE (?1 IS NULL OR layer = ?1)
               AND (?2 IS NULL OR corpus = ?2)
               AND (?3 IS NULL OR episode_id = ?3)
               AND (?4 IS NULL OR (valid_from <= ?4 AND (valid_until IS NULL OR valid_until > ?4)))
             ORDER BY id DESC
             LIMIT ?5",
        )?;
        let rows = stmt
            .query_map(
                params![layer, corpus, episode_id, as_of, limit.min(200) as i64],
                |r| {
                    let id: i64 = r.get(0)?;
                    let ep_id: i64 = r.get(1)?;
                    let lay: String = r.get(2)?;
                    let acc: i64 = r.get(11)?;
                    let last_acc: String = r.get(12)?;
                    let retention = ebbinghaus_retention(&last_acc, acc, &lay);
                    Ok(Fact {
                        id,
                        episode_id: ep_id,
                        layer: lay,
                        corpus: r.get(3)?,
                        statement: r.get(4)?,
                        confidence: r.get(5)?,
                        status: r.get(6)?,
                        citation: format!("episode:{ep_id}#fact:{id}"),
                        valid_from: r.get(7)?,
                        valid_until: r.get(8)?,
                        ingested_at: r.get(9)?,
                        supersedes_fact_id: r.get(10)?,
                        access_count: acc,
                        last_accessed_at: last_acc,
                        retention,
                    })
                },
            )?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn touch_facts(&self, ids: &[i64]) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        for &id in ids {
            self.conn.execute(
                "UPDATE facts SET access_count = access_count + 1, last_accessed_at = ?1 WHERE id = ?2",
                params![now, id],
            )?;
        }
        Ok(())
    }

    pub fn folio_entries(&self, limit: usize) -> Result<Vec<FolioEntry>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, ts, action, layer, corpus, entity_id, summary
             FROM folio_audit
             ORDER BY id DESC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit.min(500) as i64], |r| {
                Ok(FolioEntry {
                    id: r.get(0)?,
                    ts: r.get(1)?,
                    action: r.get(2)?,
                    layer: r.get(3)?,
                    corpus: r.get(4)?,
                    entity_id: r.get(5)?,
                    summary: r.get(6)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Lexical recall over Episodes and Facts with strict layer/corpus/as_of
    /// filtering and adaptive Ebbinghaus retention weighting + reinforcement.
    pub fn search_records(
        &self,
        query: &str,
        layer: Option<&str>,
        corpus: Option<&str>,
        as_of: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Value>> {
        let terms: Vec<String> = query
            .to_ascii_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| t.len() >= 2)
            .map(ToString::to_string)
            .collect();
        if terms.is_empty() {
            return Ok(vec![]);
        }
        let mut hits = Vec::new();
        let mut touched_ids = Vec::new();
        for f in self.list_facts(layer, corpus, None, as_of, 200)? {
            let hay = f.statement.to_ascii_lowercase();
            let matched = terms.iter().filter(|t| hay.contains(t.as_str())).count();
            if matched > 0 {
                let status_mult = if f.status == "superseded" && as_of.is_none() {
                    0.25
                } else {
                    1.0
                };
                let score = (matched as f64 / terms.len() as f64)
                    * f.confidence
                    * f.retention
                    * status_mult;
                touched_ids.push(f.id);
                hits.push((
                    score,
                    json!({
                        "record_type": "fact",
                        "id": f.id,
                        "episode_id": f.episode_id,
                        "layer": f.layer,
                        "corpus": f.corpus,
                        "citation": f.citation,
                        "excerpt": f.statement,
                        "score": score,
                        "status": f.status,
                        "valid_from": f.valid_from,
                        "valid_until": f.valid_until,
                        "retention": f.retention,
                        "access_count": f.access_count + 1
                    }),
                ));
            }
        }
        if !touched_ids.is_empty() {
            let _ = self.touch_facts(&touched_ids);
        }
        for ep in self.list_episodes(layer, corpus, 200)? {
            let hay = format!("{} {}", ep.title, ep.content).to_ascii_lowercase();
            let matched = terms.iter().filter(|t| hay.contains(t.as_str())).count();
            if matched > 0 {
                let score = (matched as f64 / terms.len() as f64) * 0.85;
                hits.push((
                    score,
                    json!({
                        "record_type": "episode",
                        "id": ep.id,
                        "layer": ep.layer,
                        "corpus": ep.corpus,
                        "citation": format!("episode:{}", ep.id),
                        "title": ep.title,
                        "excerpt": ep.content,
                        "score": score
                    }),
                ));
            }
        }
        hits.sort_by(|a, b| b.0.total_cmp(&a.0));
        Ok(hits.into_iter().take(limit.min(100)).map(|(_, v)| v).collect())
    }

    pub fn graph_snapshot(&self, layer: Option<&str>, corpus: Option<&str>) -> Result<Value> {
        let layers = self.list_layers()?;
        let episodes = self.list_episodes(layer, corpus, 100)?;
        let facts = self.list_facts(layer, corpus, None, None, 200)?;
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        for l in &layers {
            if layer.is_some_and(|lf| lf != l.name) {
                continue;
            }
            nodes.push(json!({"id": format!("layer:{}", l.name), "kind": "layer", "label": l.name, "episodes": l.episodes, "facts": l.facts}));
        }
        for e in &episodes {
            let eid = format!("episode:{}", e.id);
            nodes.push(json!({"id": eid, "kind": "episode", "label": e.title, "layer": e.layer, "corpus": e.corpus, "created_at": e.created_at}));
            edges.push(json!({"source": format!("layer:{}", e.layer), "target": format!("episode:{}", e.id), "kind": "contains"}));
        }
        for f in &facts {
            let fid = format!("fact:{}", f.id);
            nodes.push(json!({"id": fid, "kind": "fact", "label": f.statement, "layer": f.layer, "corpus": f.corpus, "citation": f.citation, "confidence": f.confidence, "status": f.status, "retention": f.retention}));
            edges.push(json!({"source": format!("episode:{}", f.episode_id), "target": format!("fact:{}", f.id), "kind": "cites"}));
            if let Some(old_id) = f.supersedes_fact_id {
                edges.push(json!({"source": format!("fact:{}", f.id), "target": format!("fact:{old_id}"), "kind": "supersedes"}));
            }
        }
        Ok(json!({
            "layers": layers,
            "nodes": nodes,
            "edges": edges
        }))
    }
}

pub fn is_redaction_blocked(err: &anyhow::Error) -> Option<&RedactionBlocked> {
    err.downcast_ref::<RedactionBlocked>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitemporal_supersession_ebbinghaus_and_redaction_work() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MemoryStore::open(tmp.path()).unwrap();
        assert_eq!(store.list_layers().unwrap().len(), 5);

        let ep = store
            .add_episode(&NewEpisode {
                layer: "procedural".into(),
                corpus: "ops".into(),
                title: "GPU policy".into(),
                content: "Keep fan floor at 44 percent.".into(),
                source: "test".into(),
            })
            .unwrap();
        let f1 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Fan floor is 17 percent.".into(),
                confidence: 0.9,
                status: "active".into(),
                valid_from: Some("2026-01-01T00:00:00Z".into()),
                valid_until: None,
                supersedes_fact_id: None,
            })
            .unwrap();
        let f2 = store
            .add_fact(&NewFact {
                episode_id: ep.id,
                statement: "Fan floor is 44 percent.".into(),
                confidence: 0.99,
                status: "active".into(),
                valid_from: Some("2026-06-01T00:00:00Z".into()),
                valid_until: None,
                supersedes_fact_id: Some(f1.id),
            })
            .unwrap();
        assert_eq!(f2.retention, 1.0); // procedural exempt from decay

        // Point-in-time query as_of March 2026 returns f1 only
        let past = store
            .list_facts(Some("procedural"), Some("ops"), None, Some("2026-03-01T00:00:00Z"), 10)
            .unwrap();
        assert_eq!(past.len(), 1);
        assert_eq!(past[0].id, f1.id);

        // Point-in-time query as_of July 2026 returns f2 only
        let present = store
            .list_facts(Some("procedural"), Some("ops"), None, Some("2026-07-01T00:00:00Z"), 10)
            .unwrap();
        assert_eq!(present.len(), 1);
        assert_eq!(present[0].id, f2.id);

        // Redaction guard blocks secret
        let bad = store.add_episode(&NewEpisode {
            layer: "episodic".into(),
            corpus: "ops".into(),
            title: "Leaked key".into(),
            content: format!("token={}{}", "sk-", "1234567890abcdefghijklmno"),
            source: "test".into(),
        });
        assert!(is_redaction_blocked(&bad.unwrap_err()).is_some());
    }
}
