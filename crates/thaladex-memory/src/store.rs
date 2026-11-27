use crate::{
    chunk::{Chunk, Edge, Kind},
    config::Config,
    index::{Index, Page},
};
use anyhow::{Result, ensure};
use rusqlite::{Connection, OpenFlags, params};
use std::{
    collections::HashMap,
    fs::OpenOptions,
    io::Write,
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
};
// A policy version lets existing code-root generations fail closed until
// rebuilt under the current exclusions, without changing the SQLite schema.
const CODE_ROOT_POLICY: &str = "1";

pub fn write(path: &Path, index: &Index) -> Result<()> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    let mut db = Connection::open(path)?;
    db.execute_batch("PRAGMA journal_mode=DELETE; CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL); CREATE TABLE pages(path TEXT PRIMARY KEY,text TEXT,sha256 TEXT,modified INTEGER,frontmatter TEXT,kind TEXT NOT NULL); CREATE TABLE chunks(id INTEGER PRIMARY KEY,path TEXT,text TEXT,heading_path TEXT,start_line INTEGER,end_line INTEGER,sha256 TEXT,vector BLOB,kind TEXT NOT NULL); CREATE VIRTUAL TABLE chunks_fts USING fts5(text,heading_path); CREATE TABLE edges(source TEXT,target TEXT,kind TEXT,line INTEGER); CREATE INDEX chunk_hash ON chunks(sha256); CREATE INDEX edge_target ON edges(target);")?;
    let tx = db.transaction()?;
    for (key, value) in [
        ("schema", index.schema.to_string()),
        ("embedding_model", index.model.clone()),
        (
            "embedding_dimension",
            serde_json::to_string(&index.dimension)?,
        ),
        ("built_at", index.built_at.clone()),
        ("code_roots", serde_json::to_string(&index.code_roots)?),
        ("code_root_policy", CODE_ROOT_POLICY.to_owned()),
    ] {
        tx.execute("INSERT INTO metadata VALUES(?1,?2)", params![key, value])?;
    }
    for page in &index.pages {
        tx.execute(
            "INSERT INTO pages VALUES(?1,?2,?3,?4,?5,?6)",
            params![
                page.path,
                page.text,
                page.digest,
                page.modified as i64,
                serde_json::to_string(&page.metadata)?,
                page.kind.as_str()
            ],
        )?;
    }
    for (i, c) in index.chunks.iter().enumerate() {
        let blob = c
            .vector
            .as_ref()
            .map(|v| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        tx.execute(
            "INSERT INTO chunks VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)",
            params![
                i as i64 + 1,
                c.path,
                c.text,
                c.heading_path,
                c.start_line as i64,
                c.end_line as i64,
                c.digest,
                blob,
                c.kind.as_str()
            ],
        )?;
        tx.execute(
            "INSERT INTO chunks_fts(rowid,text,heading_path) VALUES(?1,?2,?3)",
            params![i as i64 + 1, c.text, c.heading_path],
        )?;
    }
    for e in &index.edges {
        tx.execute(
            "INSERT INTO edges VALUES(?1,?2,?3,?4)",
            params![e.source, e.target, e.kind, e.line as i64],
        )?;
    }
    tx.commit()?;
    db.close().map_err(|(_, e)| e)?;
    Ok(())
}
pub fn load(config: &Config, bytes: &[u8]) -> Result<Index> {
    load_generation(config, bytes, true)
}

// Only builders may reuse cached vectors from a generation with different
// roots. Search and other readers never return content from removed roots.
pub(crate) fn load_for_rebuild(config: &Config, bytes: &[u8]) -> Result<Index> {
    load_generation(config, bytes, false)
}

fn load_generation(config: &Config, bytes: &[u8], require_current_roots: bool) -> Result<Index> {
    // SQLite only sees a private copy of bytes read through the verified descriptor.
    // It never reopens the mutable state path after link validation.
    let mut temporary = tempfile::NamedTempFile::new()?;
    temporary.write_all(bytes)?;
    let db = Connection::open_with_flags(temporary.path(), OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let meta = |key: &str| -> Result<String> {
        Ok(
            db.query_row("SELECT value FROM metadata WHERE key=?1", [key], |r| {
                r.get(0)
            })?,
        )
    };
    let schema = meta("schema")?.parse()?;
    let model = meta("embedding_model")?;
    ensure!(
        matches!(schema, 2 | 3) && model == config.model,
        "index requires rebuild"
    );
    let code_roots: Vec<PathBuf> = if schema == 3 {
        serde_json::from_str(&meta("code_roots")?)?
    } else {
        vec![]
    };
    ensure!(
        !require_current_roots || code_roots == config.absolute_code_roots()?,
        "code roots changed; index requires rebuild"
    );
    ensure!(
        !require_current_roots
            || code_roots.is_empty()
            || meta("code_root_policy").is_ok_and(|policy| policy == CODE_ROOT_POLICY),
        "code root exclusions changed; index requires rebuild"
    );
    let kind_column = if schema == 2 { "'vault'" } else { "kind" };
    let dimension: Option<usize> = serde_json::from_str(&meta("embedding_dimension")?)?;
    let mut pages = Vec::new();
    let mut stmt = db.prepare(&format!(
        "SELECT path,text,sha256,modified,frontmatter,{kind_column} FROM pages ORDER BY path"
    ))?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
            r.get::<_, i64>(3)? as u64,
            r.get::<_, String>(4)?,
            r.get::<_, String>(5)?,
        ))
    })?;
    for row in rows {
        let (path, text, digest, modified, metadata, kind) = row?;
        ensure!(
            text.len() as u64 <= config.max_page_bytes,
            "index page exceeds byte limit"
        );
        pages.push(Page {
            kind: parse_kind(&kind)?,
            path,
            text,
            digest,
            modified,
            metadata: serde_json::from_str(&metadata)?,
            vector: None,
        });
        ensure!(
            pages.len() <= config.max_snapshot_files,
            "index exceeds page count limit"
        );
    }
    let mut chunks = Vec::new();
    let mut stmt = db.prepare(
        &format!("SELECT path,text,heading_path,start_line,end_line,sha256,vector,{kind_column},id FROM chunks ORDER BY id"),
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
            r.get::<_, i64>(3)? as usize,
            r.get::<_, i64>(4)? as usize,
            r.get::<_, String>(5)?,
            r.get::<_, Option<Vec<u8>>>(6)?,
            r.get::<_, String>(7)?,
            r.get::<_, i64>(8)?,
        ))
    })?;
    for row in rows {
        let (path, text, heading_path, start_line, end_line, digest, blob, kind, id) = row?;
        ensure!(id == chunks.len() as i64 + 1, "invalid chunk row id");
        let vector = if let Some(bytes) = blob {
            ensure!(
                bytes.len() % 4 == 0 && Some(bytes.len() / 4) == dimension,
                "invalid vector dimension"
            );
            let v: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            ensure!(v.iter().all(|f| f.is_finite()), "invalid vector");
            Some(v)
        } else {
            None
        };
        chunks.push(Chunk {
            kind: parse_kind(&kind)?,
            path,
            text,
            heading_path,
            start_line,
            end_line,
            digest,
            vector,
        });
    }
    let mut first_chunks = HashMap::new();
    for chunk in &chunks {
        first_chunks.entry(chunk.path.as_str()).or_insert(chunk);
    }
    for page in &mut pages {
        page.vector = first_chunks
            .get(page.path.as_str())
            .and_then(|c| c.vector.clone());
    }
    let mut stmt = db.prepare("SELECT source,target,kind,line FROM edges")?;
    let edges = stmt
        .query_map([], |r| {
            Ok(Edge {
                source: r.get(0)?,
                target: r.get(1)?,
                kind: r.get(2)?,
                line: r.get::<_, i64>(3)? as usize,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(Index {
        schema,
        model,
        dimension,
        built_at: meta("built_at")?,
        code_roots,
        pages,
        chunks,
        edges,
        database: Some(temporary),
    })
}
fn parse_kind(kind: &str) -> Result<Kind> {
    match kind {
        "vault" => Ok(Kind::Vault),
        "code" => Ok(Kind::Code),
        _ => anyhow::bail!("invalid source kind"),
    }
}

pub fn fts_populated(index: &Index) -> Result<bool> {
    let Some(file) = &index.database else {
        return Ok(false);
    };
    let db = Connection::open_with_flags(file.path(), OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    Ok(
        db.query_row("SELECT EXISTS(SELECT 1 FROM chunks_fts LIMIT 1)", [], |r| {
            r.get(0)
        })?,
    )
}

pub fn lexical(index: &Index, query: &str) -> Result<Vec<(usize, f64)>> {
    let Some(file) = &index.database else {
        return Ok(vec![]);
    };
    let terms: Vec<_> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .take(64)
        .map(|s| format!("\"{s}\""))
        .collect();
    if terms.is_empty() {
        return Ok(vec![]);
    }
    let db = Connection::open_with_flags(file.path(), OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let mut stmt=db.prepare("SELECT rowid,bm25(chunks_fts) FROM chunks_fts WHERE chunks_fts MATCH ?1 ORDER BY bm25(chunks_fts),rowid")?;
    Ok(stmt
        .query_map([terms.join(" OR ")], |r| {
            Ok((r.get::<_, i64>(0)?, -r.get::<_, f64>(1)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?
        .into_iter()
        .filter_map(|(rowid, score)| {
            let i = usize::try_from(rowid).ok()?.checked_sub(1)?;
            (i < index.chunks.len()).then_some((i, score))
        })
        .collect())
}
