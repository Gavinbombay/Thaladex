use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

/// Sentinel previous hash for the first hash-chained row in `folio_audit`.
pub const GENESIS_PREV_HASH: &str = "GENESIS";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LedgerVerification {
    pub ok: bool,
    pub status: String,
    pub total_entries: usize,
    pub chained_entries: usize,
    pub legacy_unchained_entries: usize,
    pub head_hash: Option<String>,
    pub first_broken_seq: Option<i64>,
    pub reason: Option<String>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn folio_audit_columns(conn: &Connection) -> Result<HashSet<String>> {
    let mut stmt = conn.prepare("PRAGMA table_info(folio_audit)")?;
    let cols = stmt
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<std::result::Result<HashSet<_>, _>>()?;
    Ok(cols)
}

/// Idempotently adds `prev_hash` and `entry_hash` columns to `folio_audit`
/// without disrupting existing legacy databases or rows.
pub fn ensure_ledger_columns(conn: &Connection) -> Result<()> {
    let cols = folio_audit_columns(conn)?;
    if cols.is_empty() {
        return Ok(());
    }
    if !cols.contains("prev_hash") {
        conn.execute(
            "ALTER TABLE folio_audit ADD COLUMN prev_hash TEXT NOT NULL DEFAULT ''",
            [],
        )
        .context("add prev_hash column to folio_audit")?;
    }
    if !cols.contains("entry_hash") {
        conn.execute(
            "ALTER TABLE folio_audit ADD COLUMN entry_hash TEXT NOT NULL DEFAULT ''",
            [],
        )
        .context("add entry_hash column to folio_audit")?;
    }
    Ok(())
}

/// Computes a length-prefixed SHA-256 detail digest over all audit payload fields
/// so delimiter boundary shifts or single-field edits are always detected.
pub fn compute_detail_hash(
    action: &str,
    layer: &str,
    corpus: &str,
    entity_id: &str,
    summary: &str,
) -> String {
    let encoded = format!(
        "{}:{action}\n{}:{layer}\n{}:{corpus}\n{}:{entity_id}\n{}:{summary}",
        action.len(),
        layer.len(),
        corpus.len(),
        entity_id.len(),
        summary.len(),
    );
    sha256_hex(encoded.as_bytes())
}

/// Computes the deterministic SHA-256 chain hash for a `folio_audit` row:
/// `SHA256("v1|" || seq || "|" || prev_hash || "|" || ts || "|" || actor || "|" || action || "|" || target || "|" || detail_hash)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_entry_hash(
    seq: i64,
    prev_hash: &str,
    ts: &str,
    layer: &str,
    corpus: &str,
    action: &str,
    entity_id: &str,
    summary: &str,
) -> String {
    let actor = format!("{layer}/{corpus}");
    let target = entity_id;
    let detail_hash = compute_detail_hash(action, layer, corpus, entity_id, summary);
    let canonical = format!("v1|{seq}|{prev_hash}|{ts}|{actor}|{action}|{target}|{detail_hash}");
    sha256_hex(canonical.as_bytes())
}

fn append_audit_entry_in_tx(
    conn: &Connection,
    ts: &str,
    action: &str,
    layer: &str,
    corpus: &str,
    entity_id: &str,
    summary: &str,
) -> Result<(i64, String)> {
    let latest_hash: Option<String> = conn
        .query_row(
            "SELECT entry_hash FROM folio_audit ORDER BY id DESC LIMIT 1",
            [],
            |r| r.get(0),
        )
        .optional()?;
    let prev_hash = match latest_hash {
        Some(h) if !h.is_empty() => h,
        _ => GENESIS_PREV_HASH.to_string(),
    };

    conn.execute(
        "INSERT INTO folio_audit(ts, action, layer, corpus, entity_id, summary, prev_hash, entry_hash)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, '')",
        params![ts, action, layer, corpus, entity_id, summary, prev_hash],
    )?;
    let seq = conn.last_insert_rowid();
    let entry_hash =
        compute_entry_hash(seq, &prev_hash, ts, layer, corpus, action, entity_id, summary);
    conn.execute(
        "UPDATE folio_audit SET entry_hash = ?1 WHERE id = ?2",
        params![entry_hash, seq],
    )?;
    Ok((seq, entry_hash))
}

/// Appends a hash-chained row to `folio_audit`.
/// When called outside a transaction, acquires an IMMEDIATE write transaction so
/// concurrent writers serialize strictly and can never fork the hash chain.
pub fn append_audit_entry(
    conn: &Connection,
    ts: &str,
    action: &str,
    layer: &str,
    corpus: &str,
    entity_id: &str,
    summary: &str,
) -> Result<(i64, String)> {
    if conn.is_autocommit() {
        let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)
            .context("begin immediate audit ledger transaction")?;
        let outcome =
            append_audit_entry_in_tx(&tx, ts, action, layer, corpus, entity_id, summary)?;
        tx.commit().context("commit audit ledger transaction")?;
        Ok(outcome)
    } else {
        append_audit_entry_in_tx(conn, ts, action, layer, corpus, entity_id, summary)
    }
}

/// Verifies the full `folio_audit` SHA-256 hash chain in sequence order.
/// Detects:
/// - modified payload, action, layer/corpus actor, target, summary, or timestamp
/// - deleted or reordered middle/genesis rows (broken `prev_hash` linkage)
/// - tampered or blanked hashes after the chain has started
pub fn verify_ledger(conn: &Connection) -> Result<LedgerVerification> {
    let cols = folio_audit_columns(conn)?;
    if cols.is_empty() {
        return Ok(LedgerVerification {
            ok: false,
            status: "empty".to_string(),
            total_entries: 0,
            chained_entries: 0,
            legacy_unchained_entries: 0,
            head_hash: None,
            first_broken_seq: None,
            reason: Some("folio_audit table is absent; no hash chain to verify".to_string()),
        });
    }
    if !cols.contains("prev_hash") || !cols.contains("entry_hash") {
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM folio_audit", [], |r| r.get(0))?;
        let total = usize::try_from(count).unwrap_or(0);
        let status = if total == 0 { "empty" } else { "unchained" };
        let reason = if total == 0 {
            "ledger has no entries to verify"
        } else {
            "ledger schema lacks prev_hash/entry_hash columns (unchained legacy entries)"
        };
        return Ok(LedgerVerification {
            ok: false,
            status: status.to_string(),
            total_entries: total,
            chained_entries: 0,
            legacy_unchained_entries: total,
            head_hash: None,
            first_broken_seq: None,
            reason: Some(reason.to_string()),
        });
    }

    let mut stmt = conn.prepare(
        "SELECT id, ts, action, layer, corpus, entity_id, summary, prev_hash, entry_hash
         FROM folio_audit
         ORDER BY id ASC",
    )?;
    let mut rows = stmt.query([])?;

    let mut total_entries = 0usize;
    let mut chained_entries = 0usize;
    let mut legacy_unchained_entries = 0usize;
    let mut seen_chained = false;
    let mut expected_prev: Option<String> = None;
    let mut head_hash: Option<String> = None;
    let mut first_broken_seq: Option<i64> = None;
    let mut reason: Option<String> = None;

    while let Some(row) = rows.next()? {
        let seq: i64 = row.get(0)?;
        let ts: String = row.get(1)?;
        let action: String = row.get(2)?;
        let layer: String = row.get(3)?;
        let corpus: String = row.get(4)?;
        let entity_id: String = row.get(5)?;
        let summary: String = row.get(6)?;
        let prev_hash: String = row.get(7)?;
        let entry_hash: String = row.get(8)?;
        total_entries += 1;

        if prev_hash.is_empty() && entry_hash.is_empty() {
            if !seen_chained {
                legacy_unchained_entries += 1;
            } else if first_broken_seq.is_none() {
                first_broken_seq = Some(seq);
                reason = Some(format!(
                    "unchained entry at seq {seq} appeared after hash chain started"
                ));
            }
            continue;
        }

        if prev_hash.is_empty() || entry_hash.is_empty() {
            if first_broken_seq.is_none() {
                first_broken_seq = Some(seq);
                reason = Some(format!(
                    "partial hash chain metadata at seq {seq} (missing prev_hash or entry_hash)"
                ));
            }
            seen_chained = true;
            continue;
        }

        chained_entries += 1;
        let want_prev = if !seen_chained {
            GENESIS_PREV_HASH
        } else {
            expected_prev.as_deref().unwrap_or(GENESIS_PREV_HASH)
        };

        if prev_hash != want_prev && first_broken_seq.is_none() {
            first_broken_seq = Some(seq);
            reason = Some(if !seen_chained {
                format!(
                    "prev_hash mismatch at seq {seq}: expected {GENESIS_PREV_HASH} for first chained entry"
                )
            } else {
                format!(
                    "prev_hash linkage broken at seq {seq}: expected previous entry_hash (possible deleted or reordered row)"
                )
            });
        }

        let expected_hash =
            compute_entry_hash(seq, &prev_hash, &ts, &layer, &corpus, &action, &entity_id, &summary);
        if entry_hash != expected_hash && first_broken_seq.is_none() {
            first_broken_seq = Some(seq);
            reason = Some(format!(
                "entry_hash mismatch at seq {seq}: row payload or hash was tampered"
            ));
        }

        seen_chained = true;
        expected_prev = Some(entry_hash.clone());
        head_hash = Some(entry_hash);
    }

    let (status, ok, final_reason) = if first_broken_seq.is_some() {
        ("failed".to_string(), false, reason)
    } else if total_entries == 0 {
        (
            "empty".to_string(),
            false,
            Some("ledger has no entries to verify".to_string()),
        )
    } else if chained_entries == 0 {
        (
            "unchained".to_string(),
            false,
            Some("ledger contains only legacy unchained entries".to_string()),
        )
    } else if legacy_unchained_entries > 0 {
        (
            "partial".to_string(),
            false,
            Some("ledger has legacy unchained prefix before hash-chained entries".to_string()),
        )
    } else {
        ("verified".to_string(), true, None)
    };
    Ok(LedgerVerification {
        ok,
        status,
        total_entries,
        chained_entries,
        legacy_unchained_entries,
        head_hash,
        first_broken_seq,
        reason: final_reason,
    })
}


#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrustedLedgerVerification {
    pub report: LedgerVerification,
    pub expected_head_hash: Option<String>,
    pub expected_min_count: Option<usize>,
    pub head_matches: bool,
    pub rollback_detected: bool,
    pub trusted_valid: bool,
}

pub fn verify_ledger_with_trusted_head(
    conn: &Connection,
    expected_head_hash: Option<&str>,
    expected_min_count: Option<usize>,
) -> Result<TrustedLedgerVerification> {
    let report = verify_ledger(conn)?;
    let head_matches = expected_head_hash
        .map(|eh| report.head_hash.as_deref() == Some(eh))
        .unwrap_or(true);
    let count_ok = expected_min_count
        .map(|min_c| report.total_entries >= min_c)
        .unwrap_or(true);
    let rollback_detected = report.ok && (!head_matches || !count_ok);
    let trusted_valid = report.ok && head_matches && count_ok;
    Ok(TrustedLedgerVerification {
        report,
        expected_head_hash: expected_head_hash.map(ToString::to_string),
        expected_min_count,
        head_matches,
        rollback_detected,
        trusted_valid,
    })
}

/// Preserve the legacy response for unanchored validation.
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Checkpoint {
    pub expected_head_hash: Option<String>,
    pub expected_min_count: Option<usize>,
}

impl Checkpoint {
    pub fn verify(&self, store: &crate::memory::MemoryStore) -> Result<serde_json::Value> {
        if self.expected_head_hash.is_none() && self.expected_min_count.is_none() {
            return Ok(serde_json::to_value(store.verify_ledger()?)?);
        }
        Ok(serde_json::to_value(verify_ledger_with_trusted_head(
            store.connection(), self.expected_head_hash.as_deref(), self.expected_min_count,
        )?)?)
    }
}
