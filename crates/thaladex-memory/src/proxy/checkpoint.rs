//! Durable withdrawal watermark. All child lookups are relative to opened directories.
use anyhow::{Context, Result, ensure};
use chrono::{DateTime, Utc};
use rustix::{
    fs::{AtFlags, Mode, OFlags, fchmod, mkdirat, open, openat, renameat, unlinkat},
    io::Errno,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    os::unix::fs::MetadataExt,
    path::Path,
};

const NAME: &str = "withdrawal_checkpoint.json";
const SCHEMA: &str = "thaladex.proxy.withdrawal.v1";
const MAX_BYTES: u64 = 64 * 1024;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    schema: String,
    tombstone_epoch: u64,
    store_gen: i64,
    updated_at_utc: DateTime<Utc>,
    #[serde(skip_serializing_if = "String::is_empty")]
    checksum: String,
}

impl Checkpoint {
    // Hash the fixed-order serialization with the checksum field omitted.
    fn compute_checksum(&self) -> Result<String> {
        debug_assert!(self.checksum.is_empty());
        Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(self)?)))
    }
}

/// Validate an existing checkpoint without following links. Absence is valid on first use.
pub fn validate_checkpoint(state_root: &Path) -> Result<()> {
    Directory::open(state_root)?.load_epoch().map(|_| ())
}

pub(super) struct Directory(File);

impl Directory {
    pub fn open(state_root: &Path) -> Result<Self> {
        let flags = OFlags::DIRECTORY | OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let root = File::from(open(state_root, flags, Mode::empty())?);
        match mkdirat(&root, "proxy", Mode::RWXU) {
            Ok(()) => {
                let _ = root.sync_all();
            }
            Err(Errno::EXIST) => {}
            Err(err) => return Err(err.into()),
        }
        let dir = openat(&root, "proxy", flags, Mode::empty()).context("open proxy directory")?;
        fchmod(&dir, Mode::RWXU).context("tighten proxy directory mode")?;
        Ok(Self(File::from(dir)))
    }

    fn existing(&self) -> Result<Option<File>> {
        let flags = OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK;
        let file = match openat(&self.0, NAME, flags, Mode::empty()) {
            Ok(fd) => File::from(fd),
            Err(Errno::NOENT) => return Ok(None),
            Err(err) => return Err(err).context("open withdrawal checkpoint"),
        };
        let meta = file.metadata()?;
        ensure!(
            meta.is_file() && meta.nlink() == 1,
            "unsafe withdrawal checkpoint"
        );
        fchmod(&file, Mode::RUSR | Mode::WUSR).context("tighten withdrawal checkpoint mode")?;
        ensure!(meta.len() <= MAX_BYTES, "oversized withdrawal checkpoint");
        Ok(Some(file))
    }

    pub fn load_epoch(&self) -> Result<u64> {
        let Some(file) = self.existing()? else {
            return Ok(0);
        };
        let mut bytes = Vec::new();
        file.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 <= MAX_BYTES,
            "oversized withdrawal checkpoint"
        );
        let mut doc: Checkpoint =
            serde_json::from_slice(&bytes).context("invalid withdrawal checkpoint")?;
        ensure!(
            doc.schema == SCHEMA && doc.tombstone_epoch >= u64::try_from(doc.store_gen)?,
            "invalid withdrawal watermark"
        );
        let checksum = std::mem::take(&mut doc.checksum);
        ensure!(
            checksum == doc.compute_checksum()?,
            "invalid withdrawal checkpoint checksum"
        );
        Ok(doc.tombstone_epoch)
    }

    pub fn persist(&self, tombstone_epoch: u64, store_gen: i64) -> Result<()> {
        let mut doc = Checkpoint {
            schema: SCHEMA.into(),
            tombstone_epoch,
            store_gen,
            updated_at_utc: Utc::now(),
            checksum: String::new(),
        };
        doc.checksum = doc.compute_checksum()?;
        let tmp = format!(
            ".withdrawal-{}-{}.tmp",
            std::process::id(),
            doc.updated_at_utc.timestamp_micros()
        );
        let flags =
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let created = openat(&self.0, &tmp, flags, Mode::RUSR | Mode::WUSR)?;
        fchmod(&created, Mode::RUSR | Mode::WUSR).context("tighten checkpoint temp mode")?;
        let mut file = File::from(created);
        let result = (|| -> Result<()> {
            file.write_all(&serde_json::to_vec(&doc)?)?;
            file.sync_all()?;
            self.existing()?;
            renameat(&self.0, &tmp, &self.0, NAME)?;
            let _ = self.0.sync_all();
            Ok(())
        })();
        if result.is_err() {
            let _ = unlinkat(&self.0, &tmp, AtFlags::empty());
        }
        result
    }
}
