//! Ledger v2: lockbox versions, automatic re-baselines and chain-linked Elo.
//!
//! - **Lockbox identity.** Every lockbox score carries a version id
//!   `"<project>/<capability>@<hash8>"`, a content hash of the sealed lockbox records plus the
//!   split definition ([`lockbox_hash_records`], [`lockbox_hash_shards`]). The SDK computes it
//!   ([`crate::eval::score_capabilities`] stamps it on every score); nobody passes it by hand.
//! - **Re-baseline.** When a capability is evaluated on a lockbox version different from the
//!   incumbent's last recorded one, the incumbent re-scored on the new lockbox is written as a
//!   [`RebaselineRecord`]. No generation bump, no Elo change.
//! - **Chain-linked Elo.** A capability's Elo at a new generation is the incumbent's chained
//!   Elo plus `Elo(candidate) - Elo(incumbent)`, both on the same lockbox version. Project Elo
//!   is the mean of the capability chains. A capability added later enters at the current
//!   project level. Past generations are never re-scored: the history is a deterministic replay
//!   of the append-only ledger. The replay lives in the shared `watt-train-schema` crate
//!   ([`elo_history`]) so Mission Control serves the same numbers.

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Read as _, Write as _};
use std::path::Path;

use crate::lineage::{
    extract_f64_field, extract_str_field, extract_u64_field, fleet_lineage_dir, now_ms,
    parse_record_line, push_json_esc, sanitize_slug, ExperimentRecord, ExperimentVerdict,
    AUX_KIND_NEEDLE, CORRECTION_KIND_NEEDLE,
};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Streaming FNV-1a 64 over the lockbox content. Each record is length-prefixed so record
/// boundaries are part of the identity.
#[derive(Debug, Clone, Copy)]
pub struct LockboxHasher {
    h: u64,
}

impl Default for LockboxHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl LockboxHasher {
    #[must_use]
    pub const fn new() -> Self {
        Self { h: FNV_OFFSET }
    }

    #[inline]
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.h ^= u64::from(x);
            self.h = self.h.wrapping_mul(FNV_PRIME);
        }
    }

    /// Add one record (length-prefixed).
    pub fn record(&mut self, rec: &[u8]) {
        self.bytes(&(rec.len() as u64).to_le_bytes());
        self.bytes(rec);
    }

    /// Add the split definition (e.g. `"last_14_days"`, `"lockbox_days=14"`).
    pub fn split_def(&mut self, def: &str) {
        self.bytes(b"\x00split\x00");
        self.bytes(def.as_bytes());
    }

    #[must_use]
    pub const fn finish(&self) -> u64 {
        self.h
    }
}

/// Content hash of sealed lockbox records plus the split definition.
#[must_use]
pub fn lockbox_hash_records(records: &[&[u8]], split_def: &str) -> u64 {
    let mut h = LockboxHasher::new();
    for r in records {
        h.record(r);
    }
    h.split_def(split_def);
    h.finish()
}

/// Content hash of sealed lockbox shard files (hashed in file-name order, streamed) plus the
/// split definition.
///
/// # Errors
/// I/O errors reading a shard.
pub fn lockbox_hash_shards(paths: &[impl AsRef<Path>], split_def: &str) -> io::Result<u64> {
    let named: Vec<(String, &Path)> = paths
        .iter()
        .map(|p| {
            let p = p.as_ref();
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            (name, p)
        })
        .collect();
    let refs: Vec<(&str, &Path)> = named.iter().map(|(n, p)| (n.as_str(), *p)).collect();
    lockbox_hash_named(&refs, split_def)
}

/// Same hash as [`lockbox_hash_shards`] for files whose shard names differ from their paths
/// (e.g. shards held in a sha256-keyed download cache): `(shard name, path)` pairs, hashed
/// in name order.
///
/// # Errors
/// I/O errors reading a shard.
pub fn lockbox_hash_named(entries: &[(&str, &Path)], split_def: &str) -> io::Result<u64> {
    let mut sorted: Vec<&(&str, &Path)> = entries.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    let mut h = LockboxHasher::new();
    let mut buf = vec![0u8; 1 << 16];
    for (name, p) in sorted {
        h.record(name.as_bytes());
        let mut f = fs::File::open(p)?;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.bytes(&buf[..n]);
        }
    }
    h.split_def(split_def);
    Ok(h.finish())
}

/// `"<project>/<capability>@<hash8>"` (top 32 bits of the content hash, lowercase hex).
#[must_use]
pub fn lockbox_version_id(project: &str, capability: &str, hash: u64) -> String {
    format!("{project}/{capability}@{:08x}", hash >> 32)
}

/// The incumbent re-scored on a new lockbox version (`"kind":"rebaseline"`). Changes no
/// generation and no Elo; it re-anchors the next chain link.
#[derive(Debug, Clone, PartialEq)]
pub struct RebaselineRecord {
    pub ts_ms: i64,
    pub project: String,
    pub model: String,
    pub capability: String,
    /// Lockbox version the incumbent was last scored on (`None` = legacy row without one).
    pub old_lockbox: Option<String>,
    pub new_lockbox: String,
    /// Generation of the incumbent that was re-scored.
    pub incumbent_generation: u64,
    pub incumbent_score_old: Option<f64>,
    pub incumbent_score_new: f64,
    /// Backfill only: apply just before the promoted row with this `experiment_seq` (for the
    /// same capability) instead of at this row's file position.
    pub applies_before_seq: Option<u64>,
    /// `"auto"` (written by the SDK) or `"backfill"`.
    pub source: String,
    pub notes: Option<String>,
}

impl RebaselineRecord {
    /// Single-line JSONL form. Carries no `verdict`/`experiment_seq`, so counters and
    /// incumbent readers skip it.
    #[must_use]
    pub fn to_json_line(&self) -> String {
        let mut out = String::with_capacity(320);
        let _ = write!(
            out,
            "{{\"ts_ms\":{},\"kind\":\"rebaseline\",\"project\":\"",
            self.ts_ms
        );
        push_json_esc(&mut out, &self.project);
        out.push_str("\",\"model\":\"");
        push_json_esc(&mut out, &self.model);
        out.push_str("\",\"capability\":\"");
        push_json_esc(&mut out, &self.capability);
        out.push_str("\",\"old_lockbox\":");
        match &self.old_lockbox {
            Some(o) => {
                out.push('"');
                push_json_esc(&mut out, o);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"new_lockbox\":\"");
        push_json_esc(&mut out, &self.new_lockbox);
        let _ = write!(
            out,
            "\",\"incumbent_generation\":{},\"incumbent_score_old\":",
            self.incumbent_generation
        );
        match self.incumbent_score_old {
            Some(v) if v.is_finite() => {
                let _ = write!(out, "{v}");
            }
            _ => out.push_str("null"),
        }
        let _ = write!(out, ",\"incumbent_score_new\":{}", self.incumbent_score_new);
        if let Some(seq) = self.applies_before_seq {
            let _ = write!(out, ",\"applies_before_seq\":{seq}");
        }
        out.push_str(",\"source\":\"");
        push_json_esc(&mut out, &self.source);
        out.push('"');
        if let Some(n) = &self.notes {
            out.push_str(",\"notes\":\"");
            push_json_esc(&mut out, n);
            out.push('"');
        }
        out.push('}');
        out
    }

    /// Parse a line written by [`Self::to_json_line`].
    #[must_use]
    pub fn parse_line(line: &str) -> Option<Self> {
        if !line.contains("\"kind\":\"rebaseline\"") {
            return None;
        }
        Some(Self {
            ts_ms: extract_f64_field(line, "\"ts_ms\":").map_or(0, |v| v as i64),
            project: extract_str_field(line, "\"project\":")?,
            model: extract_str_field(line, "\"model\":")?,
            capability: extract_str_field(line, "\"capability\":")?,
            old_lockbox: extract_str_field(line, "\"old_lockbox\":"),
            new_lockbox: extract_str_field(line, "\"new_lockbox\":")?,
            incumbent_generation: extract_u64_field(line, "\"incumbent_generation\":").unwrap_or(0),
            incumbent_score_old: extract_f64_field(line, "\"incumbent_score_old\":"),
            incumbent_score_new: extract_f64_field(line, "\"incumbent_score_new\":")?,
            applies_before_seq: extract_u64_field(line, "\"applies_before_seq\":"),
            source: extract_str_field(line, "\"source\":").unwrap_or_default(),
            notes: extract_str_field(line, "\"notes\":"),
        })
    }
}

/// Append a [`RebaselineRecord`] to the project ledger in `dir` (the correction API's sibling).
///
/// # Errors
/// I/O errors, or `InvalidInput` for a non-finite `incumbent_score_new`.
pub fn append_rebaseline_to(dir: &Path, rec: &RebaselineRecord) -> io::Result<RebaselineRecord> {
    if !rec.incumbent_score_new.is_finite() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "RebaselineRecord.incumbent_score_new must be finite",
        ));
    }
    fs::create_dir_all(dir)?;
    let path = dir.join(format!("{}.jsonl", sanitize_slug(&rec.project)));
    let mut r = rec.clone();
    if r.ts_ms == 0 {
        r.ts_ms = now_ms();
    }
    let mut line = r.to_json_line();
    line.push('\n');
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    f.write_all(line.as_bytes())?;
    f.flush()?;
    Ok(r)
}

pub use watt_train_schema::control::{
    elo_history, AnnotationKind as EloAnnotationKind, CapabilityChain, CapabilityElo,
    EloAnnotation, EloHistory, EloPoint, LedgerKind, LedgerRow,
};

impl RebaselineRecord {
    /// As a ledger v2 wire row.
    #[must_use]
    pub fn to_ledger_row(&self) -> LedgerRow {
        let mut r = LedgerRow::new(
            LedgerKind::Rebaseline,
            &self.project,
            &self.model,
            &self.capability,
        );
        r.ts_ms = self.ts_ms;
        r.old_lockbox.clone_from(&self.old_lockbox);
        r.new_lockbox = Some(self.new_lockbox.clone());
        r.incumbent_generation = Some(self.incumbent_generation);
        r.incumbent_score_old = self.incumbent_score_old;
        r.incumbent_score_new = Some(self.incumbent_score_new);
        r.applies_before_seq = self.applies_before_seq;
        r.source = Some(self.source.clone());
        r.notes.clone_from(&self.notes);
        r
    }
}

/// Parse one local ledger JSONL line (experiment, rebaseline or correction) into a wire row.
/// `project_elo` rows and unparseable lines give `None`.
#[must_use]
pub fn ledger_row_from_line(line: &str) -> Option<LedgerRow> {
    if line.contains(CORRECTION_KIND_NEEDLE) {
        return crate::lineage::FleetCorrection::parse_line(line).map(|c| c.to_ledger_row());
    }
    if let Some(r) = RebaselineRecord::parse_line(line) {
        return Some(r.to_ledger_row());
    }
    if line.contains(AUX_KIND_NEEDLE) {
        return None;
    }
    parse_record_line(line).map(|r| r.to_ledger_row())
}

/// Every ledger row of `project` from the local ledger in `dir`, in append order.
#[must_use]
pub fn read_ledger_rows_from(dir: &Path, project: &str) -> Vec<LedgerRow> {
    let path = dir.join(format!("{}.jsonl", sanitize_slug(project)));
    fs::read_to_string(path)
        .map(|c| c.lines().filter_map(ledger_row_from_line).collect())
        .unwrap_or_default()
}

/// Project Elo history for `(project, model)` from `~/.area21/lineage`.
#[must_use]
pub fn project_elo_history(project: &str, model: &str) -> EloHistory {
    project_elo_history_from(&fleet_lineage_dir(), project, model)
}

/// Chain-linked Elo history of `(project, model)` from the local ledger in `dir`: the shared
/// replay ([`watt_train_schema::control::elo_history`], the same one Mission Control serves)
/// over the file's rows.
#[must_use]
pub fn project_elo_history_from(dir: &Path, project: &str, model: &str) -> EloHistory {
    elo_history(project, model, &read_ledger_rows_from(dir, project))
}

/// Write a [`RebaselineRecord`] when `capability`'s incumbent was last scored on a lockbox
/// other than `new_lockbox`. `incumbent_score_new` is the incumbent re-scored on
/// `new_lockbox`. Returns `None` when there is no incumbent or the lockbox is unchanged.
///
/// # Errors
/// I/O errors appending the row.
pub fn record_rebaseline_if_changed(
    dir: &Path,
    project: &str,
    model: &str,
    capability: &str,
    new_lockbox: &str,
    incumbent_score_new: f64,
) -> io::Result<Option<RebaselineRecord>> {
    let hist = project_elo_history_from(dir, project, model);
    let Some(chain) = hist.chain(capability) else {
        return Ok(None);
    };
    if chain.lockbox.as_deref() == Some(new_lockbox) {
        return Ok(None);
    }
    append_rebaseline_to(
        dir,
        &RebaselineRecord {
            ts_ms: 0,
            project: project.to_string(),
            model: model.to_string(),
            capability: capability.to_string(),
            old_lockbox: chain.lockbox.clone(),
            new_lockbox: new_lockbox.to_string(),
            incumbent_generation: chain.generation,
            incumbent_score_old: Some(chain.incumbent_score),
            incumbent_score_new,
            applies_before_seq: None,
            source: "auto".to_string(),
            notes: None,
        },
    )
    .map(Some)
}

/// One known historical lockbox change to backfill (see [`backfill_rebaseline`]).
#[derive(Debug, Clone, PartialEq)]
pub struct RebaselineBackfill<'a> {
    pub project: &'a str,
    pub model: &'a str,
    pub capability: &'a str,
    /// The first generation scored on the new lockbox.
    pub first_generation_on_new: u64,
    pub old_lockbox: &'a str,
    pub new_lockbox: &'a str,
    /// The previous incumbent re-scored on the new lockbox.
    pub incumbent_score_new: f64,
    pub notes: &'a str,
}

/// Seed a historical lockbox change as a re-baseline that applies just before the first
/// promoted row on the new lockbox, so the chain links on the same lockbox. Idempotent:
/// returns `None` when that backfill already exists.
///
/// # Errors
/// `NotFound` when no promoted row of that generation exists; I/O errors appending.
pub fn backfill_rebaseline(
    dir: &Path,
    b: &RebaselineBackfill<'_>,
) -> io::Result<Option<RebaselineRecord>> {
    let path = dir.join(format!("{}.jsonl", sanitize_slug(b.project)));
    let contents = fs::read_to_string(&path)?;
    let mut target: Option<ExperimentRecord> = None;
    let mut prev: Option<ExperimentRecord> = None;
    for line in contents.lines() {
        if let Some(r) = RebaselineRecord::parse_line(line) {
            if r.project == b.project
                && r.model == b.model
                && r.capability == b.capability
                && r.new_lockbox == b.new_lockbox
            {
                return Ok(None);
            }
            continue;
        }
        let Some(rec) = parse_record_line(line) else {
            continue;
        };
        if rec.project != b.project
            || rec.model != b.model
            || rec.capability != b.capability
            || rec.verdict != ExperimentVerdict::Promoted
        {
            continue;
        }
        if rec.generation == b.first_generation_on_new && target.is_none() {
            target = Some(rec);
        } else if rec.generation < b.first_generation_on_new {
            prev = Some(rec);
        }
    }
    let Some(target) = target else {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "no promoted `{}` row at generation {}",
                b.capability, b.first_generation_on_new
            ),
        ));
    };
    append_rebaseline_to(
        dir,
        &RebaselineRecord {
            ts_ms: 0,
            project: b.project.to_string(),
            model: b.model.to_string(),
            capability: b.capability.to_string(),
            old_lockbox: Some(b.old_lockbox.to_string()),
            new_lockbox: b.new_lockbox.to_string(),
            incumbent_generation: prev.as_ref().map_or(0, |p| p.generation),
            incumbent_score_old: prev.as_ref().map(|p| p.score),
            incumbent_score_new: b.incumbent_score_new,
            applies_before_seq: Some(target.experiment_seq),
            source: "backfill".to_string(),
            notes: Some(b.notes.to_string()),
        },
    )
    .map(Some)
}
