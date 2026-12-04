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
//!   of the append-only ledger ([`project_elo_history_from`]).

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Read as _, Write as _};
use std::path::Path;

use crate::lineage::{
    compute_intelligence_elo, extract_f64_field, extract_str_field, extract_u64_field,
    fleet_lineage_dir, now_ms, parse_record_line, push_json_esc, sanitize_slug, ExperimentRecord,
    ExperimentVerdict, AUX_KIND_NEEDLE, CORRECTION_KIND_NEEDLE,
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
    let mut sorted: Vec<&Path> = paths.iter().map(AsRef::as_ref).collect();
    sorted.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    let mut h = LockboxHasher::new();
    let mut buf = vec![0u8; 1 << 16];
    for p in sorted {
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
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

/// Where one capability's chain stands after replaying the ledger.
#[derive(Debug, Clone, PartialEq)]
pub struct CapabilityChain {
    pub capability: String,
    /// Chained Elo of the current incumbent.
    pub chained_elo: f64,
    /// Incumbent score on [`Self::lockbox`] (re-scored by the latest re-baseline, if any).
    pub incumbent_score: f64,
    /// Lockbox version the incumbent score refers to (`None` = legacy rows without one).
    pub lockbox: Option<String>,
    pub generation: u64,
}

/// One point of the project Elo line (one per promoted generation).
#[derive(Debug, Clone, PartialEq)]
pub struct EloPoint {
    pub generation: u64,
    pub ts_ms: i64,
    /// `"<Model> Gen N"`.
    pub display_name: String,
    pub arch: String,
    /// Mean of the capability chains.
    pub elo: f64,
    /// `(capability, chained Elo)` after this generation, in first-promotion order.
    pub capabilities: Vec<(String, f64)>,
}

/// Why the reference moved (Grafana annotations).
#[derive(Debug, Clone, PartialEq)]
pub enum EloAnnotationKind {
    /// A capability's lockbox changed. `linked` is `false` when no re-baseline was recorded,
    /// so that link compared scores across lockboxes.
    LockboxUpgraded {
        capability: String,
        old_lockbox: Option<String>,
        new_lockbox: String,
        linked: bool,
    },
    /// A capability got its first promotion after the project already had a line; it enters
    /// at `entry_elo` (the project level at that point).
    CapabilityAdded { capability: String, entry_elo: f64 },
    /// The architecture changed between generations; the line continues.
    ArchChanged { from: String, to: String },
}

#[derive(Debug, Clone, PartialEq)]
pub struct EloAnnotation {
    pub ts_ms: i64,
    /// Generation the event is attached to (the one it precedes, or the incumbent's for a
    /// re-baseline).
    pub generation: u64,
    pub kind: EloAnnotationKind,
}

/// Replayed Elo history of one project model.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EloHistory {
    pub project: String,
    pub model: String,
    pub points: Vec<EloPoint>,
    pub annotations: Vec<EloAnnotation>,
    pub chains: Vec<CapabilityChain>,
}

impl EloHistory {
    /// The latest point.
    #[must_use]
    pub fn latest(&self) -> Option<&EloPoint> {
        self.points.last()
    }

    /// The chain of one capability.
    #[must_use]
    pub fn chain(&self, capability: &str) -> Option<&CapabilityChain> {
        self.chains.iter().find(|c| c.capability == capability)
    }

    /// JSON for exporters (`{"project","model","points":[..],"annotations":[..]}`).
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256 + self.points.len() * 160);
        out.push_str("{\"project\":\"");
        push_json_esc(&mut out, &self.project);
        out.push_str("\",\"model\":\"");
        push_json_esc(&mut out, &self.model);
        out.push_str("\",\"points\":[");
        for (i, p) in self.points.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"generation\":{},\"ts_ms\":{},\"display_name\":\"",
                p.generation, p.ts_ms
            );
            push_json_esc(&mut out, &p.display_name);
            out.push_str("\",\"arch\":\"");
            push_json_esc(&mut out, &p.arch);
            let _ = write!(out, "\",\"elo\":{},\"capabilities\":{{", p.elo);
            for (j, (c, e)) in p.capabilities.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                out.push('"');
                push_json_esc(&mut out, c);
                let _ = write!(out, "\":{e}");
            }
            out.push_str("}}");
        }
        out.push_str("],\"annotations\":[");
        for (i, a) in self.annotations.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"ts_ms\":{},\"generation\":{},",
                a.ts_ms, a.generation
            );
            match &a.kind {
                EloAnnotationKind::LockboxUpgraded {
                    capability,
                    old_lockbox,
                    new_lockbox,
                    linked,
                } => {
                    out.push_str("\"kind\":\"lockbox_upgraded\",\"capability\":\"");
                    push_json_esc(&mut out, capability);
                    out.push_str("\",\"old_lockbox\":");
                    match old_lockbox {
                        Some(o) => {
                            out.push('"');
                            push_json_esc(&mut out, o);
                            out.push('"');
                        }
                        None => out.push_str("null"),
                    }
                    out.push_str(",\"new_lockbox\":\"");
                    push_json_esc(&mut out, new_lockbox);
                    let _ = write!(out, "\",\"linked\":{linked}");
                }
                EloAnnotationKind::CapabilityAdded {
                    capability,
                    entry_elo,
                } => {
                    out.push_str("\"kind\":\"capability_added\",\"capability\":\"");
                    push_json_esc(&mut out, capability);
                    let _ = write!(out, "\",\"entry_elo\":{entry_elo}");
                }
                EloAnnotationKind::ArchChanged { from, to } => {
                    out.push_str("\"kind\":\"arch_changed\",\"from\":\"");
                    push_json_esc(&mut out, from);
                    out.push_str("\",\"to\":\"");
                    push_json_esc(&mut out, to);
                    out.push('"');
                }
            }
            out.push('}');
        }
        out.push_str("]}");
        out
    }
}

enum Event {
    Promoted(ExperimentRecord),
    Rebaseline(RebaselineRecord),
}

struct OpenGroup {
    generation: u64,
    ts_ms: i64,
    arch: String,
}

#[inline]
fn elo_of(score: f64, anchor_row: &ExperimentRecord) -> f64 {
    compute_intelligence_elo(
        score,
        anchor_row.baseline,
        anchor_row.ceiling,
        anchor_row.direction,
    )
}

/// Project Elo history for `(project, model)` from `~/.area21/lineage`.
#[must_use]
pub fn project_elo_history(project: &str, model: &str) -> EloHistory {
    project_elo_history_from(&fleet_lineage_dir(), project, model)
}

/// Replay the ledger in `dir` into the chain-linked Elo history of `(project, model)`.
///
/// Promoted rows demoted by a [`crate::lineage::FleetCorrection`] are skipped. Re-baselines
/// apply at their file position, or just before `applies_before_seq` for backfills.
#[must_use]
pub fn project_elo_history_from(dir: &Path, project: &str, model: &str) -> EloHistory {
    let mut hist = EloHistory {
        project: project.to_string(),
        model: model.to_string(),
        ..EloHistory::default()
    };
    let path = dir.join(format!("{}.jsonl", sanitize_slug(project)));
    let Ok(contents) = fs::read_to_string(path) else {
        return hist;
    };

    let mut events: Vec<Event> = Vec::new();
    let mut demoted: Vec<(String, u64)> = Vec::new();
    let mut backfills: Vec<RebaselineRecord> = Vec::new();
    for line in contents.lines() {
        if extract_str_field(line, "\"project\":").as_deref() != Some(project)
            || extract_str_field(line, "\"model\":").as_deref() != Some(model)
        {
            continue;
        }
        if line.contains(CORRECTION_KIND_NEEDLE) {
            let cap = extract_str_field(line, "\"capability\":").unwrap_or_default();
            if let Some(seq) = extract_u64_field(line, "\"corrects_experiment_seq\":") {
                let key = (cap, seq);
                if extract_str_field(line, "\"corrected_verdict\":").as_deref() == Some("promoted")
                {
                    demoted.retain(|d| *d != key);
                } else {
                    demoted.push(key);
                }
            }
            continue;
        }
        if let Some(r) = RebaselineRecord::parse_line(line) {
            if r.applies_before_seq.is_some() {
                backfills.push(r);
            } else {
                events.push(Event::Rebaseline(r));
            }
            continue;
        }
        if line.contains(AUX_KIND_NEEDLE) {
            continue;
        }
        if let Some(rec) = parse_record_line(line) {
            if rec.verdict == ExperimentVerdict::Promoted {
                events.push(Event::Promoted(rec));
            }
        }
    }

    let mut chains: Vec<CapabilityChain> = Vec::new();
    let mut group: Option<OpenGroup> = None;
    for ev in events {
        match ev {
            Event::Rebaseline(r) => {
                apply_rebaseline(&mut chains, &mut hist.annotations, &r, r.ts_ms);
            }
            Event::Promoted(rec) => {
                if demoted
                    .iter()
                    .any(|(c, s)| *c == rec.capability && *s == rec.experiment_seq)
                {
                    continue;
                }
                for r in backfills.iter().filter(|r| {
                    r.capability == rec.capability
                        && r.applies_before_seq == Some(rec.experiment_seq)
                }) {
                    // A backfill is annotated where the change happened, not when written.
                    apply_rebaseline(&mut chains, &mut hist.annotations, r, rec.ts_ms);
                }
                if group
                    .as_ref()
                    .is_some_and(|g| g.generation != rec.generation)
                {
                    close_group(&mut hist, &chains, group.take());
                }
                let g = group.get_or_insert_with(|| OpenGroup {
                    generation: rec.generation,
                    ts_ms: rec.ts_ms,
                    arch: rec.arch.clone(),
                });
                g.ts_ms = g.ts_ms.max(rec.ts_ms);
                promote(&mut chains, &mut hist, &rec);
            }
        }
    }
    close_group(&mut hist, &chains, group.take());
    hist.chains = chains;
    hist
}

fn apply_rebaseline(
    chains: &mut [CapabilityChain],
    notes: &mut Vec<EloAnnotation>,
    r: &RebaselineRecord,
    ts_ms: i64,
) {
    let Some(st) = chains.iter_mut().find(|c| c.capability == r.capability) else {
        return;
    };
    notes.push(EloAnnotation {
        ts_ms,
        generation: st.generation,
        kind: EloAnnotationKind::LockboxUpgraded {
            capability: r.capability.clone(),
            old_lockbox: st.lockbox.clone().or_else(|| r.old_lockbox.clone()),
            new_lockbox: r.new_lockbox.clone(),
            linked: true,
        },
    });
    st.incumbent_score = r.incumbent_score_new;
    st.lockbox = Some(r.new_lockbox.clone());
}

fn promote(chains: &mut Vec<CapabilityChain>, hist: &mut EloHistory, rec: &ExperimentRecord) {
    let cand = elo_of(rec.score, rec);
    if let Some(st) = chains.iter_mut().find(|c| c.capability == rec.capability) {
        if let (Some(old), Some(new)) = (&st.lockbox, &rec.lockbox) {
            if old != new {
                hist.annotations.push(EloAnnotation {
                    ts_ms: rec.ts_ms,
                    generation: rec.generation,
                    kind: EloAnnotationKind::LockboxUpgraded {
                        capability: rec.capability.clone(),
                        old_lockbox: Some(old.clone()),
                        new_lockbox: new.clone(),
                        linked: false,
                    },
                });
            }
        }
        // Both Elos use the candidate row's anchor, so the link is anchor-independent.
        st.chained_elo += cand - elo_of(st.incumbent_score, rec);
        st.incumbent_score = rec.score;
        if rec.lockbox.is_some() {
            st.lockbox.clone_from(&rec.lockbox);
        }
        st.generation = rec.generation;
        return;
    }
    let chained_elo = match hist.points.last() {
        Some(p) => {
            hist.annotations.push(EloAnnotation {
                ts_ms: rec.ts_ms,
                generation: rec.generation,
                kind: EloAnnotationKind::CapabilityAdded {
                    capability: rec.capability.clone(),
                    entry_elo: p.elo,
                },
            });
            p.elo
        }
        None => cand,
    };
    chains.push(CapabilityChain {
        capability: rec.capability.clone(),
        chained_elo,
        incumbent_score: rec.score,
        lockbox: rec.lockbox.clone(),
        generation: rec.generation,
    });
}

fn close_group(hist: &mut EloHistory, chains: &[CapabilityChain], group: Option<OpenGroup>) {
    let Some(g) = group else {
        return;
    };
    if chains.is_empty() {
        return;
    }
    if let Some(prev) = hist.points.last() {
        if prev.arch != g.arch {
            hist.annotations.push(EloAnnotation {
                ts_ms: g.ts_ms,
                generation: g.generation,
                kind: EloAnnotationKind::ArchChanged {
                    from: prev.arch.clone(),
                    to: g.arch.clone(),
                },
            });
        }
    }
    let elo = chains.iter().map(|c| c.chained_elo).sum::<f64>() / chains.len() as f64;
    hist.points.push(EloPoint {
        generation: g.generation,
        ts_ms: g.ts_ms,
        display_name: format!("{} Gen {}", hist.model, g.generation),
        arch: g.arch,
        elo,
        capabilities: chains
            .iter()
            .map(|c| (c.capability.clone(), c.chained_elo))
            .collect(),
    });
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
