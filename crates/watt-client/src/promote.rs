//! Promotion through [`ChampionStore::promote_generation`] with reporting to Watt (used by
//! `watt-eval promote`; the Watt job lifecycle decides with `spec::decide` for new projects).

use watt_rl_sdk::wire::{
    self, ArtifactKind, CapabilityManifest, EvalKind, EvalReport, PromotionCapability,
    PromotionEvent,
};
use watt_rl_sdk::{
    AutoRetrainConfig, ChampionStore, GenerationCandidate, GenerationDecision, PromoteOutcome,
};

use crate::control_client::WattControlClient;
use crate::r2_store::ContentStore;

/// Where [`promote_and_report`] reports (`control: None` = decide locally only).
#[derive(Clone, Copy)]
pub struct ReportTo<'a> {
    pub control: Option<&'a WattControlClient>,
    pub store: Option<&'a ContentStore>,
    pub manifest: Option<&'a CapabilityManifest>,
}

/// Decide with [`ChampionStore::promote_generation`] (the ledger comes from Watt when
/// `to.control` is set) and report: the `EvalReport` (ledger rows), the champion in R2 when
/// promoted, the `PromotionEvent`, then flush the ledger spool.
///
/// # Errors
/// Promotion refused (missing evals, leakage) or a 4xx from Watt.
pub fn promote_and_report(
    to: ReportTo<'_>,
    champions: &ChampionStore,
    cand: &GenerationCandidate<'_>,
) -> Result<GenerationDecision, String> {
    let ReportTo {
        control,
        store,
        manifest,
    } = to;
    let model = cand.model;
    let (bytes, run_id, job_id, lineage_dir) =
        (cand.bytes, cand.run_id, cand.job_id, cand.lineage_dir);
    let remote = match control {
        Some(c) => Some(c.fetch_ledger(&model.id.project, Some(&model.id.name))?),
        None => None,
    };
    let cfg = AutoRetrainConfig::default_for(&model.id.project, "");
    let decision = champions
        .promote_generation(
            &cfg,
            &GenerationCandidate {
                ledger_rows: remote.as_deref().or(cand.ledger_rows),
                ..*cand
            },
        )
        .map_err(|e| e.to_string())?;
    let Some(c) = control else {
        return Ok(decision);
    };
    let now = now_ms();
    let promoted = decision.verdict == watt_rl_sdk::ExperimentVerdict::Promoted;
    let champion = match store {
        Some(s) if promoted => Some(s.put_bytes(bytes, ArtifactKind::Model)?),
        _ => None,
    };
    let mut report = EvalReport::new(
        &model.id.project,
        &model.id.name,
        run_id,
        EvalKind::Lockbox,
        now,
    );
    report.rows = decision
        .records
        .iter()
        .map(watt_rl_sdk::ExperimentRecord::to_ledger_row)
        .collect();
    report.candidate.clone_from(&champion);
    report.manifest = manifest.cloned();
    c.post_eval(&report)?;
    let event = PromotionEvent {
        schema: wire::WIRE_SCHEMA_VERSION,
        ts_ms: now,
        project: model.id.project.clone(),
        model: model.id.name.clone(),
        run_id: run_id.to_string(),
        job_id: job_id.map(str::to_string),
        outcome: outcome_wire(&decision.outcome),
        verdict: decision.verdict.into(),
        generation: decision.generation,
        display_name: decision.display_name.clone(),
        arch: decision.arch.clone(),
        project_elo: decision.project_elo,
        champion,
        capabilities: decision
            .capabilities
            .iter()
            .map(|d| PromotionCapability {
                capability: d.capability.clone(),
                bar: d.bar,
                candidate: d.candidate,
                beat: d.beat,
                regressed: d.regressed,
                lockbox: None,
                lcb: d.lcb.as_ref().map(|l| f64::from(l.lcb)),
            })
            .collect(),
        capability_elos: Vec::new(),
        manifest: manifest.cloned(),
    };
    c.post_promotion(&event)?;
    c.flush_ledger(lineage_dir, &model.id.project)?;
    Ok(decision)
}

/// Wire form of a [`PromoteOutcome`].
#[must_use]
pub fn outcome_wire(o: &PromoteOutcome) -> wire::PromotionOutcome {
    match o {
        PromoteOutcome::Promoted { .. } => wire::PromotionOutcome::Promoted,
        PromoteOutcome::RejectedDidNotBeatChampion => {
            wire::PromotionOutcome::RejectedDidNotBeatChampion
        }
        PromoteOutcome::RejectedLockboxGate => wire::PromotionOutcome::RejectedLockboxGate,
        PromoteOutcome::RejectedLiveGuard => wire::PromotionOutcome::RejectedLiveGuard,
        PromoteOutcome::Held => wire::PromotionOutcome::Held,
        PromoteOutcome::Unseeded => wire::PromotionOutcome::Unseeded,
    }
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}
