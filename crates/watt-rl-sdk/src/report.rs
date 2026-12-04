//! Runtime reports for Watt: everything a project used to serve on `/rl/mind`, scorecards and
//! drift/autopilot JSON goes into the [`wire::CapabilityHeartbeat`] instead, so projects serve
//! only their product.

use watt_train_schema::control as wire;

use crate::introspect::{DecisionTrace, LiveMindSnapshot, MetricSpec, ModelCard};
use crate::managed::RlTelemetrySnapshot;
use crate::monitor::{DriftReport, RewardJoinReport};

#[inline]
fn fin(v: f32) -> Option<f64> {
    Some(f64::from(v)).filter(|x| x.is_finite())
}

/// Drift report as the wire pulse.
#[must_use]
pub fn drift_pulse(d: &DriftReport) -> wire::DriftPulse {
    wire::DriftPulse {
        samples_observed: d.samples_observed,
        nan_or_inf_slots: d.nan_or_inf_slots,
        dropout_slots: d.dropout_slots,
        unexpected_active_slots: d.unexpected_active_slots,
        sigma_drift_slots: d.sigma_drift_slots,
        max_z_score: fin(d.max_z_score).unwrap_or(0.0),
        worst_slot: d.worst_slot,
        tripped_mask: d.tripped_mask,
    }
}

fn reward_join_pulse(r: &RewardJoinReport) -> wire::RewardJoinPulse {
    wire::RewardJoinPulse {
        decisions_logged: r.decisions_logged,
        rewards_joined: r.rewards_joined,
        joined_rate: fin(r.joined_rate).unwrap_or(0.0),
    }
}

/// Serving runtime telemetry (was `/rl/mind` `telemetry`).
#[must_use]
pub fn runtime_report(t: &RlTelemetrySnapshot) -> wire::RuntimeReport {
    wire::RuntimeReport {
        sdk_version: t.sdk_version.clone(),
        loaded: t.loaded,
        champion_generation: t.champion_generation,
        schema_hash: format!("0x{:016x}", t.schema_hash),
        obs_dim: t.obs_dim as u64,
        total_steps: t.total_steps,
        active_entities: t.active_entities as u64,
        reloads: t.reloads,
        val_score: fin(t.val_score),
        drift: Some(drift_pulse(&t.last_drift)),
        reward_join: Some(reward_join_pulse(&t.reward_join)),
    }
}

/// Model card (was `/rl/mind` `model_card`).
#[must_use]
pub fn model_card_report(c: &ModelCard) -> wire::ModelCardReport {
    wire::ModelCardReport {
        title: c.title.clone(),
        description: c.description.clone(),
        heads: c
            .heads
            .iter()
            .map(|h| wire::HeadCard {
                index: h.index as u64,
                name: h.name.clone(),
                continuous: h.is_continuous,
                unit: h.unit.clone(),
                action_labels: h.action_labels.clone(),
            })
            .collect(),
        features: c
            .features
            .iter()
            .map(|f| wire::FeatureCard {
                slot: f.slot as u64,
                name: f.name.clone(),
                label: f.label.clone(),
                unit: f.unit.clone(),
                min: fin(f.min),
                max: fin(f.max),
            })
            .collect(),
    }
}

/// The newest `max` decision traces (was `/rl/mind` `recent_traces`), oldest first.
#[must_use]
pub fn decision_samples(traces: &[DecisionTrace], max: usize) -> Vec<wire::DecisionSample> {
    let start = traces
        .len()
        .saturating_sub(max.min(wire::MAX_RECENT_DECISIONS));
    traces[start..]
        .iter()
        .map(|t| wire::DecisionSample {
            ts_ms: i64::try_from(t.ts_ms).unwrap_or(i64::MAX),
            decision_seq: t.decision_seq,
            entity_id: t.entity_id,
            heads: t
                .head_summaries
                .iter()
                .enumerate()
                .map(|(i, h)| wire::HeadChoice {
                    head: i as u64,
                    chosen_action: i64::from(h.chosen_action),
                    continuous_value: fin(h.continuous_value),
                    confidence: fin(h.confidence),
                    margin: fin(h.margin),
                    runner_up: Some(i64::from(h.runner_up)),
                })
                .collect(),
            top_drivers: t
                .top_drivers
                .iter()
                .filter(|d| d.2 != 0.0 || d.1 != 0.0)
                .map(|&(slot, value, attribution)| wire::DriverAttribution {
                    slot: u64::from(slot),
                    value: fin(value).unwrap_or(0.0),
                    attribution: fin(attribution).unwrap_or(0.0),
                })
                .collect(),
            state_delta: fin(t.state_delta),
            outcome: t.outcome.and_then(fin),
        })
        .collect()
}

/// Metric cards (scorecards, monitoring forecasts) as wire metrics.
#[must_use]
pub fn runtime_metrics(specs: &[MetricSpec]) -> Vec<wire::RuntimeMetric> {
    specs
        .iter()
        .take(wire::MAX_METRICS)
        .filter_map(|m| {
            Some(wire::RuntimeMetric {
                key: m.key.clone(),
                label: m.label.clone(),
                value: fin(m.value)?,
                prev_value: m.prev_value.and_then(fin),
                unit: m.unit.clone(),
                direction: m.direction.into(),
                primary: m.is_primary,
                regime: m.regime.clone(),
            })
        })
        .collect()
}

/// Feature-drift health check from the runtime's own trip mask (`fail` when any slot tripped
/// or carries NaN/Inf).
#[must_use]
pub fn drift_check(d: &DriftReport) -> wire::HealthCheck {
    let tripped = d.tripped_mask.count_ones();
    let (status, detail) = if d.samples_observed == 0 {
        (
            wire::HealthStatus::Skip,
            "no samples observed yet".to_string(),
        )
    } else if tripped > 0 || d.nan_or_inf_slots > 0 {
        (
            wire::HealthStatus::Fail,
            format!(
                "{tripped} slot(s) tripped, {} NaN/Inf, worst slot {} at z={:.2}",
                d.nan_or_inf_slots, d.worst_slot, d.max_z_score
            ),
        )
    } else {
        (
            wire::HealthStatus::Ok,
            format!(
                "max z={:.2} over {} samples",
                d.max_z_score, d.samples_observed
            ),
        )
    };
    wire::HealthCheck {
        name: "feature_drift".to_string(),
        status,
        detail,
    }
}

/// Fill the heartbeat with everything `/rl/mind` served: runtime telemetry, model card, the
/// newest decision traces, the latest generation's metric cards, and the drift check.
pub fn attach_live_mind(hb: &mut wire::CapabilityHeartbeat, mind: &LiveMindSnapshot) {
    hb.runtime = Some(runtime_report(&mind.telemetry));
    if hb.champion_generation.is_none() && mind.telemetry.loaded {
        hb.champion_generation = Some(mind.telemetry.champion_generation);
    }
    hb.model_card = mind.model_card.as_ref().map(model_card_report);
    hb.recent_decisions = decision_samples(&mind.recent_traces, wire::MAX_RECENT_DECISIONS);
    if let Some(latest) = mind.lineage.iter().max_by_key(|e| (e.generation, e.ts_ms)) {
        hb.metrics = runtime_metrics(&latest.metrics);
    }
    hb.checks.retain(|c| c.name != "feature_drift");
    if hb.checks.len() < wire::MAX_CHECKS {
        hb.checks.push(drift_check(&mind.telemetry.last_drift));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::introspect::{HeadSummary, MetricDirection};

    fn drift(tripped: u64, samples: u64) -> DriftReport {
        DriftReport {
            samples_observed: samples,
            nan_or_inf_slots: 0,
            dropout_slots: 0,
            unexpected_active_slots: 0,
            sigma_drift_slots: tripped.count_ones(),
            max_z_score: 6.5,
            worst_slot: 28,
            tripped_mask: tripped,
        }
    }

    #[test]
    fn drift_check_follows_the_runtime_trip_mask() {
        assert_eq!(drift_check(&drift(0, 0)).status, wire::HealthStatus::Skip);
        assert_eq!(drift_check(&drift(0, 500)).status, wire::HealthStatus::Ok);
        let c = drift_check(&drift(1 << 28, 500));
        assert_eq!(c.status, wire::HealthStatus::Fail);
        assert!(c.detail.contains("worst slot 28"), "{}", c.detail);
        assert_eq!(drift_pulse(&drift(1 << 28, 500)).tripped_mask, 1 << 28);
    }

    #[test]
    fn decision_traces_and_metric_cards_map_to_bounded_wire_lists() {
        let trace = |seq: u64| DecisionTrace {
            ts_ms: 1_000 + seq,
            decision_seq: seq,
            entity_id: Some(7),
            head_summaries: vec![HeadSummary {
                chosen_action: 1,
                confidence: 0.9,
                ..HeadSummary::default()
            }],
            top_drivers: [
                (28, 1.0, 0.4),
                (0, 0.0, 0.0),
                (0, 0.0, 0.0),
                (0, 0.0, 0.0),
                (0, 0.0, 0.0),
            ],
            state_delta: 0.1,
            outcome: None,
        };
        let traces: Vec<_> = (0..100).map(trace).collect();
        let samples = decision_samples(&traces, 500);
        assert_eq!(samples.len(), wire::MAX_RECENT_DECISIONS);
        assert_eq!(samples.last().unwrap().decision_seq, 99, "newest kept");
        assert_eq!(
            samples[0].top_drivers.len(),
            1,
            "empty driver slots dropped"
        );

        let m = runtime_metrics(&[MetricSpec {
            key: "mape".into(),
            label: "MAPE".into(),
            value: 0.12,
            prev_value: Some(f32::NAN),
            unit: "ratio".into(),
            direction: MetricDirection::LowerIsBetter,
            is_primary: true,
            regime: None,
        }]);
        assert_eq!(m[0].direction, wire::Direction::LowerIsBetter);
        assert_eq!(m[0].prev_value, None, "non-finite dropped");
    }
}
