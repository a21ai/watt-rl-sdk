//! Rank-head candidate selection with exact ε-greedy logging propensities.

use crate::event::Event;
use crate::mind::{Head, Mind};
use crate::policy::PolicyError;
use crate::rng::Rng;

/// ε-greedy over `n` candidates whose argmax is `best`; returns `(pick, exact_propensity)`.
#[must_use]
pub fn epsilon_greedy(best: usize, n: usize, eps: f64, rng: &mut Rng) -> Option<(usize, f64)> {
    if n == 0 || best >= n {
        return None;
    }
    let eps = if eps.is_nan() {
        0.0
    } else {
        eps.clamp(0.0, 1.0)
    };
    let uniform = eps / f64::from(u32::try_from(n).unwrap_or(u32::MAX));
    let pick = if f64::from(rng.next_f32()) < eps {
        rng.next_usize(n)
    } else {
        best
    };
    Some((
        pick,
        if pick == best {
            1.0 - eps + uniform
        } else {
            uniform
        },
    ))
}

/// Propose one of `offers` with rank `head` at exploration rate `eps` (`0` allocs once warm).
///
/// # Errors
/// `head` is not an outcome or rank head, or a policy step fails.
pub fn rank_propose<E: Event>(
    mind: &Mind,
    want: Option<&E>,
    offers: &[E],
    head: Head,
    eps: f64,
    rng: &mut Rng,
) -> Result<Option<(usize, f64)>, PolicyError> {
    if let Some(w) = want {
        mind.observe(w)?;
    }
    let mut best: Option<(usize, f32)> = None;
    for (k, offer) in offers.iter().enumerate() {
        let mut s = [f32::NAN];
        mind.score_candidates(offer.entity(), std::slice::from_ref(offer), head, &mut s)?;
        if s[0].is_finite() && best.is_none_or(|(_, b)| s[0] > b) {
            best = Some((k, s[0]));
        }
    }
    Ok(best.and_then(|(b, _)| epsilon_greedy(b, offers.len(), eps, rng)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The returned propensity is the sampling probability: empirical pick frequencies match
    /// it, and it is the same number every time a given index comes back.
    #[test]
    fn propensity_is_the_sampling_probability() {
        let (n, best, eps, draws) = (4usize, 2usize, 0.2, 200_000u32);
        let mut rng = Rng::from_seed(7);
        let mut hits = [0u32; 4];
        let mut prop = [None::<f64>; 4];
        for _ in 0..draws {
            let (k, p) = epsilon_greedy(best, n, eps, &mut rng).unwrap();
            hits[k] += 1;
            assert!(prop[k].is_none_or(|q| q.to_bits() == p.to_bits()));
            prop[k] = Some(p);
        }
        let total: f64 = prop.iter().map(|p| p.unwrap()).sum();
        assert!((total - 1.0).abs() < 1e-12, "{total}");
        assert!((prop[best].unwrap() - (1.0 - eps + eps / 4.0)).abs() < 1e-12);
        for k in 0..n {
            let freq = f64::from(hits[k]) / f64::from(draws);
            assert!(
                (freq - prop[k].unwrap()).abs() < 0.005,
                "{k}: {freq} vs {prop:?}"
            );
        }
        // ε = 0 is greedy with propensity 1; no candidates, no pick.
        assert_eq!(epsilon_greedy(1, 3, 0.0, &mut rng), Some((1, 1.0)));
        assert_eq!(epsilon_greedy(0, 0, 0.1, &mut rng), None);
    }
}
