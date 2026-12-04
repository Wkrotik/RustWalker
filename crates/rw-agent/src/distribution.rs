//! Diagonal Gaussian policy in pre-squash space and its tanh-transformed
//! action distribution.
//!
//! The policy samples `u ~ N(mean, std²)` and returns `a = tanh(u)`. Because
//! `a` is bounded by `(-1, 1)`, the change-of-variables correction
//!
//! ```text
//! log π(a | s) = log N(u; mean, std²) - Σ_i log(1 - tanh(u_i)²)
//! ```
//!
//! must be included in the PPO ratio. The `1e-6` term keeps the correction
//! finite when `tanh(u)` saturates at ±1. Entropy is reported in pre-squash
//! space, which is the standard PPO entropy bonus and keeps the value
//! independent of the saturating Jacobian.

use rand::RngExt;

/// `ln(2π)`.
pub const LOG_2PI: f32 = 1.837_877_1;
/// `0.5 * ln(2πe)`, entropy of a standard normal.
pub const STANDARD_NORMAL_ENTROPY: f32 = 1.418_939;
/// Numerical floor inside the squash correction.
pub const SQUASH_EPSILON: f32 = 1e-6;

/// A diagonal Gaussian in pre-squash action space.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionDistribution {
    mean: Vec<f32>,
    std: Vec<f32>,
    log_std: Vec<f32>,
}

impl ActionDistribution {
    /// Construct from per-dimension mean and log standard deviation.
    ///
    /// `log_std` is clamped to the supplied range, matching the clamp applied
    /// inside the neural network. The lengths must agree.
    pub fn new(mean: Vec<f32>, log_std: Vec<f32>, min_log_std: f32, max_log_std: f32) -> Self {
        assert_eq!(
            mean.len(),
            log_std.len(),
            "mean and log_std must have the same length"
        );
        assert!(!mean.is_empty(), "action distribution must be non-empty");
        assert!(
            mean.iter().all(|value| value.is_finite()),
            "policy mean must be finite"
        );
        let log_std: Vec<f32> = log_std
            .into_iter()
            .map(|value| value.clamp(min_log_std, max_log_std))
            .collect();
        let std = log_std.iter().map(|value| value.exp()).collect();
        Self { mean, std, log_std }
    }

    /// Per-dimension means.
    pub fn mean(&self) -> &[f32] {
        &self.mean
    }

    /// Per-dimension standard deviations.
    pub fn std(&self) -> &[f32] {
        &self.std
    }

    /// Per-dimension log standard deviations, after clamping.
    pub fn log_std(&self) -> &[f32] {
        &self.log_std
    }

    /// Number of action dimensions.
    pub fn len(&self) -> usize {
        self.mean.len()
    }

    /// Whether the distribution has no dimensions (never valid in practice).
    pub fn is_empty(&self) -> bool {
        self.mean.is_empty()
    }

    /// Draw one pre-squash sample `u = mean + std * z`.
    pub fn sample<R: RngExt + ?Sized>(&self, rng: &mut R) -> Vec<f32> {
        self.mean
            .iter()
            .zip(self.std.iter())
            .map(|(&mean, &std)| mean + std * sample_standard_normal(rng))
            .collect()
    }

    /// Map pre-squash values through `tanh`, producing bounded actions.
    pub fn squash(&self, raw: &[f32]) -> Vec<f32> {
        assert_eq!(raw.len(), self.len(), "raw action length mismatch");
        raw.iter().map(|&value| value.tanh()).collect()
    }

    /// Log probability of a pre-squash sample, including the tanh correction.
    pub fn log_prob(&self, raw: &[f32]) -> f32 {
        assert_eq!(raw.len(), self.len(), "raw action length mismatch");
        raw.iter()
            .zip(self.mean.iter())
            .zip(self.std.iter())
            .zip(self.log_std.iter())
            .map(|(((&raw, &mean), &std), &log_std)| {
                gaussian_log_prob(raw, mean, std, log_std) + squash_log_jacobian(raw)
            })
            .sum()
    }

    /// Differential entropy in pre-squash space, summed over dimensions.
    pub fn entropy(&self) -> f32 {
        self.log_std
            .iter()
            .map(|&log_std| STANDARD_NORMAL_ENTROPY + log_std)
            .sum()
    }
}

/// Log density of a univariate normal, given `log(std)` to avoid recomputing it.
pub fn gaussian_log_prob(raw: f32, mean: f32, std: f32, log_std: f32) -> f32 {
    let z = (raw - mean) / std;
    -0.5 * z * z - log_std - 0.5 * LOG_2PI
}

/// `ln(1 - tanh(raw)² + ε)`, the log Jacobian of `a = tanh(raw)`.
pub fn squash_log_jacobian(raw: f32) -> f32 {
    let action = raw.tanh();
    (1.0 - action * action + SQUASH_EPSILON).ln()
}

/// Draw one standard normal sample using the Box-Muller transform.
///
/// `u1` is floored at the smallest positive normal so `ln` is finite. The
/// cosine branch is sufficient because we only need one sample per call.
pub fn sample_standard_normal<R: RngExt + ?Sized>(rng: &mut R) -> f32 {
    let u1 = rng.random::<f32>().max(f32::MIN_POSITIVE);
    let u2 = rng.random::<f32>();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha12Rng;

    fn distribution() -> ActionDistribution {
        ActionDistribution::new(vec![0.0, 1.0], vec![0.0, 0.5], -5.0, 2.0)
    }

    #[test]
    fn standard_normal_log_prob_is_correct() {
        let dist = ActionDistribution::new(vec![0.0], vec![0.0], -5.0, 2.0);
        let expected = -0.5 * LOG_2PI + squash_log_jacobian(0.0);
        assert!((dist.log_prob(&[0.0]) - expected).abs() < 1e-5);
    }

    #[test]
    fn entropy_matches_standard_normal_plus_log_std() {
        let dist = distribution();
        let expected = 2.0 * STANDARD_NORMAL_ENTROPY + 0.0 + 0.5;
        assert!((dist.entropy() - expected).abs() < 1e-5);
    }

    #[test]
    fn actions_are_bounded_and_squashed() {
        let dist = distribution();
        let raw = [-20.0, 20.0];
        let actions = dist.squash(&raw);
        assert!(actions.iter().all(|value| (-1.0..=1.0).contains(value)));
        assert!((actions[0] + 1.0).abs() < 1e-5);
        assert!((actions[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn sampling_is_reproducible_for_a_fixed_seed() {
        let dist = distribution();
        let mut first = ChaCha12Rng::seed_from_u64(7);
        let mut second = ChaCha12Rng::seed_from_u64(7);
        assert_eq!(dist.sample(&mut first), dist.sample(&mut second));
    }

    #[test]
    fn log_std_is_clamped() {
        let dist = ActionDistribution::new(vec![0.0], vec![-100.0], -2.0, 1.0);
        assert_eq!(dist.log_std()[0], -2.0);
    }
}
