use alloc::vec;
use alloc::vec::Vec;

use tutti_spectrum::{Bin, ColumnCount};
use tutti_units::{Real, Unit};

/// The weight `alpha` of the decision-directed estimate of the a-priori SNR (Ephraim and Malah,
/// 1984, Sec. V, Eqs. 51 and 53), shared by the rules that gain from it: [`Wiener`](crate::Wiener)
/// and [`LogSpectralAmplitude`](crate::LogSpectralAmplitude).
///
/// It is how much of a bin's a-priori SNR is the last frame's clean estimate rather than this
/// frame's own. 0 uses this frame alone (the plain
/// Wiener gain of a power subtraction); near 1 the estimate follows the signal slowly, which
/// removes the isolated bursts of residual noise a frame-by-frame gain leaves, and slows the
/// attack of a sound that starts.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 0.999, neutral = 0.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Smoothing(f64);

/// A smoothing is a param in its own number: a write outside the range, or a NaN, is refused.
#[cfg(feature = "param")]
impl tutti_param::ParamValue for Smoothing {
    type Encoding = tutti_param::ByUnit;
}

/// The per-bin state of the decision-directed rule: the last frame's estimate of the clean
/// signal's power over the noise's, `G'^2 gamma'`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct DecisionDirected {
    smoothing: Smoothing,
    previous: Vec<f64>,
}

impl DecisionDirected {
    pub(super) fn new(bins: ColumnCount<Bin>, smoothing: Smoothing) -> Self {
        Self {
            smoothing,
            previous: vec![0.0; bins.get()],
        }
    }

    pub(super) const fn smoothing(&self) -> Smoothing {
        self.smoothing
    }

    pub(super) const fn set_smoothing(&mut self, smoothing: Smoothing) {
        self.smoothing = smoothing;
    }

    pub(super) fn bins(&self) -> ColumnCount<Bin> {
        ColumnCount::new(self.previous.len())
    }

    /// The bins' a-posteriori SNR `gamma = (X / N)^2` of the magnitudes `noisy` and `noise`, with
    /// the a-priori SNR `xi = alpha G'^2 gamma' + (1 - alpha) max(gamma - 1, 0)`: `None` when
    /// there is no noise to measure against (or the ratio overflows).
    pub(super) fn priori(&self, bin: usize, noisy: f64, noise: f64) -> Option<(f64, f64)> {
        let ratio = noisy / noise;
        let posteriori = ratio * ratio;
        if noise <= 0.0 || !posteriori.is_finite() {
            return None;
        }
        let alpha = self.smoothing.get();
        let priori = alpha * self.previous[bin] + (1.0 - alpha) * (posteriori - 1.0).max(0.0);
        Some((priori, posteriori))
    }

    /// Keeps the frame's clean estimate `gain^2 gamma` for the next frame.
    pub(super) fn remember(&mut self, bin: usize, gain: f64, posteriori: f64) {
        self.previous[bin] = gain * gain * posteriori;
    }

    /// A bin with no noise to measure against has nothing to carry.
    pub(super) fn forget(&mut self, bin: usize) {
        self.previous[bin] = 0.0;
    }

    pub(super) fn reset(&mut self) {
        self.previous.fill(0.0);
    }
}

/// The gains of a rule from the bins' `gamma` and `xi`, in `f64`; the frame loop is the same for
/// every rule that estimates `xi` this way.
pub(super) fn run_frame<F: Real>(
    state: &mut DecisionDirected,
    floor: f64,
    noisy: impl Iterator<Item = F>,
    noise: impl Iterator<Item = F>,
    gains: &mut [F],
    gain_of: impl Fn(f64, f64) -> f64,
) {
    for (bin, ((x, n), g)) in noisy.zip(noise).zip(gains).enumerate() {
        let (x, n): (f64, f64) = (x.into(), n.into());
        let gain = match state.priori(bin, x, n) {
            None => {
                state.forget(bin);
                1.0
            }
            Some((priori, posteriori)) => {
                let gain = gain_of(priori, posteriori).clamp(floor, 1.0);
                state.remember(bin, gain, posteriori);
                gain
            }
        };
        *g = F::from_design(gain);
    }
}

/// The most bins a saved rule has: 2^20, a transform of two million points, the state of which is
/// 8 MiB. A read allocates the rule's state, so a count past this is refused before it does.
#[cfg(feature = "serde")]
const MAX_SAVED_BINS: usize = 1 << 20;

/// The saved form of a rule that follows the decision-directed estimate ([`Wiener`](super::Wiener)
/// and [`LogSpectralAmplitude`](super::LogSpectralAmplitude)): its bins, weight and floor. The
/// previous frame's estimate is state, not a setting: a rule that is read starts with none, as
/// after [`reset`](super::GainRule::reset).
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct SavedRule {
    bins: ColumnCount<Bin>,
    smoothing: Smoothing,
    floor: super::SpectralFloor,
}

#[cfg(feature = "serde")]
impl SavedRule {
    pub(super) fn new(
        bins: ColumnCount<Bin>,
        smoothing: Smoothing,
        floor: super::SpectralFloor,
    ) -> Self {
        Self {
            bins,
            smoothing,
            floor,
        }
    }

    /// The bins, weight and floor, once the bins are within [`MAX_SAVED_BINS`].
    pub(super) fn checked(
        self,
    ) -> Result<(ColumnCount<Bin>, Smoothing, super::SpectralFloor), SavedRuleError> {
        if self.bins.get() > MAX_SAVED_BINS {
            return Err(SavedRuleError {
                bins: self.bins.get(),
            });
        }
        Ok((self.bins, self.smoothing, self.floor))
    }
}

/// A saved rule with more bins than a rule is read with.
#[cfg(feature = "serde")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{bins} bins is past the most a saved rule has, {MAX_SAVED_BINS}")]
pub(super) struct SavedRuleError {
    bins: usize,
}
