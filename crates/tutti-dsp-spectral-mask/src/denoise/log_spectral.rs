use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
use tutti_units::Real;

use super::exponential_integral::exponential_integral;
use super::priori::Smoothing;
#[cfg(feature = "serde")]
use super::priori::{SavedRule, SavedRuleError};
use super::rule::{DecisionRule, GainLaw};
use super::{GainRule, SpectralFloor};
use crate::hpss::MaskError;

/// The gain of each bin that minimises the mean-square error of the log of the spectral
/// amplitude, Y. Ephraim and D. Malah, "Speech enhancement using a minimum mean-square error
/// log-spectral amplitude estimator", IEEE Trans. ASSP 33(2), 1985, Eqs. 12, 20 and 21:
///
/// `G = xi / (1 + xi) exp(1/2 E1(v))`, `v = xi gamma / (1 + xi)`
///
/// where `E1` is the exponential integral (`E1(v)` is the integral of `e^-t / t` from `v` on),
/// `gamma = X^2 / N^2` is the a-posteriori SNR of the noisy magnitude `X` and the noise's `N`, and
/// the a-priori SNR `xi` is the decision-directed estimate [`Wiener`](super::Wiener) takes, with
/// the same [`Smoothing`]. The gain is the Wiener gain `xi / (1 + xi)` times a factor of at least
/// 1 that is largest at a low `v`, where the Wiener gain would cut deepest, so less of a weak
/// bin is removed than by the Wiener or the power-subtraction gains. The paper shows the gain is
/// always below that of the MMSE amplitude estimator of the 1984 paper (Eq. 22), with a
/// lower residual noise level (Sec. III). The gain is limited to 1 and to the floor, and it
/// tends to 1 as `xi` grows.
///
/// With [`Smoothing`] near 1 the a-priori SNR follows the signal's own history and the isolated
/// bursts of a frame-by-frame gain are removed as well.
///
/// The rule keeps the previous frame's estimate per bin, as [`Wiener`](super::Wiener) does. A
/// frame that is refused moves nothing.
///
/// ```
/// use tutti_dsp_spectral_mask::{GainRule, LogSpectralAmplitude, Smoothing, SpectralFloor};
/// use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
///
/// let mut rule = LogSpectralAmplitude::new(ColumnCount::<Bin>::new(1), Smoothing::new(0.0).unwrap(), SpectralFloor::new(0.0).unwrap());
/// let mut gain = [0.0f64];
/// // A bin at 1.414 times the noise has gamma = 2 and xi = 1, so v = 1 and G = 1/2 exp(E1(1) / 2).
/// rule.gains(Spectrum::new(&[2.0f64.sqrt()]), Spectrum::new(&[1.0]), SpectrumMut::new(&mut gain)).unwrap();
/// assert!((gain[0] - 0.557_967_136_6).abs() < 1e-9);
/// ```
///
/// With the `serde` feature the rule saves as its bins, [`Smoothing`] and floor, not the previous
/// frame's estimate: a rule that is deserialized starts as if it had just been [`reset`](crate::GainRule::reset). A count of
/// bins past 2^20 is refused.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "SavedRule", try_from = "SavedRule")
)]
pub struct LogSpectralAmplitude {
    rule: DecisionRule<LogSpectralLaw>,
}

impl LogSpectralAmplitude {
    /// The rule for frames of `bins` bins. It allocates its state.
    #[must_use]
    pub fn new(bins: ColumnCount<Bin>, smoothing: Smoothing, floor: SpectralFloor) -> Self {
        Self {
            rule: DecisionRule::new(bins, smoothing, floor),
        }
    }

    /// The weight `alpha` of the decision-directed estimate (see [`Smoothing`]).
    #[must_use]
    pub const fn smoothing(&self) -> Smoothing {
        self.rule.smoothing()
    }

    /// The spectral floor.
    #[must_use]
    pub const fn floor(&self) -> SpectralFloor {
        self.rule.floor()
    }

    /// Smooths the a-priori SNR by `smoothing` from the next frame on. What the rule keeps of the
    /// frame before stays. Allocates nothing.
    pub const fn set_smoothing(&mut self, smoothing: Smoothing) {
        self.rule.set_smoothing(smoothing);
    }

    /// Takes `floor` as the lowest gain from the next frame on. What the rule keeps of the frame
    /// before stays. Allocates nothing.
    pub const fn set_floor(&mut self, floor: SpectralFloor) {
        self.rule.set_floor(floor);
    }

    /// The bins the rule is for.
    #[must_use]
    pub fn bins(&self) -> ColumnCount<Bin> {
        self.rule.bins()
    }
}

#[cfg(feature = "serde")]
impl From<LogSpectralAmplitude> for SavedRule {
    fn from(rule: LogSpectralAmplitude) -> Self {
        Self::from(rule.rule)
    }
}

#[cfg(feature = "serde")]
impl TryFrom<SavedRule> for LogSpectralAmplitude {
    type Error = SavedRuleError;

    fn try_from(saved: SavedRule) -> Result<Self, SavedRuleError> {
        DecisionRule::try_from(saved).map(|rule| Self { rule })
    }
}

impl GainRule for LogSpectralAmplitude {
    fn gains<F: Real>(
        &mut self,
        noisy: Spectrum<'_, F, Bin>,
        noise: Spectrum<'_, F, Bin>,
        gains: SpectrumMut<'_, F, Bin>,
    ) -> Result<(), MaskError> {
        self.rule.gains(noisy, noise, gains)
    }

    fn reset(&mut self) {
        self.rule.reset();
    }
}

// The gain law of `LogSpectralAmplitude`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LogSpectralLaw;

impl GainLaw for LogSpectralLaw {
    fn gain(priori: f64, posteriori: f64) -> f64 {
        log_spectral_gain(priori, posteriori)
    }
}

/// `G(xi, gamma)` of the type's docs, before the limits to the floor and 1: 0 where `xi` is 0 (the
/// limit of the gain as `xi` falls is `sqrt(xi / gamma)`, which is 0).
pub(super) fn log_spectral_gain(priori: f64, posteriori: f64) -> f64 {
    let v = priori * posteriori / (1.0 + priori);
    if v <= 0.0 {
        return 0.0;
    }
    priori / (1.0 + priori) * Real::exp(0.5 * exponential_integral(v))
}
