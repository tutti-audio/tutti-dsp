use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
use tutti_units::Real;

use super::exponential_integral::exponential_integral;
use super::priori::Smoothing;
#[cfg(feature = "serde")]
use super::priori::{SavedRule, SavedRuleError};
use super::rule::{DecisionRule, GainLaw};
use super::{GainRule, SpectralFloor};
use crate::hpss::MaskError;

/// Noise removal that is gentler on weak sounds than [`Wiener`](super::Wiener).
///
/// It estimates the signal-to-noise ratio the same way. Its gain is higher where that ratio is low,
/// so less of a quiet sound is cut, and the leftover noise sounds smoother.
///
/// # Examples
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
/// # The gain
///
/// `G = xi / (1 + xi) * exp(E1(v) / 2)`, where `v = xi * gamma / (1 + xi)`. `E1` is the exponential
/// integral, the integral of `e^-t / t` from `v` on. `gamma = X^2 / N^2` compares the bin's size
/// `X` with the noise's `N`. `xi` is the estimate described at [`Wiener`](super::Wiener), with the
/// same [`Smoothing`]. The gain is limited to 1 and to the floor, and tends to 1 as `xi` grows.
///
/// With smoothing near 1, the estimate follows the signal's own history, and the chirps of a
/// frame-by-frame gain are removed too. A rejected frame changes no state.
///
/// # Background
///
/// Y. Ephraim and D. Malah, "Speech enhancement using a minimum mean-square error log-spectral
/// amplitude estimator", IEEE Trans. ASSP 33(2), 1985, Eqs. 12, 20 and 21. It minimises the error
/// of the logarithm of each bin's size. The paper shows its gain is always below that of the 1984
/// amplitude estimator (Eq. 22), with less noise left (Sec. III).
///
/// With the `serde` feature it saves its bin count, smoothing and floor, not the last frame's
/// estimate. A loaded rule starts as after [`reset`](crate::GainRule::reset), and a bin count past
/// 2^20 is refused.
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
    /// Creates the rule for frames of `bins` bins. It allocates.
    ///
    /// See [`LogSpectralAmplitude`] for an example.
    #[must_use]
    pub fn new(bins: ColumnCount<Bin>, smoothing: Smoothing, floor: SpectralFloor) -> Self {
        Self {
            rule: DecisionRule::new(bins, smoothing, floor),
        }
    }

    /// Returns the weight given to the previous frame.
    #[must_use]
    pub const fn smoothing(&self) -> Smoothing {
        self.rule.smoothing()
    }

    /// Returns the lowest gain.
    #[must_use]
    pub const fn floor(&self) -> SpectralFloor {
        self.rule.floor()
    }

    /// Changes the smoothing from the next frame on.
    ///
    /// The estimate kept from the last frame stays. It allocates nothing.
    ///
    /// See [`Wiener::set_smoothing`](super::Wiener::set_smoothing) for an example.
    pub const fn set_smoothing(&mut self, smoothing: Smoothing) {
        self.rule.set_smoothing(smoothing);
    }

    /// Changes the lowest gain from the next frame on.
    ///
    /// See [`Wiener::set_smoothing`](super::Wiener::set_smoothing) for an example.
    pub const fn set_floor(&mut self, floor: SpectralFloor) {
        self.rule.set_floor(floor);
    }

    /// Returns the number of bins the rule was built for.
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
