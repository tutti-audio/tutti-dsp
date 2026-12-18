//! The log-spectral amplitude gain of Ephraim and Malah (1985).

use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
use tutti_units::Real;

use super::exponential_integral::exponential_integral;
use super::priori::{DecisionDirected, Smoothing, run_frame};
#[cfg(feature = "serde")]
use super::priori::{SavedRule, SavedRuleError};
use super::{GainRule, SpectralFloor, check_frames};
use crate::hpss::MaskError;

/// The gain of each bin that minimises the mean-square error of the log of the spectral
/// amplitude, Y. Ephraim and D. Malah, "Speech enhancement using a minimum mean-square error
/// log-spectral amplitude estimator", IEEE Trans. ASSP 33(2), 1985:
///
/// `G = xi / (1 + xi) exp(1/2 E1(v))`, `v = xi gamma / (1 + xi)`
///
/// where `E1` is the exponential integral (`E1(v)` is the integral of `e^-t / t` from `v` on),
/// `gamma = X^2 / N^2` is the a-posteriori SNR of the noisy magnitude `X` and the noise's `N`, and
/// the a-priori SNR `xi` is the decision-directed estimate [`Wiener`](super::Wiener) takes, with
/// the same [`Smoothing`]. The gain is the Wiener gain `xi / (1 + xi)` times a factor of at least
/// 1 that is largest at a low `v`, where the Wiener gain would cut deepest, so less of a weak
/// bin is removed than by the Wiener or the power-subtraction gains: the residual noise is a
/// steadier, less tonal hiss, which is how the estimator treats the musical noise. The gain is
/// limited to 1 and to the floor, and it tends to 1 as `xi` grows.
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
/// frame's estimate: a rule that is deserialized starts as if it had just been [`reset`](GainRule::reset). A count of
/// bins past 2^20 is refused.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "SavedRule", try_from = "SavedRule")
)]
pub struct LogSpectralAmplitude {
    state: DecisionDirected,
    floor: SpectralFloor,
}

impl LogSpectralAmplitude {
    /// The rule for frames of `bins` bins. It allocates its state.
    #[must_use]
    pub fn new(bins: ColumnCount<Bin>, smoothing: Smoothing, floor: SpectralFloor) -> Self {
        Self {
            state: DecisionDirected::new(bins, smoothing),
            floor,
        }
    }

    /// The weight `alpha` of the decision-directed estimate (see [`Smoothing`]).
    #[must_use]
    pub const fn smoothing(&self) -> Smoothing {
        self.state.smoothing()
    }

    /// The spectral floor.
    #[must_use]
    pub const fn floor(&self) -> SpectralFloor {
        self.floor
    }

    /// The bins the rule is for.
    #[must_use]
    pub fn bins(&self) -> ColumnCount<Bin> {
        self.state.bins()
    }
}

#[cfg(feature = "serde")]
impl From<LogSpectralAmplitude> for SavedRule {
    fn from(rule: LogSpectralAmplitude) -> Self {
        Self::new(rule.bins(), rule.smoothing(), rule.floor)
    }
}

#[cfg(feature = "serde")]
impl TryFrom<SavedRule> for LogSpectralAmplitude {
    type Error = SavedRuleError;

    fn try_from(saved: SavedRule) -> Result<Self, SavedRuleError> {
        let (bins, smoothing, floor) = saved.checked()?;
        Ok(Self::new(bins, smoothing, floor))
    }
}

/// `G(xi, gamma)` of the type's docs, before the limits to the floor and 1: 0 where `xi` is 0 (the
/// limit of the gain as `xi` falls is `sqrt(xi / gamma)`, which is 0).
pub(super) fn log_spectral_gain(priori: f64, posteriori: f64) -> f64 {
    let v = priori * posteriori / (1.0 + priori);
    if v <= 0.0 {
        return 0.0;
    }
    priori / (1.0 + priori) * libm::exp(0.5 * exponential_integral(v))
}

impl GainRule for LogSpectralAmplitude {
    fn gains<F: Real>(
        &mut self,
        noisy: Spectrum<'_, F, Bin>,
        noise: Spectrum<'_, F, Bin>,
        mut gains: SpectrumMut<'_, F, Bin>,
    ) -> Result<(), MaskError> {
        check_frames(self.state.bins().get(), &noisy, &noise, &gains)?;
        run_frame(
            &mut self.state,
            self.floor.get(),
            noisy.iter().copied(),
            noise.iter().copied(),
            gains.as_mut_slice(),
            log_spectral_gain,
        );
        Ok(())
    }

    fn reset(&mut self) {
        self.state.reset();
    }
}
