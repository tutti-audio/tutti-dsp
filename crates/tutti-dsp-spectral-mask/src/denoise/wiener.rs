use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
use tutti_units::Real;

use super::priori::Smoothing;
#[cfg(feature = "serde")]
use super::priori::{SavedRule, SavedRuleError};
use super::rule::{DecisionRule, GainLaw};
use super::{GainRule, SpectralFloor};
use crate::hpss::MaskError;

/// The Wiener gain `xi / (1 + xi)` of each bin, from its a-priori SNR `xi`: the ratio of the
/// signal's power to the noise's, which is estimated from the noisy magnitude `X` and the
/// noise's `N` by the decision-directed rule of Y. Ephraim and D. Malah, "Speech enhancement
/// using a minimum mean-square error short-time spectral amplitude estimator", IEEE Trans. ASSP
/// 32(6), 1984, Sec. V, Eq. 53:
///
/// `xi = alpha G'^2 gamma' + (1 - alpha) max(gamma - 1, 0)`
///
/// where `gamma = X^2 / N^2` is the a-posteriori SNR, and `G'^2 gamma'` is the clean-signal
/// estimate of the frame before (its gain squared times its `gamma`). At [`Smoothing`] 0 the gain
/// is that of the power subtraction `max(X^2 - N^2, 0) / X^2`: the Wiener gain of the ML SNR
/// estimate. The gain is at least the floor and at most 1; a bin with no noise has gain 1.
///
/// The rule keeps the previous frame's estimate per bin: it is sized in [`new`](Self::new), and
/// [`reset`](crate::GainRule::reset) clears it. A frame that is refused moves nothing.
///
/// ```
/// use tutti_dsp_spectral_mask::{GainRule, Smoothing, SpectralFloor, Wiener};
/// use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
///
/// let mut rule = Wiener::new(ColumnCount::<Bin>::new(1), Smoothing::new(0.0).unwrap(), SpectralFloor::new(0.0).unwrap());
/// let mut gain = [0.0f64];
/// // A bin at twice the noise has gamma = 4 and xi = 3, so a gain of 3/4.
/// rule.gains(Spectrum::new(&[2.0]), Spectrum::new(&[1.0]), SpectrumMut::new(&mut gain)).unwrap();
/// assert_eq!(gain, [0.75]);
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
pub struct Wiener {
    rule: DecisionRule<WienerLaw>,
}

impl Wiener {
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
impl From<Wiener> for SavedRule {
    fn from(rule: Wiener) -> Self {
        Self::from(rule.rule)
    }
}

#[cfg(feature = "serde")]
impl TryFrom<SavedRule> for Wiener {
    type Error = SavedRuleError;

    fn try_from(saved: SavedRule) -> Result<Self, SavedRuleError> {
        DecisionRule::try_from(saved).map(|rule| Self { rule })
    }
}

impl GainRule for Wiener {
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

// The gain law of `Wiener`: `xi / (1 + xi)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WienerLaw;

impl GainLaw for WienerLaw {
    fn gain(priori: f64, _posteriori: f64) -> f64 {
        priori / (1.0 + priori)
    }
}
