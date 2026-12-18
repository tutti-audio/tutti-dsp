//! The Wiener gain from the a-priori SNR, which the decision-directed estimate gives.

use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
use tutti_units::Real;

use super::priori::{DecisionDirected, Smoothing, run_frame};
#[cfg(feature = "serde")]
use super::priori::{SavedRule, SavedRuleError};
use super::{GainRule, SpectralFloor, check_frames};
use crate::hpss::MaskError;

/// The Wiener gain `xi / (1 + xi)` of each bin, from its a-priori SNR `xi`: the ratio of the
/// signal's power to the noise's, which is estimated from the noisy magnitude `X` and the
/// noise's `N` by the decision-directed rule of Y. Ephraim and D. Malah, "Speech enhancement
/// using a minimum mean-square error short-time spectral amplitude estimator", IEEE Trans. ASSP
/// 32(6), 1984:
///
/// `xi = alpha G'^2 gamma' + (1 - alpha) max(gamma - 1, 0)`
///
/// where `gamma = X^2 / N^2` is the a-posteriori SNR, and `G'^2 gamma'` is the clean-signal
/// estimate of the frame before (its gain squared times its `gamma`). At [`Smoothing`] 0 the gain
/// is that of the power subtraction `max(X^2 - N^2, 0) / X^2`: the Wiener gain of the ML SNR
/// estimate. The gain is at least the floor and at most 1; a bin with no noise has gain 1.
///
/// The rule keeps the previous frame's estimate per bin: it is sized in [`new`](Self::new), and
/// [`reset`](GainRule::reset) clears it. A frame that is refused moves nothing.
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
/// frame's estimate: a rule that is deserialized starts as if it had just been [`reset`](GainRule::reset). A count of
/// bins past 2^20 is refused.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "SavedRule", try_from = "SavedRule")
)]
pub struct Wiener {
    state: DecisionDirected,
    floor: SpectralFloor,
}

impl Wiener {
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
impl From<Wiener> for SavedRule {
    fn from(rule: Wiener) -> Self {
        Self::new(rule.bins(), rule.smoothing(), rule.floor)
    }
}

#[cfg(feature = "serde")]
impl TryFrom<SavedRule> for Wiener {
    type Error = SavedRuleError;

    fn try_from(saved: SavedRule) -> Result<Self, SavedRuleError> {
        let (bins, smoothing, floor) = saved.checked()?;
        Ok(Self::new(bins, smoothing, floor))
    }
}

impl GainRule for Wiener {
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
            |priori, _| priori / (1.0 + priori),
        );
        Ok(())
    }

    fn reset(&mut self) {
        self.state.reset();
    }
}
