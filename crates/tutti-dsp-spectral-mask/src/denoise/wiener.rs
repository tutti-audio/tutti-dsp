use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
use tutti_units::Real;

use super::priori::Smoothing;
#[cfg(feature = "serde")]
use super::priori::{SavedRule, SavedRuleError};
use super::rule::{DecisionRule, GainLaw};
use super::{GainRule, SpectralFloor};
use crate::hpss::MaskError;

/// Noise removal that judges each bin by its signal-to-noise ratio.
///
/// The gain is `xi / (1 + xi)`, where `xi` is how many times stronger the wanted sound is than the
/// noise, in power. It keeps the last frame's estimate for each bin, so it leaves fewer chirps than
/// [`SpectralSubtraction`](crate::SpectralSubtraction).
///
/// # Examples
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
/// # How is the ratio estimated?
///
/// With the bin's size `X` and the noise's `N`, let `gamma = X^2 / N^2`. Then
/// `xi = alpha * G'^2 * gamma' + (1 - alpha) * max(gamma - 1, 0)`. Here `alpha` is the
/// [`Smoothing`], and `G'` and `gamma'` belong to the frame before. At smoothing 0 the gain is
/// `max(X^2 - N^2, 0) / X^2`. The gain is at least the floor and at most 1.
///
/// A rejected frame changes no state.
///
/// # Background
///
/// Y. Ephraim and D. Malah, "Speech enhancement using a minimum mean-square error short-time
/// spectral amplitude estimator", IEEE Trans. ASSP 32(6), 1984, Sec. V, Eq. 53.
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
pub struct Wiener {
    rule: DecisionRule<WienerLaw>,
}

impl Wiener {
    /// Creates the rule for frames of `bins` bins. It allocates.
    ///
    /// See [`Wiener`] for an example.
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
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_spectral_mask::{Smoothing, SpectralFloor, Wiener};
    /// use tutti_spectrum::{Bin, ColumnCount};
    ///
    /// let mut rule = Wiener::new(ColumnCount::<Bin>::new(513), Smoothing::new(0.9).unwrap(), SpectralFloor::new(0.0).unwrap());
    /// rule.set_smoothing(Smoothing::new(0.98).unwrap());
    /// rule.set_floor(SpectralFloor::new(0.1).unwrap());
    /// assert_eq!((rule.smoothing().get(), rule.floor().get()), (0.98, 0.1));
    /// ```
    pub const fn set_smoothing(&mut self, smoothing: Smoothing) {
        self.rule.set_smoothing(smoothing);
    }

    /// Changes the lowest gain from the next frame on.
    ///
    /// See [`set_smoothing`](Self::set_smoothing) for an example.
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
