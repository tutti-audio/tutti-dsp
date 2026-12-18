//! A gain rule over the decision-directed estimate, whose gain function is a [`GainLaw`].

use core::marker::PhantomData;

use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
use tutti_units::Real;

use super::priori::{DecisionDirected, Smoothing, run_frame};
#[cfg(feature = "serde")]
use super::priori::{SavedRule, SavedRuleError};
use super::{GainRule, SpectralFloor, check_frames};
use crate::hpss::MaskError;

/// The gain of a bin from its a-priori SNR `xi` and its a-posteriori SNR `gamma`, before the
/// limits to the floor and 1. A [`DecisionRule`] over a law is a [`GainRule`].
pub trait GainLaw: Clone + core::fmt::Debug + PartialEq {
    /// The gain for `priori` and `posteriori`.
    fn gain(priori: f64, posteriori: f64) -> f64;
}

/// A [`GainRule`] that estimates each bin's a-priori SNR by the decision-directed rule of Y.
/// Ephraim and D. Malah, 1984, and takes its gain from the [`GainLaw`] `L`: [`Wiener`](super::Wiener)
/// and [`LogSpectralAmplitude`](super::LogSpectralAmplitude) are the two laws.
///
/// The rule keeps the previous frame's estimate per bin: it is sized in [`new`](Self::new), and
/// [`reset`](GainRule::reset) clears it. A frame that is refused moves nothing.
///
/// With the `serde` feature the rule saves as its bins, [`Smoothing`] and floor, not the previous
/// frame's estimate: a rule that is deserialized starts as if it had just been
/// [`reset`](GainRule::reset). A count of bins past 2^20 is refused.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "SavedRule", try_from = "SavedRule", bound = "")
)]
pub struct DecisionRule<L: GainLaw> {
    state: DecisionDirected,
    floor: SpectralFloor,
    law: PhantomData<L>,
}

impl<L: GainLaw> DecisionRule<L> {
    /// The rule for frames of `bins` bins. It allocates its state.
    #[must_use]
    pub fn new(bins: ColumnCount<Bin>, smoothing: Smoothing, floor: SpectralFloor) -> Self {
        Self {
            state: DecisionDirected::new(bins, smoothing),
            floor,
            law: PhantomData,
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
impl<L: GainLaw> From<DecisionRule<L>> for SavedRule {
    fn from(rule: DecisionRule<L>) -> Self {
        Self::new(rule.bins(), rule.smoothing(), rule.floor)
    }
}

#[cfg(feature = "serde")]
impl<L: GainLaw> TryFrom<SavedRule> for DecisionRule<L> {
    type Error = SavedRuleError;

    fn try_from(saved: SavedRule) -> Result<Self, SavedRuleError> {
        let (bins, smoothing, floor) = saved.checked()?;
        Ok(Self::new(bins, smoothing, floor))
    }
}

impl<L: GainLaw> GainRule for DecisionRule<L> {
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
            L::gain,
        );
        Ok(())
    }

    fn reset(&mut self) {
        self.state.reset();
    }
}
