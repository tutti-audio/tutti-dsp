// The decision-directed gain rule that `Wiener` and `LogSpectralAmplitude` wrap, whose gain
// function is a `GainLaw`.

use core::marker::PhantomData;

use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
use tutti_units::Real;

use super::priori::{DecisionDirected, Smoothing, run_frame};
#[cfg(feature = "serde")]
use super::priori::{SavedRule, SavedRuleError};
use super::{GainRule, SpectralFloor, check_frames};
use crate::hpss::MaskError;

// The gain of a bin from its a-priori SNR `xi` and its a-posteriori SNR `gamma`, before the
// limits to the floor and 1.
pub(crate) trait GainLaw: Clone + core::fmt::Debug + PartialEq {
    fn gain(priori: f64, posteriori: f64) -> f64;
}

// A `GainRule` that estimates each bin's a-priori SNR by the decision-directed rule and takes
// its gain from the `GainLaw` `L`. Its state is sized in `new`; `reset` clears it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DecisionRule<L: GainLaw> {
    state: DecisionDirected,
    floor: SpectralFloor,
    law: PhantomData<L>,
}

impl<L: GainLaw> DecisionRule<L> {
    #[must_use]
    pub(crate) fn new(bins: ColumnCount<Bin>, smoothing: Smoothing, floor: SpectralFloor) -> Self {
        Self {
            state: DecisionDirected::new(bins, smoothing),
            floor,
            law: PhantomData,
        }
    }

    #[must_use]
    pub(crate) const fn smoothing(&self) -> Smoothing {
        self.state.smoothing()
    }

    #[must_use]
    pub(crate) const fn floor(&self) -> SpectralFloor {
        self.floor
    }

    pub(crate) const fn set_smoothing(&mut self, smoothing: Smoothing) {
        self.state.set_smoothing(smoothing);
    }

    pub(crate) const fn set_floor(&mut self, floor: SpectralFloor) {
        self.floor = floor;
    }

    #[must_use]
    pub(crate) fn bins(&self) -> ColumnCount<Bin> {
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
