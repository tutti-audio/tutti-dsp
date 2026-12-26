use tutti_spectrum::{Bin, Spectrum, SpectrumMut};
use tutti_units::{Real, Unit};

use super::{GainRule, check_frames};
use crate::hpss::MaskError;

/// The over-subtraction factor `alpha` of spectral subtraction: how many times the noise
/// magnitude is taken off. 1 is Boll's plain subtraction of the average noise magnitude (Boll,
/// Sec. III-F); more removes more noise and more of the signal with it, and is this crate's
/// generalisation of it.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 1.0, max = 20.0, neutral = 1.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct OverSubtraction(f64);

/// The spectral floor `beta` of spectral subtraction: the least gain a bin gets, from 0 (a bin
/// may be removed whole) to 1 (nothing is removed). A floor above 0 leaves a little of the noise
/// in every bin, which hides the isolated peaks the subtraction would leave.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 1.0, neutral = 0.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct SpectralFloor(f64);

/// Each setting is a param in its own number: a write outside the range, or a NaN, is refused.
#[cfg(feature = "param")]
mod param {
    use tutti_param::{ByUnit, ParamValue};

    use super::{OverSubtraction, SpectralFloor};

    impl ParamValue for OverSubtraction {
        type Encoding = ByUnit;
    }

    impl ParamValue for SpectralFloor {
        type Encoding = ByUnit;
    }
}

/// Spectral subtraction (S. F. Boll, "Suppression of acoustic noise in speech using spectral
/// subtraction", IEEE Trans. ASSP 27(2), 1979), as a gain: with the noisy magnitude `X` and the
/// noise's `N`, the gain is `1 - alpha N / X`, limited to the range from the floor `beta` and 1. A
/// bin with no noise has gain 1, and a bin with no signal has gain `beta`. With `alpha = 1` and the
/// floor 0 it is Boll's estimate `|S| = |X| - mu` with the negative values set to zero (half-wave
/// rectification, Sec. III-F); the floor `beta` is this crate's, not Boll's.
///
/// It keeps no state: the gain of a frame depends on that frame and the profile alone.
///
/// ```
/// use tutti_dsp_spectral_mask::{GainRule, OverSubtraction, SpectralFloor, SpectralSubtraction};
/// use tutti_spectrum::{Spectrum, SpectrumMut};
///
/// let mut rule = SpectralSubtraction::new(OverSubtraction::new(2.0).unwrap(), SpectralFloor::new(0.1).unwrap());
/// let mut gains = [0.0f64; 2];
/// // A bin four times the noise has gain 1 - 2 / 4; a bin at the noise is at the floor.
/// rule.gains(Spectrum::new(&[4.0, 1.0]), Spectrum::new(&[1.0, 1.0]), SpectrumMut::new(&mut gains)).unwrap();
/// assert_eq!(gains, [0.5, 0.1]);
/// ```
///
/// With the `serde` feature the rule saves as its two fields, each read back through its own range.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpectralSubtraction {
    over_subtraction: OverSubtraction,
    floor: SpectralFloor,
}

impl SpectralSubtraction {
    /// The rule with the given factor and floor.
    #[must_use]
    pub const fn new(over_subtraction: OverSubtraction, floor: SpectralFloor) -> Self {
        Self {
            over_subtraction,
            floor,
        }
    }

    /// The over-subtraction factor.
    #[must_use]
    pub const fn over_subtraction(&self) -> OverSubtraction {
        self.over_subtraction
    }

    /// The spectral floor.
    #[must_use]
    pub const fn floor(&self) -> SpectralFloor {
        self.floor
    }

    /// Subtracts the noise `over_subtraction` times from the next frame on. Allocates nothing.
    pub const fn set_over_subtraction(&mut self, over_subtraction: OverSubtraction) {
        self.over_subtraction = over_subtraction;
    }

    /// Takes `floor` as the lowest gain from the next frame on. Allocates nothing.
    pub const fn set_floor(&mut self, floor: SpectralFloor) {
        self.floor = floor;
    }

    /// The gain of a bin of magnitude `noisy` against noise of magnitude `noise` (finite, not
    /// negative).
    #[must_use]
    pub fn gain(&self, noisy: f64, noise: f64) -> f64 {
        if noise <= 0.0 {
            return 1.0;
        }
        // A bin with no signal divides by zero to an infinite ratio, which the floor takes.
        (1.0 - self.over_subtraction.get() * noise / noisy).clamp(self.floor.get(), 1.0)
    }
}

impl Default for SpectralSubtraction {
    /// Twice the noise taken off, over a floor of 0.05.
    fn default() -> Self {
        Self::new(
            OverSubtraction::new(2.0).unwrap(),
            SpectralFloor::new(0.05).unwrap(),
        )
    }
}

impl GainRule for SpectralSubtraction {
    fn gains<F: Real>(
        &mut self,
        noisy: Spectrum<'_, F, Bin>,
        noise: Spectrum<'_, F, Bin>,
        mut gains: SpectrumMut<'_, F, Bin>,
    ) -> Result<(), MaskError> {
        check_frames(noisy.len().get(), &noisy, &noise, &gains)?;
        for ((&x, &n), g) in noisy.iter().zip(noise.iter()).zip(gains.as_mut_slice()) {
            *g = F::from_design(self.gain(x.into(), n.into()));
        }
        Ok(())
    }

    fn reset(&mut self) {}
}
