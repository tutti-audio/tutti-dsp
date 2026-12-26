use tutti_spectrum::{Bin, Spectrum, SpectrumMut};
use tutti_units::{Real, Unit};

use super::{GainRule, check_frames};
use crate::hpss::MaskError;

/// How many times the noise level spectral subtraction takes off, from 1 to 20.
///
/// At 1 it removes the average noise. More removes more noise, and more of the sound with it.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 1.0, max = 20.0, neutral = 1.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct OverSubtraction(f64);

/// The lowest gain a bin can get, from 0 to 1.
///
/// At 0 a bin can be removed completely. A little above 0 keeps some noise everywhere. That hides
/// the isolated chirps removal otherwise leaves behind.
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

/// The simplest noise removal: take the noise level off each bin.
///
/// With a bin of size `X` and noise of size `N`, the gain is `1 - alpha * N / X`, kept between the
/// [`floor`](Self::floor) and 1. `alpha` is the [`OverSubtraction`]. A bin
/// with no signal gets the floor, and one with no noise gets 1. It remembers nothing between
/// frames.
///
/// # Examples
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
/// # Background
///
/// S. F. Boll, "Suppression of acoustic noise in speech using spectral subtraction", IEEE Trans.
/// ASSP 27(2), 1979. Boll's estimate is `alpha` of 1 and a floor of 0, with negative results set to
/// zero (Sec. III-F). The floor and `alpha` above 1 are this crate's additions.
///
/// With the `serde` feature it saves both settings, and loading checks each range.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpectralSubtraction {
    over_subtraction: OverSubtraction,
    floor: SpectralFloor,
}

impl SpectralSubtraction {
    /// Creates the rule with the given factor and floor.
    ///
    /// See [`SpectralSubtraction`] for an example.
    #[must_use]
    pub const fn new(over_subtraction: OverSubtraction, floor: SpectralFloor) -> Self {
        Self {
            over_subtraction,
            floor,
        }
    }

    /// Returns how many times the noise is taken off.
    #[must_use]
    pub const fn over_subtraction(&self) -> OverSubtraction {
        self.over_subtraction
    }

    /// Returns the lowest gain.
    #[must_use]
    pub const fn floor(&self) -> SpectralFloor {
        self.floor
    }

    /// Changes how many times the noise is taken off, from the next frame on.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_spectral_mask::{OverSubtraction, SpectralFloor, SpectralSubtraction};
    ///
    /// let mut rule = SpectralSubtraction::default();
    /// rule.set_over_subtraction(OverSubtraction::new(1.0).unwrap());
    /// rule.set_floor(SpectralFloor::new(0.0).unwrap());
    /// assert_eq!(rule.gain(4.0, 1.0), 0.75);
    /// ```
    pub const fn set_over_subtraction(&mut self, over_subtraction: OverSubtraction) {
        self.over_subtraction = over_subtraction;
    }

    /// Changes the lowest gain, from the next frame on.
    ///
    /// See [`set_over_subtraction`](Self::set_over_subtraction) for an example.
    pub const fn set_floor(&mut self, floor: SpectralFloor) {
        self.floor = floor;
    }

    /// Returns the gain of one bin of size `noisy` against noise of size `noise`.
    ///
    /// Both should be finite and not negative.
    ///
    /// # Examples
    ///
    /// The default takes the noise off twice, over a floor of 0.05:
    ///
    /// ```
    /// use tutti_dsp_spectral_mask::SpectralSubtraction;
    ///
    /// let rule = SpectralSubtraction::default();
    /// assert_eq!(rule.gain(4.0, 1.0), 0.5);
    /// assert_eq!(rule.gain(1.0, 1.0), 0.05);
    /// assert_eq!(rule.gain(1.0, 0.0), 1.0);
    /// ```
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
