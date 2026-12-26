use tutti_dsp_section::{DesignError, MAX_GAIN, SecondOrder, clamp_gain, prewarp, prewarp_clamped};
use tutti_units::{Db, Hz, SampleRate};

use crate::Sos;
use crate::stage::{Parts, Stage};

/// A *tilt* equalizer: makes a sound brighter or darker by turning the whole spectrum about one
/// frequency.
///
/// The low end goes down by half the gain and the high end up by half, or the other way round. The
/// centre frequency is left alone.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tutti_buffers::ChannelIndex;
/// use tutti_dsp_lti::Lti;
/// use tutti_dsp_recursive_design::Tilt;
/// use tutti_units::{Db, Hz, SampleRate};
///
/// let tilt = Tilt::new(Db::new(6.0)).design(Hz::new(1_000.0), SampleRate::HZ_48000).unwrap();
/// assert_eq!(tilt.len(), 1);
/// let mut gain = [Complex64::new(0.0, 0.0); 2];
/// tilt.frequency_response(ChannelIndex::new(0).unwrap(), &[Hz::new(0.0), Hz::new(1_000.0)], &mut gain)
///     .unwrap();
/// // 3 dB down at the bottom, unchanged at the centre.
/// assert!((20.0 * gain[0].norm().log10() + 3.0).abs() < 1e-9);
/// assert!((gain[1].norm() - 1.0).abs() < 1e-9);
/// ```
///
/// # Method
///
/// A first-order shelf `H(s) = (As + 1) / (s + A)` in `s / wc`, with `A = 10^(gain / 40)`, through
/// the bilinear transform prewarped at the centre. See Zavalishin, *The Art of VA Filter Design*,
/// section 10.2, "Shelving and tilting filters".
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Tilt {
    gain: Db,
}

impl Tilt {
    /// Creates a tilt of `gain` decibels between the bottom and the top.
    ///
    /// A positive gain is brighter, a negative one darker, and 0 dB changes nothing. The gain is
    /// checked by [`design`](Self::design). See [`Tilt`] for an example.
    #[must_use]
    pub const fn new(gain: Db) -> Self {
        Self { gain }
    }

    /// Returns the gain between 0 Hz and Nyquist.
    #[must_use]
    pub const fn gain(&self) -> Db {
        self.gain
    }

    /// Designs the tilt around `centre`, for signals at `rate`, as one section.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] for a centre that is not above 0 and below Nyquist,
    /// [`DesignError::Gain`] for a gain that is not finite or beyond [`MAX_GAIN`], and
    /// [`DesignError::Unstable`] if the section is not stable.
    ///
    /// See [`Tilt`] for an example.
    pub fn design(&self, centre: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        let g = prewarp(centre, rate)?;
        if !(self.gain.get().is_finite() && self.gain.get().abs() <= MAX_GAIN.get()) {
            return Err(DesignError::Gain(self.gain));
        }
        Self::from_prewarped(g, self.gain, rate)
    }

    /// Designs the tilt, moving what is out of range into it instead of failing.
    ///
    /// The centre goes into [`cutoff_range`](tutti_dsp_section::cutoff_range) (a NaN gives the
    /// lower end) and the gain into [`MAX_GAIN`] (a NaN is 0 dB). Inside the ranges the result is
    /// bit for bit that of [`design`](Self::design).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::Tilt;
    /// use tutti_units::{Db, Hz, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let tilt = Tilt::new(Db::new(1e9));
    /// assert!(tilt.design(Hz::new(1_000.0), rate).is_err());
    /// assert_eq!(tilt.design_clamped(Hz::new(1_000.0), rate).len(), 1);
    /// ```
    #[must_use]
    pub fn design_clamped(&self, centre: Hz, rate: SampleRate) -> Sos {
        Self::from_prewarped(prewarp_clamped(centre, rate), clamp_gain(self.gain), rate)
            .unwrap_or_else(|_| {
                // No centre and gain in the ranges make an unstable section; the cascade of the
                // identity stands for it.
                let mut sos = Sos::new(rate);
                sos.push(Stage::IDENTITY);
                sos
            })
    }

    /// The tilt of `gain` at the prewarped centre `g`.
    fn from_prewarped(g: f64, gain: Db, rate: SampleRate) -> Result<Sos, DesignError> {
        let a = Db::new(gain.get() / 2.0).to_amplitude().get();
        // `s = (1 - z^-1) / (g (1 + z^-1))` into `(A s + 1) / (s + A)`.
        let d = 1.0 + a * g;
        let direct = SecondOrder {
            b0: (a + g) / d,
            b1: (g - a) / d,
            b2: 0.0,
            a1: (a * g - 1.0) / d,
            a2: 0.0,
        };
        // In `S' = S / A` the shelf is `(A S' + 1 / A) / (S' + 1)`: the first-order section `(c0 +
        // c1 S') / (1 + S')` of the state-variable form with `c0 = 1 / A`, `c1 = A`, whose
        // integrator gain is `g A`.
        let (c0, c1) = (1.0 / a, a);
        let parts = Parts {
            g: g * a,
            k: 2.0,
            mix: [c1, c0 - c1, c0 - c1],
        };
        let stage = Stage::new(direct, parts).ok_or(DesignError::Unstable)?;
        let mut sos = Sos::new(rate);
        sos.push(stage);
        Ok(sos)
    }
}

#[cfg(test)]
mod tests;
