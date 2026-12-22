use tutti_dsp_section::{DesignError, MAX_GAIN, SecondOrder, clamp_gain, prewarp, prewarp_clamped};
use tutti_units::{Db, Hz, SampleRate};

use crate::Sos;
use crate::stage::{Parts, Stage};

/// A tilt equalizer, described without a sample rate: a first-order shelf pivoting about a centre,
/// the low end down by half the gain and the high end up by half. The analog shelf is
/// `H(s) = (A s + 1) / (s + A)` in `s / wc`, for the centre `wc` and `A = 10^(gain / 40)`. Its
/// magnitude is `-gain / 2` dB at DC, `+gain / 2` dB far above the centre and 0 dB at the centre,
/// the geometric mean of its pole and zero (after Zavalishin, *The Art of VA Filter Design*,
/// section 10.2, "Shelving and tilting filters").
///
/// The digital filter is its bilinear transform prewarped at the centre, so the response at the
/// centre is exactly 0 dB, at DC `-gain / 2` dB and at Nyquist `+gain / 2` dB, and at any frequency
/// `f` the analog magnitude at `tan(pi f / fs) / tan(pi fc / fs)` times the centre. It is one
/// first-order section.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::Tilt;
/// use tutti_units::{Db, Hz, SampleRate};
///
/// let tilt = Tilt::new(Db::new(6.0)).design(Hz::new(1_000.0), SampleRate::HZ_48000).unwrap();
/// assert_eq!(tilt.len(), 1);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Tilt {
    gain: Db,
}

impl Tilt {
    /// Creates a tilt equalizer: with a positive `gain` the low end is cut and the high end
    /// boosted by `gain / 2` each (brighter), with a negative `gain` the reverse (darker), and
    /// at 0 dB it is the identity. The gain is checked by [`design`](Self::design).
    #[must_use]
    pub const fn new(gain: Db) -> Self {
        Self { gain }
    }

    /// The gain between DC and Nyquist.
    #[must_use]
    pub const fn gain(&self) -> Db {
        self.gain
    }

    /// Designs the tilt at `centre` and `rate`: one first-order section.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a centre outside `(0, Nyquist)`, [`DesignError::Gain`] for a
    /// gain that is not finite or is beyond [`MAX_GAIN`] either way, and
    /// [`DesignError::Unstable`] if the arguments design a section that is not stable.
    pub fn design(&self, centre: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        let g = prewarp(centre, rate)?;
        if !(self.gain.get().is_finite() && self.gain.get().abs() <= MAX_GAIN.get()) {
            return Err(DesignError::Gain(self.gain));
        }
        Self::from_prewarped(g, self.gain, rate)
    }

    /// As [`design`](Self::design) with the centre moved into
    /// [`cutoff_range`](tutti_dsp_section::cutoff_range) (a NaN gives the lower edge) and the gain
    /// into [`MAX_GAIN`] either way (a NaN is 0 dB), so no tilt is refused. Inside the ranges it is
    /// the cascade `design` returns, bit for bit.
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
