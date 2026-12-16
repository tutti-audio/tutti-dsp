use tutti_dsp_section::{DesignError, MAX_GAIN, SecondOrder};
use tutti_units::{Db, Hz, SampleRate};

use crate::Sos;
use crate::stage::{Parts, Stage};
use tutti_dsp_section::prewarp;

/// A tilt equalizer, described without a sample rate: a first-order shelf pivoting about a centre,
/// the low end down by half the gain and the high end up by half. The analog shelf is
/// `H(s) = (A s + 1) / (s + A)` in `s / wc`, for the centre `wc` and `A = 10^(gain / 40)`. Its
/// magnitude is `-gain / 2` dB at DC, `+gain / 2` dB far above the centre and 0 dB at the centre,
/// the geometric mean of its pole and zero (Smith, *Introduction to Digital Filters*, "Shelving
/// Filters"; Zavalishin, *The Art of VA Filter Design*, "Shelving filters", "Tilt filters").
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
pub struct Tilt {
    gain: Db,
}

impl Tilt {
    /// A tilt of `gain` between DC and Nyquist: positive brightens (the high end up, the low end
    /// down), negative darkens, a wire at 0 dB.
    #[must_use]
    pub const fn new(gain: Db) -> Self {
        Self { gain }
    }

    /// Designs the tilt at `centre` and `rate`: one first-order section.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a centre outside `(0, Nyquist)` and [`DesignError::Gain`] for a
    /// gain that is not finite or is beyond [`MAX_GAIN`] either way.
    pub fn design(&self, centre: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        let g = prewarp(centre, rate)?;
        if !(self.gain.get().is_finite() && self.gain.get().abs() <= MAX_GAIN.get()) {
            return Err(DesignError::Gain(self.gain));
        }
        let a = Db::new(self.gain.get() / 2.0).to_amplitude().get();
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
        let nyquist = rate.nyquist_scaled(1.0);
        let stage = Stage::new(direct, parts).ok_or(DesignError::Cutoff {
            cutoff: centre,
            nyquist,
        })?;
        let mut sos = Sos::new(rate);
        sos.push(stage);
        Ok(sos)
    }
}

#[cfg(test)]
mod tests;
