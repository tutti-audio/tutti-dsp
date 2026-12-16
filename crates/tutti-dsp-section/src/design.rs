//! What every design function shares: the refusal of an argument that cannot design a section,
//! the prewarped frequency, and the evaluation of a response on the unit circle.

use num_complex::Complex64;
use tutti_units::{Db, Hz, Real, SampleRate};

/// A section that cannot be designed from the arguments.
///
/// A design is solved in `f64` at control time and returns this where its arguments have no
/// section: a cutoff the bilinear transform cannot place, a gain that is not finite, a radius
/// outside the unit circle.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum DesignError {
    /// The cutoff is not above 0 Hz and below the Nyquist frequency, where `tan(pi fc / fs)` of
    /// the prewarping (Zavalishin, section 3.8) is zero or diverges.
    #[error("the cutoff {cutoff:?} is not above 0 Hz and below the Nyquist frequency {nyquist:?}")]
    Cutoff {
        /// The cutoff asked for.
        cutoff: Hz,
        /// Half the sample rate.
        nyquist: Hz,
    },
    /// The gain of a shelf or a peaking filter is not finite or is beyond [`MAX_GAIN`] either way.
    #[error("the gain {0:?} is not finite or is beyond 200 dB either way")]
    Gain(Db),
    /// The radius of a resonator's poles is not in `0..1`: at 1 or beyond the filter is not
    /// stable.
    #[error("the radius {0} is not in 0 up to, and not including, 1")]
    Radius(f64),
}

/// The largest gain, in decibels either way, a shelf or a peaking design solves for. 200 dB is a
/// factor of `10^10` in amplitude, past anything audible, and keeps every coefficient finite in
/// `f32`.
pub const MAX_GAIN: Db = Db::new(200.0);

/// The digital angular frequency `w = 2 pi fc / fs` of `cutoff`, or the refusal of a cutoff
/// outside `(0, Nyquist)`: at 0 and at Nyquist the prewarping and the Cookbook's `sin w` leave
/// the filter without a corner.
pub(crate) fn omega(cutoff: Hz, rate: SampleRate) -> Result<f64, DesignError> {
    let nyquist = rate.nyquist_scaled(1.0);
    if cutoff.get() > 0.0 && cutoff < nyquist {
        Ok(cutoff.to_radians_per_frame(rate).get())
    } else {
        Err(DesignError::Cutoff { cutoff, nyquist })
    }
}

/// The analog frequency the bilinear transform takes `frequency` from: `tan(pi f / fs)`.
///
/// The bilinear transform of Julius O. Smith, *Introduction to Digital Filters* ("Bilinear
/// Transformation"), `s = 2 fs (z - 1) / (z + 1)`, takes the analog frequency `Omega` to the
/// digital frequency `w` by `Omega = 2 fs tan(w / 2)`: the whole analog axis is squeezed into
/// `0..fs / 2`, and a design whose edge is to land on `frequency` must put it at the analog `Omega`
/// of this map (prewarping, Zavalishin, *The Art of VA Filter Design*, "Prewarping").
/// `prewarp` returns that `Omega` over `2 fs`, the gain `g` of a trapezoidal integrator
/// (Zavalishin, "Trapezoidal integration"): the analog frequency in the units of the transform
/// `s = (z - 1) / (z + 1)`, where `w = 2 atan(g)` exactly and the digital response at `f` is the
/// analog response at `g` for the filter whose edge is 1.
///
/// # Errors
///
/// [`DesignError::Cutoff`] for a frequency that is not above 0 Hz and below the Nyquist
/// frequency, where the map has no image (`tan` diverges at Nyquist).
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::prewarp;
/// use tutti_units::{Hz, SampleRate};
///
/// // A quarter of the rate is the digital frequency pi / 2: `tan(pi / 4) = 1`.
/// let g = prewarp(Hz::new(12_000.0), SampleRate::HZ_48000).unwrap();
/// assert!((g - 1.0).abs() < 1e-15);
/// ```
pub fn prewarp(frequency: Hz, rate: SampleRate) -> Result<f64, DesignError> {
    let nyquist = rate.nyquist_scaled(1.0);
    if frequency.get() > 0.0 && frequency < nyquist {
        Ok(<f64 as Real>::tan(
            core::f64::consts::PI * frequency.get() / rate.get(),
        ))
    } else {
        Err(DesignError::Cutoff {
            cutoff: frequency,
            nyquist,
        })
    }
}

/// The amplitude `A = 10^(gain / 40)` of the Cookbook's shelves and peaking filter: the square
/// root of the linear gain, so that a filter's gain at its centre is `A` and its plateau `A^2`.
pub(crate) fn half_gain(gain: Db) -> Result<f64, DesignError> {
    if gain.get().is_finite() && gain.get().abs() <= MAX_GAIN.get() {
        Ok(Db::new(0.5 * gain.get()).to_amplitude().get())
    } else {
        Err(DesignError::Gain(gain))
    }
}

/// `z^-1` on the unit circle at `frequency`: `e^(-jw)`, `w = 2 pi f / fs`.
pub(crate) fn unit_delay(frequency: Hz, rate: SampleRate) -> Complex64 {
    let w = frequency.to_radians_per_frame(rate).get();
    Complex64::new(<f64 as Real>::cos(w), -<f64 as Real>::sin(w))
}

#[cfg(test)]
mod tests;
