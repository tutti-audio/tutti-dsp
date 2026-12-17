//! What every design function shares: the refusal of an argument that cannot design a section,
//! the prewarped frequency, and the evaluation of a response on the unit circle.

use num_complex::Complex64;
use tutti_units::{Db, Hz, Real, SampleRate};

/// A design that cannot be made from its arguments.
///
/// A design is solved in `f64` at setup time and returns this where its arguments have no
/// section: a frequency the bilinear transform cannot place, a gain that is not finite, a radius
/// outside the unit circle, a cascade that does not fit the room it is asked into.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum DesignError {
    /// A frequency (a cutoff, a centre, a corner or a break frequency) is not above 0 Hz and below
    /// the Nyquist frequency, half the sample rate, where the prewarping `tan(pi f / fs)`
    /// (after Zavalishin, section 3.8) is zero or diverges.
    #[error(
        "the frequency {cutoff:?} is not above 0 Hz and below the Nyquist frequency {nyquist:?}"
    )]
    Cutoff {
        /// The frequency asked for.
        cutoff: Hz,
        /// Half the sample rate.
        nyquist: Hz,
    },
    /// The gain of a shelf or a peaking filter is not finite or is beyond the largest the design
    /// takes either way ([`MAX_GAIN`], or less for a design that says so).
    #[error("the gain {0:?} is not finite or is beyond the largest the design takes either way")]
    Gain(Db),
    /// The radius of a resonator's poles is not in `0..1`: at 1 or beyond the filter is not
    /// stable.
    #[error("the radius {0} is not in 0 up to, and not including, 1")]
    Radius(f64),
    /// The arguments design a section whose poles are not inside the unit circle, or whose
    /// coefficients are not finite.
    #[error("the arguments design a section that is not stable")]
    Unstable,
    /// The integrator gain `g` or the damping `k` of a state-variable filter is not finite and
    /// above 0.
    #[error("the integrator gain {g} and the damping {k} must both be finite and above 0")]
    Integrator {
        /// The integrator gain asked for.
        g: f64,
        /// The damping asked for.
        k: f64,
    },
    /// A mix weight of a state-variable filter is not finite.
    #[error("a mix weight is not finite")]
    Mix,
    /// The cascade has more sections than the room it is asked into.
    #[error("the cascade needs {needed} sections and there is room for {room}")]
    Sections {
        /// The sections the cascade has.
        needed: usize,
        /// The sections the destination holds.
        room: usize,
    },
    /// The attenuation of an elliptic filter is not above its ripple, so no transition lies
    /// between the bands.
    #[error("the attenuation {attenuation:?} is not above the ripple {ripple:?}")]
    Tolerances {
        /// The passband ripple asked for.
        ripple: Db,
        /// The stopband attenuation asked for.
        attenuation: Db,
    },
    /// The transition an order leaves between an elliptic filter's bands is narrower than `f64`
    /// can place: its selectivity is above `max`, or is not a number.
    #[error("the selectivity {selectivity} is above {max}, or not a number")]
    Selectivity {
        /// The selectivity the order gives.
        selectivity: f64,
        /// The largest selectivity a design takes.
        max: f64,
    },
    /// The number of gains is not the number of bands.
    #[error("{got} gains were given for {expected} bands")]
    Count {
        /// The number of bands.
        expected: usize,
        /// The number of gains given.
        got: usize,
    },
}

/// The largest gain, in decibels either way, a shelf or a peaking design solves for. 200 dB is a
/// factor of `10^10` in amplitude, past anything audible, and keeps every coefficient finite in
/// `f32`.
pub const MAX_GAIN: Db = Db::new(200.0);

/// `frequency` itself, or the refusal of one outside `(0, Nyquist)`: at 0 and at Nyquist the
/// prewarping `tan(pi f / fs)` and the Cookbook's `sin w` leave the filter without a corner.
fn checked(frequency: Hz, rate: SampleRate) -> Result<Hz, DesignError> {
    let nyquist = Hz::new(rate.get() / 2.0);
    if frequency.get() > 0.0 && frequency < nyquist {
        Ok(frequency)
    } else {
        Err(DesignError::Cutoff {
            cutoff: frequency,
            nyquist,
        })
    }
}

/// The digital angular frequency `w = 2 pi fc / fs` of `cutoff`, or the refusal of a cutoff
/// outside `(0, Nyquist)`.
pub(crate) fn omega(cutoff: Hz, rate: SampleRate) -> Result<f64, DesignError> {
    Ok(checked(cutoff, rate)?.to_radians_per_frame(rate).get())
}

/// Returns `tan(pi * frequency / rate)`, the frequency prewarped for the bilinear transform.
///
/// The bilinear transform `s = 2 fs (z - 1) / (z + 1)` takes the analog frequency `Omega` to the
/// digital frequency `w` by `Omega = 2 fs tan(w / 2)`, so the whole analog axis is squeezed into
/// `0..fs / 2`. A design whose edge is to land on `frequency` puts its analog edge at the
/// `Omega` of this map (prewarping, after Zavalishin, *The Art of VA Filter Design*, section 3.8;
/// the transform itself after Smith, *Introduction to Digital Filters*, "Bilinear A/D
/// Transformation"). `prewarp` returns that `Omega` over `2 fs`, which is also the gain `g` of a
/// trapezoidal integrator (after Zavalishin, section 3.6): the analog frequency in the units of
/// the transform `s = (z - 1) / (z + 1)`, where `w = 2 atan(g)` exactly.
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
    let frequency = checked(frequency, rate)?;
    Ok(<f64 as Real>::tan(
        core::f64::consts::PI * frequency.get() / rate.get(),
    ))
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
