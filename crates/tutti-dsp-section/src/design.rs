use core::ops::RangeInclusive;
use num_complex::Complex64;
use tutti_units::{Cents, Db, Hz, Q, Real, SampleRate};

// What every design function shares: the refusal of an argument that cannot design a section,
// the prewarped frequency, and the evaluation of a response on the unit circle.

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
    /// A bandwidth is not finite and above 0.
    #[error("the bandwidth {0:?} is not finite and above 0")]
    Bandwidth(Cents),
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

/// The lowest cutoff the clamped designs reach: 1 Hz, below the 20 Hz of hearing and low enough
/// that a sub-audio filter (a DC blocker, a rumble filter) stays inside. An engineering choice:
/// the trapezoidal form keeps its precision there (`g = tan(pi / rate)` is about 1.6e-5 at 192
/// kHz, far above the `f32` step of the coefficients it forms).
pub const MIN_CUTOFF: Hz = Hz::new(1.0);

/// The highest cutoff the clamped designs reach, as a fraction of the sample rate: 0.499, just
/// under Nyquist (0.5), where `g = tan(pi f / rate)` is about 318 and every response is still
/// finite. An engineering choice.
pub const MAX_CUTOFF_OF_RATE: f64 = 0.499;

/// The lowest `Q` the clamped designs reach: 0.01, a damping `k = 1 / Q` of 100, a response flat
/// past anything a section is asked for. An engineering choice: below it `k` grows without bound
/// and leaves `f32`.
pub const MIN_Q: Q = match Q::new(0.01) {
    Some(q) => q,
    None => unreachable!(),
};

/// The highest `Q` the clamped designs reach: 1000, a damping of 0.001, whose poles stay inside the
/// unit circle in `f32` over the whole cutoff band. An engineering choice.
pub const MAX_Q: Q = match Q::new(1000.0) {
    Some(q) => q,
    None => unreachable!(),
};

/// The cutoffs the clamped designs reach at `rate`: from [`MIN_CUTOFF`] up to
/// [`MAX_CUTOFF_OF_RATE`] of the rate, or from that upper edge alone where the rate is so low that
/// 1 Hz is above it. Every cutoff in the band is above 0 Hz and below the Nyquist frequency, so
/// the fallible designs accept it too.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::cutoff_range;
/// use tutti_units::{Hz, SampleRate};
///
/// let band = cutoff_range(SampleRate::HZ_48000);
/// assert_eq!(*band.start(), Hz::new(1.0));
/// assert_eq!(*band.end(), Hz::new(0.499 * 48_000.0));
/// ```
#[must_use]
pub fn cutoff_range(rate: SampleRate) -> RangeInclusive<Hz> {
    let upper = MAX_CUTOFF_OF_RATE * rate.get();
    Hz::new(<f64 as Real>::min(MIN_CUTOFF.get(), upper))..=Hz::new(upper)
}

/// `frequency` moved into [`cutoff_range`] at `rate`; NaN gives the lower edge.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{clamp_cutoff, cutoff_range};
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// assert_eq!(clamp_cutoff(Hz::new(1e9), rate), *cutoff_range(rate).end());
/// assert_eq!(clamp_cutoff(Hz::new(f64::NAN), rate), *cutoff_range(rate).start());
/// assert_eq!(clamp_cutoff(Hz::new(440.0), rate), Hz::new(440.0));
/// ```
#[must_use]
pub fn clamp_cutoff(frequency: Hz, rate: SampleRate) -> Hz {
    let band = cutoff_range(rate);
    let (low, high) = (band.start().get(), band.end().get());
    if frequency.get().is_nan() {
        Hz::new(low)
    } else {
        Hz::new(<f64 as Real>::min(
            <f64 as Real>::max(frequency.get(), low),
            high,
        ))
    }
}

/// [`prewarp`] of `frequency` moved into [`cutoff_range`] at `rate`: the gain of a clamped design,
/// which no frequency refuses.
#[must_use]
pub fn prewarp_clamped(frequency: Hz, rate: SampleRate) -> f64 {
    <f64 as Real>::tan(core::f64::consts::PI * clamp_cutoff(frequency, rate).get() / rate.get())
}

/// `gain` moved into [`MAX_GAIN`] either way; NaN reads as 0 dB.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{MAX_GAIN, clamp_gain};
/// use tutti_units::Db;
///
/// assert_eq!(clamp_gain(Db::new(1e6)), MAX_GAIN);
/// assert_eq!(clamp_gain(Db::new(f64::NAN)), Db::new(0.0));
/// assert_eq!(clamp_gain(Db::new(-6.0)), Db::new(-6.0));
/// ```
#[must_use]
pub fn clamp_gain(gain: Db) -> Db {
    if gain.get().is_nan() {
        Db::new(0.0)
    } else {
        Db::new(<f64 as Real>::min(
            <f64 as Real>::max(gain.get(), -MAX_GAIN.get()),
            MAX_GAIN.get(),
        ))
    }
}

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

/// Returns the `Q` of the second-order design whose band is `bandwidth` wide about `centre`:
/// the digital form of Robert Bristow-Johnson's Audio EQ Cookbook,
///
/// ```text
/// 1 / Q = 2 sinh( ln(2) / 2 * BW * w0 / sin(w0) ),  w0 = 2 pi centre / rate
/// ```
///
/// with `BW` the bandwidth in octaves (an octave is 1200 cents), measured between the -3 dB
/// frequencies of a band-pass or notch and between the half-gain (`gain / 2` dB) frequencies of a
/// peaking filter. The factor `w0 / sin(w0)` is the Cookbook's compensation of the bilinear
/// transform's squeezing of the frequency axis: far under the sample rate the band edges land on
/// their octaves, and near Nyquist they are approximate. A band so wide that `Q` is under the
/// smallest float is the smallest `Q`.
///
/// # Errors
///
/// [`DesignError::Cutoff`] for a centre that is not above 0 Hz and below the Nyquist frequency,
/// and [`DesignError::Bandwidth`] for a bandwidth that is not finite and above 0.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::q_from_bandwidth;
/// use tutti_units::{Cents, Hz, SampleRate};
///
/// // An octave far under the rate: `1 / (2 sinh(ln 2 / 2)) = sqrt 2`.
/// let q = q_from_bandwidth(Cents::new(1_200.0), Hz::new(10.0), SampleRate::HZ_48000).unwrap();
/// assert!((q.get() - 2.0f64.sqrt()).abs() < 1e-5);
/// ```
pub fn q_from_bandwidth(bandwidth: Cents, centre: Hz, rate: SampleRate) -> Result<Q, DesignError> {
    let w0 = omega(centre, rate)?;
    let octaves = bandwidth.get() / 1_200.0;
    if !(octaves.is_finite() && octaves > 0.0) {
        return Err(DesignError::Bandwidth(bandwidth));
    }
    let x = 0.5 * core::f64::consts::LN_2 * octaves * w0 / <f64 as Real>::sin(w0);
    Ok(Q::clamped(0.5 / <f64 as Real>::sinh(x)))
}

/// Returns the `Q` of the second-order lowpass or highpass whose gain at its cutoff is `gain`:
/// `Q = 10^(gain / 20)`, since the analog prototype `1 / (s^2 + s / Q + 1)` has the modulus `Q` at
/// `s = j`, and the bilinear transform with the cutoff prewarped keeps it. It is a resonance
/// stated in decibels: 0 dB is `Q = 1`, and -3 dB about the Butterworth `Q`.
///
/// # Errors
///
/// [`DesignError::Gain`] for a gain that is not finite or is beyond [`MAX_GAIN`] either way.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::q_from_cutoff_gain;
/// use tutti_units::Db;
///
/// assert_eq!(q_from_cutoff_gain(Db::new(20.0)).unwrap().get(), 10.0);
/// ```
pub fn q_from_cutoff_gain(gain: Db) -> Result<Q, DesignError> {
    if gain.get().is_finite() && gain.get().abs() <= MAX_GAIN.get() {
        Ok(Q::clamped(gain.to_amplitude().get()))
    } else {
        Err(DesignError::Gain(gain))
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
