use core::ops::RangeInclusive;
use num_complex::Complex64;
use tutti_units::{Db, Hz, Octaves, Q, Real, SampleRate};

// What every design function shares: the refusal of an argument that cannot design a section,
// the prewarped frequency, and the evaluation of a response on the unit circle.

/// A filter that cannot be made from the values given.
///
/// Designs happen at setup time and return this, so a bad value never reaches the audio.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum DesignError {
    /// A frequency (a cutoff, a centre, a corner or a break frequency) is not above 0 Hz and below
    /// the Nyquist frequency, half the sample rate, where the prewarping `tan(pi f / fs)`
    /// (after Zavalishin, section 3.8) is zero or diverges.
    #[error(
        "the frequency {cutoff:?} is not above 0 Hz and below the Nyquist frequency {nyquist:?}"
    )]
    /// A frequency is not above 0 Hz and below the *Nyquist frequency*, half the sample rate.
    Cutoff {
        /// The frequency asked for.
        cutoff: Hz,
        /// Half the sample rate.
        nyquist: Hz,
    },
    /// The gain of a shelf or bell is not finite, or is too large either way (see [`MAX_GAIN`]).
    #[error("the gain {0:?} is not finite or is beyond the largest the design takes either way")]
    Gain(Db),
    /// A bandwidth is not finite and above 0.
    #[error("the bandwidth {0:?} is not finite and above 0")]
    Bandwidth(Octaves),
    /// A resonator's radius is not in `0..1`. At 1 or more it would never stop.
    #[error("the radius {0} is not in 0 up to, and not including, 1")]
    Radius(f64),
    /// The values make a filter that is unstable, or has coefficients that are not finite.
    #[error("the arguments design a section that is not stable")]
    Unstable,
    /// The `g` or `k` of a state-variable filter is not finite and above 0.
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
    /// The cascade has more sections than there is room for.
    #[error("the cascade needs {needed} sections and there is room for {room}")]
    Sections {
        /// The sections the cascade has.
        needed: usize,
        /// The sections there is room for.
        room: usize,
    },
    /// The stopband attenuation of an elliptic filter is not above its passband ripple.
    #[error("the attenuation {attenuation:?} is not above the ripple {ripple:?}")]
    Tolerances {
        /// The passband ripple asked for.
        ripple: Db,
        /// The stopband attenuation asked for.
        attenuation: Db,
    },
    /// An elliptic filter's order leaves a transition between its bands too narrow for `f64`.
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

/// The largest gain a shelf or bell takes, up or down: 200 dB.
///
/// That is a factor of `10^10` in amplitude, past anything audible, and it keeps coefficients
/// finite in `f32`.
pub const MAX_GAIN: Db = Db::new(200.0);

/// The lowest cutoff of the clamped designs: 1 Hz, below the range of hearing.
pub const MIN_CUTOFF: Hz = Hz::new(1.0);

/// The highest cutoff of the clamped designs, as a fraction of the sample rate: 0.499.
pub const MAX_CUTOFF_OF_RATE: f64 = 0.499;

/// The lowest `Q` of the clamped designs: 0.01.
pub const MIN_Q: Q = match Q::new(0.01) {
    Some(q) => q,
    None => unreachable!(),
};

/// The highest `Q` of the clamped designs: 1000.
pub const MAX_Q: Q = match Q::new(1000.0) {
    Some(q) => q,
    None => unreachable!(),
};

/// Returns the cutoffs that the clamped designs use at `rate`.
///
/// The range runs from [`MIN_CUTOFF`] to [`MAX_CUTOFF_OF_RATE`] times the rate. At a rate so low
/// that 1 Hz is above the top, both ends are the top. The other designs accept every value in it.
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

/// Returns `frequency` moved into [`cutoff_range`]. NaN gives the lower end.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{clamp_cutoff, cutoff_range};
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// assert_eq!(clamp_cutoff(Hz::new(440.0), rate), Hz::new(440.0));
/// assert_eq!(clamp_cutoff(Hz::new(1e9), rate), *cutoff_range(rate).end());
/// assert_eq!(clamp_cutoff(Hz::new(f64::NAN), rate), *cutoff_range(rate).start());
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

/// As [`prewarp`], with `frequency` first moved into [`cutoff_range`], so it never fails.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{clamp_cutoff, prewarp, prewarp_clamped};
/// use tutti_units::{Hz, SampleRate};
///
/// let (rate, high) = (SampleRate::HZ_48000, Hz::new(1e9));
/// assert_eq!(Ok(prewarp_clamped(high, rate)), prewarp(clamp_cutoff(high, rate), rate));
/// ```
#[must_use]
pub fn prewarp_clamped(frequency: Hz, rate: SampleRate) -> f64 {
    <f64 as Real>::tan(core::f64::consts::PI * clamp_cutoff(frequency, rate).get() / rate.get())
}

/// Returns `gain` moved into [`MAX_GAIN`] either way. NaN gives 0 dB.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{MAX_GAIN, clamp_gain};
/// use tutti_units::Db;
///
/// assert_eq!(clamp_gain(Db::new(-6.0)), Db::new(-6.0));
/// assert_eq!(clamp_gain(Db::new(1e6)), MAX_GAIN);
/// assert_eq!(clamp_gain(Db::new(f64::NAN)), Db::new(0.0));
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

/// Returns `tan(pi * frequency / rate)`, the number a filter design starts from.
///
/// Filters here are analog designs carried over to samples. That squeezes the frequency axis, and
/// this value undoes it, so a cutoff lands exactly where asked.
///
/// It is also the gain `g` of the integrator in an [`Svf`](crate::Svf).
///
/// # Errors
///
/// Returns [`DesignError::Cutoff`] unless `frequency` is above 0 Hz and below *Nyquist*, half the
/// sample rate.
///
/// # Background
///
/// The *bilinear transform* `s = 2 fs (z - 1) / (z + 1)` maps the analog frequency
/// `Omega = 2 fs tan(w / 2)` to the digital `w` (Smith, *Introduction to Digital Filters*,
/// "Bilinear A/D Transformation"). This is prewarping (Zavalishin, *The Art of VA Filter Design*,
/// sections 3.6 and 3.8).
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::prewarp;
/// use tutti_units::{Hz, SampleRate};
///
/// // A quarter of the sample rate: `tan(pi / 4) = 1`.
/// let g = prewarp(Hz::new(12_000.0), SampleRate::HZ_48000)?;
/// assert!((g - 1.0).abs() < 1e-15);
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
pub fn prewarp(frequency: Hz, rate: SampleRate) -> Result<f64, DesignError> {
    let frequency = checked(frequency, rate)?;
    Ok(<f64 as Real>::tan(
        core::f64::consts::PI * frequency.get() / rate.get(),
    ))
}

/// Returns the `Q` for a band that is `bandwidth` octaves wide around `centre`.
///
/// Use it for a band-pass, notch or bell described by its width. The width is measured where a
/// band-pass or notch is 3 dB down, and where a bell is at half its gain in decibels.
///
/// Far below the sample rate the width is exact. Near *Nyquist*, half the sample rate, it is
/// approximate.
///
/// # Errors
///
/// Returns [`DesignError::Cutoff`] for a `centre` not above 0 Hz and below Nyquist, and
/// [`DesignError::Bandwidth`] for a width not finite and above 0.
///
/// # Algorithm
///
/// Robert Bristow-Johnson's *Audio EQ Cookbook*, with `BW` in octaves:
///
/// ```text
/// 1 / Q = 2 sinh( ln(2) / 2 * BW * w0 / sin(w0) ),  w0 = 2 pi centre / rate
/// ```
///
/// A band so wide that `Q` would be below the smallest float gives the smallest `Q`.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::q_from_bandwidth;
/// use tutti_units::{Hz, Octaves, SampleRate};
///
/// // One octave, far below the sample rate: `Q` is the square root of 2.
/// let q = q_from_bandwidth(Octaves::new(1.0), Hz::new(10.0), SampleRate::HZ_48000)?;
/// assert!((q.get() - 2.0f64.sqrt()).abs() < 1e-5);
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
pub fn q_from_bandwidth(
    bandwidth: Octaves,
    centre: Hz,
    rate: SampleRate,
) -> Result<Q, DesignError> {
    let w0 = omega(centre, rate)?;
    let octaves = bandwidth.get();
    if !(octaves.is_finite() && octaves > 0.0) {
        return Err(DesignError::Bandwidth(bandwidth));
    }
    let x = 0.5 * core::f64::consts::LN_2 * octaves * w0 / <f64 as Real>::sin(w0);
    Ok(Q::clamped(0.5 / <f64 as Real>::sinh(x)))
}

/// Returns the `Q` of a low-pass or high-pass that has the given gain at its cutoff.
///
/// This states a resonance in decibels: 0 dB is `Q = 1`, and -3 dB is close to [`Q::BUTTERWORTH`].
/// The formula is `Q = 10^(gain / 20)`.
///
/// # Errors
///
/// Returns [`DesignError::Gain`] if `gain` is not finite or is beyond [`MAX_GAIN`] either way.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::q_from_cutoff_gain;
/// use tutti_units::Db;
///
/// assert_eq!(q_from_cutoff_gain(Db::new(20.0))?.get(), 10.0);
/// # Ok::<(), tutti_dsp_section::DesignError>(())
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
