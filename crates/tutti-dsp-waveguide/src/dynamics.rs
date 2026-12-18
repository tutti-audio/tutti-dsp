//! [`DynamicsBandwidth`]: the corner of the low-pass that sets how bright a pluck is.

use core::f64::consts::PI;

use tutti_dsp_section::FirstOrder;
use tutti_units::{Hz, Real, SampleRate, Unit};

/// The bandwidth `L` of the dynamics low-pass: finite and above zero. No filtering is no bandwidth,
/// `None` in [`KarplusStrongControls::dynamics`](crate::KarplusStrongControls::dynamics).
///
/// A string is plucked harder to sound brighter: the excitation passes through the one-pole
/// low-pass `H_L(z) = (1 - R) / (1 - R z^-1)` with `R = exp(-pi L / fs)` (Julius O. Smith, *Physical
/// Audio Signal Processing*, "Extended Karplus-Strong Algorithm", where `L` is the desired
/// bandwidth in hertz and `fs` the sample rate), so a narrow bandwidth is a soft pluck and a
/// string with none (`None`) passes the excitation unchanged. The filter has unit gain at zero frequency, its
/// impulse response is `(1 - R) R^n`, and its gain at `w` radians a frame is
/// `(1 - R) / sqrt(1 - 2 R cos w + R^2)`. It sits in front of the loop, so it does not move the
/// pitch or the decay.
///
/// [`new`](Self::new) refuses a bandwidth that is not finite and above zero (a NaN included) and
/// never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_waveguide::DynamicsBandwidth;
/// use tutti_units::Hz;
///
/// assert!(DynamicsBandwidth::new(Hz::new(2_000.0)).is_some());
/// assert_eq!(DynamicsBandwidth::new(Hz::ZERO), None);
/// assert_eq!(DynamicsBandwidth::new(Hz::new(f64::INFINITY)), None);
/// ```
///
/// With the `serde` feature a bandwidth saves as its frequency and is read back through
/// [`new`](Self::new), which refuses a frequency that is not finite and above zero.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "finite and above zero",
    valid = |raw| raw.get().is_finite() && raw.get() > 0.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct DynamicsBandwidth(Hz);

impl DynamicsBandwidth {
    /// The pole `R = exp(-pi L / fs)`; zero for `None`, no bandwidth limit, since `exp(-infinity)` is
    /// exactly zero and the section is then the identity.
    pub(crate) fn pole(bandwidth: Option<Self>, rate: SampleRate) -> f64 {
        bandwidth.map_or(0.0, |b| <f64 as Real>::exp(-PI * b.0.get() / rate.get()))
    }

    /// The low-pass `(1 - R) / (1 - R z^-1)`; the identity for `None`.
    pub(crate) fn filter<F: Real>(bandwidth: Option<Self>, rate: SampleRate) -> FirstOrder<F> {
        let r = Self::pole(bandwidth, rate);
        FirstOrder {
            b0: F::from_design(1.0 - r),
            b1: F::ZERO,
            a1: F::from_design(-r),
        }
    }
}

#[cfg(test)]
mod tests;
