//! [`DynamicsBandwidth`]: the corner of the low-pass that sets how bright a pluck is.

use core::f64::consts::PI;

use tutti_dsp_section::FirstOrder;
use tutti_units::{Hz, Real, SampleRate, Unit};

/// The bandwidth `L` of the dynamics low-pass: positive, and infinite for no filtering.
///
/// A string is plucked harder to sound brighter: the excitation passes through the one-pole
/// low-pass `H_L(z) = (1 - R) / (1 - R z^-1)` with `R = exp(-pi L / fs)` (Julius O. Smith, *Physical
/// Audio Signal Processing*, "Extended Karplus-Strong Algorithm", where `L` is the desired
/// bandwidth in hertz and `fs` the sample rate), so a narrow bandwidth is a soft pluck and an
/// infinite one passes the excitation unchanged. The filter has unit gain at zero frequency, its
/// impulse response is `(1 - R) R^n`, and its gain at `w` radians a frame is
/// `(1 - R) / sqrt(1 - 2 R cos w + R^2)`. It sits in front of the loop, so it does not move the
/// pitch or the decay.
///
/// [`new`](Self::new) refuses a bandwidth that is not above zero (a NaN included) and never
/// clamps; positive infinity is allowed.
///
/// # Examples
///
/// ```
/// use tutti_dsp_waveguide::DynamicsBandwidth;
/// use tutti_units::Hz;
///
/// assert!(DynamicsBandwidth::new(Hz::new(2_000.0)).is_some());
/// assert_eq!(DynamicsBandwidth::new(Hz::ZERO), None);
/// assert_eq!(DynamicsBandwidth::UNLIMITED.get(), Hz::new(f64::INFINITY));
/// ```
///
/// With the `serde` feature a bandwidth saves as its frequency, or as `None` for
/// [`UNLIMITED`](Self::UNLIMITED), since a text format has no infinity. It is read back through
/// [`new`](Self::new), which refuses a frequency that is not above zero.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "above zero (infinity included)",
    valid = |raw| raw.get() > 0.0
))]
pub struct DynamicsBandwidth(Hz);

impl DynamicsBandwidth {
    /// No filtering: an infinite bandwidth, the default.
    pub const UNLIMITED: Self = Self(Hz::new(f64::INFINITY));

    /// The pole `R = exp(-pi L / fs)`; zero for an infinite bandwidth.
    pub(crate) fn pole(self, rate: SampleRate) -> f64 {
        <f64 as Real>::exp(-PI * self.0.get() / rate.get())
    }

    /// The low-pass `(1 - R) / (1 - R z^-1)`.
    pub(crate) fn filter<F: Real>(self, rate: SampleRate) -> FirstOrder<F> {
        let r = self.pole(rate);
        FirstOrder {
            b0: F::from_design(1.0 - r),
            b1: F::ZERO,
            a1: F::from_design(-r),
        }
    }
}

impl Default for DynamicsBandwidth {
    fn default() -> Self {
        Self::UNLIMITED
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for DynamicsBandwidth {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let finite = self.0.get().is_finite().then_some(self.0);
        finite.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for DynamicsBandwidth {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match <Option<Hz> as serde::Deserialize>::deserialize(deserializer)? {
            None => Ok(Self::UNLIMITED),
            Some(hz) => Self::new(hz)
                .filter(|bandwidth| bandwidth.0.get().is_finite())
                .ok_or_else(|| {
                    serde::de::Error::custom("a bandwidth is above zero and finite, or null")
                }),
        }
    }
}

#[cfg(test)]
mod tests;
