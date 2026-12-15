//! The magnitude and the phase of a bin.

use num_complex::Complex;
use tutti_units::{Radians, Real};

/// The magnitude of a bin, `hypot(re, im)`, widened to `f64`.
///
/// The square root is `libm`'s, so the result is the same on every platform: the standard
/// library's `hypot` is the platform's. Where the platform's result is wanted, and the hot path is
/// the reason, `Complex::norm` is the faster call (see the bench of this crate).
///
/// ```
/// use tutti_dsp_spectrum::{Complex, magnitude};
///
/// assert_eq!(magnitude(Complex::new(3.0f32, 4.0)), 5.0);
/// ```
#[inline]
#[must_use]
pub fn magnitude<F: Real>(bin: Complex<F>) -> f64 {
    libm::hypot(bin.re.into(), bin.im.into())
}

/// The phase of a bin, `atan2(im, re)` in radians from `-pi` to `pi`, widened to `f64`, computed
/// by `libm` so the result is the same on every platform.
///
/// ```
/// use tutti_dsp_spectrum::{Complex, phase};
///
/// assert_eq!(phase(Complex::new(0.0f64, 1.0)).get(), core::f64::consts::FRAC_PI_2);
/// ```
#[inline]
#[must_use]
pub fn phase<F: Real>(bin: Complex<F>) -> Radians {
    Radians::new(libm::atan2(bin.im.into(), bin.re.into()))
}

#[cfg(test)]
mod tests;
