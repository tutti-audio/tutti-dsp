//! The magnitude and the phase of a bin.

use num_complex::Complex;
use tutti_units::{Radians, Real};

/// Returns the magnitude `hypot(re, im)` of a bin as an `f64`: the length of the vector from the
/// origin, computed without overflow.
///
/// It is computed with the pure-Rust `libm` rather than the platform's math library, so it does
/// not depend on which platform the code runs on. `benches/magnitude.rs` compares it with
/// `Complex::norm`.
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

/// Returns the phase angle `atan2(im, re)` of a bin, in radians from `-pi` to `pi`, computed with
/// the pure-Rust `libm`. A bin of `+0 + 0i` has phase 0.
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
