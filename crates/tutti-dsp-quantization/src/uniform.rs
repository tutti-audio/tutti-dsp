//! [`quantize`], the uniform quantizer of a word length, and its step.

use tutti_units::{Amplitude, BitDepth, Real};

/// The levels per unit of amplitude of `bits`, `q = 2^(b-1)`. A whole depth is an exact power of
/// two.
pub(crate) fn levels(bits: BitDepth) -> f64 {
    let b = bits.get();
    // A depth is within `1..=32`, so the cast is exact for a whole depth.
    let whole = b as u32;
    if f64::from(whole) == b {
        f64::from(1u32 << (whole - 1))
    } else {
        <f64 as Real>::exp2(b - 1.0)
    }
}

/// Returns the distance between neighbouring levels of [`quantize`] for a word length of `bits`
/// bits, `Δ = 2^(1-b)`, for a signal whose peak is 1: the least significant bit of a word of `bits`
/// bits (after Zölzer, *Digital Audio Signal Processing*). `bits` runs from 1 to 32 and need not
/// be whole: the step is `2^(1-b)` for the real `b`.
///
/// # Examples
///
/// ```
/// use tutti_dsp_quantization::quantization_step;
/// use tutti_units::BitDepth;
///
/// assert_eq!(quantization_step(BitDepth::new(16.0).unwrap()).get(), 1.0 / 32768.0);
/// ```
#[must_use]
pub fn quantization_step(bits: BitDepth) -> Amplitude {
    Amplitude::clamped(1.0 / levels(bits))
}

/// Returns `x` rounded to the nearest level of a uniform quantizer of `bits` bits,
/// `clamp(round(x q) / q, -1, 1)` with `q = 2^(b-1)`.
///
/// The levels are the multiples of [`quantization_step`], and 0 is one of them (a mid-tread
/// quantizer). The rounding is half to even, and for `|x| <= 1` the error `quantize(x) - x` is
/// within half a step. A value past `±1` is clamped to the end level, NaN stays NaN, and an
/// infinity is an end level.
///
/// A whole depth `b` has `2^b + 1` levels over `-1..=1`: both ends are levels, so `+1.0` is one
/// here though a `b`-bit two's-complement word has no level at `+1.0`. `F` is `f32` or `f64`.
///
/// # Examples
///
/// ```
/// use tutti_dsp_quantization::quantize;
/// use tutti_units::BitDepth;
///
/// let bits = BitDepth::new(3.0).unwrap(); // a step of 0.25
/// assert_eq!(quantize(0.3f64, bits), 0.25);
/// assert_eq!(quantize(0.125f64, bits), 0.0); // the tie goes to the even level
/// assert_eq!(quantize(2.0f64, bits), 1.0);
/// ```
#[must_use]
pub fn quantize<F: Real>(x: F, bits: BitDepth) -> F {
    crush(x, F::from_design(levels(bits)))
}

/// [`quantize`] with `q` already read from the depth.
#[inline(always)]
pub(crate) fn crush<F: Real>(x: F, q: F) -> F {
    ((x * q).round_ties_even() / q).clamp(-F::ONE, F::ONE)
}

#[cfg(test)]
mod tests;
