//! The uniform quantizer of a word length, and the frame count of a hold.

use tutti_buffers::Float;
use tutti_units::{Amplitude, BitDepth, HoldFactor, Real, Samples};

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

/// The step `Δ = 2^(1-b)` of a quantizer of `bits`, for a signal that peaks at 1: the distance
/// between neighbouring levels, and so the least significant bit of a word of `bits` bits (Zölzer,
/// *Digital Audio Signal Processing*, "Quantization"). A depth need not be whole: the step is
/// `2^(1-b)` for the real `b`.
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

/// `x` rounded to the nearest level of a uniform mid-tread quantizer of `bits`:
/// `clamp(round(x q) / q, -1, 1)` with `q = 2^(b-1)`, so the levels are the multiples of
/// [`quantization_step`] and 0 is one of them.
///
/// The rounding is half to even. For `|x| <= 1` the error `quantize(x) - x` is within half a step.
/// A whole depth `b` has `2^b + 1` levels over `-1..=1`: the ends are levels of the quantizer, not
/// of a `b`-bit word, which has one level fewer at the top. The clamp holds a value past `±1` at
/// the end level. NaN stays NaN, and an infinity is an end level. `q` is solved in `f64` and
/// crosses to `F` once.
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
pub fn quantize<F: Float>(x: F, bits: BitDepth) -> F {
    crush(x, F::from_design(levels(bits)))
}

/// [`quantize`] with `q` already read from the depth.
#[inline(always)]
pub(crate) fn crush<F: Float>(x: F, q: F) -> F {
    ((x * q).round_ties_even() / q).clamp(-F::ONE, F::ONE)
}

/// The frames one held value lasts at `hold`: the factor rounded to the nearest whole number, ties
/// to even (`2.4` is 2, `2.6` is 3, `2.5` is 2 and `3.5` is 4), and at least 1. The largest factor,
/// [`HoldFactor::MAX`], is `u32::MAX` frames: a hold that in practice never captures again.
///
/// # Examples
///
/// ```
/// use tutti_dsp_quantization::hold_frames;
/// use tutti_units::{HoldFactor, Samples};
///
/// assert_eq!(hold_frames(HoldFactor::new(2.6).unwrap()), Samples::new(3));
/// assert_eq!(hold_frames(HoldFactor::new(2.5).unwrap()), Samples::new(2));
/// ```
#[must_use]
pub fn hold_frames(hold: HoldFactor) -> Samples {
    // A factor is within `1..=u32::MAX`, which `usize` holds on every target this crate runs on.
    Samples::new(<f64 as Real>::round_ties_even(hold.get()) as usize)
}

#[cfg(test)]
mod tests;
