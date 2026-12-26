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

/// Returns the size of one step of a `bits`-bit scale, for a signal that peaks at 1.
///
/// This is the distance between neighbouring levels of [`quantize`], `2^(1-bits)`: the smallest
/// change the format can store. `bits` runs from 1 to 32 and need not be whole.
///
/// # Examples
///
/// A step of 16-bit audio is 1/32768:
///
/// ```
/// use tutti_dsp_quantization::quantization_step;
/// use tutti_units::BitDepth;
///
/// assert_eq!(quantization_step(BitDepth::new(16.0).unwrap()).get(), 1.0 / 32768.0);
/// ```
///
/// # Background
///
/// The least significant bit of a `bits`-bit word (Zölzer, *Digital Audio Signal Processing*).
#[must_use]
pub fn quantization_step(bits: BitDepth) -> Amplitude {
    Amplitude::clamped(1.0 / levels(bits))
}

/// Returns `x` rounded to the nearest level of a `bits`-bit scale, between -1 and 1.
///
/// The levels are the multiples of [`quantization_step`], and 0 is one of them. A tie goes to the
/// even level. For `x` within -1 to 1 the error is at most half a step.
///
/// A value past 1 or -1 is limited to that end. NaN stays NaN, and an infinity becomes an end.
///
/// This does no dithering. To save audio to a file, use [`Quantizer`](crate::Quantizer).
///
/// # Examples
///
/// At 3 bits the step is 0.25:
///
/// ```
/// use tutti_dsp_quantization::quantize;
/// use tutti_units::BitDepth;
///
/// let bits = BitDepth::new(3.0).unwrap();
/// assert_eq!(quantize(0.3f64, bits), 0.25);
/// assert_eq!(quantize(0.125f64, bits), 0.0); // a tie goes to the even level
/// assert_eq!(quantize(2.0f64, bits), 1.0);
/// ```
///
/// # Details
///
/// The result is `clamp(round(x q) / q, -1, 1)` with `q = 2^(bits-1)`, a uniform *mid-tread*
/// quantizer (one whose scale has a level at 0).
///
/// A whole depth `b` has `2^b + 1` levels over -1 to 1. Both ends are levels, so +1.0 is one here,
/// although a `b`-bit integer format has no level at +1.0.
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
