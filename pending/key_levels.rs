//! The level of a sidechain key: [`key_levels`], the loudest channel's magnitude at each frame.

use core::ops::Range;

use tutti_buffers::{Float, Planes};

/// The level an infinite sample is held to: `f32::MAX` (770 dB) at both widths, so the level's dB,
/// and the gain over it, stay finite at the narrowest float.
#[inline]
fn held<F: Float>() -> F {
    F::from_f32(f32::MAX)
}

/// `x`'s magnitude as a level: a NaN reads as quiet (0) and an infinity as the largest `f32`, so a
/// detector never sees a value its dB conversion turns into an infinity.
#[inline]
fn level<F: Float>(x: F) -> F {
    let a = x.abs();
    if a.is_nan() { F::ZERO } else { a.min(held()) }
}

/// Writes the key's level at each frame of `frames` into `out`: the loudest channel of `key`, as
/// per-sample levels in `F`.
///
/// A level is a magnitude, never NaN and never infinite: a NaN reads as 0 and an infinity as
/// `f32::MAX`, so what a detector does with it stays finite. A key with no channels gives zeros.
///
/// # Panics
///
/// If `frames` is not within the key's frames. `out` is as long as `frames`; a longer one is
/// zeroed past them, and a shorter one gets the levels that fit.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes};
/// use tutti_dsp_core::key_levels;
///
/// let key = [0.5f32, -0.25, 0.0, 2.0, 0.1, -0.75]; // two planes of three frames
/// let key = Planes::new(&key, ChannelCount::STEREO)?;
/// let mut out = [0.0f32; 3];
/// key_levels(&key, 0..3, &mut out);
/// assert_eq!(out, [2.0, 0.25, 0.75]);
/// # Ok::<(), tutti_buffers::BufferError>(())
/// ```
#[inline]
pub fn key_levels<F: Float>(key: &Planes<'_, F>, frames: Range<usize>, out: &mut [F]) {
    debug_assert_eq!(out.len(), frames.len(), "one level for each frame");
    out.fill(F::ZERO);
    for plane in key.iter() {
        for (m, &x) in out.iter_mut().zip(&plane[frames.clone()]) {
            *m = m.max(level(x));
        }
    }
}

#[cfg(test)]
mod tests;
