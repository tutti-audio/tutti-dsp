use core::ops::Range;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes};

/// The level an infinite sample is limited to: `f32::MAX` (770 dB) at both widths, so the level's
/// dB, and the gain over it, stay finite at the narrowest float.
#[inline]
pub(crate) fn largest_level<F: Float>() -> F {
    F::from_f32(f32::MAX)
}

/// The largest magnitude a true-peak limiter and a loudness meter read a finite sample as: `2^100`
/// (600 dB over full scale). See each for the sums it keeps finite.
pub(crate) const LOUDEST_INPUT: f64 = 1.267_650_600_228_229_4e30;

/// `x`'s magnitude as a level of a signal: a NaN reads as quiet (0) and an infinity as the largest
/// `f32`, so a detector never sees a value its dB conversion turns into an infinity.
#[inline]
pub(crate) fn level<F: Float>(x: F) -> F {
    let a = x.abs();
    if a.is_nan() {
        F::ZERO
    } else {
        a.min(largest_level())
    }
}

/// `x`'s magnitude as the level of a key: a NaN or an infinity reads as quiet (0), a finite sample
/// as its magnitude, at most the largest `f32`. A key sample that is not a number says nothing
/// about the level, so it cannot push a follower to a state that takes seconds to leave.
#[inline]
pub(crate) fn key_level<F: Float>(x: F) -> F {
    if x.is_finite() { level(x) } else { F::ZERO }
}

/// Writes the level of `key` at each frame of `frames` into `out`: its loudest channel.
///
/// A *key* is the signal a processor listens to. A level is a size, never NaN and never infinite.
/// A sample that is not finite reads as 0, and a finite one is at most `f32::MAX`. A key with no
/// channels gives zeros.
///
/// `out` should be as long as `frames`. A longer one is zeroed past them, and a shorter one gets
/// the levels that fit.
///
/// # Panics
///
/// Panics if `frames` is not within the key's frames.
///
/// # Examples
///
/// Two channels of three frames:
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes};
/// use tutti_dsp_dynamics::key_levels;
///
/// let key = [0.5f32, -0.25, 0.0, 2.0, 0.1, -0.75]; // the left plane, then the right
/// let key = Planes::new(&key, ChannelCount::STEREO)?;
/// let mut out = [0.0f32; 3];
/// key_levels(&key, 0..3, &mut out);
/// assert_eq!(out, [2.0, 0.25, 0.75]);
/// # Ok::<(), tutti_buffers::BufferError>(())
/// ```
#[inline]
pub fn key_levels<F: Float>(key: &Planes<'_, F>, frames: Range<usize>, out: &mut [F]) {
    out.fill(F::ZERO);
    for plane in key.iter() {
        for (m, &x) in out.iter_mut().zip(&plane[frames.clone()]) {
            *m = m.max(key_level(x));
        }
    }
}

/// Checks that `key` has as many frames as `block`.
///
/// A key with no channels is not connected: it passes, and a processor reads it as silence, so a
/// compressor compresses nothing and a gate stays closed.
///
/// # Errors
///
/// Returns [`BlockMismatch::Frames`] if the key has channels and another number of frames than the
/// block.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, Planes, PlanesMut};
/// use tutti_dsp_dynamics::expect_key;
///
/// let input = [0.0f32; 8];
/// let mut output = [0.0f32; 8];
/// let block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output))?;
/// let key = [0.0f32; 5]; // shorter than the block
/// assert!(expect_key(&block, &Planes::mono(&key)).is_err());
/// assert!(expect_key(&block, &Planes::default()).is_ok()); // no key: fine
/// # Ok::<(), tutti_buffers::BufferError>(())
/// ```
pub fn expect_key<F: Float>(
    block: &Block<'_, F>,
    key: &Planes<'_, F>,
) -> Result<(), BlockMismatch> {
    if key.channels() == ChannelCount::EMPTY {
        return Ok(());
    }
    block.check_frames(key)
}

#[cfg(test)]
mod tests;
