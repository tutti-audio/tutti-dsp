use tutti_buffers::BlockMismatch;
use tutti_units::{Real, Samples};

use crate::Offset;

/// A per-frame offset signal a runner adds to one of its controls: the [`Offset`] law and one
/// offset per frame, in the audio's float.
///
/// A runner takes a `Modulation` for each control it modulates, and it is required: a control that
/// nothing drives takes a signal of zeros, which every law maps to the control's own value, bit for
/// bit. There is one reading of "no offset" and one code path for it. The runner adds the signal
/// after the control's own smoothing, so the signal is never smoothed.
///
/// A frame that is not finite is an offset of 0, and so is one whose result is not finite
/// ([`Offset::apply`]).
///
/// ```
/// use tutti_dsp_interpolation::{Modulation, Offset};
///
/// let octaves = [0.0f32, 1.0, -1.0];
/// let cutoff = Modulation { law: Offset::Octaves, frames: &octaves };
/// assert_eq!(cutoff.apply(1_000.0, 0), 1_000.0);
/// assert_eq!(cutoff.apply(1_000.0, 1), 2_000.0);
/// assert_eq!(cutoff.apply(1_000.0, 2), 500.0);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Modulation<'a, F> {
    /// How a frame moves the control.
    pub law: Offset,
    /// The offset of each frame, in the unit of `law`.
    pub frames: &'a [F],
}

impl<F: Real> Modulation<'_, F> {
    /// Returns `Ok` when the signal has at least `frames` frames.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Frames`] when it is shorter, naming both lengths.
    pub fn check(&self, frames: Samples) -> Result<(), BlockMismatch> {
        if self.frames.len() < frames.get() {
            return Err(BlockMismatch::Frames {
                expected: frames,
                found: Samples::new(self.frames.len()),
            });
        }
        Ok(())
    }

    /// Whether the first `frames` frames are all 0 (of either sign), so that the signal moves
    /// nothing by any law: [`apply`](Self::apply) is the base, bit for bit. A signal shorter than
    /// `frames` is not. The scan is a branch-free OR over the frames' bits.
    #[must_use]
    pub fn is_zero(&self, frames: Samples) -> bool {
        let Some(head) = self.frames.get(..frames.get()) else {
            return false;
        };
        // The sign bit is shifted out: -0 moves nothing either.
        head.iter()
            .fold(0u64, |any, &x| any | (x.into().to_bits() << 1))
            == 0
    }

    /// The offset of frame `i` as a number: the frame, or 0 past the end of the signal.
    #[inline]
    #[must_use]
    pub fn offset(&self, i: usize) -> f64 {
        self.frames.get(i).map_or(0.0, |&x| x.into())
    }

    /// `base` moved by the offset of frame `i`, by the law. A frame that is not finite, or one
    /// whose result is not finite, gives `base`; a frame past the end of the signal is 0. The
    /// result is not clamped: the domain is the runner's.
    #[inline]
    #[must_use]
    pub fn apply(&self, base: f64, i: usize) -> f64 {
        self.law.apply(base, self.offset(i))
    }
}

#[cfg(test)]
mod tests;
