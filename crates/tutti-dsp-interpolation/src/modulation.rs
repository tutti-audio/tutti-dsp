use tutti_buffers::BlockMismatch;
use tutti_units::{Real, Samples};

use crate::Offset;

/// A signal that moves one setting frame by frame: an [`Offset`] rule and one offset per frame.
///
/// Processors in the other tutti crates take one for each setting that can be modulated. It is
/// applied after the setting's own smoothing, and is not smoothed itself. When nothing should move
/// a setting, pass a signal of zeros.
///
/// A frame that is NaN or infinite counts as 0.
///
/// # Examples
///
/// A cutoff of 1 kHz moved up and down an octave:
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
    /// How a frame moves the setting.
    pub law: Offset,
    /// The offset of each frame, in the unit of `law`.
    pub frames: &'a [F],
}

impl<F: Real> Modulation<'_, F> {
    /// Checks that the signal has at least `frames` frames.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Frames`], with both lengths, if it is shorter.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::{Modulation, Offset};
    /// use tutti_units::Samples;
    ///
    /// let frames = [0.0f32; 64];
    /// let signal = Modulation { law: Offset::Linear, frames: &frames };
    /// assert!(signal.check(Samples::new(64)).is_ok());
    /// assert!(signal.check(Samples::new(65)).is_err());
    /// ```
    pub fn check(&self, frames: Samples) -> Result<(), BlockMismatch> {
        if self.frames.len() < frames.get() {
            return Err(BlockMismatch::Frames {
                expected: frames,
                found: Samples::new(self.frames.len()),
            });
        }
        Ok(())
    }

    /// Returns `true` if the first `frames` frames are all 0, so the signal moves nothing.
    ///
    /// Use it to skip the work of a signal that is not doing anything. `-0.0` counts as 0. A signal
    /// shorter than `frames` gives `false`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::{Modulation, Offset};
    /// use tutti_units::Samples;
    ///
    /// let still = Modulation { law: Offset::Linear, frames: &[0.0f32, -0.0] };
    /// assert!(still.is_zero(Samples::new(2)));
    /// assert!(!still.is_zero(Samples::new(3)));
    /// ```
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

    /// Returns the offset of frame `i`, or 0 past the end of the signal.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::{Modulation, Offset};
    ///
    /// let signal = Modulation { law: Offset::Linear, frames: &[0.5f32] };
    /// assert_eq!((signal.offset(0), signal.offset(1)), (0.5, 0.0));
    /// ```
    #[inline]
    #[must_use]
    pub fn offset(&self, i: usize) -> f64 {
        self.frames.get(i).map_or(0.0, |&x| x.into())
    }

    /// Returns `base` moved by the offset of frame `i`.
    ///
    /// A frame that is not finite, or whose result is not finite, gives `base`. So does a frame
    /// past the end. The result is not clamped to any range.
    ///
    /// See [`Modulation`] for an example.
    #[inline]
    #[must_use]
    pub fn apply(&self, base: f64, i: usize) -> f64 {
        self.law.apply(base, self.offset(i))
    }
}

#[cfg(test)]
mod tests;
