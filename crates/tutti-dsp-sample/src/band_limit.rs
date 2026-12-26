use alloc::boxed::Box;

use tutti_dsp_interpolation::{WindowedSinc, lerp};
use tutti_units::{Real, SampleSpan};

use crate::ReadRate;

/// The table's points per frame of the kernel.
const PHASES: usize = 512;

/// The longest reach of a read, in frames each side of the position.
const MAX_REACH: f64 = 4096.0;

/// The high-quality way to read between samples: a windowed-sinc filter that follows the rate.
///
/// Playing a sample faster than recorded pushes its highest tones past what the output can hold
/// (half its sample rate, the *Nyquist frequency*), and they come back as false tones (*aliasing*).
/// A `BandLimit` removes them first. Pass it as
/// [`Interpolation::Sinc`](crate::Interpolation::Sinc).
///
/// It is built from a [`WindowedSinc`] kernel (see its page for what a *window* and a *zero
/// crossing* are) and the highest rate you will play at. Building it allocates, so do it before the
/// audio starts.
///
/// # Examples
///
/// A filter good up to two octaves above the recorded pitch:
///
/// ```
/// use tutti_dsp_interpolation::WindowedSinc;
/// use tutti_dsp_sample::{BandLimit, ReadRate};
/// use tutti_dsp_window::CosineWindow;
///
/// let kernel = WindowedSinc::new(1.0, 16.0, CosineWindow::BLACKMAN_HARRIS).unwrap();
/// let band: BandLimit<f32> = BandLimit::new(&kernel, ReadRate::new(4.0).unwrap())?;
/// assert_eq!(band.max_rate(), ReadRate::new(4.0).unwrap());
/// # Ok::<(), tutti_dsp_sample::BandLimitError>(())
/// ```
///
/// # Above the highest rate
///
/// At a rate `r` above 1 the kernel is stretched by `r`, which lowers its cutoff to `1/r` of the
/// sample's Nyquist frequency. A read then weighs about `2 r half_width` frames. That work is
/// limited: above `max_rate` the kernel stays stretched by `max_rate`, and **the output aliases by
/// design**.
///
/// # How clean it is
///
/// With a Blackman-Harris window, a cutoff of 1 and `N` zero crossings, in cycles per frame of the
/// sample, for `r` above 1 and up to `max_rate`:
///
/// | `N` | within 0.1 dB of unity up to | at most -80 dB from |
/// |---|---|---|
/// | 8 | `0.35 / r` | `0.72 / r` |
/// | 16 | `0.42 / r` | `0.61 / r` |
/// | 32 | `0.46 / r` | `0.56 / r` |
///
/// So above rate 1 nothing folded stays above -80 dB below `0.28`, `0.39` and `0.44` cycles per
/// output frame.
///
/// # Current implementation
///
/// One side of the kernel is tabulated at 512 points a frame and read linearly. For a kernel cutoff
/// of at most 1 it is within `2e-6` of the kernel.
#[derive(Clone, Debug)]
pub struct BandLimit<F> {
    /// `kernel(k / PHASES)`, to the first point past the half-width and one more.
    table: Box<[F]>,
    half: f64,
    max_rate: ReadRate,
    /// Whether, at whole offsets and a cutoff of 1, the kernel is 1 at its centre and 0 elsewhere
    /// to rounding: a kernel cut at Nyquist is, and one cut below it is not.
    impulse: bool,
}

/// Why a [`BandLimit`] was refused.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum BandLimitError {
    /// The kernel's half-width, stretched by the highest rate, passes 4096 frames.
    #[error("a read reaching {reach:?} frames each side is past 4096")]
    TooLong {
        /// The frames a read would reach each side of its position.
        reach: SampleSpan,
    },
}

impl<F: Real> BandLimit<F> {
    /// Creates a filter from `kernel` that works up to `max_rate`.
    ///
    /// A `max_rate` of 1 or less never stretches the kernel. This allocates.
    ///
    /// # Errors
    ///
    /// Returns [`BandLimitError::TooLong`] when a read would reach more than 4096 frames each side.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_interpolation::WindowedSinc;
    /// use tutti_dsp_sample::{BandLimit, ReadRate};
    /// use tutti_dsp_window::CosineWindow;
    ///
    /// let kernel = WindowedSinc::new(1.0, 512.0, CosineWindow::BLACKMAN_HARRIS).unwrap();
    /// // 512 crossings times a rate of 16 reaches 8192 frames: too far.
    /// assert!(BandLimit::<f32>::new(&kernel, ReadRate::new(16.0).unwrap()).is_err());
    /// assert!(BandLimit::<f32>::new(&kernel, ReadRate::new(8.0).unwrap()).is_ok());
    /// ```
    pub fn new(kernel: &WindowedSinc, max_rate: ReadRate) -> Result<Self, BandLimitError> {
        let half = kernel.half_width();
        let reach = half * max_rate.get().max(1.0);
        if reach > MAX_REACH {
            return Err(BandLimitError::TooLong {
                reach: SampleSpan::clamped(reach),
            });
        }
        let points = <f64 as Real>::ceil(half * PHASES as f64) as usize;
        let table = (0..points + 2)
            .map(|k| F::from_design(kernel.weight(k as f64 / PHASES as f64)))
            .collect();
        // What a sum over whole offsets differs from the frame itself by, for frames of size 1:
        // a kernel cut at Nyquist is off by rounding only, under an epsilon a tap.
        let off: f64 = (1..=<f64 as Real>::floor(half) as u32)
            .map(|m| 2.0 * <f64 as Real>::abs(kernel.weight(f64::from(m))))
            .sum::<f64>()
            + <f64 as Real>::abs(kernel.weight(0.0) - 1.0);
        let impulse = off <= (2.0 * half + 1.0) * f64::EPSILON;
        Ok(Self {
            impulse,
            table,
            half,
            max_rate,
        })
    }

    /// Returns the highest rate this filters for.
    #[must_use]
    pub fn max_rate(&self) -> ReadRate {
        self.max_rate
    }

    /// The kernel's half-width, in its own frames.
    pub(crate) fn half_width(&self) -> f64 {
        self.half
    }

    /// The factor a read at `rate` scales the kernel's offsets and weights by: its cutoff.
    pub(crate) fn scale(&self, rate: f64) -> f64 {
        1.0 / rate.min(self.max_rate.get()).max(1.0)
    }

    /// Whether a read at a whole frame and at `rate` is that frame.
    pub(crate) fn gives_frames(&self, rate: f64) -> bool {
        self.impulse && rate <= 1.0
    }

    /// The unstretched kernel `offset` frames from its centre, for an `offset` of 0 or more.
    #[inline]
    pub(crate) fn weight(&self, offset: f64) -> F {
        if offset > self.half {
            return F::ZERO;
        }
        let at = offset * PHASES as f64;
        // `at` is under 2^21 (a half-width of 4096), so a signed count holds it, and converts to and
        // from a float in one instruction where an unsigned one does not.
        let k = at as i32;
        let index = k as usize;
        lerp(
            self.table[index],
            self.table[index + 1],
            F::from_design(at - f64::from(k)),
        )
    }
}

#[cfg(test)]
mod tests;
