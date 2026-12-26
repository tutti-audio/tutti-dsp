use tutti_units::{SampleRate, Samples, Seconds, Unit};

use crate::MAX_CAPACITY;

/// The longest time a delay can be set to: more than 0 and at most 10 seconds.
///
/// A delay allocates a buffer this long for each channel when it is built, so this is a choice
/// about memory, made once. The delay time heard while playing is a separate setting, up to this.
///
/// [`new`](Self::new) returns `None` for 0, a negative time, NaN, infinity or more than
/// [`CAP`](Self::CAP). It never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::DelayTime;
/// use tutti_units::{SampleRate, Samples, Seconds};
///
/// let time = DelayTime::new(Seconds::new(0.004_1)).unwrap();
/// // 4.1 ms at 1 kHz is 4.1 frames, which needs a line of 5.
/// assert_eq!(time.frames(SampleRate::new(1_000.0).unwrap()), Samples::new(5));
/// assert_eq!(DelayTime::new(Seconds::ZERO), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "finite, above zero and at most 10 seconds",
    valid = |raw| raw.get().is_finite() && raw.get() > 0.0 && raw.get() <= DelayTime::CAP.get()
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct DelayTime(Seconds);

impl DelayTime {
    /// The longest time [`new`](Self::new) accepts: 10 s.
    ///
    /// A line this long at 192 kHz is 1.92 million frames, which is 7.7 MB per channel of `f32`
    /// (123 MB for 16 channels).
    pub const CAP: Seconds = Seconds::new(10.0);

    /// 2 seconds, the value of [`Default`].
    pub const DEFAULT: Self = Self(Seconds::new(2.0));

    /// Returns the number of frames a buffer needs to hold this time at `rate`.
    ///
    /// It is the time multiplied by the rate, rounded up: at least 1 and at most [`MAX_CAPACITY`].
    ///
    /// Use it to size a buffer, not to tune a loop. The product is computed in `f64` and can land just
    /// above a whole number. So choose an exact loop length, such as a comb's, in frames.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::DelayTime;
    /// use tutti_units::{SampleRate, Samples, Seconds};
    ///
    /// let time = DelayTime::new(Seconds::new(0.07)).unwrap();
    /// // 0.07 s at 44.1 kHz is 3087 frames, but the product lands just above that.
    /// assert_eq!(time.frames(SampleRate::new(44_100.0).unwrap()), Samples::new(3_088));
    /// ```
    #[must_use]
    pub fn frames(self, rate: SampleRate) -> Samples {
        Samples::new(
            self.0
                .to_samples_ceil(rate)
                .get()
                .clamp(1, MAX_CAPACITY.get()),
        )
    }
}

impl Default for DelayTime {
    fn default() -> Self {
        Self::DEFAULT
    }
}
