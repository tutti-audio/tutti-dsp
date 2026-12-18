//! [`DelayTime`]: the longest delay a line is built to hold.

use tutti_units::{SampleRate, Samples, Seconds, Unit};

use crate::MAX_CAPACITY;

/// The longest delay a line is built to hold: a finite time above zero, at most
/// [`CAP`](Self::CAP).
///
/// [`new`](Self::new) refuses anything else and never clamps: the time becomes an allocation (a line
/// per channel), so a NaN, a negative span or a finite one of 1e30 seconds must not reach it.
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::DelayTime;
/// use tutti_units::{SampleRate, Samples, Seconds};
///
/// let time = DelayTime::new(Seconds::new(0.004_1)).unwrap();
/// // 4.1 ms at 1 kHz is 4.1 frames, which a line of 5 holds.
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
    /// The longest time [`new`](Self::new) accepts: 10 s. A line this long at 192 kHz is 1.92
    /// million frames, which is 7.7 MB per channel as `f32`; 16 channels hold 123 MB.
    pub const CAP: Seconds = Seconds::new(10.0);

    /// The longest delay of a delay built without one: 2 s.
    pub const DEFAULT: Self = Self(Seconds::new(2.0));

    /// Returns the number of frames needed to hold this time at `rate`: the time times the rate,
    /// rounded up (at least 1, since a delay time is above zero). Saturated at [`MAX_CAPACITY`], over 87 s at 192 kHz, so a rate no
    /// device has cannot make an allocation that aborts.
    ///
    /// This is a ceiling that sizes a capacity, not a tuning: a time that is a loop length (a comb's
    /// 25 ms) can land one frame high, because the product of a time and a rate in `f64` can sit just
    /// above a whole number (0.3 s at 44.1 kHz is 13231). To get a loop length in frames, convert from
    /// the tuning in frames instead of from a time.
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
