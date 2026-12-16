//! [`DelayTime`]: the longest delay a line is built to hold.

use core::num::NonZeroUsize;

use tutti_units::{SampleRate, Seconds, Unit};

use crate::DelayLine;

/// A delay time that sizes a line: finite, above zero and at most [`CAP`](Self::CAP).
///
/// [`new`](Self::new) refuses anything else and never clamps: the time becomes an allocation (a line
/// per channel), so a NaN, a negative span or a finite one of 1e30 seconds must not reach it.
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::DelayTime;
/// use tutti_units::{SampleRate, Seconds};
///
/// let time = DelayTime::new(Seconds::new(0.004_1)).unwrap();
/// // 4.1 ms at 1 kHz is 4.1 frames, which a line of 5 holds.
/// assert_eq!(time.frames(SampleRate::new(1_000.0).unwrap()).get(), 5);
/// assert_eq!(DelayTime::new(Seconds::ZERO), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "finite, above zero and at most 10 seconds",
    valid = |raw| raw.get().is_finite() && raw.get() > 0.0 && raw.get() <= DelayTime::CAP.get()
))]
pub struct DelayTime(Seconds);

impl DelayTime {
    /// The longest time [`new`](Self::new) accepts: 10 s. A line of that length at 192 kHz is 1.92
    /// million frames of `f32`, so 16 channels hold 123 MB: the cap is what a capacity allocated at a
    /// device's rate can be.
    pub const CAP: Seconds = Seconds::new(10.0);

    /// The longest delay of a delay built without one: 2 s.
    pub const DEFAULT: Self = Self(Seconds::new(2.0));

    /// The frames of a line that holds it at `rate`: `ceil(time * rate)`, from the exact product,
    /// which is at least one for a time above zero. Saturated at [`DelayLine::MAX_CAPACITY`], over 87 s at
    /// 192 kHz: a rate no device has must not make an allocation that aborts.
    ///
    /// This is a ceiling that sizes a capacity, not a tuning: a time that is a loop length (a comb's
    /// 25 ms) can land one frame high, because the product of a time and a rate in `f64` can sit just
    /// above a whole number (0.3 s at 44.1 kHz is 13231). Take a loop length from the tuning in
    /// frames.
    #[must_use]
    pub fn frames(self, rate: SampleRate) -> NonZeroUsize {
        NonZeroUsize::new(
            self.0
                .to_samples_ceil(rate)
                .get()
                .min(DelayLine::<f32>::MAX_CAPACITY.get()),
        )
        .unwrap_or(NonZeroUsize::MIN)
    }
}

impl Default for DelayTime {
    fn default() -> Self {
        Self::DEFAULT
    }
}
