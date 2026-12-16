//! [`ChannelTimes`]: the delay times of the channels past the first.

use tutti_buffers::MAX_CHANNELS;
use tutti_units::Seconds;

/// The delay times of the channels past the first, in seconds: a stereo delay's right channel
/// longer than its left, say. Channel 0's time is the control's.
///
/// By default the channels are [linked](Self::linked): every channel follows the control.
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::ChannelTimes;
/// use tutti_units::Seconds;
///
/// let right = ChannelTimes::try_from(&[Seconds::new(0.75)][..]).unwrap();
/// assert_eq!(right.fixed(), &[Seconds::new(0.75)]);
/// assert!(ChannelTimes::linked().is_linked());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelTimes {
    count: usize,
    times: [Seconds; MAX_CHANNELS - 1],
    linked: bool,
}

/// A refused [`ChannelTimes`], or [`ChannelTimes`] a [`DelayLayout`](crate::DelayLayout) refuses.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ChannelTimesError {
    /// A time is NaN, infinite or negative.
    #[error("the time of channel {channel} is {time:?}: it must be finite and not negative")]
    NotATime {
        /// The channel, counted from 1.
        channel: usize,
        /// The time.
        time: Seconds,
    },
    /// More times than a bus has channels past the first.
    #[error("{count} channel times: a bus has at most {max} past the first")]
    TooMany {
        /// The times given.
        count: usize,
        /// The most there are room for.
        max: usize,
    },
    /// Not one time for each channel past the first.
    #[error("{got} channel times on a {width}-channel delay, which takes {expected}")]
    Length {
        /// The channels of the delay.
        width: usize,
        /// The times it takes.
        expected: usize,
        /// The times given.
        got: usize,
    },
    /// A time past the longest delay.
    #[error("the time of channel {channel} is {time:?}, past the longest delay {max:?}")]
    Past {
        /// The channel, counted from 1.
        channel: usize,
        /// The time.
        time: Seconds,
        /// The longest delay.
        max: Seconds,
    },
}

impl ChannelTimes {
    /// Every channel follows the control.
    #[must_use]
    pub const fn linked() -> Self {
        Self {
            count: 0,
            times: [Seconds::ZERO; MAX_CHANNELS - 1],
            linked: true,
        }
    }

    /// Whether every channel follows the control.
    #[must_use]
    pub const fn is_linked(&self) -> bool {
        self.linked
    }

    /// The times of channels 1 and up, empty when linked.
    #[must_use]
    pub fn fixed(&self) -> &[Seconds] {
        &self.times[..self.count]
    }
}

impl TryFrom<&[Seconds]> for ChannelTimes {
    type Error = ChannelTimesError;

    /// The times of channels 1 and up, each finite and not negative.
    fn try_from(times: &[Seconds]) -> Result<Self, ChannelTimesError> {
        if times.len() > MAX_CHANNELS - 1 {
            return Err(ChannelTimesError::TooMany {
                count: times.len(),
                max: MAX_CHANNELS - 1,
            });
        }
        let mut all = [Seconds::ZERO; MAX_CHANNELS - 1];
        for (i, &t) in times.iter().enumerate() {
            if !(t.get().is_finite() && t.get() >= 0.0) {
                return Err(ChannelTimesError::NotATime {
                    channel: i + 1,
                    time: t,
                });
            }
            all[i] = t;
        }
        Ok(Self {
            count: times.len(),
            times: all,
            linked: false,
        })
    }
}

impl Default for ChannelTimes {
    fn default() -> Self {
        Self::linked()
    }
}
