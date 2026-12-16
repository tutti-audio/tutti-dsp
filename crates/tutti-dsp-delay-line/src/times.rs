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
pub struct ChannelTimes(Times);

/// What [`ChannelTimes`] holds: no time of its own, or a time for each channel past the first.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Times {
    Linked,
    Each {
        count: usize,
        times: [Seconds; MAX_CHANNELS - 1],
    },
}

/// Why a [`ChannelTimes`] could not be built.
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
    /// More times than [`MAX_CHANNELS`] less the first channel.
    #[error("{count} channel times: at most {max} are supported past the first channel")]
    TooMany {
        /// The times given.
        count: usize,
        /// The most there are room for.
        max: usize,
    },
}

impl ChannelTimes {
    /// Returns the times of a delay whose every channel follows the control.
    #[must_use]
    pub const fn linked() -> Self {
        Self(Times::Linked)
    }

    /// Returns whether every channel follows the control.
    #[must_use]
    pub const fn is_linked(&self) -> bool {
        matches!(self.0, Times::Linked)
    }

    /// Returns the times of channels 1 and up, empty when linked.
    #[must_use]
    pub fn fixed(&self) -> &[Seconds] {
        match &self.0 {
            Times::Linked => &[],
            Times::Each { count, times } => &times[..*count],
        }
    }
}

impl TryFrom<&[Seconds]> for ChannelTimes {
    type Error = ChannelTimesError;

    /// Builds the times of channels 1 and up, each finite and not negative.
    ///
    /// # Errors
    ///
    /// [`ChannelTimesError::TooMany`] for more than `MAX_CHANNELS - 1` times, and
    /// [`ChannelTimesError::NotATime`] for a time that is NaN, infinite or negative.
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
        Ok(Self(Times::Each {
            count: times.len(),
            times: all,
        }))
    }
}

impl Default for ChannelTimes {
    fn default() -> Self {
        Self::linked()
    }
}
