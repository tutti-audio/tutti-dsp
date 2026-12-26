use tutti_buffers::MAX_CHANNELS;
use tutti_units::Seconds;

/// Separate delay times for the channels after the first, in seconds.
///
/// Use it to make, say, the right channel of a stereo delay echo later than the left. The first
/// channel's time is always [`DelayControls::time`](crate::DelayControls::time). By default the
/// channels are [linked](Self::linked): all of them follow that one setting.
///
/// Build a list with [`TryFrom`], one time for each channel after the first, and give it to
/// [`DelayLayout::with_times`](crate::DelayLayout::with_times).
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
///
/// # Saving
///
/// With the `serde` feature the times are saved as `Linked`, or as `Each` with the list. Loading
/// goes through [`TryFrom`], so it refuses what `TryFrom` refuses.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "ChannelTimesForm", try_from = "ChannelTimesForm")
)]
pub struct ChannelTimes(Times);

/// What [`ChannelTimes`] holds: no time of its own when `linked`, or the first `count` of `times`,
/// the time of each channel past the first.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Times {
    linked: bool,
    count: usize,
    times: [Seconds; MAX_CHANNELS - 1],
}

/// The error returned when a [`ChannelTimes`] cannot be built from a list.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ChannelTimesError {
    /// A time is NaN, infinite or negative.
    #[error("the time of channel {channel} is {time:?}: it must be finite and not negative")]
    NotATime {
        /// The channel, counting the first channel as 0, so the first time in the list is channel
        /// 1.
        channel: usize,
        /// The value that was refused.
        time: Seconds,
    },
    /// The list is longer than [`MAX_CHANNELS`] minus 1.
    #[error("{count} channel times: at most {max} are supported past the first channel")]
    TooMany {
        /// The number of times given.
        count: usize,
        /// The longest list accepted.
        max: usize,
    },
}

impl ChannelTimes {
    /// Returns the setting where every channel follows the delay time.
    #[must_use]
    pub const fn linked() -> Self {
        Self(Times {
            linked: true,
            count: 0,
            times: [Seconds::ZERO; MAX_CHANNELS - 1],
        })
    }

    /// Returns `true` if every channel follows the delay time.
    #[must_use]
    pub const fn is_linked(&self) -> bool {
        self.0.linked
    }

    /// Returns the times of the second channel onward, or an empty slice when linked.
    #[must_use]
    pub fn fixed(&self) -> &[Seconds] {
        &self.0.times[..self.0.count]
    }
}

impl TryFrom<&[Seconds]> for ChannelTimes {
    type Error = ChannelTimesError;

    /// Builds the times of the second channel onward.
    ///
    /// # Errors
    ///
    /// - Returns [`ChannelTimesError::TooMany`] if there are more than `MAX_CHANNELS - 1` times.
    /// - Returns [`ChannelTimesError::NotATime`] if a time is NaN, infinite or negative.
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
        Ok(Self(Times {
            linked: false,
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

/// The saved form of [`ChannelTimes`]: the times as a list, not the fixed array.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "ChannelTimes")]
enum ChannelTimesForm {
    Linked,
    Each(alloc::vec::Vec<Seconds>),
}

#[cfg(feature = "serde")]
impl From<ChannelTimes> for ChannelTimesForm {
    fn from(times: ChannelTimes) -> Self {
        if times.is_linked() {
            Self::Linked
        } else {
            Self::Each(times.fixed().to_vec())
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<ChannelTimesForm> for ChannelTimes {
    type Error = ChannelTimesError;

    fn try_from(form: ChannelTimesForm) -> Result<Self, ChannelTimesError> {
        match form {
            ChannelTimesForm::Linked => Ok(Self::linked()),
            ChannelTimesForm::Each(times) => Self::try_from(times.as_slice()),
        }
    }
}
