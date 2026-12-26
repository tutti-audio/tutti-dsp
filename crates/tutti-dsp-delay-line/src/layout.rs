use tutti_buffers::{ChannelCount, MAX_CHANNELS};
use tutti_music::NoteDuration;
use tutti_units::{Db, Feedback, SampleRate, Seconds, Tail};

use crate::ring_out::echo_train_to_input_limited;
use crate::{
    ChannelTimes, DelaySync, DelayTime, FeedbackRouting, FeedbackRoutingError, InterpolationMode,
    NoteTimes,
};

/// The fastest a delay time may change: 1/8 of a frame of delay per frame.
///
/// Changing a delay while it plays changes the pitch of the echoes (the Doppler effect). If the
/// delay grows by `s` frames per frame, the pitch drops to `1 - s` of itself. Shrinking raises it
/// to `1 + s`.
///
/// At 1/8 the pitch moves by at most 12.5%, a little over two semitones (2.3 down, 2.0 up), however
/// far the time jumps. A jump of 0.5 s at 48 kHz therefore takes 4 s.
///
/// It is the rate of a [`Steps::Rate`](tutti_dsp_interpolation::Steps::Rate), a plain number.
///
/// See Julius O. Smith, *Physical Audio Signal Processing*, "Doppler Effect".
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::DELAY_SLEW;
///
/// // The line is read at `1 - s` frames per frame while the delay grows by `s`.
/// let down = 12.0 * (1.0 - DELAY_SLEW).log2();
/// let up = 12.0 * (1.0 + DELAY_SLEW).log2();
/// assert!((down + 2.31).abs() < 0.01 && (up - 2.04).abs() < 0.01);
/// // A jump of 0.5 s at 48 kHz is 24,000 frames of delay.
/// assert_eq!(24_000.0 / DELAY_SLEW, 192_000.0);
/// ```
pub const DELAY_SLEW: f64 = 0.125;

/// The settings of a [`Delay`](crate::Delay) that can change while it plays.
///
/// Pass it to [`Delay::retarget`](crate::Delay::retarget). The default is free-running (not
/// synced to a tempo), with a time of 0 and no feedback, so set at least the time:
///
/// ```
/// use tutti_dsp_delay_line::DelayControls;
/// use tutti_units::{Feedback, Seconds};
///
/// let controls = DelayControls {
///     time: Seconds::new(0.25),
///     feedback: Feedback::new(0.4).unwrap(),
///     ..DelayControls::DEFAULT
/// };
/// assert_eq!(controls.cross_feedback, Feedback::NEUTRAL);
/// ```
///
/// With the `serde` feature it is saved as its four fields. Loading checks each field's type only;
/// a time out of range is clamped when the settings are applied.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DelayControls {
    /// Whether the time is [`time`](Self::time) in seconds, or the layout's notes at the tempo.
    ///
    /// Switching glides each channel's time to the new one and keeps the echoes.
    pub sync: DelaySync,
    /// The delay time of the first channel, and of every channel
    /// [linked](ChannelTimes::linked) to it.
    ///
    /// It is clamped to between 0 and the longest delay, and a NaN or infinity means 0. It is not
    /// used while [`Synced`](DelaySync::Synced), but it is remembered for when you switch back.
    pub time: Seconds,
    /// How much of a channel's own echo goes back into it.
    ///
    /// With the cross-feedback it is scaled so that the two sum to at most
    /// [`Feedback::MAX_STABLE`] (see [`stable_pair`](crate::stable_pair)).
    pub feedback: Feedback,
    /// How much of the other channels' echoes goes into a channel, as the [`FeedbackRouting`]
    /// directs.
    ///
    /// This makes a ping-pong bounce. It does nothing if the routing feeds no channel into another.
    pub cross_feedback: Feedback,
}

impl DelayControls {
    /// Free-running (not synced to a tempo), a time of 0, no feedback and no cross-feedback.
    pub const DEFAULT: Self = Self {
        sync: DelaySync::Free,
        time: Seconds::ZERO,
        feedback: Feedback::NEUTRAL,
        cross_feedback: Feedback::NEUTRAL,
    };
}

impl Default for DelayControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The error returned when a [`DelayLayout`] refuses a setting.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum DelayLayoutError {
    /// The delay would have more than [`MAX_CHANNELS`] channels.
    #[error("a delay has at most {MAX_CHANNELS} channels, not {width}")]
    Width {
        /// The number of channels asked for.
        width: usize,
    },
    /// The routing was made for a different number of channels.
    #[error(transparent)]
    Routing(#[from] FeedbackRoutingError),
    /// The list of channel times does not have one entry for each channel after the first.
    #[error("{got} channel times on a {width}-channel delay, which takes {expected}")]
    TimesLength {
        /// The number of channels of the delay.
        width: usize,
        /// The number of times it takes.
        expected: usize,
        /// The number of times given.
        got: usize,
    },
    /// A channel time is longer than the longest delay.
    #[error("the time of channel {channel} is {time:?}, past the longest delay {max:?}")]
    TimePast {
        /// The channel, counting the first channel as 0.
        channel: usize,
        /// The time that was refused.
        time: Seconds,
        /// The longest delay of the layout.
        max: Seconds,
    },
    /// The list of notes does not have one entry for each channel.
    #[error("{got} note times on a {width}-channel delay")]
    NotesLength {
        /// The number of channels of the delay.
        width: usize,
        /// The number of notes given.
        got: usize,
    },
}

/// The choices made once when a [`Delay`](crate::Delay) is built.
///
/// These are the number of channels, the longest delay time, how to read between frames, how
/// channels feed each other, and each channel's own time or note. What changes while playing is in
/// [`DelayControls`].
///
/// Start with [`new`](Self::new) and change what you need with the `with_` methods.
///
/// A stereo layout is a ping-pong ([`FeedbackRouting::swap`]) unless you say otherwise. Any other
/// width starts with no channel feeding another ([`FeedbackRouting::none`]).
///
/// The routing is heard only with some [`cross_feedback`](DelayControls::cross_feedback).
///
/// # Examples
///
/// A stereo delay of up to 4 s whose right channel stays at 0.75 s, while the left follows the
/// time setting:
///
/// ```
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_delay_line::{ChannelTimes, DelayLayout, DelayTime, InterpolationMode};
/// use tutti_units::Seconds;
///
/// let longest = DelayTime::new(Seconds::new(4.0)).unwrap();
/// let layout = DelayLayout::new(ChannelCount::STEREO, longest).unwrap()
///     .with_interpolation(InterpolationMode::CubicHermite)
///     .with_times(ChannelTimes::try_from(&[Seconds::new(0.75)][..]).unwrap())
///     .unwrap();
/// assert_eq!(layout.width(), ChannelCount::STEREO);
/// ```
///
/// # Saving
///
/// With the `serde` feature a layout is saved as its six values. Loading goes through the same
/// `with_` methods, so it returns their errors.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "DelayLayoutForm", try_from = "DelayLayoutForm")
)]
pub struct DelayLayout {
    width: ChannelCount,
    max_delay: DelayTime,
    interpolation: InterpolationMode,
    routing: FeedbackRouting,
    times: ChannelTimes,
    notes: NoteTimes,
}

impl DelayLayout {
    /// Creates a layout of `width` channels that can delay by up to `max_delay`.
    ///
    /// It reads with the default [`InterpolationMode`]. All channels are linked, both in seconds
    /// and, when synced, at a quarter note. Two channels are routed as a ping-pong, and other
    /// widths not at all.
    ///
    /// # Errors
    ///
    /// Returns [`DelayLayoutError::Width`] if `width` is more than 64
    /// ([`MAX_CHANNELS`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::{DelayLayout, DelayLayoutError, DelayTime};
    ///
    /// assert!(DelayLayout::new(ChannelCount::from_count(64), DelayTime::DEFAULT).is_ok());
    /// assert_eq!(
    ///     DelayLayout::new(ChannelCount::from_count(65), DelayTime::DEFAULT),
    ///     Err(DelayLayoutError::Width { width: 65 })
    /// );
    /// ```
    pub fn new(width: ChannelCount, max_delay: DelayTime) -> Result<Self, DelayLayoutError> {
        if width.count() > MAX_CHANNELS {
            return Err(DelayLayoutError::Width {
                width: width.count(),
            });
        }
        Ok(Self {
            width,
            max_delay,
            interpolation: InterpolationMode::default(),
            routing: if width == ChannelCount::STEREO {
                FeedbackRouting::swap()
            } else {
                FeedbackRouting::none(width)
            },
            times: ChannelTimes::linked(),
            notes: NoteTimes::linked(NoteDuration::QUARTER),
        })
    }

    /// Sets how the delay lines are read between frames.
    ///
    /// See [`DelayLayout`](Self#examples) for an example.
    #[must_use]
    pub const fn with_interpolation(mut self, interpolation: InterpolationMode) -> Self {
        self.interpolation = interpolation;
        self
    }

    /// Sets which channels' echoes feed which.
    ///
    /// # Errors
    ///
    /// Returns [`DelayLayoutError::Routing`], holding [`FeedbackRoutingError::Width`], if the
    /// routing is for a different number of channels.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::{DelayLayout, DelayTime, FeedbackRouting};
    ///
    /// let mono = DelayLayout::new(ChannelCount::MONO, DelayTime::DEFAULT).unwrap();
    /// assert!(mono.with_routing(FeedbackRouting::swap()).is_err());
    ///
    /// let stereo = DelayLayout::new(ChannelCount::STEREO, DelayTime::DEFAULT).unwrap();
    /// assert!(stereo.with_routing(FeedbackRouting::swap()).is_ok());
    /// ```
    pub fn with_routing(mut self, routing: FeedbackRouting) -> Result<Self, DelayLayoutError> {
        if routing.width() != self.width {
            return Err(FeedbackRoutingError::Width {
                routing: routing.width().count(),
                delay: self.width.count(),
            }
            .into());
        }
        self.routing = routing;
        Ok(self)
    }

    /// Sets the delay times of the channels after the first, used while the delay is
    /// [`Free`](DelaySync::Free).
    ///
    /// # Errors
    ///
    /// - Returns [`DelayLayoutError::TimesLength`] if the times are not
    ///   [linked](ChannelTimes::linked) and are not one for each channel after the first.
    /// - Returns [`DelayLayoutError::TimePast`] if a time is longer than the longest delay.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::{ChannelTimes, DelayLayout, DelayTime};
    /// use tutti_units::Seconds;
    ///
    /// let stereo = DelayLayout::new(ChannelCount::STEREO, DelayTime::DEFAULT).unwrap();
    /// let right = ChannelTimes::try_from(&[Seconds::new(0.75)][..]).unwrap();
    /// assert!(stereo.with_times(right).is_ok());
    ///
    /// // A mono delay has no channel after the first.
    /// let mono = DelayLayout::new(ChannelCount::MONO, DelayTime::DEFAULT).unwrap();
    /// assert!(mono.with_times(right).is_err());
    /// ```
    pub fn with_times(mut self, times: ChannelTimes) -> Result<Self, DelayLayoutError> {
        let expected = self.width.count().saturating_sub(1);
        if !times.is_linked() && times.fixed().len() != expected {
            return Err(DelayLayoutError::TimesLength {
                width: self.width.count(),
                expected,
                got: times.fixed().len(),
            });
        }
        let max = self.max_delay.get();
        if let Some(i) = times.fixed().iter().position(|t| t.get() > max.get()) {
            return Err(DelayLayoutError::TimePast {
                channel: i + 1,
                time: times.fixed()[i],
                max,
            });
        }
        self.times = times;
        Ok(self)
    }

    /// Sets each channel's note, used while the delay is [`Synced`](DelaySync::Synced).
    ///
    /// A note that lasts longer than the longest delay at the current tempo is treated as the
    /// longest delay.
    ///
    /// # Errors
    ///
    /// Returns [`DelayLayoutError::NotesLength`] if the notes are not [linked](NoteTimes::linked)
    /// and are not one for each channel.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::{DelayLayout, DelayTime, NoteTimes};
    /// use tutti_music::NoteDuration;
    ///
    /// let stereo = DelayLayout::new(ChannelCount::STEREO, DelayTime::DEFAULT).unwrap();
    /// let quarters = NoteTimes::linked(NoteDuration::QUARTER);
    /// assert!(stereo.with_notes(quarters).is_ok());
    /// ```
    pub fn with_notes(mut self, notes: NoteTimes) -> Result<Self, DelayLayoutError> {
        if !notes.is_linked() && notes.notes().len() != self.width.count() {
            return Err(DelayLayoutError::NotesLength {
                width: self.width.count(),
                got: notes.notes().len(),
            });
        }
        self.notes = notes;
        Ok(self)
    }

    /// Returns the number of channels.
    #[must_use]
    pub const fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns the longest delay.
    #[must_use]
    pub const fn max_delay(&self) -> DelayTime {
        self.max_delay
    }

    /// Returns how the delay lines are read between frames.
    #[must_use]
    pub const fn interpolation(&self) -> InterpolationMode {
        self.interpolation
    }

    /// Returns which channels feed which.
    #[must_use]
    pub const fn routing(&self) -> &FeedbackRouting {
        &self.routing
    }

    /// Returns the times of the channels after the first, used while [`Free`](DelaySync::Free).
    #[must_use]
    pub const fn times(&self) -> &ChannelTimes {
        &self.times
    }

    /// Returns each channel's note, used while [`Synced`](DelaySync::Synced).
    #[must_use]
    pub const fn notes(&self) -> &NoteTimes {
        &self.notes
    }

    /// Returns the longest tail any [`Delay`](crate::Delay) with this layout can have at `rate`.
    ///
    /// The *tail* is how long it keeps sounding after the input stops, until it is `floor` below
    /// the input's peak. [`Delay::tail`](crate::Delay::tail) at the same `floor` is never longer.
    ///
    /// Use it to size a buffer or to report a bound before the settings are known. It assumes
    /// feedback at [`Feedback::MAX_STABLE`], the longest delay and a moving time.
    ///
    /// It is always finite, but long. With cubic or Lagrange order 2 and up, each pass counts 1288
    /// extra frames and four times as many passes are needed: see [`echo_train_to_input_limited`].
    ///
    /// # Examples
    ///
    /// At a feedback of 0.99, the echoes after pass 1146 add up to less than -60 dB:
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::{DelayLayout, DelayTime};
    /// use tutti_units::{Db, SampleRate, Samples, Seconds, Tail};
    ///
    /// let longest = DelayTime::new(Seconds::new(1.0)).unwrap();
    /// let layout = DelayLayout::new(ChannelCount::MONO, longest).unwrap();
    /// let tail = layout.tail(SampleRate::new(1_000.0).unwrap(), Db::new(-60.0));
    /// assert_eq!(tail, Tail::Finite(Samples::new(1147 * 1002)));
    /// ```
    #[must_use]
    pub fn tail(&self, rate: SampleRate, floor: Db) -> Tail {
        let frames = self.max_delay.frames(rate).get();
        echo_train_to_input_limited(
            (frames + self.interpolation.spread()) as f64,
            2,
            self.interpolation.taps(),
            Feedback::MAX_STABLE.get(),
            true,
            floor,
        )
    }
}

/// The saved form of [`DelayLayout`]: its six values.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "DelayLayout")]
struct DelayLayoutForm {
    width: ChannelCount,
    max_delay: DelayTime,
    interpolation: InterpolationMode,
    routing: FeedbackRouting,
    times: ChannelTimes,
    notes: NoteTimes,
}

#[cfg(feature = "serde")]
impl From<DelayLayout> for DelayLayoutForm {
    fn from(layout: DelayLayout) -> Self {
        Self {
            width: layout.width,
            max_delay: layout.max_delay,
            interpolation: layout.interpolation,
            routing: layout.routing,
            times: layout.times,
            notes: layout.notes,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<DelayLayoutForm> for DelayLayout {
    type Error = DelayLayoutError;

    fn try_from(form: DelayLayoutForm) -> Result<Self, DelayLayoutError> {
        Self::new(form.width, form.max_delay)?
            .with_interpolation(form.interpolation)
            .with_routing(form.routing)?
            .with_times(form.times)?
            .with_notes(form.notes)
    }
}

#[cfg(test)]
mod tests;
