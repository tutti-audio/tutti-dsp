use tutti_buffers::ChannelCount;
use tutti_music::NoteDuration;
use tutti_units::{Db, Feedback, SampleRate, Seconds, Tail};

use crate::ring_out::echo_train_to_input_limited;
use crate::{
    ChannelTimes, DelaySync, DelayTime, FeedbackRouting, FeedbackRoutingError, InterpolationMode,
    NoteTimes,
};

/// The most a delay time may change in one frame: 1/8 of a frame of delay per frame.
///
/// A delay that changes while it is read also changes the pitch of what it reads (the Doppler
/// effect; J. O. Smith, *Physical Audio Signal Processing*, "Doppler Effect"). If the delay grows
/// by `s` frames per frame, the line is read at `1 - s` frames per frame, so the pitch falls to
/// `1 - s` of itself; if it shrinks, the pitch rises to `1 + s` of itself. At 1/8 the pitch moves by
/// 12.5%, a little over two semitones (down 2.3, up 2.0), however far the time moves: a jump of
/// 0.5 s at 48 kHz takes 192,000 frames (4 s).
///
/// The value is a plain number of frames per frame, so it has no unit type. It is the rate of a
/// [`Steps::Rate`](tutti_dsp_interpolation::Steps::Rate).
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::DELAY_SLEW;
///
/// // The read pointer advances `1 - s` frames per frame while the delay grows by `s`.
/// let down = 12.0 * (1.0 - DELAY_SLEW).log2();
/// let up = 12.0 * (1.0 + DELAY_SLEW).log2();
/// assert!((down + 2.31).abs() < 0.01 && (up - 2.04).abs() < 0.01);
/// // A jump of 0.5 s at 48 kHz is 24,000 frames of delay, which takes 192,000 frames at this rate.
/// assert_eq!(24_000.0 / DELAY_SLEW, 192_000.0);
/// ```
pub const DELAY_SLEW: f64 = 0.125;

/// The settings a [`Delay`](crate::Delay) is told while it runs: time, feedback and cross-feedback.
///
/// With the `serde` feature the controls save as their four fields. Each field is checked when the
/// controls are applied, so a read refuses only what a field's own type refuses.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DelayControls {
    /// Whether the times are the seconds below or the layout's notes at the tempo. A switch moves
    /// each channel's time to the other source's at no more than [`DELAY_SLEW`], and the lines keep
    /// what they hold.
    pub sync: DelaySync,
    /// The delay of channel 0, and of every channel that follows it
    /// ([`ChannelTimes::linked`]): clamped into `0..=max_delay`, and a time that is not finite is no
    /// delay. Not in use while [`Synced`](DelaySync::Synced), and kept: a switch back to
    /// [`Free`](DelaySync::Free) aims at it.
    pub time: Seconds,
    /// How much of a channel's own delayed tap recirculates into its line. Bounded, with the
    /// cross-feedback, as a pair ([`stable_pair`](crate::stable_pair)), so the loop gain stays under
    /// [`Feedback::MAX_STABLE`].
    pub feedback: Feedback,
    /// How much of the routed taps ([`FeedbackRouting`]) recirculates: a stereo ping-pong's
    /// cross-feed. Inert on a delay with no routing.
    pub cross_feedback: Feedback,
}

impl DelayControls {
    /// Free-running (not tempo-synced), zero delay, no feedback and no cross-feedback.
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

/// Why a [`DelayLayout`] refused a setting.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum DelayLayoutError {
    /// The routing does not fit the width.
    #[error(transparent)]
    Routing(#[from] FeedbackRoutingError),
    /// Not one time for each channel past the first.
    #[error("{got} channel times on a {width}-channel delay, which takes {expected}")]
    TimesLength {
        /// The channels of the delay.
        width: usize,
        /// The times it takes.
        expected: usize,
        /// The times given.
        got: usize,
    },
    /// A time past the longest delay.
    #[error("the time of channel {channel} is {time:?}, past the longest delay {max:?}")]
    TimePast {
        /// The channel, counted from 1.
        channel: usize,
        /// The time.
        time: Seconds,
        /// The longest delay.
        max: Seconds,
    },
    /// Not one note for each channel.
    #[error("{got} note times on a {width}-channel delay")]
    NotesLength {
        /// The channels of the delay.
        width: usize,
        /// The notes given.
        got: usize,
    },
}

/// What a [`Delay`](crate::Delay) is built to: `width` channels, each a line of up to a
/// [`DelayTime`], read with an [`InterpolationMode`], recirculating through its own tap and, with a
/// [`FeedbackRouting`], the others', with the times its channels hold in seconds
/// ([`ChannelTimes`]) and the notes they hold at a tempo ([`NoteTimes`]); [`DelaySync`] says which
/// a running delay reads.
///
/// The longest delay, the interpolation, the routing, the channel times and the notes are
/// construction constants, not controls: the longest delay sizes the lines and the others are a
/// build-time choice. A stereo delay is routed by [`FeedbackRouting::swap`] (a ping-pong) and any
/// other width by [`FeedbackRouting::none`], until [`with_routing`](Self::with_routing) says otherwise.
///
/// # Examples
///
/// ```
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_delay_line::{ChannelTimes, DelayLayout, DelayTime, InterpolationMode};
/// use tutti_units::Seconds;
///
/// // A stereo delay of up to 4 s, its right channel at 0.75 s while the left follows the control.
/// let layout = DelayLayout::new(ChannelCount::STEREO, DelayTime::new(Seconds::new(4.0)).unwrap())
///     .with_interpolation(InterpolationMode::CubicHermite)
///     .with_times(ChannelTimes::try_from(&[Seconds::new(0.75)][..]).unwrap())
///     .unwrap();
/// assert_eq!(layout.width(), ChannelCount::STEREO);
/// ```
///
/// With the `serde` feature a layout saves as its six values and is read back through the builder:
/// [`new`](Self::new), then [`with_routing`](Self::with_routing), [`with_times`](Self::with_times)
/// and [`with_notes`](Self::with_notes), so a routing of another width, a time past the longest
/// delay and a list of notes of the wrong length are refused with the builder's error.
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
    /// A delay of `width` channels holding up to `max_delay`, reading with the default
    /// [`InterpolationMode`], its channels linked in seconds, a quarter note each when synced, and
    /// routed by the default for its width.
    #[must_use]
    pub fn new(width: ChannelCount, max_delay: DelayTime) -> Self {
        Self {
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
        }
    }

    /// The delay reading with `interpolation`.
    #[must_use]
    pub const fn with_interpolation(mut self, interpolation: InterpolationMode) -> Self {
        self.interpolation = interpolation;
        self
    }

    /// The delay routed by `routing`.
    ///
    /// # Errors
    ///
    /// [`FeedbackRoutingError::Width`] when the routing is for another width.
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

    /// The delay with the channels past the first at `times`, in seconds, while it is
    /// [`Free`](DelaySync::Free).
    ///
    /// # Errors
    ///
    /// [`DelayLayoutError::TimesLength`] unless the times are [linked](ChannelTimes::linked) or have
    /// one time for each channel past the first, and [`DelayLayoutError::TimePast`] for a time past
    /// the longest delay.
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

    /// The delay with each channel at its note of `notes` at the tempo, while it is
    /// [`Synced`](DelaySync::Synced). A note longer than the delay holds at the tempo is read as the
    /// longest delay.
    ///
    /// # Errors
    ///
    /// [`DelayLayoutError::NotesLength`] unless the notes are [linked](NoteTimes::linked) or one for
    /// each channel.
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

    /// Returns the longest delay a line holds.
    #[must_use]
    pub const fn max_delay(&self) -> DelayTime {
        self.max_delay
    }

    /// Returns how the line is read between frames.
    #[must_use]
    pub const fn interpolation(&self) -> InterpolationMode {
        self.interpolation
    }

    /// Returns the routing of the channels' feedback.
    #[must_use]
    pub const fn routing(&self) -> &FeedbackRouting {
        &self.routing
    }

    /// Returns the times of the channels past the first, in seconds: what a delay reads while
    /// [`Free`](DelaySync::Free).
    #[must_use]
    pub const fn times(&self) -> &ChannelTimes {
        &self.times
    }

    /// Returns the channels' notes: what a delay reads while [`Synced`](DelaySync::Synced).
    #[must_use]
    pub const fn notes(&self) -> &NoteTimes {
        &self.notes
    }

    /// Returns the longest ring-out this delay can have at `rate`, whatever the controls and the
    /// signals: feedback at its highest stable value ([`Feedback::MAX_STABLE`]) through the longest
    /// line, its time moving. [`Delay::tail`](crate::Delay::tail) to the same `floor` is never
    /// longer. Use it to size a buffer or to report a worst case before the controls are known.
    ///
    /// It is finite for every read ([`echo_train_to_input_limited`]), and long: a read with
    /// negative weights (cubic, or Lagrange of order 2 or more) counts 1288 frames past the line a
    /// pass and four times the passes of a linear read.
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
        Self::new(form.width, form.max_delay)
            .with_interpolation(form.interpolation)
            .with_routing(form.routing)?
            .with_times(form.times)?
            .with_notes(form.notes)
    }
}

#[cfg(test)]
mod tests;
