//! [`DelayLayout`]: what a delay is built to, and [`DelayControls`], what it is told.

use tutti_buffers::ChannelCount;
use tutti_music::NoteDuration;
use tutti_units::{Feedback, SampleRate, Seconds, Tail};

use crate::ring_out::echo_train;
use crate::{
    ChannelTimes, ChannelTimesError, DelaySync, DelayTime, FeedbackRouting, FeedbackRoutingError,
    InterpolationMode, NoteTimes, NoteTimesError,
};

/// The farthest a delay time moves in one frame: 1/8 of a frame of delay per frame.
///
/// A moving delay is a pitch shift (Julius O. Smith, *Physical Audio Signal Processing*, "Doppler
/// Effect"): a delay that grows by `s` frames per frame lowers the pitch by the factor `1 / (1 +
/// s)`, so the ramp's speed bounds the bend, and a time that jumps is a pitch bend as long as the
/// jump is far. At 1/8 the bend is at most 12.5%, about 2 semitones (`12 log2(1.125) = 2.04`),
/// however far the time moves: a jump of 0.5 s at 48 kHz ramps for 192,000 frames (4 s).
///
/// A plain number, frames of delay per frame, so no unit: a span of frames is not a rate, and none
/// of the units covers a dimensionless slope. It is the rate of a
/// [`Steps::Rate`](tutti_dsp_interpolation::Steps::Rate).
pub const DELAY_SLEW: f64 = 0.125;

/// The controls of a [`Delay`](crate::Delay).
#[derive(Clone, Copy, Debug, PartialEq)]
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
    /// cross-feedback, as a pair ([`Feedback::stable_pair`]), so the loop gain stays under
    /// [`Feedback::MAX_STABLE`].
    pub feedback: Feedback,
    /// How much of the routed taps ([`FeedbackRouting`]) recirculates: a stereo ping-pong's
    /// cross-feed. Inert on a delay with no routing.
    pub cross_feedback: Feedback,
}

impl DelayControls {
    /// No delay, no recirculation.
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

/// A refused [`DelayLayout`] setting.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum DelayLayoutError {
    /// The routing does not fit the width.
    #[error(transparent)]
    Routing(#[from] FeedbackRoutingError),
    /// The channel times do not fit the width or the longest delay.
    #[error(transparent)]
    Times(#[from] ChannelTimesError),
    /// The note times do not fit the width.
    #[error(transparent)]
    Notes(#[from] NoteTimesError),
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
#[derive(Clone, Copy, Debug, PartialEq)]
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
            notes: NoteTimes::all(NoteDuration::QUARTER),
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
    /// [`ChannelTimesError::Length`] unless the times are [linked](ChannelTimes::linked) or have one
    /// time for each channel past the first, and [`ChannelTimesError::Past`] for a time past the
    /// longest delay.
    pub fn with_times(mut self, times: ChannelTimes) -> Result<Self, DelayLayoutError> {
        let expected = self.width.count().saturating_sub(1);
        if !times.is_linked() && times.fixed().len() != expected {
            return Err(ChannelTimesError::Length {
                width: self.width.count(),
                expected,
                got: times.fixed().len(),
            }
            .into());
        }
        let max = self.max_delay.get();
        if let Some(i) = times.fixed().iter().position(|t| t.get() > max.get()) {
            return Err(ChannelTimesError::Past {
                channel: i + 1,
                time: times.fixed()[i],
                max,
            }
            .into());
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
    /// [`NoteTimesError::Length`] unless the notes are [for all](NoteTimes::all) or one for each
    /// channel.
    pub fn with_notes(mut self, notes: NoteTimes) -> Result<Self, DelayLayoutError> {
        if !notes.is_linked() && notes.notes().len() != self.width.count() {
            return Err(NoteTimesError::Length {
                width: self.width.count(),
                got: notes.notes().len(),
            }
            .into());
        }
        self.notes = notes;
        Ok(self)
    }

    /// The channels.
    #[must_use]
    pub const fn width(&self) -> ChannelCount {
        self.width
    }

    /// The longest delay a line holds.
    #[must_use]
    pub const fn max_delay(&self) -> DelayTime {
        self.max_delay
    }

    /// How a delayed position is read.
    #[must_use]
    pub const fn interpolation(&self) -> InterpolationMode {
        self.interpolation
    }

    /// How the channels recirculate into each other.
    #[must_use]
    pub const fn routing(&self) -> &FeedbackRouting {
        &self.routing
    }

    /// The times of the channels past the first, in seconds: what a delay reads while
    /// [`Free`](DelaySync::Free).
    #[must_use]
    pub const fn times(&self) -> &ChannelTimes {
        &self.times
    }

    /// The channels' notes: what a delay reads while [`Synced`](DelaySync::Synced).
    #[must_use]
    pub const fn notes(&self) -> &NoteTimes {
        &self.notes
    }

    /// The most the delay rings after its input stops at `rate`, over every control: the loop at the
    /// greatest stable gain ([`Feedback::MAX_STABLE`]) through the longest line.
    /// [`Delay::tail`](crate::Delay::tail) is at most this: it is the ceiling a node declares before
    /// any control is known.
    #[must_use]
    pub fn tail(&self, rate: SampleRate) -> Tail {
        let frames = self.max_delay.frames(rate).get();
        Tail::Finite(echo_train(
            frames + self.interpolation.spread(),
            Feedback::MAX_STABLE.get(),
        ))
    }
}

#[cfg(test)]
mod tests;
