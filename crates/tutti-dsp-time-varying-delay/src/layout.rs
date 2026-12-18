use core::num::NonZeroUsize;

use tutti_buffers::ChannelCount;
use tutti_dsp_delay_line::{DelayTime, InterpolationMode};
use tutti_units::{Hz, Phase, SampleRate, Samples};

use crate::SweepRange;

/// Why a [`PhaserLayout`] cannot be made.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PhaserLayoutError {
    /// The top of the range is above [`SweepRange::ceiling`] of the rate the phaser is built at.
    #[error("the sweep top {max:?} is above the ceiling {ceiling:?} of the rate")]
    TooHigh {
        /// The refused top.
        max: Hz,
        /// The highest top the rate allows.
        ceiling: Hz,
    },
}

/// What a [`ModulatedDelay`](crate::ModulatedDelay) is built to: `width` channels at `sample_rate`,
/// each a line of up to `longest`, a feedback that takes `steps` frames to reach a new value
/// (the number of frames of the ramp from the old feedback to the new one), and
/// optionally the `spread` of the channels' LFOs and the read's [`InterpolationMode`].
///
/// These are construction constants, not controls: the longest delay sizes the lines, and the rest
/// is a build-time choice. A control is a [`Sweep`](crate::Sweep).
///
/// A layout is a struct of build values, as the delay line's
/// [`DelayLayout`](tutti_dsp_delay_line::DelayLayout) is, so a build parameter added later is a
/// method and not a new argument.
///
/// # Examples
///
/// ```
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_delay_line::{DelayTime, InterpolationMode};
/// use tutti_dsp_time_varying_delay::ModulatedDelayLayout;
/// use tutti_units::{Phase, SampleRate, Samples, Seconds};
///
/// // A stereo chorus whose channels are a quarter cycle apart, read cubically.
/// let layout = ModulatedDelayLayout::new(
///     ChannelCount::STEREO,
///     SampleRate::HZ_48000,
///     DelayTime::new(Seconds::new(0.05)).unwrap(),
///     Samples::new(240),
/// )
/// .with_spread(Phase::new(0.25).unwrap())
/// .with_interpolation(InterpolationMode::CubicHermite);
/// assert_eq!(layout.width(), ChannelCount::STEREO);
/// ```
///
/// With the `serde` feature a layout saves as its six values. Each is checked by its own type on
/// read, and the layout has no constraint between them.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ModulatedDelayLayout {
    width: ChannelCount,
    sample_rate: SampleRate,
    longest: DelayTime,
    steps: Samples,
    spread: Phase,
    interpolation: InterpolationMode,
}

impl ModulatedDelayLayout {
    /// A layout of `width` channels at `sample_rate`, each a line of `longest`, whose feedback takes
    /// `steps` frames to reach a new value; the channels' LFOs in phase (no spread) and linear reads.
    #[must_use]
    pub const fn new(
        width: ChannelCount,
        sample_rate: SampleRate,
        longest: DelayTime,
        steps: Samples,
    ) -> Self {
        Self {
            width,
            sample_rate,
            longest,
            steps,
            spread: Phase::START,
            interpolation: InterpolationMode::Linear,
        }
    }

    /// The layout with channel `c`'s LFO `c * spread` cycles ahead of channel 0's: a quarter cycle
    /// makes a chorus wide, a half cycle a flanger, none is what a vibrato wants (a pitch swing that
    /// moved between channels would be a chorus).
    #[must_use]
    pub const fn with_spread(mut self, spread: Phase) -> Self {
        self.spread = spread;
        self
    }

    /// The layout reading with `interpolation`: [`Linear`](InterpolationMode::Linear) is the default,
    /// the cubic read keeps the highs a linear one loses (it is bounded under fast modulation, with
    /// peaks of a loop at most 1.5 times the linear read's), and
    /// [`Nearest`](InterpolationMode::Nearest) steps by a whole frame at a time, which
    /// sounds like zipper noise when the delay is swept.
    #[must_use]
    pub const fn with_interpolation(mut self, interpolation: InterpolationMode) -> Self {
        self.interpolation = interpolation;
        self
    }

    /// Returns the number of channels.
    #[must_use]
    pub const fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns the sample rate the effect was built for.
    #[must_use]
    pub const fn sample_rate(&self) -> SampleRate {
        self.sample_rate
    }

    /// Returns the longest delay a line holds.
    #[must_use]
    pub const fn longest(&self) -> DelayTime {
        self.longest
    }

    /// Returns the number of frames a new feedback takes to arrive.
    #[must_use]
    pub const fn steps(&self) -> Samples {
        self.steps
    }

    /// Returns how far apart the channels' LFOs are, in cycles.
    #[must_use]
    pub const fn spread(&self) -> Phase {
        self.spread
    }

    /// Returns how the line is read between frames.
    #[must_use]
    pub const fn interpolation(&self) -> InterpolationMode {
        self.interpolation
    }
}

/// What a [`Phaser`](crate::Phaser) is built to: `width` channels at `sample_rate`, a chain of
/// `stages` all-passes on each, the [`SweepRange`] the break frequency crosses, the frames a depth or
/// feedback takes to reach a new value, and optionally the `spread` of the channels' LFOs.
///
/// A layout is a struct of build values, as [`ModulatedDelayLayout`] and the delay line's
/// [`DelayLayout`](tutti_dsp_delay_line::DelayLayout) are, so a build parameter added later is a
/// method and not a new argument.
///
/// A layout is checked once, when it is made: a range whose top is above
/// [`SweepRange::ceiling`] for the rate is refused, so a phaser built from a layout cannot have a tail
/// that grows without bound near Nyquist.
///
/// # Examples
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_time_varying_delay::{PhaserLayout, SweepRange};
/// use tutti_units::{Hz, Phase, SampleRate, Samples};
///
/// let layout = PhaserLayout::new(
///     ChannelCount::STEREO,
///     SampleRate::HZ_48000,
///     NonZeroUsize::new(4).unwrap(),
///     SweepRange::DEFAULT,
///     Samples::new(240),
/// )
/// .unwrap()
/// .with_spread(Phase::new(0.25).unwrap());
/// assert_eq!(layout.stages().get(), 4);
/// ```
///
/// With the `serde` feature a layout saves as its six values and is read back through
/// [`new`](Self::new) and [`with_spread`](Self::with_spread), so a sweep top above the ceiling of
/// the rate is refused with [`PhaserLayoutError::TooHigh`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "PhaserLayoutForm", try_from = "PhaserLayoutForm")
)]
pub struct PhaserLayout {
    width: ChannelCount,
    sample_rate: SampleRate,
    stages: NonZeroUsize,
    range: SweepRange,
    steps: Samples,
    spread: Phase,
}

impl PhaserLayout {
    /// A layout of `width` channels at `sample_rate`, `stages` all-passes on each, sweeping `range`,
    /// whose depth and feedback take `steps` frames to reach a new value; the channels' LFOs in phase.
    ///
    /// # Errors
    ///
    /// [`PhaserLayoutError::TooHigh`] when the top of `range` is above
    /// [`SweepRange::ceiling`] of the rate.
    pub fn new(
        width: ChannelCount,
        sample_rate: SampleRate,
        stages: NonZeroUsize,
        range: SweepRange,
        steps: Samples,
    ) -> Result<Self, PhaserLayoutError> {
        let ceiling = SweepRange::ceiling(sample_rate);
        if range.max() > ceiling {
            return Err(PhaserLayoutError::TooHigh {
                max: range.max(),
                ceiling,
            });
        }
        Ok(Self {
            width,
            sample_rate,
            stages,
            range,
            steps,
            spread: Phase::START,
        })
    }

    /// The layout with channel `c`'s LFO `c * spread` cycles ahead of channel 0's.
    #[must_use]
    pub const fn with_spread(mut self, spread: Phase) -> Self {
        self.spread = spread;
        self
    }

    /// Returns the number of channels.
    #[must_use]
    pub const fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns the sample rate the effect was built for.
    #[must_use]
    pub const fn sample_rate(&self) -> SampleRate {
        self.sample_rate
    }

    /// Returns the number of all-pass sections on each channel.
    #[must_use]
    pub const fn stages(&self) -> NonZeroUsize {
        self.stages
    }

    /// Returns the band the break frequency sweeps.
    #[must_use]
    pub const fn range(&self) -> SweepRange {
        self.range
    }

    /// Returns the number of frames a new depth or feedback takes to arrive.
    #[must_use]
    pub const fn steps(&self) -> Samples {
        self.steps
    }

    /// Returns how far apart the channels' LFOs are, in cycles.
    #[must_use]
    pub const fn spread(&self) -> Phase {
        self.spread
    }
}

/// The saved form of [`PhaserLayout`]: its six values.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "PhaserLayout")]
struct PhaserLayoutForm {
    width: ChannelCount,
    sample_rate: SampleRate,
    stages: NonZeroUsize,
    range: SweepRange,
    steps: Samples,
    spread: Phase,
}

#[cfg(feature = "serde")]
impl From<PhaserLayout> for PhaserLayoutForm {
    fn from(layout: PhaserLayout) -> Self {
        Self {
            width: layout.width,
            sample_rate: layout.sample_rate,
            stages: layout.stages,
            range: layout.range,
            steps: layout.steps,
            spread: layout.spread,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<PhaserLayoutForm> for PhaserLayout {
    type Error = PhaserLayoutError;

    fn try_from(form: PhaserLayoutForm) -> Result<Self, PhaserLayoutError> {
        Ok(Self::new(
            form.width,
            form.sample_rate,
            form.stages,
            form.range,
            form.steps,
        )?
        .with_spread(form.spread))
    }
}
