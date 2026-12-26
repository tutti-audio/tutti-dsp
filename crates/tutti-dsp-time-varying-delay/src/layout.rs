use core::num::NonZeroUsize;

use tutti_buffers::ChannelCount;
use tutti_dsp_delay_line::{DelayTime, InterpolationMode};
use tutti_units::{Hz, Phase, SampleRate, Samples};

use crate::SweepRange;

/// Why a [`PhaserLayout`] cannot be made.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PhaserLayoutError {
    /// The top of the sweep is above [`SweepRange::ceiling`] of the sample rate.
    #[error("the sweep top {max:?} is above the ceiling {ceiling:?} of the rate")]
    TooHigh {
        /// The top that was refused.
        max: Hz,
        /// The highest top the sample rate allows.
        ceiling: Hz,
    },
}

/// What is chosen once for a [`ModulatedDelay`](crate::ModulatedDelay): channels, rate and longest
/// delay.
///
/// What changes while it plays is a [`Sweep`](crate::Sweep).
///
/// # Examples
///
/// A stereo chorus whose two channels swing a quarter of a cycle apart, for width:
///
/// ```
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_delay_line::{DelayTime, InterpolationMode};
/// use tutti_dsp_time_varying_delay::ModulatedDelayLayout;
/// use tutti_units::{Phase, SampleRate, Samples, Seconds};
///
/// let layout = ModulatedDelayLayout::new(
///     ChannelCount::STEREO,
///     SampleRate::HZ_48000,
///     DelayTime::new(Seconds::new(0.05)).unwrap(), // the longest delay
///     Samples::new(240),                            // frames a new feedback takes
/// )
/// .with_spread(Phase::new(0.25).unwrap())
/// .with_interpolation(InterpolationMode::CubicHermite);
/// assert_eq!(layout.width(), ChannelCount::STEREO);
/// assert_eq!(layout.spread(), Phase::new(0.25).unwrap());
/// ```
///
/// With the `serde` feature a layout saves as its six values.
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
    /// Creates a layout of `width` channels with delay lines of up to `longest`.
    ///
    /// A new feedback takes `steps` frames to arrive. The channels swing together and the line is
    /// read linearly.
    ///
    /// See [`ModulatedDelayLayout`](Self#examples) for an example.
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

    /// Returns the layout with each channel's LFO `spread` cycles ahead of the one before.
    ///
    /// A quarter cycle makes a chorus wide, half a cycle a flanger. A vibrato wants none, or the
    /// pitch would differ between channels, which sounds like a chorus.
    ///
    /// See [`ModulatedDelayLayout`](Self#examples) for an example.
    #[must_use]
    pub const fn with_spread(mut self, spread: Phase) -> Self {
        self.spread = spread;
        self
    }

    /// Returns the layout that reads the line between frames by `interpolation`.
    ///
    /// - [`Linear`](InterpolationMode::Linear), the default, dulls the highs a little.
    /// - A cubic read keeps them; a loop's peaks are at most 1.5 times the linear read's.
    /// - [`Nearest`](InterpolationMode::Nearest) jumps a whole frame at a time, which crackles when
    ///   swept.
    ///
    /// See [`ModulatedDelayLayout`](Self#examples) for an example.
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

    /// Returns the sample rate the effect is built for.
    #[must_use]
    pub const fn sample_rate(&self) -> SampleRate {
        self.sample_rate
    }

    /// Returns the longest delay a line can have.
    #[must_use]
    pub const fn longest(&self) -> DelayTime {
        self.longest
    }

    /// Returns how many frames a new feedback takes to arrive.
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

/// What is chosen once for a [`Phaser`](crate::Phaser): channels, rate, stages and sweep range.
///
/// More *stages* (all-pass filters in the chain) make more notches in the sound: two stages per
/// notch.
///
/// # Examples
///
/// A stereo phaser of four stages, and a range that is too high:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_time_varying_delay::{PhaserLayout, PhaserLayoutError, SweepRange};
/// use tutti_units::{Hz, Phase, SampleRate, Samples};
///
/// let four = NonZeroUsize::new(4).unwrap();
/// let steps = Samples::new(240);
/// let rate = SampleRate::HZ_48000;
/// let layout = PhaserLayout::new(ChannelCount::STEREO, rate, four, SweepRange::DEFAULT, steps)
///     .unwrap()
///     .with_spread(Phase::new(0.25).unwrap());
/// assert_eq!(layout.stages().get(), 4);
///
/// let too_high = SweepRange::new(Hz::new(200.0), Hz::new(23_000.0)).unwrap();
/// assert!(matches!(
///     PhaserLayout::new(ChannelCount::STEREO, rate, four, too_high, steps),
///     Err(PhaserLayoutError::TooHigh { .. })
/// ));
/// ```
///
/// With the `serde` feature a layout saves as its six values and is checked again when read.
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
    /// Creates a layout of `width` channels with `stages` all-passes each, sweeping `range`.
    ///
    /// A new depth or feedback takes `steps` frames to arrive. The channels swing together.
    ///
    /// # Errors
    ///
    /// Returns [`PhaserLayoutError::TooHigh`] if the top of `range` is above
    /// [`SweepRange::ceiling`] of `sample_rate`. So a built phaser always has a bounded tail.
    ///
    /// See [`PhaserLayout`](Self#examples) for an example.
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

    /// Returns the layout with each channel's LFO `spread` cycles ahead of the one before.
    ///
    /// See [`PhaserLayout`](Self#examples) for an example.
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

    /// Returns the sample rate the effect is built for.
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

    /// Returns how many frames a new depth or feedback takes to arrive.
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
