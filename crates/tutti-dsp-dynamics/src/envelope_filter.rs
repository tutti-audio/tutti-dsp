//! [`EnvelopeFilter`], a filter whose cutoff follows the level of its input (an auto-wah).

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Lerp;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::{DesignError, Filter, OnePoleState, Section, Svf, SvfCoefficients};
use tutti_units::{Ballistics, Hz, Latency, Q, SampleRate, Samples, Seconds, Semitones, Tail};

use crate::Follower;
use crate::common::CHUNK;
use crate::error::{ControlsError, within};
use crate::key::key_levels;

/// The highest cutoff, as a fraction of Nyquist: 0.998.
const NYQUIST_MARGIN: f64 = 0.998;

/// The response of the filter an [`EnvelopeFilter`] sweeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FilterResponse {
    /// A second-order low-pass: the wah's usual sweep.
    #[default]
    LowPass,
    /// A second-order band-pass of unity gain at its centre.
    BandPass,
    /// A second-order high-pass.
    HighPass,
}

impl FilterResponse {
    /// The state-variable design of this response at `cutoff`.
    fn design<F: Float>(self, cutoff: Hz, q: Q, rate: SampleRate) -> Result<Svf<F>, DesignError> {
        match self {
            Self::LowPass => Svf::lowpass(cutoff, q, rate),
            Self::BandPass => Svf::bandpass(cutoff, q, rate),
            Self::HighPass => Svf::highpass(cutoff, q, rate),
        }
    }
}

/// The controls of an [`EnvelopeFilter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvelopeFilterControls {
    /// The cutoff of a silent input, above 0 Hz and below Nyquist.
    pub base: Hz,
    /// How far the cutoff rises, in semitones, for an input at full scale: it is `base` times
    /// `2^(depth * level / 12)`. Within [`MAX_DEPTH`](Self::MAX_DEPTH) either way; negative sweeps
    /// down.
    pub depth: Semitones,
    /// The quality of the filter.
    pub q: Q,
    /// How fast the level rises (attack) and falls (release), as time constants.
    pub times: Ballistics,
}

impl EnvelopeFilterControls {
    /// The largest depth either way: ten octaves.
    pub const MAX_DEPTH: Semitones = Semitones::new(120.0);
}

impl Default for EnvelopeFilterControls {
    /// A cutoff of 1 kHz, an octave of depth, Butterworth `Q`, a 10 ms attack and a 100 ms release.
    fn default() -> Self {
        Self {
            base: Hz::new(1_000.0),
            depth: Semitones::OCTAVE,
            q: Q::BUTTERWORTH,
            times: Ballistics::new(Seconds::new(0.01), Seconds::new(0.1))
                .expect("the default times are finite and not negative"),
        }
    }
}

/// A filter whose cutoff follows the level of its input: the envelope follower of a compressor
/// ([`Follower`]) on the loudest channel (limited to 1: a level over full scale is full scale) moves the
/// corner of a state-variable filter, as an auto-wah does.
///
/// The cutoff is `base * 2^(depth * level / 12)`, limited between 1 Hz and 0.998 of Nyquist. The filter
/// is a state-variable section ([`Svf`]), which is safe under a moving cutoff where a direct form can
/// diverge (see [`Filter`]); the cutoff is designed every `interval` frames and the coefficients ramp
/// between the designs, so any cut of the stream into blocks renders the same bits. The level is of
/// the input, so there is no feedback.
///
/// There is no latency; the tail is the longest ring-out of the filter over the cutoffs it can reach.
/// A NaN or an infinity in the signal resets the filter's channel after the block that had it; in the
/// level it reads as quiet or as full scale.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_dynamics::{EnvelopeFilter, EnvelopeFilterControls, FilterResponse};
/// use tutti_units::{SampleRate, Samples};
///
/// let mut wah = EnvelopeFilter::<f32>::new(
///     ChannelCount::MONO,
///     FilterResponse::LowPass,
///     SampleRate::HZ_48000,
///     Samples::new(16),
/// )
/// .unwrap();
/// wah.retarget(&EnvelopeFilterControls::default()).unwrap();
/// let input = [0.5f32; 64];
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// wah.process(&mut block).unwrap();
/// ```
#[derive(Clone, Debug)]
pub struct EnvelopeFilter<F: Float + Lerp> {
    response: FilterResponse,
    rate: SampleRate,
    interval: usize,
    controls: EnvelopeFilterControls,
    follower: Follower<F>,
    level: OnePoleState<F>,
    filter: Filter<SvfCoefficients<F>>,
    /// The frames since the last design.
    phase: usize,
}

impl<F: Float + Lerp> EnvelopeFilter<F> {
    /// A filter of `width` channels and `response` at `rate`, at [`EnvelopeFilterControls::default`],
    /// whose cutoff is designed every `interval` frames (16 is a good figure) and ramped between.
    /// Allocates: build it on the control side.
    ///
    /// # Errors
    ///
    /// [`ControlsError::OutOfRange`] for an interval of 0 or one over 64 frames.
    pub fn new(
        width: ChannelCount,
        response: FilterResponse,
        rate: SampleRate,
        interval: Samples,
    ) -> Result<Self, ControlsError> {
        within(
            "interval",
            interval.get() as f64,
            1.0,
            CHUNK as f64,
            "from 1 to 64 frames",
        )?;
        let controls = EnvelopeFilterControls::default();
        let initial = response.design::<F>(controls.base, controls.q, rate)?;
        let mut wah = Self {
            response,
            rate,
            interval: interval.get(),
            controls,
            follower: Follower::HOLD,
            level: OnePoleState::ZERO,
            filter: Filter::new(width, SvfCoefficients::from(initial), interval),
            phase: 0,
        };
        wah.retarget(&controls)?;
        wah.jump_to_target();
        Ok(wah)
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.filter.width()
    }

    /// The cutoff for a level `level` (0 to 1), in Hz.
    fn cutoff_at(&self, level: F) -> Hz {
        let ratio = (self.controls.depth * level.into()).to_pitch_ratio();
        (self.controls.base * ratio).clamp(Hz::new(1.0), self.rate.nyquist_scaled(NYQUIST_MARGIN))
    }

    /// The filter's design at `level`.
    fn design(&self, level: F) -> SvfCoefficients<F> {
        // The cutoff is limited to the rate's range, and `Q` is range-checked.
        let svf = self
            .response
            .design::<F>(self.cutoff_at(level), self.controls.q, self.rate);
        debug_assert!(svf.is_ok());
        svf.map_or(SvfCoefficients::IDENTITY, SvfCoefficients::from)
    }

    /// Back to silence: the level at 0, the state empty, the filter at the base cutoff. No allocation.
    pub fn reset(&mut self) {
        self.level = OnePoleState::ZERO;
        self.phase = 0;
        self.filter.reset();
        self.jump_to_target();
    }

    /// Rests the filter on the cutoff of the current level now, so a first design sounds whole.
    pub fn jump_to_target(&mut self) {
        self.filter.retarget(self.design(self.level.get()));
        self.filter.jump_to_target();
    }

    /// Aims at `controls`: the times and the sweep land at the next design. No allocation.
    ///
    /// # Errors
    ///
    /// [`ControlsError::Design`] for a base that is not above 0 Hz and below Nyquist,
    /// [`ControlsError::NotFinite`] or [`ControlsError::OutOfRange`] for a depth that is not finite or
    /// is past 120 semitones either way. Nothing changes then.
    pub fn retarget(&mut self, controls: &EnvelopeFilterControls) -> Result<(), ControlsError> {
        let max = EnvelopeFilterControls::MAX_DEPTH.get();
        within(
            "depth",
            controls.depth.get(),
            -max,
            max,
            "within 120 semitones either way",
        )?;
        self.response
            .design::<f64>(controls.base, controls.q, self.rate)?;
        self.controls = *controls;
        self.follower = Follower::new(controls.times, self.rate);
        Ok(())
    }

    /// No latency.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the filter rings after its input stops: the longest over the cutoff at silence and
    /// at full scale (the ring-out is longest at the lowest cutoff, and a one-pole state decays
    /// toward the cutoff the level then sets).
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.design(F::ZERO)
            .tail(TAIL_FLOOR)
            .max(self.design(F::ONE).tail(TAIL_FLOOR))
    }

    /// Runs the block's input into its output through the filter, the cutoff following the level of
    /// the input. No allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the filter's width. Nothing is processed
    /// then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let width = self.filter.width();
        block.check_channels(width, width)?;
        let frames = block.frames().get();
        let (input, mut output) = block.split();
        let mut levels = [F::ZERO; CHUNK];
        let mut start = 0;
        while start < frames {
            let n = (frames - start).min(self.interval - self.phase);
            let end = start + n;
            if self.phase == 0 {
                self.filter.retarget(self.design(self.level.get()));
            }
            let levels = &mut levels[..n];
            key_levels(&input, start..end, levels);
            for l in levels.iter() {
                self.follower.step(&mut self.level, l.min(F::ONE));
            }
            let mut part = Block::new(input.slice(start..end), output.slice_mut(start..end));
            debug_assert!(part.is_ok(), "both slices are `n` frames of the block");
            if let Ok(part) = &mut part {
                let ran = self.filter.process(part);
                debug_assert!(ran.is_ok(), "the slices are the filter's width");
            }
            self.phase = (self.phase + n) % self.interval;
            start = end;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
