use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_section::{DesignError, Filter, OnePoleState, Section, Svf, SvfCoefficients};
use tutti_units::{Ballistics, Db, Hz, Latency, Q, SampleRate, Samples, Seconds, Semitones, Tail};

use crate::Follower;
use crate::common::{CHUNK, ramp_tail};
use crate::error::{ControlsError, within};
use crate::key::key_levels;

/// The highest cutoff, as a fraction of Nyquist: 0.998, which keeps the prewarped corner away from
/// its pole at Nyquist.
const NYQUIST_MARGIN: f64 = 0.998;

/// The response of the filter an [`EnvelopeFilter`] sweeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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

    /// The controls with every value moved into what [`EnvelopeFilter::retarget`] accepts at `rate`,
    /// so none is refused: the base into [`Svf::cutoff_range`] (a NaN is its lower edge), the depth
    /// into [`MAX_DEPTH`](Self::MAX_DEPTH) either way (a NaN is 0) and the `Q` into
    /// [`Svf::MIN_Q`] up to [`Svf::MAX_Q`] (a NaN is [`Q::BUTTERWORTH`]). The times are valid by
    /// their type. Controls that `retarget` accepts come back unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::EnvelopeFilterControls;
    /// use tutti_dsp_section::Svf;
    /// use tutti_units::{Hz, Q, SampleRate, Semitones};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let wild = EnvelopeFilterControls {
    ///     base: Hz::new(1e9),
    ///     depth: Semitones::new(f64::NAN),
    ///     q: Q::BUTTERWORTH,
    ///     ..EnvelopeFilterControls::default()
    /// };
    /// let tame = wild.clamped(rate);
    /// assert_eq!(tame.base, *Svf::<f64>::cutoff_range(rate).end());
    /// assert_eq!(tame.depth, Semitones::new(0.0));
    /// ```
    #[must_use]
    pub fn clamped(&self, rate: SampleRate) -> Self {
        let band = Svf::<f64>::cutoff_range(rate);
        let base = self.base.get();
        let base = if base.is_nan() {
            *band.start()
        } else {
            Hz::new(base.clamp(band.start().get(), band.end().get()))
        };
        let max = Self::MAX_DEPTH.get();
        let depth = self.depth.get();
        let depth = Semitones::new(if depth.is_nan() {
            0.0
        } else {
            depth.clamp(-max, max)
        });
        let q = self.q.get();
        let q = if q.is_nan() {
            Q::BUTTERWORTH
        } else {
            Q::clamped(q.clamp(Svf::<f64>::MIN_Q.get(), Svf::<f64>::MAX_Q.get()))
        };
        Self {
            base,
            depth,
            q,
            times: self.times,
        }
    }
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
/// between the designs, so the output is the same however the signal is split into blocks. The level
/// is of the input, so there is no feedback.
///
/// There is no latency; the [`tail`](Self::tail) is the longer of the filter's longest ring-out over the cutoffs it can reach and the cutoff coming to rest.
/// A NaN or an infinity in the signal resets the filter's channel after the block that had it; in the
/// level it reads as quiet.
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
///     SampleRate::HZ_48000,
///     FilterResponse::LowPass,
///     Samples::new(16),
/// )
/// .unwrap();
/// wah.retarget(&EnvelopeFilterControls::default()).unwrap();
/// // A constant 0.5 is the lowest frequency there is: a low-pass passes it whatever its cutoff, and
/// // the output converges to it.
/// let input = vec![0.5f32; 960];
/// let mut output = vec![0.0f32; 960];
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// wah.process(&mut block).unwrap();
/// assert!((output[959] - 0.5).abs() < 1e-3);
/// ```
#[derive(Clone, Debug)]
pub struct EnvelopeFilter<F: Float> {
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

impl<F: Float> EnvelopeFilter<F> {
    /// A filter of `width` channels at `rate` and `response`, at [`EnvelopeFilterControls::default`],
    /// whose cutoff is designed every `interval` frames (16 is a good figure) and ramped between.
    /// Allocates. Do not call it from the audio thread.
    ///
    /// # Errors
    ///
    /// [`ControlsError::OutOfRange`] for an interval of 0 or one over 64 frames.
    pub fn new(
        width: ChannelCount,
        rate: SampleRate,
        response: FilterResponse,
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

    /// The cutoff of `controls` for a level `level` (0 to 1), in Hz.
    fn cutoff_at(&self, controls: &EnvelopeFilterControls, level: F) -> Hz {
        let ratio = (controls.depth * level.into()).to_pitch_ratio();
        (controls.base * ratio).clamp(
            Hz::new(1.0),
            Hz::new(self.rate.get() / 2.0 * NYQUIST_MARGIN),
        )
    }

    /// The filter's design for `controls` at `level`.
    fn design_for(
        &self,
        controls: &EnvelopeFilterControls,
        level: F,
    ) -> Result<SvfCoefficients<F>, DesignError> {
        self.response
            .design::<F>(self.cutoff_at(controls, level), controls.q, self.rate)
            .map(SvfCoefficients::from)
    }

    /// The filter's design at `level`.
    fn design(&self, level: F) -> SvfCoefficients<F> {
        // The cutoff is limited to the rate's range, and `Q` is range-checked.
        let svf = self.design_for(&self.controls, level);
        debug_assert!(svf.is_ok());
        svf.unwrap_or(SvfCoefficients::IDENTITY)
    }

    /// Checks `controls` as [`retarget`](Self::retarget) does, changing nothing.
    fn check(&self, controls: &EnvelopeFilterControls) -> Result<(), ControlsError> {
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
        Ok(())
    }

    /// Back to silence: the level at 0, the state empty, the filter at the base cutoff. Allocates nothing.
    pub fn reset(&mut self) {
        self.level = OnePoleState::ZERO;
        self.phase = 0;
        self.filter.reset();
        self.jump_to_target();
    }

    /// Sets the filter to the cutoff of the current level at once, so the first block starts there
    /// and not from the default.
    pub fn jump_to_target(&mut self) {
        self.filter.retarget(self.design(self.level.get()));
        self.filter.jump_to_target();
    }

    /// Aims at `controls`: the times and the sweep land at the next design. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`ControlsError::Design`] for a base that is not above 0 Hz and below Nyquist,
    /// [`ControlsError::NotFinite`] or [`ControlsError::OutOfRange`] for a depth that is not finite or
    /// is past 120 semitones either way. Nothing changes then.
    /// [`retarget_clamped`](Self::retarget_clamped) moves the controls into range instead of
    /// refusing them.
    pub fn retarget(&mut self, controls: &EnvelopeFilterControls) -> Result<(), ControlsError> {
        self.check(controls)?;
        self.adopt(controls);
        Ok(())
    }

    /// As [`retarget`](Self::retarget) with the controls moved into range first
    /// ([`EnvelopeFilterControls::clamped`]), so none are refused. Controls that `retarget` accepts
    /// take effect as they do there. Allocates nothing.
    pub fn retarget_clamped(&mut self, controls: &EnvelopeFilterControls) {
        self.adopt(&controls.clamped(self.rate));
    }

    /// Takes `controls` that are already in range.
    fn adopt(&mut self, controls: &EnvelopeFilterControls) {
        self.controls = *controls;
        self.follower = Follower::new(controls.times, self.rate);
    }

    /// No latency.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long after the signal goes silent the filter keeps moving, to `floor`: the longer of
    /// its ring-out, the longest over the cutoff at silence and at full scale (the ring-out is
    /// longest at the lowest cutoff, and a one-pole state decays toward the cutoff the level then
    /// sets), and the cutoff coming to rest. [`TAIL_FLOOR`] is the usual `floor`.
    ///
    /// The cutoff follows the level, which falls from at most 1 (the level is limited to full
    /// scale) to 0 with the follower's release: `ceil(ln(floor) / ln(decay))` frames and one more
    /// (see [`Dynamics::tail`](crate::Dynamics::tail)), and the two intervals the filter takes to
    /// design the cutoff and ramp to it. A level that was lower takes less.
    ///
    /// The answer is [`Tail::Unknown`] while the cutoff can still move on silence: while the
    /// coefficients ramp, before new controls are designed, and while the level is high enough
    /// that its design differs from the design at silence. A section whose coefficients change from
    /// frame to frame is a different system at each frame, and no frozen design bounds its
    /// ring-out. On silence the level only falls, so once it designs the coefficients of silence,
    /// bit for bit, they stay and the figure is given. That takes up to about 40 release time
    /// constants in `f64` and fewer in `f32`; a depth of 0 takes none.
    ///
    /// [`TAIL_FLOOR`]: tutti_dsp_lti::TAIL_FLOOR
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if !self.cutoff_stays(floor) {
            return Tail::Unknown;
        }
        self.tail_for(&self.controls, floor)
    }

    /// Whether silence leaves the coefficients as they are: no ramp is in flight, and both the
    /// target and the design of the level are the design at silence. The level only falls on
    /// silence and the cutoff moves one way with it, so no later design differs.
    fn cutoff_stays(&self, floor: Db) -> bool {
        // The section filter answers `Unknown` exactly while its coefficients ramp.
        if self.filter.tail(floor) == Tail::Unknown {
            return false;
        }
        let silent = self.design(F::ZERO);
        self.filter.target() == silent && self.design(self.level.get()) == silent
    }

    /// The tail [`tail`](Self::tail) reports once `controls` are taken and the cutoff has come to
    /// rest, without changing the filter: the longer of the longest ring-out over the cutoffs `controls` can reach and the
    /// cutoff coming to rest at their release. [`Tail::Unknown`] for controls that
    /// [`retarget`](Self::retarget) would refuse.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::{EnvelopeFilter, EnvelopeFilterControls, FilterResponse};
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let mut wah = EnvelopeFilter::<f32>::new(
    ///     ChannelCount::MONO,
    ///     SampleRate::HZ_48000,
    ///     FilterResponse::LowPass,
    ///     Samples::new(16),
    /// )?;
    /// let low = EnvelopeFilterControls { base: Hz::new(50.0), ..EnvelopeFilterControls::default() };
    /// let asked = wah.tail_at(&low, TAIL_FLOOR);
    /// wah.retarget(&low)?;
    /// wah.jump_to_target();
    /// assert_eq!(wah.tail(TAIL_FLOOR), asked);
    /// # Ok::<(), tutti_dsp_dynamics::ControlsError>(())
    /// ```
    #[must_use]
    pub fn tail_at(&self, controls: &EnvelopeFilterControls, floor: Db) -> Tail {
        self.tail_for(controls, floor)
    }

    fn tail_for(&self, controls: &EnvelopeFilterControls, floor: Db) -> Tail {
        if self.check(controls).is_err() {
            return Tail::Unknown;
        }
        let at = |level: F| {
            self.design_for(controls, level)
                .map_or(Tail::Unknown, |design| design.tail(floor))
        };
        let ring = at(F::ZERO).max(at(F::ONE));
        let moving = Follower::<F>::new(controls.times, self.rate)
            .release_tail(floor)
            .then(ramp_tail(Samples::new(2 * self.interval)));
        ring.max(moving)
    }

    /// Runs the block's input into its output through the filter, the cutoff following the level of
    /// the input. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's channels are not the filter's width. Nothing is processed
    /// then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let width = self.filter.width();
        block.check_channels(width, width)?;
        let frames = block.frames().get();
        let input = block.input();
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
            let ran = self.filter.process(&mut block.slice_mut(start..end));
            debug_assert!(ran.is_ok(), "the slice is the filter's width");
            self.phase = (self.phase + n) % self.interval;
            start = end;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
