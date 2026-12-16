//! [`Phaser`]: a chain of first-order all-pass sections swept by an LFO, and the values it is built
//! to and told ([`SweepRange`], [`PhaserControls`]).

use alloc::boxed::Box;
use alloc::vec;
use core::num::NonZeroUsize;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::echo_train_spread;
use tutti_dsp_interpolation::{Lerp, Ramp};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_dsp_section::{FirstOrder, OrthogonalAllPass, OrthogonalAllPassState, Section};
use tutti_units::{Feedback, Hz, Latency, Normalized, Phase, SampleRate, Samples, Tail};

/// The band an all-pass break frequency sweeps across: its trough `min` and its peak `max`.
///
/// A range-checked value: [`new`](Self::new) refuses a bound that is not finite, a `min` that is not
/// above zero and a `min` above the `max`, and never clamps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepRange {
    min: Hz,
    max: Hz,
}

/// A refused [`SweepRange`] or a phaser that cannot be built to one: the raws it carries.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SweepRangeError {
    /// A bound is not finite.
    #[error("the sweep range {min:?}..{max:?} is not finite")]
    NotFinite {
        /// The refused bottom.
        min: Hz,
        /// The refused top.
        max: Hz,
    },
    /// The bottom is not above 0 Hz, where an all-pass has no break frequency.
    #[error("the sweep bottom {0:?} is not above 0 Hz")]
    NotPositive(Hz),
    /// The bottom is above the top.
    #[error("the sweep bottom {min:?} is above its top {max:?}")]
    Order {
        /// The refused bottom.
        min: Hz,
        /// The refused top.
        max: Hz,
    },
    /// The top is not below the Nyquist frequency of the rate the phaser is built at.
    #[error("the sweep top {max:?} is not below the Nyquist frequency {nyquist:?}")]
    AboveNyquist {
        /// The refused top.
        max: Hz,
        /// Half the sample rate.
        nyquist: Hz,
    },
}

impl SweepRange {
    /// The default sweep: 200 to 4000 Hz.
    pub const DEFAULT: Self = Self {
        min: Hz::new(200.0),
        max: Hz::new(4_000.0),
    };

    /// The range from `min` to `max`.
    ///
    /// # Errors
    ///
    /// [`SweepRangeError::NotFinite`], [`NotPositive`](SweepRangeError::NotPositive) and
    /// [`Order`](SweepRangeError::Order).
    pub fn new(min: Hz, max: Hz) -> Result<Self, SweepRangeError> {
        let (lo, hi) = (min.get(), max.get());
        if !(lo.is_finite() && hi.is_finite()) {
            return Err(SweepRangeError::NotFinite { min, max });
        }
        if lo <= 0.0 {
            return Err(SweepRangeError::NotPositive(min));
        }
        if lo > hi {
            return Err(SweepRangeError::Order { min, max });
        }
        Ok(Self { min, max })
    }

    /// The bottom: where the break frequency sits at the LFO's trough.
    #[must_use]
    pub const fn min(&self) -> Hz {
        self.min
    }

    /// The top: where the break frequency sits at the LFO's peak, at full depth.
    #[must_use]
    pub const fn max(&self) -> Hz {
        self.max
    }
}

impl Default for SweepRange {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The controls of a [`Phaser`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaserControls {
    /// How fast the notches sweep. Phaser rates are slow, typically 0.1 to 2 Hz. A negative rate
    /// runs the LFO backwards, and a rate that is not finite is not taken.
    pub rate: Hz,
    /// How much of the [`SweepRange`] the sweep covers, `0..=1`: 1 sweeps the whole range, 0 parks
    /// the break frequency at its bottom.
    pub depth: Normalized,
    /// How much of the chain's output recirculates into its input: deepens and sharpens the
    /// notches.
    pub feedback: Feedback,
}

impl PhaserControls {
    /// 0.3 Hz, half depth, half feedback: where a phaser starts.
    pub const DEFAULT: Self = Self {
        rate: Hz::new(0.3),
        depth: Normalized::new(0.5).unwrap(),
        feedback: Feedback::new(0.5).unwrap(),
    };
}

impl Default for PhaserControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A phaser of any width: on each channel a chain of `stages` first-order all-pass sections
/// `(c + z^-1) / (1 + c z^-1)`, all at one break frequency that an LFO sweeps across a
/// [`SweepRange`], with the chain's output fed back into its input (Julius O. Smith, *Physical Audio
/// Signal Processing*, chapter 5, "Phasing"; Udo Zölzer (ed.), *DAFX*, chapter 3, "Phaser").
///
/// **The output is the chain's, the wet signal.** One all-pass has gain 1 at every frequency and its
/// phase falls from 0 at DC to a half turn at Nyquist (a quarter turn at its break frequency), so a
/// chain of `N` has a phase that falls `N` half turns, and the sum with the direct signal has a notch
/// wherever that phase passes an odd multiple of a half turn: `floor(N / 2)` of them, at
/// `tan(pi f / fs) = g tan((2m + 1) pi / (2N))` for `m = 0 ..`, with `g = tan(pi f_break / fs)`. Two
/// stages put the one notch at the break frequency itself. A flanger's delay has a notch for every
/// `1 / delay` of frequency; a phaser's are few and unevenly spaced.
///
/// **The sweep is stable at any rate, because the stage is lossless.** A stage is the orthogonal
/// (normalized) form of the all-pass, `y = c x + r s`, `s' = r x - c s` with `r = sqrt(1 - c^2)`, which
/// has the transfer function `(c + z^-1) / (1 + c z^-1)` of [`FirstOrder::allpass`] at a frozen `c`
/// and keeps `y^2 + s'^2 = x^2 + s^2` at every frame, so a chain never gains energy however `c` moves, at
/// audio rate too. The loop through the feedback is then the operator `g z^-1 A`, with `A` a
/// contraction, whose gain is at most `g < 1`: the energy of the output is at most `1 / (1 - g)`
/// times the input's, for any sweep. The direct-form section ([`FirstOrder::tick`]) does not give that:
/// its state obeys `s' = (1 - c^2) x - c s`, which is bounded without feedback but is not lossless, and
/// in a loop at feedback 0.99 under an LFO of 1 to 24 kHz it overflows (the tests run it). A modulated
/// second-order filter is a state-variable filter instead
/// ([`SvfCoefficients`](tutti_dsp_section::SvfCoefficients)). The break frequency is held between the
/// range's ends, and the range's top is below Nyquist, so `|c| < 1`.
///
/// The channels' LFOs are `spread` of a cycle apart. The depth and the feedback are ramped over the
/// `steps` the phaser was built with; the rate keeps the LFOs' phases.
///
/// A channel whose chain holds a NaN or an infinity after a block is reset after that block: the block
/// that wrote it is passed on and the next starts from silence. The LFO keeps running.
///
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process) allocates nothing.
///
/// # Examples
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_time_varying_delay::{Phaser, PhaserControls, SweepRange};
/// use tutti_units::{Phase, SampleRate, Samples};
///
/// let mut phaser = Phaser::<f32>::new(
///     ChannelCount::MONO,
///     SampleRate::HZ_48000,
///     NonZeroUsize::new(4).unwrap(),
///     SweepRange::DEFAULT,
///     Phase::START,
///     &PhaserControls::DEFAULT,
///     Samples::new(240),
/// )
/// .unwrap();
/// let input = [0.5f32; 64];
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// phaser.process(&mut block).unwrap();
/// assert!(output.iter().all(|y| y.is_finite()));
/// ```
#[derive(Clone, Debug)]
pub struct Phaser<F> {
    sample_rate: SampleRate,
    range: SweepRange,
    stages: NonZeroUsize,
    lfos: Box<[Lfo]>,
    /// The word of every stage, channel-major: `states[c * stages + s]`.
    states: Box<[OrthogonalAllPassState<F>]>,
    /// Each channel's last output, fed back into its input.
    last: Box<[F]>,
    depth: Ramp<f64>,
    feedback: Ramp<F>,
}

impl<F: Float + Lerp> Phaser<F> {
    /// A silent phaser of `width` channels at `sample_rate`, `stages` all-passes on each, sweeping
    /// `range`, the channels' LFOs `spread` of a cycle apart, and every control at what `controls`
    /// say, sounding whole from the first frame. A new depth or feedback reached by
    /// [`retarget`](Self::retarget) takes `steps` frames to arrive. Allocates: build it on the control
    /// side.
    ///
    /// # Errors
    ///
    /// [`SweepRangeError::AboveNyquist`] when the top of `range` is not below Nyquist.
    pub fn new(
        width: ChannelCount,
        sample_rate: SampleRate,
        stages: NonZeroUsize,
        range: SweepRange,
        spread: Phase,
        controls: &PhaserControls,
        steps: Samples,
    ) -> Result<Self, SweepRangeError> {
        let nyquist = sample_rate.nyquist_scaled(1.0);
        if range.max >= nyquist {
            return Err(SweepRangeError::AboveNyquist {
                max: range.max,
                nyquist,
            });
        }
        let lfo = Lfo::new(
            LfoWave::Sine,
            controls.rate.finite_or(Hz::ZERO),
            sample_rate,
        );
        let mut this = Self {
            sample_rate,
            range,
            stages,
            lfos: (0..width.count())
                .map(|c| {
                    let mut lfo = lfo;
                    lfo.locate(c as f64 * spread.get());
                    lfo
                })
                .collect(),
            states: vec![OrthogonalAllPassState::default(); width.count() * stages.get()]
                .into_boxed_slice(),
            last: vec![F::ZERO; width.count()].into_boxed_slice(),
            depth: Ramp::new(0.0).steps(steps),
            feedback: Ramp::new(F::ZERO).steps(steps),
        };
        this.retarget(controls);
        this.jump_to_target();
        Ok(this)
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.last.len())
    }

    /// The number of all-pass sections on each channel.
    #[must_use]
    pub fn stages(&self) -> NonZeroUsize {
        self.stages
    }

    /// Aims the phaser at `controls`: the depth and the feedback are ramped over the phaser's
    /// `steps`, the rate keeps the LFOs' phases (a rate that is not finite is not taken). Aiming
    /// again at a target that is already set leaves the ramp as it is. No allocation.
    pub fn retarget(&mut self, controls: &PhaserControls) {
        if controls.rate.get().is_finite() {
            for lfo in &mut self.lfos {
                lfo.retarget(controls.rate, self.sample_rate);
            }
        }
        let depth = controls.depth.get();
        if depth != self.depth.target() {
            self.depth.retarget(depth);
        }
        let feedback = F::from_unit(controls.feedback);
        if feedback != self.feedback.target() {
            self.feedback.retarget(feedback);
        }
    }

    /// Rests the depth and the feedback on their targets now, so a first design sounds whole.
    pub fn jump_to_target(&mut self) {
        self.depth.jump_to_target();
        self.feedback.jump_to_target();
    }

    /// Silences every chain and its feedback. The controls keep their targets and the LFOs their
    /// phases.
    pub fn reset(&mut self) {
        self.states.fill(OrthogonalAllPassState::default());
        self.last.fill(F::ZERO);
    }

    /// The processing latency: none, the sweep is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// The all-pass of a break frequency of the sweep, designed as [`FirstOrder::allpass`] designs it:
    /// the break frequency is inside the range the phaser was built to, which is above 0 Hz and
    /// below Nyquist, so the design exists. Only its figures are read (the tail's).
    fn design(&self, frequency: Hz) -> FirstOrder<F> {
        FirstOrder::allpass(frequency, self.sample_rate).unwrap_or(FirstOrder::IDENTITY)
    }

    /// How long the phaser rings after its input stops, until it is
    /// [`TAIL_FLOOR`] down, for the controls it is aimed at, erring long.
    ///
    /// The feedback loop `g z^-1 A(z)^N` loses `g` a trip, a trip takes the frame of the delay and
    /// the group delay of the chain, at most `N` times the greatest of one stage's, and the first
    /// echo is the chain's own ring-out. A stage's group delay is greatest at DC for a break
    /// frequency under a quarter of the rate (`1 / tan(pi f / fs)` frames) and at Nyquist above it
    /// (`tan(pi f / fs)`), so the range's ends bound it.
    #[must_use]
    pub fn tail(&self) -> Tail {
        let gain: f64 = f64::max(self.feedback.now().into(), self.feedback.target().into());
        self.tail_at_gain(gain)
    }

    /// The most [`tail`](Self::tail) reports for any controls of this phaser with a feedback of at
    /// most `feedback_max`: the value for a node's `Shape::tail`, taken before any control moves.
    /// The range is fixed when the phaser is built, so only the feedback is left to bound.
    #[must_use]
    pub fn tail_ceiling(&self, feedback_max: Feedback) -> Tail {
        self.tail_at_gain(feedback_max.into())
    }

    /// The tail at a loop gain of `gain`.
    fn tail_at_gain(&self, gain: f64) -> Tail {
        let n = self.stages.get() as f64;
        let ends = [self.range.min, self.range.max].map(|f| self.design(f));
        let group_delay = ends
            .iter()
            .map(|s| {
                let c: f64 = s.a1.into();
                // The group delay of `(c + z^-1) / (1 + c z^-1)` at DC is `(1 - c) / (1 + c)` and at
                // Nyquist `(1 + c) / (1 - c)`.
                f64::max((1.0 - c) / (1.0 + c), (1.0 + c) / (1.0 - c))
            })
            .fold(0.0, f64::max);
        let ring_out = ends
            .iter()
            .map(|s| s.tail(TAIL_FLOOR))
            .fold(Tail::None, Tail::max);
        let Tail::Finite(ring_out) = ring_out else {
            return Tail::Unbounded;
        };
        // A trip is the frame of the delay and the chain's group delay; the chain's own ring-out is
        // added to the first echo of each of the `n` stages.
        let trips = echo_train_spread(1.0 + n * group_delay, 0, gain);
        let frames = trips.get().saturating_add(n as usize * ring_out.get());
        Tail::Finite(Samples::new(frames))
    }

    /// Runs channel `c` of the block's input through its chain into channel `c` of its output: frame
    /// `i` of each channel is the input plus the last output scaled by the feedback, through the
    /// stages at the break frequency the LFO gives that frame. No allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the phaser's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        let depth = self.depth.block(frames);
        let feedback = self.feedback.block(frames);
        let span = self.range.max.get() - self.range.min.get();
        let stages = self.stages.get();
        for c in 0..width.count() {
            let x = input.plane(c);
            let y = output.plane_mut(c);
            let chain = &mut self.states[c * stages..(c + 1) * stages];
            let lfo = &mut self.lfos[c];
            let mut last = self.last[c];
            for (i, (y, &x)) in y.iter_mut().zip(x).enumerate() {
                let sweep = lfo.value().get() * 0.5 + 0.5;
                lfo.advance(Samples::new(1));
                let frequency = self.range.min.get() + span * sweep * depth.at(i);
                // The frequency is inside the range the phaser was built to, which is above 0 Hz and
                // below Nyquist, so the design exists.
                let stage = OrthogonalAllPass::new(Hz::new(frequency), self.sample_rate)
                    .unwrap_or(OrthogonalAllPass::IDENTITY);
                let mut v = x + last * feedback.at(i);
                for s in chain.iter_mut() {
                    v = stage.tick(s, v);
                }
                last = v;
                *y = v;
            }
            self.last[c] = last;
            if !(last.is_finite() && chain.iter().all(OrthogonalAllPass::<F>::is_finite)) {
                chain.fill(OrthogonalAllPassState::default());
                self.last[c] = F::ZERO;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
