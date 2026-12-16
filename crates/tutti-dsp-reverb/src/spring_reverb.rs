//! [`SpringReverb`]: a spring's dispersive echoes, after Valimaki, Parker and Abel, "Parametric
//! spring reverberation effect", *Journal of the Audio Engineering Society* 58(7/8), 2010.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::num::NonZeroUsize;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::{AllPassForm, DelayFilter, DelayLine};
use tutti_dsp_interpolation::{Lerp, Ramp};
use tutti_dsp_section::{OnePole, OnePoleState};
use tutti_units::{
    AllPassCoefficient, Bipolar, Feedback, Hz, Latency, Mix, PerTripDecay, SampleRate, Samples,
    Seconds, Tail,
};

use crate::chunk::{CHUNK, ramp_chunks};
use crate::network::echo_train_smooth;
use crate::{Absorption, AbsorptionError, Fdn, Line, Matrix, MaxDecay, Network, Stage};

/// The stretched unit delay `K` of every all-pass, in frames.
const STRETCH: NonZeroUsize = NonZeroUsize::new(4).unwrap();
/// The all-pass coefficient of the low cascade at full dispersion.
const LOW_COEFFICIENT: f64 = 0.6;
/// The all-pass coefficient of the high cascade at full dispersion.
const HIGH_COEFFICIENT: f64 = 0.3;
/// The most stages in a cascade.
pub const MAX_STAGES: usize = 512;
/// The lowest tone cutoff.
const MIN_TONE: Hz = Hz::new(20.0);

/// Why a [`SpringReverb`] cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SpringError {
    /// A cascade has from one to [`MAX_STAGES`] all-passes.
    #[error("a cascade has 1 to {MAX_STAGES} all-passes, not {0}")]
    Stages(usize),
    /// The loop delay is outside 5 ms to 1 s.
    #[error("the spring length {0:?} is outside 5 ms to 1 s")]
    Length(Seconds),
    /// The reverb has no channel.
    #[error("the reverb has no channel")]
    Width,
}

/// Why a [`SpringReverb`] cannot be aimed.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SpringControlError {
    /// The decay time is not above zero.
    #[error(transparent)]
    Decay(#[from] AbsorptionError),
    /// The tone is not a finite frequency.
    #[error("the tone {0:?} is not finite")]
    Tone(Hz),
}

/// What a [`SpringReverb`] is built to: fixed at construction, since it sets the lines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringLayout {
    /// The channels: each is a spring of its own.
    pub width: ChannelCount,
    /// The all-passes in each cascade, `1..=512`: the more, the longer and the more audible the chirp.
    pub stages: usize,
    /// The loop delay, from 5 ms to 1 s: the time between a spring's echoes, before the chirp's own
    /// delay. At least one chunk of 32 frames, whatever the rate.
    pub length: Seconds,
    /// The longest decay the controls may ask for.
    pub max_decay: MaxDecay,
}

impl SpringLayout {
    /// Forty stages and a loop of 40 ms on two channels.
    pub const DEFAULT: Self = Self {
        width: ChannelCount::STEREO,
        stages: 40,
        length: Seconds::new(0.04),
        max_decay: MaxDecay::DEFAULT,
    };
}

impl Default for SpringLayout {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// What a [`SpringReverb`] is told.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringControls {
    /// The reverberation time of the slowest trip (the loop delay, the chirp's delay at DC and the
    /// tone's): from 50 ms to the layout's [`MaxDecay`], held to them. A loop that cannot hold it (its
    /// gain is held at the [`Feedback`] ceiling) rings at that ceiling.
    pub decay: Seconds,
    /// The cutoff of the loop's one-pole low-pass, held from 20 Hz; at or above Nyquist it is no filter.
    pub tone: Hz,
    /// How far the chirp is dispersed: 0 is a plain delay and 1 the coefficients of 0.6 for the low
    /// cascade and 0.3 for the high one.
    pub dispersion: Mix,
}

impl SpringControls {
    /// A decay of 2 s, a 4 kHz tone and full dispersion.
    pub const DEFAULT: Self = Self {
        decay: Seconds::new(2.0),
        tone: Hz::new(4_000.0),
        dispersion: Mix::WET,
    };
}

impl Default for SpringControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One channel's spring: the loop's line, its two cascades and the tone's state.
#[derive(Clone, Debug)]
struct Spring<F> {
    line: DelayLine<F>,
    low: Box<[DelayFilter<F>]>,
    high: Box<[DelayFilter<F>]>,
    tone: OnePoleState<F>,
}

/// A spring's dispersive echoes: a signal that goes round a loop of a delay of `N` frames, a pair of
/// cascades of `M` first-order all-passes whose unit delay is stretched to `K = 4` frames,
/// `A(z) = (z^-K - g) / (1 - g z^-K)`, and a one-pole low-pass (the tone). A spring carries a pulse as
/// a chirp, its high frequencies faster than its low ones: each all-pass has the group delay
/// `K (1 - g^2) / (1 + g^2 - 2 g cos(w K))` frames at `w`, for `g > 0` greatest at DC,
/// `K (1 + g) / (1 - g)`, and least at `w K = pi`, `K (1 - g) / (1 + g)`, so the lows arrive later.
/// Two cascades of the same `M` and `K` run side by side, the low at the coefficient `0.6` scaled by
/// the dispersion and the high at `0.3` scaled by it, and their mean is the spring's path
/// `P = (A_low + A_high) / 2`, of magnitude at most one.
///
/// The echo is that path in the loop `L(z) = g_loop T(z) z^-N P(z)`. `|P| <= 1` and `|T| <= 1`, so
/// `|L| <= g_loop < 1` at every frequency and the loop is stable whatever the dispersion and tone. The
/// loop gain is set so that the slowest trip (`N`, the DC group delay of the low cascade and the
/// tone's) falls 60 dB in the decay time: `g_loop = 10^(-3 T_trip / (t fs))`, held under
/// [`Feedback::MAX_STABLE`]. The output is the path's output, so the first echo is at `N` and the
/// chirp's own delay.
///
/// The decay, tone and dispersion move on ramps the reverb owns, 20 ms in chunks of 32 frames. A NaN
/// or an infinity that reaches a channel resets it after the block that wrote it. The reverb is the
/// [`Network`] of one loop of the slowest trip at `g_loop` ([`network`](Self::network)).
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_reverb::{SpringControls, SpringLayout, SpringReverb};
/// use tutti_units::SampleRate;
///
/// let rate = SampleRate::HZ_48000;
/// let mut spring = SpringReverb::<f32>::new(&SpringLayout::DEFAULT, rate).unwrap();
/// spring.retarget(&SpringControls::DEFAULT).unwrap();
/// spring.jump_to_target();
/// let mut input = [0.0f32; 2 * 4_800];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 2 * 4_800];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::STEREO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// spring.process(&mut block).unwrap();
/// // A channel with no input stays silent.
/// assert!(output[4_800..].iter().all(|&y| y == 0.0));
/// assert!(output[..4_800].iter().any(|&y| y != 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct SpringReverb<F> {
    rate: SampleRate,
    max_decay: MaxDecay,
    width: ChannelCount,
    /// The loop delay `N` in frames.
    length: usize,
    stages: usize,
    springs: Box<[Spring<F>]>,
    /// The decay time in seconds, the tone's decay pole and the dispersion, stepped once a chunk.
    decay: Ramp<F>,
    tone: Ramp<F>,
    dispersion: Ramp<F>,
    /// The controls aimed at, for the model.
    aimed: (f64, f64, f64),
    into: usize,
}

/// The frames a trip takes at DC: the loop delay, the low cascade and the tone: `N + M K (1 + g) /
/// (1 - g) + p / (1 - p)`.
fn trip_frames(length: usize, stages: usize, g_low: f64, tone_pole: f64) -> f64 {
    length as f64
        + stages as f64 * STRETCH.get() as f64 * (1.0 + g_low) / (1.0 - g_low)
        + tone_pole / (1.0 - tone_pole)
}

/// The loop gain that makes a trip of `trip` frames fall 60 dB in `decay` seconds, held under
/// [`Feedback::MAX_STABLE`].
fn loop_gain(trip: f64, decay: f64, rate: SampleRate) -> f64 {
    libm::pow(10.0, -3.0 * trip / (decay * rate.get())).min(Feedback::MAX_STABLE.get())
}

impl<F: Float + Lerp> SpringReverb<F> {
    /// A silent spring of `layout` at `rate`, on the default controls and at rest on them. Allocates
    /// the lines.
    ///
    /// # Errors
    ///
    /// [`SpringError`] for a cascade of no stage or more than [`MAX_STAGES`], a loop outside 5 ms to
    /// 1 s and no channel.
    pub fn new(layout: &SpringLayout, rate: SampleRate) -> Result<Self, SpringError> {
        if layout.stages == 0 || layout.stages > MAX_STAGES {
            return Err(SpringError::Stages(layout.stages));
        }
        if !(0.005..=1.0).contains(&layout.length.get()) {
            return Err(SpringError::Length(layout.length));
        }
        if layout.width == ChannelCount::EMPTY {
            return Err(SpringError::Width);
        }
        let length = (libm::round(layout.length.get() * rate.get()) as usize).max(CHUNK);
        let cascade = || -> Box<[DelayFilter<F>]> {
            (0..layout.stages)
                .map(|_| {
                    DelayFilter::allpass(AllPassForm::Lattice, STRETCH, AllPassCoefficient::NEUTRAL)
                })
                .collect()
        };
        let steps = Samples::new(ramp_chunks(rate));
        let springs: Vec<Spring<F>> = (0..layout.width.count())
            .map(|_| Spring {
                line: DelayLine::new(Samples::new(length)),
                low: cascade(),
                high: cascade(),
                tone: OnePoleState::ZERO,
            })
            .collect();
        let mut spring = Self {
            rate,
            max_decay: layout.max_decay,
            width: layout.width,
            length,
            stages: layout.stages,
            springs: springs.into_boxed_slice(),
            decay: Ramp::new(F::ONE).steps(steps),
            tone: Ramp::new(F::ZERO).steps(steps),
            dispersion: Ramp::new(F::ZERO).steps(steps),
            aimed: (0.0, 0.0, 0.0),
            into: 0,
        };
        // The default controls are in range, so they are never refused.
        spring.retarget(&SpringControls::DEFAULT).ok();
        spring.jump_to_target();
        Ok(spring)
    }

    /// Aims the decay, tone and dispersion at those of `controls`, each moving in a line over 20 ms.
    /// No allocation.
    ///
    /// # Errors
    ///
    /// [`SpringControlError`] for a decay that is not above zero or is NaN, and a tone that is not
    /// finite; the reverb is left as it was.
    pub fn retarget(&mut self, controls: &SpringControls) -> Result<(), SpringControlError> {
        let aimed = self.hold(controls)?;
        self.aimed = aimed;
        let (decay, pole, dispersion) = aimed;
        for (ramp, to) in [
            (&mut self.decay, decay),
            (&mut self.tone, pole),
            (&mut self.dispersion, dispersion),
        ] {
            let to = F::from_design(to);
            if to != ramp.target() {
                ramp.retarget(to);
            }
        }
        Ok(())
    }

    /// The decay time, the tone's decay pole and the dispersion that `controls` ask for once held to
    /// their ranges: what [`retarget`](Self::retarget) aims at.
    fn hold(&self, controls: &SpringControls) -> Result<(f64, f64, f64), SpringControlError> {
        let t = controls.decay;
        if t.get().is_nan() || t.get() <= 0.0 {
            return Err(AbsorptionError::Decay(t).into());
        }
        if !controls.tone.get().is_finite() {
            return Err(SpringControlError::Tone(controls.tone));
        }
        let decay = t
            .get()
            .clamp(MaxDecay::MIN.get(), self.max_decay.get().get());
        // At or above Nyquist the low-pass is no filter: a pole of 0 moves the value in one step.
        let cutoff = controls.tone.get().max(MIN_TONE.get());
        let pole = if cutoff >= 0.5 * self.rate.get() {
            0.0
        } else {
            OnePole::<f64>::from_cutoff(Hz::new(cutoff), self.rate).decay()
        };
        Ok((decay, pole, controls.dispersion.get()))
    }

    /// Rests the three controls on their targets now, so a first design sounds whole.
    pub fn jump_to_target(&mut self) {
        for ramp in [&mut self.decay, &mut self.tone, &mut self.dispersion] {
            ramp.jump_to_target();
        }
    }

    /// Silences the lines, the cascades and the tone, and counts the chunks from here. The controls
    /// keep their targets. No allocation.
    pub fn reset(&mut self) {
        for s in &mut self.springs {
            s.line.reset();
            for f in s.low.iter_mut().chain(&mut s.high) {
                f.reset();
            }
            s.tone = OnePoleState::ZERO;
        }
        self.into = 0;
    }

    /// The processing latency: none, the echoes are the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// The reverb as a [`Network`] at the controls it is aimed at: one line of the slowest trip at the
    /// loop gain. Allocates: it is a control-side answer.
    #[must_use]
    pub fn network(&self) -> Network {
        self.model(self.aimed)
    }

    fn model(&self, (decay, pole, dispersion): (f64, f64, f64)) -> Network {
        let trip = trip_frames(self.length, self.stages, LOW_COEFFICIENT * dispersion, pole);
        let gain = PerTripDecay::clamped(loop_gain(trip, decay, self.rate));
        let line = Line::new(
            NonZeroUsize::new(libm::ceil(trip) as usize).unwrap_or(NonZeroUsize::MIN),
            Absorption::new(gain, 0.0).unwrap_or(Absorption::LOSSLESS),
        );
        Network {
            rate: self.rate,
            stages: alloc::vec![Stage::Fdn(Fdn::new(alloc::vec![line], Matrix::Diagonal))],
        }
    }

    /// How long it rings after its input stops, until it is [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR)
    /// down, for the controls it is aimed at and those it is leaving, whichever are slower: the
    /// network's echo train. No allocation.
    #[must_use]
    pub fn tail(&self) -> Tail {
        let decay: f64 = self.decay.now().max(self.decay.target()).into();
        let pole: f64 = self.tone.now().max(self.tone.target()).into();
        let dispersion: f64 = self.dispersion.now().max(self.dispersion.target()).into();
        self.ring(decay, pole, dispersion)
    }

    /// How long it would ring at `controls`, as [`tail`](Self::tail) after they were
    /// [aimed](Self::retarget) at and the ramps had settled: the reverb is not touched. The
    /// controls are held as `retarget` holds them, and one it would refuse (a decay that is not
    /// above zero, a tone that is not finite) answers the [ceiling](Self::tail_ceiling). It does
    /// not fall as the decay, the dispersion or the tone's darkness rises.
    /// [`tail`](Self::tail) while the ramps move is the longer of `tail_at` of the controls they
    /// leave and of those they go to, per control.
    #[must_use]
    pub fn tail_at(&self, controls: &SpringControls) -> Tail {
        let Ok((decay, pole, dispersion)) = self.hold(controls) else {
            return self.tail_ceiling();
        };
        let through = |x: f64| -> f64 { F::from_design(x).into() };
        self.ring(through(decay), through(pole), through(dispersion))
    }

    /// The longest [`tail`](Self::tail) any controls make: the layout's [`MaxDecay`] at full
    /// dispersion with the tone at its lowest. A node declares this as the ceiling and narrows it per
    /// block.
    #[must_use]
    pub fn tail_ceiling(&self) -> Tail {
        let pole = OnePole::<f64>::from_cutoff(MIN_TONE, self.rate).decay();
        self.ring(self.max_decay.get().get(), pole, 1.0)
    }

    /// The frames the echoes ring at these controls, erring long, and not falling as a control
    /// rises. The echoes of a loop of `trip` frames at gain `g` fall to the floor in `x = ln floor
    /// / ln g` trips, each `trip + 2` frames with the frames a read spreads an echo over, so `(1 + x)
    /// (trip + 2)`. Here `g` follows the trip (it is the gain that makes the trip fall 60 dB in
    /// `decay`), so `x` is `decay fs / trip` and the figure is `decay fs + trip + 2 + 2 decay fs /
    /// trip`, which is convex in the trip and falls where a longer trip is a shorter ring (a trip
    /// under `sqrt(2 decay fs)`). The figure is the larger of this trip's and the shortest trip's
    /// (no dispersion, no tone), which the convexity makes the largest over every trip between them:
    /// a longer trip never gives a shorter tail.
    fn ring(&self, decay: f64, pole: f64, dispersion: f64) -> Tail {
        let figure = |trip: f64| echo_train_smooth(trip, loop_gain(trip, decay, self.rate)).get();
        let trip = trip_frames(self.length, self.stages, LOW_COEFFICIENT * dispersion, pole);
        let shortest = trip_frames(self.length, self.stages, 0.0, 0.0);
        Tail::Finite(Samples::new(figure(trip).max(figure(shortest))))
    }

    /// Runs channel `c` of the block's input through spring `c` into channel `c` of its output. No
    /// allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the layout's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let frames = block.frames().get();
        let (input, mut output) = block.split();
        let mut at = 0;
        while at < frames {
            if self.into == 0 {
                for ramp in [&mut self.decay, &mut self.tone, &mut self.dispersion] {
                    ramp.advance(Samples::new(1));
                }
            }
            let run = (CHUNK - self.into).min(frames - at);
            let (decay, pole, dispersion): (f64, f64, f64) = (
                self.decay.now().into(),
                self.tone.now().into(),
                self.dispersion.now().into(),
            );
            let (g_low, g_high) = (LOW_COEFFICIENT * dispersion, HIGH_COEFFICIENT * dispersion);
            let trip = trip_frames(self.length, self.stages, g_low, pole);
            let feedback = F::from_design(loop_gain(trip, decay, self.rate));
            let tone = OnePole::Decay(self.tone.now());
            let half = F::from_design(0.5);
            for (c, spring) in self.springs.iter_mut().enumerate() {
                for (filters, g) in [(&mut spring.low, g_low), (&mut spring.high, g_high)] {
                    for f in filters.iter_mut() {
                        f.retarget(Bipolar::clamped(g));
                    }
                }
                // The loop delay reaches back at least a chunk, so the chunk's echoes are all in the line
                // before it starts: frame `k` of the chunk reads `N - 1 - k` back.
                let mut low = [F::ZERO; CHUNK];
                for (k, z) in low[..run].iter_mut().enumerate() {
                    *z = spring.line.read_whole(Samples::new(self.length - 1 - k));
                }
                let mut high = low;
                for f in spring.low.iter_mut() {
                    f.process(&mut low[..run]);
                }
                for f in spring.high.iter_mut() {
                    f.process(&mut high[..run]);
                }
                let x = &input.plane(c)[at..at + run];
                let y = &mut output.plane_mut(c)[at..at + run];
                for k in 0..run {
                    let path = half * (low[k] + high[k]);
                    y[k] = path;
                    let fed = feedback * tone.step(&mut spring.tone, path);
                    spring.line.push(x[k] + fed);
                }
            }
            self.into = (self.into + run) % CHUNK;
            at += run;
        }
        for spring in &mut self.springs {
            if !spring.line.is_finite() {
                // A channel's loop holds a NaN or an infinity: this channel is dropped, the others
                // keep theirs.
                spring.line.reset();
                for f in spring.low.iter_mut().chain(&mut spring.high) {
                    f.reset();
                }
                spring.tone = OnePoleState::ZERO;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
