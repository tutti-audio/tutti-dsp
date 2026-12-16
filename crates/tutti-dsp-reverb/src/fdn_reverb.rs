//! [`FdnReverb`]: a feedback delay network reverberator (Julius O. Smith, *Physical Audio Signal
//! Processing*, "Feedback Delay Networks"; Jot and Chaigne 1991).

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::num::NonZeroUsize;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
use tutti_dsp_interpolation::{Lerp, Ramp};
use tutti_dsp_section::{OnePole, OnePoleState};
use tutti_units::{Latency, ReadPosition, SampleRate, Samples, Seconds, Tail};

use crate::chunk::{CHUNK, mix_down, ramp_chunks};
use crate::{
    Absorption, AbsorptionError, Fdn, Line, Matrix, MatrixError, MaxDecay, Network, Stage,
};

/// The most delay lines a network has.
pub const MAX_LINES: usize = 64;

/// The line lengths at 44.1 kHz of [`FdnLayout::tuned`], values near primes so that the delays share
/// few factors.
const LENGTHS: [usize; 16] = [
    1031, 1327, 1523, 1801, 2053, 2287, 2621, 2999, 3331, 3571, 3911, 4241, 4549, 4793, 5099, 5393,
];

/// Why an [`FdnReverb`] cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum FdnError {
    /// A network has from one to [`MAX_LINES`] lines.
    #[error("a network has 1 to {MAX_LINES} lines, not {0}")]
    Lines(usize),
    /// The output has no channel.
    #[error("the output has no channel")]
    Width,
    /// The matrix does not mix this many lines.
    #[error(transparent)]
    Matrix(#[from] MatrixError),
}

/// What an [`FdnReverb`] is built to: the lines, how they mix and how many channels it outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct FdnLayout {
    /// The length of each line in frames: they should share few factors.
    pub lengths: Vec<NonZeroUsize>,
    /// The feedback matrix.
    pub matrix: Matrix,
    /// The output channels. Line `i` feeds channel `i mod width`, scaled by `sqrt(width / N)` so
    /// that the output has the energy of the lines.
    pub width: ChannelCount,
    /// The longest decay the controls may ask for.
    pub max_decay: MaxDecay,
}

impl FdnLayout {
    /// The first `lines` (at most 16) of a table of lengths near primes, from 1031 to 5393 frames at
    /// 44.1 kHz, scaled to `rate`; a Householder matrix, a stereo output and the default longest decay.
    #[must_use]
    pub fn tuned(rate: SampleRate, lines: usize) -> Self {
        let lengths = LENGTHS
            .iter()
            .take(lines)
            .map(|&m| {
                let frames = libm::round(rate.get() / 44_100.0 * m as f64) as usize;
                NonZeroUsize::new(frames.min(1 << 20)).unwrap_or(NonZeroUsize::MIN)
            })
            .collect();
        Self {
            lengths,
            matrix: Matrix::Householder,
            width: ChannelCount::STEREO,
            max_decay: MaxDecay::DEFAULT,
        }
    }
}

/// What an [`FdnReverb`] is told: the decay times at DC and at Nyquist, which become each line's
/// [`Absorption`] (Jot's design, so every line decays alike).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FdnControls {
    /// The time to fall 60 dB at DC: from 50 ms to the layout's [`MaxDecay`], held to it, or
    /// infinite for a loop that never decays.
    pub low: Seconds,
    /// The time at Nyquist, no longer than `low`.
    pub high: Seconds,
}

impl FdnControls {
    /// Two seconds, darker above: 2 s at DC and 1.2 s at Nyquist.
    pub const DEFAULT: Self = Self {
        low: Seconds::new(2.0),
        high: Seconds::new(1.2),
    };

    /// A loop that never decays: the lossless prototype.
    pub const LOSSLESS: Self = Self {
        low: Seconds::new(f64::INFINITY),
        high: Seconds::new(f64::INFINITY),
    };
}

impl Default for FdnControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One line's coefficients: the gain and the damping its [`Absorption`] makes.
#[derive(Clone, Copy, Debug)]
struct Coefficients<F> {
    gain: F,
    damping: OnePole<F>,
}

/// A feedback delay network of `N` lines: `s[n + M_i] = A G(s[n]) + b x[n]`, the output the sum of
/// the lines' own outputs (before their absorption, so nothing sounds before the shortest line has
/// gone round and the loop gain is the network's).
///
/// Each line's output goes through its [`Absorption`] `G_i`, the matrix mixes the `N` of them and the
/// input is added back in. Lines of a mixing [`Matrix`] with absorption at gain one are lossless: the
/// energy in the lines is kept for ever. The decay times are the controls ([`FdnControls`]): at DC and
/// at Nyquist they become every line's gain and one-pole damping, designed for that line's length, so
/// all the lines decay at one rate and the reverb at the times asked for (PASP: `g_i =
/// 10^(-3 M_i T / T60(0))`). The input is the mean of the input's channels and `b` has gain
/// `1 / sqrt(N)` on every line and the opposite sign on the last, which is not an eigenvector of the
/// Householder matrix, so a mixing matrix spreads it.
///
/// The controls move on ramps the reverb owns, 20 ms in chunks of 32 frames. A NaN or an infinity
/// that reaches a line resets the whole network after the block that wrote it (the lines are
/// coupled). It is the [`Network`] [`network`](Self::network) returns, and its tail is that value's.
///
/// # Examples
///
/// A lossless network of four lines keeps the energy of an impulse for ever:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_reverb::{FdnControls, FdnLayout, FdnReverb};
/// use tutti_units::{SampleRate, Tail};
///
/// let rate = SampleRate::HZ_48000;
/// let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 4), rate).unwrap();
/// reverb.retarget(&FdnControls::LOSSLESS).unwrap();
/// reverb.jump_to_target();
/// assert_eq!(reverb.tail(), Tail::Unbounded);
///
/// let mut input = [0.0f32; 4_800];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 2 * 4_800];
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// reverb.process(&mut block).unwrap();
/// // Nothing sounds before the shortest line (1031 frames at 44.1 kHz, 1122 at 48) has gone round.
/// assert!(output[..1_100].iter().all(|&y| y == 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct FdnReverb<F> {
    rate: SampleRate,
    matrix: Matrix,
    width: ChannelCount,
    max_decay: MaxDecay,
    lines: Box<[DelayLine<F>]>,
    /// Where each line's output is read: its length.
    reads: Box<[ReadPosition]>,
    stores: Box<[OnePoleState<F>]>,
    coefficients: Box<[Coefficients<F>]>,
    /// The input gains `b`.
    input: Box<[F]>,
    /// The scale of a channel's sum of lines, `sqrt(width / N)`.
    output: F,
    /// The decay rates at DC and at Nyquist, in decades (60 dB) a second, stepped once a chunk.
    low: Ramp<F>,
    high: Ramp<F>,
    /// Frames of the current chunk already run: 0 at a chunk's start.
    into: usize,
    /// The line outputs and the mixed feedback of a frame.
    outs: Box<[F]>,
    mixed: Box<[F]>,
    /// The network at the controls it is aimed at, and the slower of that and the one it left while
    /// the ramps move: the longest it can ring.
    aimed: Fdn,
    bound: Fdn,
    /// The tail at the layout's longest decay.
    ceiling: Tail,
}

impl<F: Float + Lerp> FdnReverb<F> {
    /// A silent network of `layout` at `rate`, on the default controls and at rest on them.
    /// Allocates the lines.
    ///
    /// # Errors
    ///
    /// [`FdnError`] for no lines or more than [`MAX_LINES`], an output of no channel, and a matrix
    /// that does not mix this many lines (a Hadamard matrix of a number that is not a power of two).
    pub fn new(layout: &FdnLayout, rate: SampleRate) -> Result<Self, FdnError> {
        let n = layout.lengths.len();
        if n == 0 || n > MAX_LINES {
            return Err(FdnError::Lines(n));
        }
        if layout.width == ChannelCount::EMPTY {
            return Err(FdnError::Width);
        }
        layout.matrix.check(n)?;
        let unit = |m: &NonZeroUsize| Line {
            length: *m,
            absorption: Absorption::LOSSLESS,
        };
        let model = Fdn {
            lines: layout.lengths.iter().map(unit).collect(),
            matrix: layout.matrix,
        };
        let sign = |i: usize| if n > 2 && i + 1 == n { -1.0 } else { 1.0 };
        let steps = Samples::new(ramp_chunks(rate));
        let mut reverb = Self {
            rate,
            matrix: layout.matrix,
            width: layout.width,
            max_decay: layout.max_decay,
            // The delay `M` of a line is read before the push that writes it, one nearer.
            lines: layout
                .lengths
                .iter()
                .map(|m| DelayLine::new(Samples::new(m.get())))
                .collect(),
            reads: layout
                .lengths
                .iter()
                .map(|m| ReadPosition::from_samples(Samples::new(m.get())))
                .collect(),
            stores: (0..n).map(|_| OnePoleState::ZERO).collect(),
            coefficients: (0..n)
                .map(|_| Coefficients {
                    gain: F::ZERO,
                    damping: OnePole::INSTANT,
                })
                .collect(),
            input: (0..n)
                .map(|i| F::from_design(sign(i) / libm::sqrt(n as f64)))
                .collect(),
            output: F::from_design(libm::sqrt(layout.width.count() as f64 / n as f64)),
            low: Ramp::new(F::ZERO).steps(steps),
            high: Ramp::new(F::ZERO).steps(steps),
            into: 0,
            outs: (0..n).map(|_| F::ZERO).collect(),
            mixed: (0..n).map(|_| F::ZERO).collect(),
            aimed: model.clone(),
            bound: model,
            ceiling: Tail::None,
        };
        let start = FdnControls::DEFAULT;
        reverb.aim(3.0 / start.low.get(), 3.0 / start.high.get());
        reverb.jump_to_target();
        reverb.ceiling = {
            let max = 3.0 / layout.max_decay.get().get();
            design(&mut reverb.bound, rate, max, max);
            let tail = reverb.bound.tail();
            reverb.rest_bound();
            tail
        };
        Ok(reverb)
    }

    /// Aims the decay times at those of `controls`: `low` is held to [`MaxDecay`] (and to 50 ms) unless
    /// it is infinite, and `high` to no more than `low`. Each rate moves in a line from where it is
    /// over 20 ms. No allocation.
    ///
    /// # Errors
    ///
    /// [`AbsorptionError`] for a time that is not above zero or is NaN, and for a `high` longer than
    /// `low`; the reverb is left as it was.
    pub fn retarget(&mut self, controls: &FdnControls) -> Result<(), AbsorptionError> {
        for t in [controls.low, controls.high] {
            if t.get().is_nan() || t.get() <= 0.0 {
                return Err(AbsorptionError::Decay(t));
            }
        }
        if controls.high > controls.low {
            return Err(AbsorptionError::HighLongerThanLow {
                low: controls.low,
                high: controls.high,
            });
        }
        let hold = |t: Seconds| {
            if t.get().is_infinite() {
                t.get()
            } else {
                t.get()
                    .clamp(MaxDecay::MIN.get(), self.max_decay.get().get())
            }
        };
        let (low, high) = (hold(controls.low), hold(controls.high.min(controls.low)));
        self.aim(3.0 / low, 3.0 / high);
        Ok(())
    }

    /// Aims the rates at `low` and `high` decades a second, the models with them.
    fn aim(&mut self, low: f64, high: f64) {
        let (was_low, was_high): (f64, f64) = (self.low.now().into(), self.high.now().into());
        self.low.retarget(F::from_design(low));
        self.high.retarget(F::from_design(high));
        design(&mut self.aimed, self.rate, low, high);
        // The slower of the two designs on each end is the smaller rate.
        design(
            &mut self.bound,
            self.rate,
            was_low.min(low),
            was_high.min(high),
        );
    }

    /// Rests both rates on their targets now, so a first design sounds whole.
    pub fn jump_to_target(&mut self) {
        self.low.jump_to_target();
        self.high.jump_to_target();
        self.rest_bound();
        self.set_coefficients();
    }

    /// Makes the bound the aimed design, line by line (a `clone_from` of the model would allocate).
    fn rest_bound(&mut self) {
        for (bound, aimed) in self.bound.lines.iter_mut().zip(&self.aimed.lines) {
            bound.absorption = aimed.absorption;
        }
    }

    /// Sets every line's gain and damping from the ramps' present rates.
    fn set_coefficients(&mut self) {
        let (low, high): (f64, f64) = (self.low.now().into(), self.high.now().into());
        for (c, line) in self.coefficients.iter_mut().zip(&self.aimed.lines) {
            let a = Absorption::from_decade_rates(line.length, low, high.max(low), self.rate);
            c.gain = F::from_design(a.gain().get());
            c.damping = OnePole::Decay(F::from_design(a.pole()));
        }
    }

    /// Silences the lines and the damping, and counts the chunks from here. The controls keep
    /// their targets. No allocation.
    pub fn reset(&mut self) {
        for line in &mut self.lines {
            line.reset();
        }
        self.stores.fill(OnePoleState::ZERO);
        self.into = 0;
    }

    /// The processing latency: none, the reverb is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long it rings after its input stops, until it is
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) down, erring long: [`Fdn::tail`] of the controls it
    /// is aimed at, or while the rates move of the slower of those and the ones it left.
    /// [`Tail::Unbounded`] for the lossless loop.
    #[must_use]
    pub fn tail(&self) -> Tail {
        if self.low.is_moving() || self.high.is_moving() {
            self.bound.tail()
        } else {
            self.aimed.tail()
        }
    }

    /// The longest finite [`tail`](Self::tail) any controls make: the layout's [`MaxDecay`] at DC and
    /// at Nyquist. A node declares this as the ceiling and narrows it per block; a lossless
    /// loop is unbounded, past it.
    #[must_use]
    pub fn tail_ceiling(&self) -> Tail {
        self.ceiling
    }

    /// The reverb as a [`Network`], at the controls it is aimed at: one feedback stage whose lines carry
    /// the [`Absorption`] designed for each length. Allocates: it is a control-side answer.
    #[must_use]
    pub fn network(&self) -> Network {
        Network {
            rate: self.rate,
            stages: alloc::vec![Stage::Fdn(self.aimed.clone())],
        }
    }

    /// Runs the mean of the block's input channels through the network into the output's channels
    /// (line `i` into channel `i mod width`). No allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Output`] when the block's output is not the layout's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_output(self.width)?;
        let frames = block.frames().get();
        let (input, mut output) = block.split();
        let scale = F::from_design(1.0 / input.channels().count().max(1) as f64);
        let width = self.width.count();
        let mut x = [F::ZERO; CHUNK];
        let mut at = 0;
        while at < frames {
            if self.into == 0 {
                self.low.advance(Samples::new(1));
                self.high.advance(Samples::new(1));
                self.set_coefficients();
            }
            let run = (CHUNK - self.into).min(frames - at);
            mix_down(&input, at, scale, &mut x[..run]);
            for (k, &x) in x[..run].iter().enumerate() {
                for (i, line) in self.lines.iter().enumerate() {
                    let y = line.loop_tap(self.reads[i], InterpolationMode::Nearest);
                    self.outs[i] = y;
                    let c = self.coefficients[i];
                    self.mixed[i] = c.gain * c.damping.step(&mut self.stores[i], y);
                }
                self.matrix.apply(&mut self.mixed);
                for (i, line) in self.lines.iter_mut().enumerate() {
                    line.push(self.input[i] * x + self.mixed[i]);
                }
                for c in 0..width {
                    let sum = self
                        .outs
                        .iter()
                        .skip(c)
                        .step_by(width)
                        .fold(F::ZERO, |s, &y| s + y);
                    output.plane_mut(c)[at + k] = sum * self.output;
                }
            }
            self.into = (self.into + run) % CHUNK;
            at += run;
        }
        if self.lines.iter().any(|l| !l.is_finite()) {
            self.reset();
        }
        Ok(())
    }
}

/// Writes into `fdn` the absorption of every line for the decay rates `low` and `high`, in decades a
/// second.
fn design(fdn: &mut Fdn, rate: SampleRate, low: f64, high: f64) {
    for line in &mut fdn.lines {
        line.absorption = Absorption::from_decade_rates(line.length, low, high.max(low), rate);
    }
}

#[cfg(test)]
mod tests;
