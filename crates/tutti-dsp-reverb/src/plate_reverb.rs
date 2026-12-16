//! [`PlateReverb`]: Dattorro's plate (Jon Dattorro, "Effect Design, Part 1: Reverberator and Other
//! Filters", *Journal of the Audio Engineering Society* 45(9), 1997).

use alloc::vec::Vec;
use core::num::NonZeroUsize;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::{AllPassForm, DelayFilter, DelayLine, InterpolationMode};
use tutti_dsp_interpolation::{Lerp, Ramp};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::{OnePole, OnePoleState, ring};
use tutti_units::{
    AllPassCoefficient, Hz, Latency, Mix, PerTripDecay, ReadPosition, SampleRate, Samples, Seconds,
    Tail,
};

use crate::chunk::{CHUNK, mix_down, ramp_chunks};
use crate::{Absorption, AbsorptionError, AllPass, Fdn, Line, Matrix, MaxDecay, Network, Stage};

/// The rate the paper's lengths are at.
const PAPER_RATE: f64 = 29_761.0;

/// The input diffusers, in series: the delay in frames at 29761 Hz and the coefficient (the paper's
/// input diffusion 1, then 2).
const INPUT_DIFFUSERS: [(usize, f64); 4] = [(142, 0.75), (107, 0.75), (379, 0.625), (277, 0.625)];

/// The decay diffusion 1 coefficient: negative, as the paper's figure notes.
const DECAY_DIFFUSION_1: f64 = -0.70;

/// One tank half's lengths at 29761 Hz.
#[derive(Clone, Copy, Debug)]
struct Half {
    /// The first lattice (decay diffusion 1).
    lattice1: usize,
    /// The delay after it.
    delay1: usize,
    /// The lattice after the damping (decay diffusion 2).
    lattice2: usize,
    /// The delay after it.
    delay2: usize,
}

/// The two tank halves, left then right.
const HALVES: [Half; 2] = [
    Half {
        lattice1: 672,
        delay1: 4453,
        lattice2: 1800,
        delay2: 3720,
    },
    Half {
        lattice1: 908,
        delay1: 4217,
        lattice2: 2656,
        delay2: 3163,
    },
];

/// Where inside a tank half an output tap reads.
#[derive(Clone, Copy, Debug)]
enum Point {
    Delay1,
    Lattice2,
    Delay2,
}

/// An output tap: `sign` times the signal `offset` frames (at 29761 Hz) into `point` of half `half`.
#[derive(Clone, Copy, Debug)]
struct OutTap {
    half: usize,
    point: Point,
    offset: usize,
    sign: f64,
}

const fn tap(half: usize, point: Point, offset: usize, sign: f64) -> OutTap {
    OutTap {
        half,
        point,
        offset,
        sign,
    }
}

/// The left and right output taps (the paper's table 2).
const OUTPUT_TAPS: [[OutTap; 7]; 2] = [
    [
        tap(1, Point::Delay1, 266, 1.0),
        tap(1, Point::Delay1, 2974, 1.0),
        tap(1, Point::Lattice2, 1913, -1.0),
        tap(1, Point::Delay2, 1996, 1.0),
        tap(0, Point::Delay1, 1990, -1.0),
        tap(0, Point::Lattice2, 187, -1.0),
        tap(0, Point::Delay2, 1066, -1.0),
    ],
    [
        tap(0, Point::Delay1, 353, 1.0),
        tap(0, Point::Delay1, 3627, 1.0),
        tap(0, Point::Lattice2, 1228, -1.0),
        tap(0, Point::Delay2, 2673, 1.0),
        tap(1, Point::Delay1, 2111, -1.0),
        tap(1, Point::Lattice2, 335, -1.0),
        tap(1, Point::Delay2, 121, -1.0),
    ],
];

/// The gain of every output tap (the paper's 0.6).
const OUTPUT_GAIN: f64 = 0.6;

/// The lowest bandwidth: 10 Hz; the highest is 0.9 of Nyquist.
const MIN_BANDWIDTH: Hz = Hz::new(10.0);

/// The largest damping pole.
const MAX_DAMPING: f64 = 0.999;

/// A paper length scaled to `rate`: `max(1, round(n * rate / 29761))` frames.
fn scaled(paper: usize, rate: SampleRate) -> NonZeroUsize {
    let frames = libm::round(paper as f64 * rate.get() / PAPER_RATE) as usize;
    NonZeroUsize::new(frames.min(1 << 20)).unwrap_or(NonZeroUsize::MIN)
}

/// Why a [`PlateReverb`] cannot be aimed.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PlateError {
    /// The decay time is not above zero.
    #[error(transparent)]
    Decay(#[from] AbsorptionError),
    /// The bandwidth is not a finite frequency.
    #[error("the bandwidth {0:?} is not finite")]
    Bandwidth(Hz),
}

/// What a [`PlateReverb`] is told.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlateControls {
    /// The reverberation time of the tank's loop of the eight delays, `T` frames, at the gain the decay
    /// asks for: from 50 ms to the reverb's [`MaxDecay`], held to them. The lattices lengthen each
    /// trip at some frequencies, so the slowest frequency falls in up to 1.4 times this and the
    /// network says by how much; the damping shortens it.
    pub decay: Seconds,
    /// The damping: the pole of the one-pole low-pass in each half, `damping * 0.999`.
    pub damping: Mix,
    /// The input bandwidth: the cutoff of the one-pole low-pass the input goes through, held from
    /// 10 Hz to 0.9 of Nyquist.
    pub bandwidth: Hz,
}

impl PlateControls {
    /// The paper's table 1 where it names a figure: the RT60 of its decay of 0.5 (1.8 s), a damping of
    /// 0.0005 and a bandwidth of 20 kHz (the paper's 0.9995 is nearly transparent).
    pub const DEFAULT: Self = Self {
        decay: Seconds::new(1.8),
        damping: Mix::new(0.0005).unwrap(),
        bandwidth: Hz::new(20_000.0),
    };
}

impl Default for PlateControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One tank half: its lattices and delays and the damping's state.
#[derive(Clone, Debug)]
struct TankHalf<F> {
    lattice1: DelayLine<F>,
    delay1: DelayLine<F>,
    lattice2: DelayLine<F>,
    delay2: DelayLine<F>,
    damped: OnePoleState<F>,
    /// The four lengths in frames.
    lengths: [NonZeroUsize; 4],
}

/// The plate: the mean of the input's channels through a one-pole low-pass (the bandwidth) and four
/// lattice all-passes in series (the input diffusers) into a tank of two halves wired in a figure
/// eight, and seven taps inside the tank on each of two output channels.
///
/// A half is a lattice all-pass (decay diffusion 1), a delay, a one-pole damping low-pass, the decay
/// gain, a second lattice (decay diffusion 2), a delay and the decay gain again, each half fed the
/// diffused input and the other half's output. The lengths and the output taps are the paper's
/// tables 1 and 2, scaled from 29761 Hz to the rate. A trip round the loop passes the decay gain
/// four times, so the loop gain is `c^4` and the loop is `T` frames, the sum of the eight delays: the
/// decay control is the time `-3 T / (fs log10 c^4)`, and `c` follows from it, with decay diffusion 2
/// at `c + 0.15` held to `0.25..=0.5` as the paper says. The paper's modulation of the first lattices
/// is not here.
///
/// A lattice is `v[n] = x[n] + g v[n - D]`, `y[n] = v[n - D] - g v[n]` (PASP, "Allpass Filters"), a
/// damping `y[n] = (1 - p) x[n] + p y[n - 1]`. The decay, damping and bandwidth move on ramps the
/// reverb owns, 20 ms in chunks of 32 frames. A NaN or an infinity that reaches the tank resets
/// everything after the block that wrote it.
///
/// The plate's decay and tail are those of a [`Network`] ([`network`](Self::network)): the input
/// diffusers as an all-pass stage and the tank as one loop at the gain `c^4` whose length is the
/// longest trip any frequency takes: `T` plus what the lattices add to it at their group delay
/// (an all-pass has unit gain, so the frequency with the longest trip falls slowest, and the network
/// says how long that takes; the damping only shortens it). The decay control names the time of the
/// loop of `T` frames, and the slowest frequency falls in up to 1.4 times that.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_reverb::{MaxDecay, PlateControls, PlateReverb};
/// use tutti_units::SampleRate;
///
/// let mut plate = PlateReverb::<f32>::new(SampleRate::HZ_48000, MaxDecay::DEFAULT);
/// plate.retarget(&PlateControls::DEFAULT).unwrap();
/// plate.jump_to_target();
/// let mut input = [0.0f32; 4_800];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 2 * 4_800];
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// plate.process(&mut block).unwrap();
/// assert!(output.iter().any(|&y| y != 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct PlateReverb<F> {
    rate: SampleRate,
    max_decay: MaxDecay,
    bandwidth: OnePoleState<F>,
    input: Vec<DelayFilter<F>>,
    halves: [TankHalf<F>; 2],
    /// The output taps at the rate, `(half, point, delay, sign)`.
    taps: [[(usize, Point, ReadPosition, F); 7]; 2],
    /// The decay gain `c`, the damping pole and the bandwidth pole's decay, stepped once a chunk.
    decay: Ramp<F>,
    damping: Ramp<F>,
    band: Ramp<F>,
    /// The decay gain `c` the controls aim at, in `f64`.
    aimed_gain: f64,
    aimed_pole: f64,
    aimed_band: f64,
    into: usize,
    /// The loop length `T` in frames.
    loop_frames: usize,
}

impl<F: Float + Lerp> PlateReverb<F> {
    /// A silent plate at `rate` whose decay is held to `max_decay`, on the default controls and at
    /// rest on them. Allocates the lines.
    #[must_use]
    pub fn new(rate: SampleRate, max_decay: MaxDecay) -> Self {
        let input = INPUT_DIFFUSERS
            .iter()
            .map(|&(n, g)| {
                DelayFilter::allpass(
                    AllPassForm::Lattice,
                    scaled(n, rate),
                    AllPassCoefficient::clamped(g),
                )
            })
            .collect();
        let half = |h: Half| {
            let lengths = [h.lattice1, h.delay1, h.lattice2, h.delay2].map(|n| scaled(n, rate));
            let line = |m: NonZeroUsize| DelayLine::new(Samples::new(m.get()));
            TankHalf {
                lattice1: line(lengths[0]),
                delay1: line(lengths[1]),
                lattice2: line(lengths[2]),
                delay2: line(lengths[3]),
                damped: OnePoleState::ZERO,
                lengths,
            }
        };
        let taps = OUTPUT_TAPS.map(|side| {
            side.map(|t| {
                let at = ReadPosition::from_samples(Samples::new(scaled(t.offset, rate).get()));
                (t.half, t.point, at, F::from_design(t.sign * OUTPUT_GAIN))
            })
        });
        let halves = HALVES.map(half);
        let loop_frames = halves
            .iter()
            .flat_map(|h| h.lengths)
            .map(NonZeroUsize::get)
            .sum();
        let steps = Samples::new(ramp_chunks(rate));
        let mut plate = Self {
            rate,
            max_decay,
            bandwidth: OnePoleState::ZERO,
            input,
            halves,
            taps,
            decay: Ramp::new(F::ZERO).steps(steps),
            damping: Ramp::new(F::ZERO).steps(steps),
            band: Ramp::new(F::ZERO).steps(steps),
            aimed_gain: 0.0,
            aimed_pole: 0.0,
            aimed_band: 0.0,
            into: 0,
            loop_frames,
        };
        // The default controls are in range, so they are never refused.
        plate.retarget(&PlateControls::DEFAULT).ok();
        plate.jump_to_target();
        plate
    }

    /// The decay gain `c` of a decay time: `(10^(-3 T / (T60 fs)))^(1/4)`.
    fn gain_for(&self, decay: f64) -> f64 {
        libm::pow(
            10.0,
            -3.0 * self.loop_frames as f64 / (decay * self.rate.get()) / 4.0,
        )
    }

    /// Aims the decay, damping and bandwidth at those of `controls`, each moving in a line over
    /// 20 ms. The decay is held from 50 ms to [`MaxDecay`], the bandwidth from 10 Hz to 0.9 of
    /// Nyquist. No allocation.
    ///
    /// # Errors
    ///
    /// [`PlateError`] for a decay that is not above zero or is NaN, and a bandwidth that is not
    /// finite; the plate is left as it was.
    pub fn retarget(&mut self, controls: &PlateControls) -> Result<(), PlateError> {
        let t = controls.decay;
        if t.get().is_nan() || t.get() <= 0.0 {
            return Err(AbsorptionError::Decay(t).into());
        }
        if !controls.bandwidth.get().is_finite() {
            return Err(PlateError::Bandwidth(controls.bandwidth));
        }
        let decay = t
            .get()
            .clamp(MaxDecay::MIN.get(), self.max_decay.get().get());
        let cutoff = controls
            .bandwidth
            .get()
            .clamp(MIN_BANDWIDTH.get(), 0.9 * self.rate.get() / 2.0);
        self.aimed_gain = self.gain_for(decay);
        self.aimed_pole = (controls.damping.get() * MAX_DAMPING).min(MAX_DAMPING);
        self.aimed_band = OnePole::<f64>::from_cutoff(Hz::new(cutoff), self.rate).decay();
        for (ramp, to) in [
            (&mut self.decay, self.aimed_gain),
            (&mut self.damping, self.aimed_pole),
            (&mut self.band, self.aimed_band),
        ] {
            let to = F::from_design(to);
            if to != ramp.target() {
                ramp.retarget(to);
            }
        }
        Ok(())
    }

    /// Rests the three controls on their targets now, so a first design sounds whole.
    pub fn jump_to_target(&mut self) {
        for ramp in [&mut self.decay, &mut self.damping, &mut self.band] {
            ramp.jump_to_target();
        }
    }

    /// Silences the lines and the filters, and counts the chunks from here. The controls keep their
    /// targets. No allocation.
    pub fn reset(&mut self) {
        self.bandwidth = OnePoleState::ZERO;
        for filter in &mut self.input {
            filter.reset();
        }
        for h in &mut self.halves {
            for line in [
                &mut h.lattice1,
                &mut h.delay1,
                &mut h.lattice2,
                &mut h.delay2,
            ] {
                line.reset();
            }
            h.damped = OnePoleState::ZERO;
        }
        self.into = 0;
    }

    /// The processing latency: none, the reverb is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// The frames a trip round the tank takes at the frequency where it takes longest, with the decay
    /// gain `c`: the four delays that no lattice touches, and each lattice of `D` frames and coefficient
    /// `g` at its group delay `D (1 + g) / (1 - g)` at DC or `D (1 - g) / (1 + g)` at Nyquist,
    /// whichever sum is the larger (an all-pass has unit gain at every frequency, so every
    /// frequency falls at the same gain a trip, and the one with the longest trip falls slowest).
    fn effective_loop(&self, c: f64) -> usize {
        let g2 = (c + 0.15).clamp(0.25, 0.5);
        let (mut fixed, mut dc, mut nyquist) = (0.0, 0.0, 0.0);
        for h in &self.halves {
            fixed += (h.lengths[1].get() + h.lengths[3].get()) as f64;
            for (d, g) in [(h.lengths[0], DECAY_DIFFUSION_1), (h.lengths[2], g2)] {
                let d = d.get() as f64;
                dc += d * (1.0 + g) / (1.0 - g);
                nyquist += d * (1.0 - g) / (1.0 + g);
            }
        }
        libm::ceil(fixed + dc.max(nyquist)) as usize
    }

    /// The reverb as a [`Network`] at the decay gain `c` (a loop of `c^4`) given: the input diffusers
    /// as an all-pass stage and the tank as one line of its [effective](Self::effective_loop) length.
    /// Allocates.
    fn model(&self, c: f64) -> Network {
        let diffusers = self
            .input
            .iter()
            .zip(INPUT_DIFFUSERS)
            .map(|(f, (_, g))| AllPass {
                delay: f.delay(),
                gain: AllPassCoefficient::clamped(g),
            })
            .collect();
        let loop_gain = PerTripDecay::clamped(c * c * c * c);
        let tank = Fdn {
            lines: alloc::vec![Line {
                length: NonZeroUsize::new(self.effective_loop(c)).unwrap_or(NonZeroUsize::MIN),
                absorption: Absorption::new(loop_gain, 0.0).unwrap_or(Absorption::LOSSLESS),
            }],
            matrix: Matrix::Diagonal,
        };
        Network {
            rate: self.rate,
            stages: alloc::vec![Stage::AllPass(diffusers), Stage::Fdn(tank)],
        }
    }

    /// The reverb as a [`Network`], at the controls it is aimed at. Allocates: it is a control-side
    /// answer.
    #[must_use]
    pub fn network(&self) -> Network {
        self.model(self.aimed_gain)
    }

    /// How long it rings after its input stops, until it is [`TAIL_FLOOR`] down, for the decay it is
    /// aimed at and the one it is leaving, whichever is longer: the [`Network`]'s tail and the
    /// bandwidth low-pass's ring. No allocation.
    #[must_use]
    pub fn tail(&self) -> Tail {
        let c = self.decay.now().max(self.decay.target());
        self.ring(c.into(), self.band.now().max(self.band.target()).into())
    }

    /// The longest finite [`tail`](Self::tail) any controls make: the layout's [`MaxDecay`] with the
    /// bandwidth at its lowest. A node declares this as the ceiling and narrows it per block.
    #[must_use]
    pub fn tail_ceiling(&self) -> Tail {
        let c = self.gain_for(self.max_decay.get().get());
        let slowest = OnePole::<f64>::from_cutoff(MIN_BANDWIDTH, self.rate).decay();
        self.ring(c, slowest)
    }

    fn ring(&self, c: f64, band: f64) -> Tail {
        // The tank's loop of `T` frames and `c^4` a trip, and the input diffusers before it.
        let chain = self
            .input
            .iter()
            .zip(INPUT_DIFFUSERS)
            .map(|(f, (_, g))| crate::ring_out::echo_train(f.delay().get(), g))
            .fold(Samples::ZERO, |sum, t| sum + t);
        let tank = crate::ring_out::echo_train(self.effective_loop(c), c * c * c * c);
        let input = ring(band, TAIL_FLOOR).to_samples_ceil();
        Tail::Finite(chain + tank + input)
    }

    /// Runs the mean of the block's input channels through the plate into output channels 0 and 1. No
    /// allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Output`] when the block's output is not two channels wide. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_output(ChannelCount::STEREO)?;
        let frames = block.frames().get();
        let (input, mut output) = block.split();
        let scale = F::from_design(1.0 / input.channels().count().max(1) as f64);
        let mut x = [F::ZERO; CHUNK];
        let mut at = 0;
        while at < frames {
            if self.into == 0 {
                for ramp in [&mut self.decay, &mut self.damping, &mut self.band] {
                    ramp.advance(Samples::new(1));
                }
            }
            let (c, damping, band) = (self.decay.now(), self.damping.now(), self.band.now());
            // The second lattice of each half is `c + 0.15` held to `0.25..=0.5`.
            let c64: f64 = c.into();
            let g2 = F::from_design((c64 + 0.15).clamp(0.25, 0.5));
            let run = (CHUNK - self.into).min(frames - at);
            mix_down(&input, at, scale, &mut x[..run]);
            for (k, &x) in x[..run].iter().enumerate() {
                let (left, right) = self.frame(x, c, g2, damping, band);
                output.plane_mut(0)[at + k] = left;
                output.plane_mut(1)[at + k] = right;
            }
            self.into = (self.into + run) % CHUNK;
            at += run;
        }
        let finite = self.halves.iter().all(|h| {
            [&h.lattice1, &h.delay1, &h.lattice2, &h.delay2]
                .iter()
                .all(|l| l.is_finite())
        }) && self.input.iter().all(DelayFilter::is_finite);
        if !finite {
            self.reset();
        }
        Ok(())
    }

    /// One frame: `x` through the bandwidth, the input diffusers and the tank, and the left and right
    /// taps.
    #[inline]
    fn frame(&mut self, x: F, c: F, g2: F, damping: F, band: F) -> (F, F) {
        let smoothed = OnePole::Decay(band).step(&mut self.bandwidth, x);
        let u = self.input.iter_mut().fold(smoothed, |u, f| f.tick(u));
        let g1 = F::from_design(DECAY_DIFFUSION_1);
        // Each half reads the other's last delay before either writes this frame.
        let ends = [0, 1].map(|h| {
            let half = &self.halves[h];
            let m = half.lengths[3].get();
            half.delay2.loop_tap(
                ReadPosition::from_samples(Samples::new(m)),
                InterpolationMode::Nearest,
            )
        });
        for h in 0..2 {
            let half = &mut self.halves[h];
            let [d_l1, d_1, d_l2, _] = half
                .lengths
                .map(|n| ReadPosition::from_samples(Samples::new(n.get())));
            let input = u + c * ends[1 - h];
            let y = lattice(&mut half.lattice1, input, g1, d_l1);
            let z = half.delay1.loop_tap(d_1, InterpolationMode::Nearest);
            half.delay1.push(y);
            let damped = OnePole::Decay(damping).step(&mut half.damped, z);
            let y = lattice(&mut half.lattice2, c * damped, g2, d_l2);
            half.delay2.push(y);
        }
        let [left, right] = self.taps.map(|side| {
            side.iter().fold(F::ZERO, |sum, &(h, point, at, gain)| {
                let half = &self.halves[h];
                let line = match point {
                    Point::Delay1 => &half.delay1,
                    Point::Lattice2 => &half.lattice2,
                    Point::Delay2 => &half.delay2,
                };
                sum + gain * line.read(at, InterpolationMode::Nearest)
            })
        });
        (left, right)
    }
}

/// A lattice of coefficient `g` over `line` of `delay` frames: `x` in, `y` out.
#[inline]
fn lattice<F: Float>(line: &mut DelayLine<F>, x: F, g: F, delay: ReadPosition) -> F {
    let old = line.loop_tap(delay, InterpolationMode::Nearest);
    let v = x + g * old;
    line.push(v);
    old - g * v
}

#[cfg(test)]
mod tests;
