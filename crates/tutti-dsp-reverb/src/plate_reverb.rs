use alloc::vec::Vec;
use core::cell::Cell;
use core::f64::consts::TAU;
use core::num::NonZeroUsize;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::{AllPassFilter, AllPassForm, DelayLine, InterpolationMode, loop_gain};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_section::{OnePole, OnePoleState, Pole};
use tutti_units::{
    AllPassCoefficient, Db, Hz, Latency, Mix, PerTripDecay, ReadPosition, Real, RunningPhase,
    SampleRate, SampleSpan, Samples, Seconds, Tail,
};

use crate::absorption::{check_decay, clamp_decay, clamp_or};
use crate::chunk::{CHUNK, Chunks, mix_down, ramp_chunks, sweep_phase};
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

/// An output tap: `sign` times the signal `offset` frames (at 29761 Hz) into `point` of half
/// `half`.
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

/// The deepest excursion of the modulated lattices, in frames at 29761 Hz and scaled to the rate,
/// at a depth of one: the paper's 16.
const EXCURSION: f64 = 16.0;

/// The rates of the modulation, in hertz: Dattorro's "of the order of 1 Hz", clamped to 0.05 to 5.
const MODULATION_RATES: (Hz, Hz) = (Hz::new(0.05), Hz::new(5.0));

/// A paper length scaled to `rate`: `max(1, round(n * rate / 29761))` frames.
fn scaled(paper: usize, rate: SampleRate) -> NonZeroUsize {
    let frames = <f64 as Real>::round(paper as f64 * rate.get() / PAPER_RATE) as usize;
    NonZeroUsize::new(frames.min(1 << 20)).unwrap_or(NonZeroUsize::MIN)
}

/// The grid of the path bound: `BOUND_GRID_POINTS` exponential rates `w` in nepers a second, from
/// `BOUND_GRID_TOP` down by `BOUND_GRID_STEP` (an eighth of an octave) each.
const BOUND_GRID_TOP: f64 = 2_000.0;
const BOUND_GRID_STEP: f64 = 0.917_004_043_204_671_2;
const BOUND_GRID_POINTS: usize = 160;
const _: () = assert!(
    BOUND_GRID_POINTS.is_multiple_of(8),
    "the grid is read eight at a time"
);

/// The half-passes of the tank the path bound sizes one by one; the passes after them share one
/// bound.
const BOUND_PASSES: usize = 12;

/// The most frames the modulation moves a lattice's delay, either way, at `rate`.
fn excursion_frames(rate: SampleRate) -> f64 {
    EXCURSION * rate.get() / PAPER_RATE
}

/// Why a [`PlateReverb`] refused new settings.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PlateError {
    /// The reverberation time is not above zero and finite.
    #[error(transparent)]
    Decay(#[from] AbsorptionError),
    /// The bandwidth is not a finite frequency.
    #[error("the bandwidth {0:?} is not finite")]
    Bandwidth(Hz),
    /// The modulation rate is not finite.
    #[error("the modulation rate {0:?} is not finite")]
    Rate(Hz),
}

/// What is chosen once for a [`PlateReverb`]: the longest reverberation time, which sizes its
/// lines.
///
/// # Examples
///
/// ```
/// use tutti_dsp_reverb::{MaxDecay, PlateLayout};
///
/// let layout = PlateLayout::new(MaxDecay::DEFAULT);
/// assert_eq!(layout, PlateLayout::DEFAULT);
/// assert_eq!(layout.max_decay(), MaxDecay::DEFAULT);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlateLayout {
    max_decay: MaxDecay,
}

impl PlateLayout {
    /// A longest reverberation time of 8 s.
    pub const DEFAULT: Self = Self {
        max_decay: MaxDecay::DEFAULT,
    };

    /// Creates a layout whose settings may ask for up to `max_decay`.
    ///
    /// See [`PlateLayout`](Self#examples) for an example.
    #[must_use]
    pub const fn new(max_decay: MaxDecay) -> Self {
        Self { max_decay }
    }

    /// Returns the longest reverberation time the settings may ask for.
    #[must_use]
    pub const fn max_decay(&self) -> MaxDecay {
        self.max_decay
    }
}

impl Default for PlateLayout {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The settings of a [`PlateReverb`] that can change while it runs.
///
/// # Examples
///
/// A darker plate with a longer ring:
///
/// ```
/// use tutti_dsp_reverb::PlateControls;
/// use tutti_units::{Hz, Mix, Seconds};
///
/// let dark = PlateControls {
///     decay: Some(Seconds::new(3.0)),
///     damping: Mix::new(0.4).unwrap(),
///     bandwidth: Hz::new(8_000.0),
///     ..PlateControls::DEFAULT
/// };
/// assert!(dark.bandwidth < PlateControls::DEFAULT.bandwidth);
/// ```
///
/// With the `serde` feature the settings save as their fields, `None` as `null`. A missing field is
/// an error. A value is kept as written, and `retarget` judges it later.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlateControls {
    // The reverberation time of the tank's loop of the eight delays, `T` frames, at the gain the decay
    // asks for: from 50 ms to the reverb's [`MaxDecay`], clamped to them; `None` for no limit,
    // which is the reverb's [`MaxDecay`] (the plate's loop is bounded by its layout; freeze it for a
    // loop that never decays). The lattices lengthen each
    // trip at some frequencies, so the slowest frequency can take up to the
    // stretch [`PlateReverb`] states (1.75 at the paper's coefficients) times as long, and the network says
    // by how much; the damping shortens it.
    /// The reverberation time (to fall 60 dB), from 50 ms to the reverb's [`MaxDecay`].
    ///
    /// `None` means the longest allowed. For echoes that never die,
    /// [freeze](PlateReverb::set_frozen) the plate.
    ///
    /// The named time is for the plate's main loop. Some frequencies take up to 1.75 times as long,
    /// and damping shortens it.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub decay: Option<Seconds>,
    /// How fast the high frequencies die, from 0 to 1.
    pub damping: Mix,
    /// The highest frequency let into the reverb, clamped to 10 Hz to 0.9 of Nyquist.
    ///
    /// It is the cutoff of a one-pole low-pass at the input. Nyquist is half the sample rate.
    pub bandwidth: Hz,
    /// How much the echoes are smeared, from 0 (distinct) to 1 (the paper's smooth setting).
    pub diffusion: Mix,
    /// The *modulation depth*: how far two inner delays waver, which breaks up metallic ringing.
    ///
    /// At 1 they move 16 frames at 29,761 Hz either way, scaled to your rate; at 0 they stand
    /// still.
    pub depth: Mix,
    /// How fast they waver, clamped to between 0.05 and 5 Hz.
    pub rate: Hz,
}

impl PlateControls {
    /// The paper's figures: a 1.8 s reverberation time, almost no damping, 20 kHz bandwidth, full
    /// diffusion and no wavering.
    ///
    /// The rate of 1 Hz does nothing until `depth` is above zero.
    pub const DEFAULT: Self = Self {
        decay: Some(Seconds::new(1.8)),
        damping: Mix::new(0.0005).unwrap(),
        bandwidth: Hz::new(20_000.0),
        diffusion: Mix::WET,
        depth: Mix::DRY,
        rate: Hz::new(1.0),
    };
}

impl Default for PlateControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The controls a tail is asked at: the decay gain `c`, the bandwidth's decay pole, the damping
/// pole, the diffusion and the depth.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ring {
    c: f64,
    band: f64,
    damping: f64,
    diffusion: f64,
    depth: f64,
}

/// The controls clamped to their ranges: what [`PlateReverb::retarget`] takes.
#[derive(Clone, Copy, Debug)]
struct Clamped {
    /// The decay gain `c`.
    gain: f64,
    damping: f64,
    /// The decay of the bandwidth's one-pole.
    band: f64,
    diffusion: f64,
    depth: f64,
    rate: f64,
}

/// One tank half: its lattices and delays and the damping's state.
#[derive(Clone, Debug)]
struct TankHalf<F> {
    /// The modulated lattice, with room for the excursion.
    lattice1: AllPassFilter<F>,
    delay1: DelayLine<F>,
    lattice2: AllPassFilter<F>,
    delay2: DelayLine<F>,
    damped: OnePoleState<F>,
    /// The four lengths in frames.
    lengths: [NonZeroUsize; 4],
}

// The plate is Dattorro's (Jon Dattorro, "Effect Design, Part 1: Reverberator and Other
// Filters", *Journal of the Audio Engineering Society* 45(9), 1997).
//
// In detail: the mean of the input's channels goes through a one-pole low-pass (the bandwidth) and four
// lattice all-passes in series (the input diffusers) into a tank of two halves wired in a figure
// eight, and seven taps inside the tank on each of two output channels.
//
// A half is a lattice all-pass (decay diffusion 1, modulated), a delay, a one-pole damping low-pass, the
// decay gain, a second lattice (decay diffusion 2), a delay and the decay gain again, each half fed
// the diffused input and the other half's output. The lengths and the output taps are the paper's
// tables 1 and 2, scaled from 29761 Hz to the rate. A trip round the loop passes the decay gain four
// times, so the loop gain is `c^4` and the loop is `T` frames, the sum of the eight delays: the decay
// control is the time `-3 T / (fs log10 c^4)`, and `c` follows from it, with decay diffusion 2 at
// `c + 0.15` clamped to `0.25..=0.5` as the paper says.
//
// A lattice is `v[n] = x[n] + g v[n - D]`, `y[n] = v[n - D] - g v[n]` (PASP, "Allpass Filters"), a
// damping `y[n] = (1 - p) x[n] + p y[n - 1]`. The decay, damping, bandwidth, diffusion and depth move on
// ramps the reverb owns, 20 ms in chunks of 32 frames. The **diffusion** scales every lattice's
// coefficient (the four input diffusers' and the tank's) and the **modulation** moves the two
// decay-diffusion-1 lattices' delays by a sine of the depth and rate, a quarter of a turn
// apart between the halves, linearly across each chunk, read with linear interpolation. A NaN or an
// infinity in the input is passed on, as [`FdnReverb`](crate::FdnReverb) does: it goes round the
// diffusers and the tank in the block that wrote it, and everything (the bandwidth filter included)
// is reset after that block, so the next block starts from silence. A finite input large enough to
// overflow the tank to infinity is treated the same way. A pre-delay, a width and a wet level are
// not here.
//
// The plate's decay and tail are those of a [`Network`] ([`network`](Self::network)): the input
// diffusers as an all-pass stage and the tank as one loop at the gain `c^4` whose length is the
// longest trip any frequency takes: `T` plus what the lattices add to it at their own longest
// group delay. A lattice of `D` frames and coefficient `g` has the group delay `D (1 - g^2) / (1 + g^2 - 2 g
// cos(w D))`, which is greatest, `D (1 + |g|) / (1 - |g|)`, where `cos(w D)` is `1` (or `-1` for a negative
// `g`), and each of the four lattices has it at its own frequency, so the trip is bounded by the sum
// of the four peaks, whichever frequency has the longest (an all-pass has unit gain at every
// frequency, so the one with the longest trip falls slowest, and the damping only shortens it). The
// decay control names the time of the loop of `T` frames, and the slowest frequency falls in up to
// 1.75 times that at the paper's coefficients and the full diffusion.
//
// The [`tail`](Self::tail) is the least of that network's tail (a figure that does not follow a short
// decay, since the group delay of the lattices is a delay of a tone and not of the energy) and an
// exponential bound on the size of the plate's impulse response, which does: a decay under a second
// states a tail that falls with it, down to what the input diffusers and the first pass of the tank
// need.
/// A plate reverb: the dense, smooth sound of a studio plate, a sheet of metal that rings.
///
/// Choose it for vocals and drums, or when you want a wash that is thick from the start. It takes
/// the mean of the input's channels and writes two channels of echoes only.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_reverb::{PlateControls, PlateLayout, PlateReverb};
/// use tutti_units::{SampleRate, Seconds};
///
/// let mut plate = PlateReverb::<f32>::new(&PlateLayout::DEFAULT, SampleRate::HZ_48000);
/// let controls = PlateControls {
///     decay: Some(Seconds::new(2.5)),
///     ..PlateControls::DEFAULT
/// };
/// plate.retarget(&controls).unwrap();
/// plate.jump_to_target(); // start on these settings
///
/// let mut input = [0.0f32; 4_800];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 2 * 4_800];
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// plate.process(&mut block).unwrap();
/// let (left, right) = output.split_at(4_800);
/// assert!(left.iter().any(|&y| y != 0.0));
/// assert!(left != right);
/// ```
///
/// # How it is built
///
/// The input is filtered, smeared by four all-passes, and fed into a figure-eight loop of delays,
/// all-passes and damping filters. Each output channel is picked from seven points in the loop.
///
/// The decay, damping, bandwidth, diffusion and depth glide over 20 ms. A NaN or an infinity resets
/// the whole plate after the block that has it, and so does input so large that the loop overflows.
///
/// A pre-delay, stereo width and wet level are yours to add.
///
/// # Background
///
/// Jon Dattorro, "Effect Design, Part 1: Reverberator and Other Filters", *Journal of the Audio
/// Engineering Society* 45(9), 1997. Lengths are the paper's, scaled from 29,761 Hz.
#[derive(Clone, Debug)]
pub struct PlateReverb<F> {
    rate: SampleRate,
    max_decay: MaxDecay,
    bandwidth: OnePoleState<F>,
    input: Vec<AllPassFilter<F>>,
    halves: [TankHalf<F>; 2],
    /// The output taps at the rate, `(half, point, delay, sign)`.
    taps: [[(usize, Point, ReadPosition, F); 7]; 2],
    /// The decay gain `c`, the damping pole, the bandwidth pole's decay, the diffusion and the
    /// depth, stepped once a chunk.
    decay: Ramp<F>,
    damping: Ramp<F>,
    band: Ramp<F>,
    diffusion: Ramp<F>,
    depth: Ramp<F>,
    /// The controls last taken, in `f64`.
    taken: Clamped,
    /// Whether the plate is frozen: the decay gain one, no damping and the input muted.
    frozen: bool,
    /// The gain of the input, one, or zero while frozen, stepped once a chunk.
    gate: Ramp<F>,
    /// Where each half's modulated lattice reads at the start and at the end of the chunk, in
    /// frames.
    start: [f64; 2],
    end: [f64; 2],
    /// The modulation's phase at the end of the last chunk begun.
    phase: RunningPhase,
    chunks: Chunks,
    /// The loop length `T` in frames.
    loop_frames: usize,
    /// Where each of `decay`, `band`, `damping`, `diffusion` and `depth` was when it last got a new
    /// target: the value the ramp left, which bounds every value it takes on its way.
    left: [f64; 5],
    /// What the path bound reads at each point of its grid, which the lengths and the rate fix.
    grid: Vec<BoundPoint>,
    fed: Fed,
    /// The last [`tail`](Self::tail) asked and its answer, so a repeated question costs a
    /// comparison.
    memo: Cell<Option<TailMemo>>,
}

/// One point `w` of the path bound's grid, with `e^(w d)` for every length `d` the bound reads that
/// no control moves.
#[derive(Clone, Debug)]
struct BoundPoint {
    w: f64,
    /// `e^w`.
    s: f64,
    /// `1 / sqrt(1 - e^(-2 w))`: what the supremum's norm gives a sum's tail.
    spread: f64,
    /// The four input lattices' delays.
    input: [f64; 4],
    /// Each half's four delays; the modulated lattice's, which the depth moves, is not read.
    halves: [[f64; 4]; 2],
    /// Each output tap's read, a frame longer.
    taps: [[f64; 7]; 2],
}

/// The grid of the path bound at `rate` for a plate of the delays given.
fn bound_grid(
    rate: SampleRate,
    input: &[AllPassFilter<impl Float>],
    halves: &[[NonZeroUsize; 4]; 2],
) -> Vec<BoundPoint> {
    let mut per_second = BOUND_GRID_TOP;
    (0..BOUND_GRID_POINTS)
        .map(|_| {
            let w = per_second / rate.get();
            per_second *= BOUND_GRID_STEP;
            let grow = |frames: f64| <f64 as Real>::exp(w * frames);
            BoundPoint {
                w,
                s: <f64 as Real>::exp(w),
                spread: 1.0 / <f64 as Real>::sqrt(1.0 - <f64 as Real>::exp(-2.0 * w)),
                input: core::array::from_fn(|j| grow(input[j].delay().get() as f64)),
                halves: halves.map(|h| h.map(|n| grow(n.get() as f64))),
                taps: OUTPUT_TAPS
                    .map(|side| side.map(|t| grow(scaled(t.offset, rate).get() as f64 + 1.0))),
            }
        })
        .collect()
}

/// What the frames run since the tank was last found silent did: what it carries comes of them.
#[derive(Clone, Copy, Debug, Default)]
struct Fed {
    /// The largest value of each control a frame ran, the bandwidth as its pole.
    c: f64,
    band: f64,
    damping: f64,
    diffusion: f64,
    depth: f64,
    /// Whether a frame ran frozen: a lossless tank mixes what it holds, which no figure from the
    /// input bounds.
    frozen: bool,
}

/// A [`PlateReverb::tail`] answer with the ring and the floor it was asked at.
#[derive(Clone, Copy, Debug)]
struct TailMemo {
    ring: Ring,
    floor: Db,
    tail: Tail,
}

impl<F: Float> PlateReverb<F> {
    /// Creates a silent plate from `layout` at `rate`, on the default settings.
    ///
    /// It allocates the lines, so call it while setting up.
    ///
    /// See [`PlateReverb`](Self#examples) for an example.
    #[must_use]
    pub fn new(layout: &PlateLayout, rate: SampleRate) -> Self {
        // The modulated lattice's line has room for its excursion and two frames of interpolation.
        let room = <f64 as Real>::ceil(excursion_frames(rate)) as usize + 2;
        let input: Vec<_> = INPUT_DIFFUSERS
            .iter()
            .map(|&(n, g)| {
                AllPassFilter::new(
                    AllPassForm::Lattice,
                    scaled(n, rate),
                    AllPassCoefficient::clamped(g),
                )
            })
            .collect();
        let half = |h: Half| {
            let lengths = [h.lattice1, h.delay1, h.lattice2, h.delay2].map(|n| scaled(n, rate));
            let line = |m: NonZeroUsize| DelayLine::new(Samples::new(m.get()));
            let lattice = |m: NonZeroUsize, g: f64| {
                AllPassFilter::new(AllPassForm::Lattice, m, AllPassCoefficient::clamped(g))
            };
            TankHalf {
                lattice1: lattice(lengths[0].saturating_add(room), DECAY_DIFFUSION_1),
                delay1: line(lengths[1]),
                lattice2: lattice(lengths[2], 0.0),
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
        let grid = bound_grid(rate, &input, &halves.each_ref().map(|h| h.lengths));
        let steps = Samples::new(ramp_chunks(rate));
        let mut plate = Self {
            rate,
            max_decay: layout.max_decay(),
            bandwidth: OnePoleState::ZERO,
            input,
            halves,
            taps,
            decay: Ramp::new(F::ZERO).with_steps(steps),
            damping: Ramp::new(F::ZERO).with_steps(steps),
            band: Ramp::new(F::ZERO).with_steps(steps),
            diffusion: Ramp::new(F::ZERO).with_steps(steps),
            depth: Ramp::new(F::ZERO).with_steps(steps),
            frozen: false,
            gate: Ramp::new(F::ONE).with_steps(steps),
            taken: Clamped {
                gain: 0.0,
                damping: 0.0,
                band: 0.0,
                diffusion: 0.0,
                depth: 0.0,
                rate: PlateControls::DEFAULT.rate.get(),
            },
            start: [0.0; 2],
            end: [0.0; 2],
            phase: RunningPhase::ZERO,
            chunks: Chunks::new(),
            loop_frames,
            grid,
            left: [0.0; 5],
            fed: Fed::default(),
            memo: Cell::new(None),
        };
        // The default controls are in range, so they are never refused.
        plate.retarget(&PlateControls::DEFAULT).ok();
        plate.jump_to_target();
        plate
    }

    /// The decay gain `c` of a decay time: the loop of `T` frames passes `c` four times, so each
    /// pass is the per-trip gain of a quarter of the loop.
    fn gain_for(&self, decay: f64) -> f64 {
        let quarter = Seconds::new(self.loop_frames as f64 / 4.0 / self.rate.get());
        loop_gain(quarter, Some(Seconds::new(decay))).get()
    }

    /// The controls refused as [`retarget`](Self::retarget) refuses them, then clamped to their
    /// ranges.
    fn clamp_controls(&self, controls: &PlateControls) -> Result<Clamped, PlateError> {
        check_decay(controls.decay)?;
        if !controls.bandwidth.get().is_finite() {
            return Err(PlateError::Bandwidth(controls.bandwidth));
        }
        if !controls.rate.get().is_finite() {
            return Err(PlateError::Rate(controls.rate));
        }
        Ok(self.design(controls))
    }

    /// The controls moved into their ranges, whatever they are: the decay from 50 ms to
    /// [`MaxDecay`] (a NaN is 50 ms), the bandwidth from 10 Hz to 0.9 of Nyquist (a NaN is 0.9 of
    /// Nyquist) and the modulation rate from 0.05 Hz to 5 Hz (a NaN is 0.05 Hz).
    fn design(&self, controls: &PlateControls) -> Clamped {
        // `None` is the longest decay the layout takes.
        let decay = controls.decay.map_or(self.max_decay.get().get(), |t| {
            clamp_decay(t, self.max_decay.get()).get()
        });
        let top = 0.9 * self.rate.get() / 2.0;
        let cutoff = clamp_or(controls.bandwidth.get(), MIN_BANDWIDTH.get(), top, top);
        Clamped {
            gain: self.gain_for(decay),
            damping: (controls.damping.get() * MAX_DAMPING).min(MAX_DAMPING),
            band: OnePole::<f64>::from_cutoff(Hz::new(cutoff), self.rate).decay(),
            diffusion: controls.diffusion.get(),
            depth: controls.depth.get(),
            rate: clamp_or(
                controls.rate.get(),
                MODULATION_RATES.0.get(),
                MODULATION_RATES.1.get(),
                MODULATION_RATES.0.get(),
            ),
        }
    }

    /// Sets new settings, which the plate glides to over 20 ms.
    ///
    /// The decay is clamped to between 50 ms and [`MaxDecay`], the bandwidth to 10 Hz to 0.9 of
    /// Nyquist, and the modulation rate to 0.05 to 5 Hz. A value already at its target is left
    /// alone.
    ///
    /// # Errors
    ///
    /// Returns [`PlateError`], and leaves the plate as it was, for a decay that is not finite and
    /// above zero, or a bandwidth or rate that is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{PlateControls, PlateError, PlateLayout, PlateReverb};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let mut plate = PlateReverb::<f32>::new(&PlateLayout::DEFAULT, SampleRate::HZ_48000);
    /// let broken = PlateControls { bandwidth: Hz::new(f64::NAN), ..PlateControls::DEFAULT };
    /// assert!(matches!(plate.retarget(&broken), Err(PlateError::Bandwidth(_))));
    /// ```
    pub fn retarget(&mut self, controls: &PlateControls) -> Result<(), PlateError> {
        self.taken = self.clamp_controls(controls)?;
        self.aim();
        Ok(())
    }

    /// Sets new settings, moving any that [`retarget`](Self::retarget) would refuse into range.
    ///
    /// - A decay of zero or less, `-inf` or NaN becomes 50 ms; above [`MaxDecay`] or `+inf`, that.
    /// - A bandwidth that is not finite is clamped like any other; NaN becomes 0.9 of Nyquist.
    /// - A NaN modulation rate becomes 0.05 Hz.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{PlateControls, PlateLayout, PlateReverb};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let mut plate = PlateReverb::<f32>::new(&PlateLayout::DEFAULT, SampleRate::HZ_48000);
    /// let broken = PlateControls { bandwidth: Hz::new(f64::NAN), ..PlateControls::DEFAULT };
    /// plate.retarget_clamped(&broken); // nothing to refuse
    /// ```
    pub fn retarget_clamped(&mut self, controls: &PlateControls) {
        self.taken = self.design(controls);
        self.aim();
    }

    // Moves the plate on by `frames` frames without running them: the modulation's phase, the count
    // of chunks and the ramps are where `frames` frames of silent input through
    // [`process`](Self::process) would leave them, bit for bit. The lines, the lattices and the
    // filters are not touched: a caller that skips a silent stretch has just [reset](Self::reset)
    // them or has them silent. Constant time: the chunks are counted, and only the last two are
    // designed.
    //
    // The modulation's phase is a fixed-point count of `2^-64` cycles, a whole step a chunk: it is
    // within `1e-5` cycles of the exact phase after `2^40` chunks, at a rate of up to 5 Hz and a
    // sample rate of 8 kHz or more.
    /// Moves the settings on by `frames` frames of silence without processing any audio.
    ///
    /// Use it to skip silent input, when the plate is silent or has just been [reset](Self::reset).
    /// The result is exactly that of processing the silence, in constant time.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{PlateLayout, PlateReverb};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let mut plate = PlateReverb::<f32>::new(&PlateLayout::DEFAULT, SampleRate::HZ_48000);
    /// plate.advance(Samples::new(48_000));
    /// assert!(plate.is_at_rest());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        let starts = self.chunks.advance(frames.get());
        // The chunks before the last two only move the phase; those two are begun as `process` begins
        // them, for the lattices' coefficients and for the span the next chunk's first frames read
        // across.
        let drift = starts.saturating_sub(2);
        for ramp in self.ramps_mut() {
            ramp.advance(Samples::new(drift));
        }
        self.drift(drift);
        for _ in drift..starts {
            for ramp in self.ramps_mut() {
                ramp.advance(Samples::new(1));
            }
            self.begin_chunk(false);
        }
        if frames != Samples::ZERO {
            self.bandwidth = OnePoleState::ZERO;
            for filter in &mut self.input {
                StatefulProcessor::advance(filter, frames);
            }
            for h in &mut self.halves {
                StatefulProcessor::advance(&mut h.lattice1, frames);
                StatefulProcessor::advance(&mut h.lattice2, frames);
                h.delay1.forget();
                h.delay2.forget();
                h.damped = OnePoleState::ZERO;
            }
            self.fed = Fed::default();
        }
    }

    // Whether every state the next frame reads is exactly 0: the bandwidth filter, the four input
    // diffusers, and in each half its two lattices, its two delays and its damping. Silence in then
    // gives exactly 0 out for ever, and [`advance`](Self::advance) is the same as running the silence,
    // bit for bit. The modulation's phase, the chunk count and the ramps are not state, they move by
    // `advance`. A line stores a word under [`negligible()`](tutti_dsp_section::negligible) as 0 and
    // counts its consecutive exact-zero writes ([`DelayLine::is_at_rest`]), and a one-pole
    // falling toward 0 ends at exactly 0 under flush-to-zero, so under it (the renderer's) a ring comes to rest; a [frozen](Self::set_frozen) plate that holds sound never
    // does. The work is a comparison a line, and nothing of a buffer is read.
    /// Returns `true` if silent input would give exactly silent output from now on.
    ///
    /// With flush-to-zero on, a fading plate gets there by itself. A [frozen](Self::set_frozen)
    /// plate that holds sound never does.
    ///
    /// See [`advance`](Self::advance) for an example.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.bandwidth == OnePoleState::ZERO
            && self.input.iter().all(AllPassFilter::is_at_rest)
            && self.halves.iter().all(|h| {
                h.lattice1.is_at_rest()
                    && h.delay1.is_at_rest()
                    && h.lattice2.is_at_rest()
                    && h.delay2.is_at_rest()
                    && h.damped == OnePoleState::ZERO
            })
    }

    /// The ramps that step once a chunk.
    fn ramps_mut(&mut self) -> [&mut Ramp<F>; 6] {
        [
            &mut self.decay,
            &mut self.damping,
            &mut self.band,
            &mut self.diffusion,
            &mut self.depth,
            &mut self.gate,
        ]
    }

    /// Moves the modulation's phase `chunks` chunks on.
    fn drift(&mut self, chunks: usize) {
        self.phase = sweep_phase(self.phase, Hz::new(self.taken.rate), self.rate, chunks);
    }

    // Freezes the plate or thaws it: a frozen plate has the decay gain `c` at one and no damping,
    // so the tank is a lossless loop of all-passes and delays, and the input is muted: what is in the
    // tank goes round for ever (the freeze mode of Jezar's Freeverb: room size 1, damping 0 and the
    // input gain 0, as its `revmodel.cpp` sets them; Dattorro's paper has no freeze). The
    // controls [`retarget`](Self::retarget) takes while frozen are kept and apply when it thaws.
    // The gain, the damping and the input's gain move on 20 ms ramps;
    // [`jump_to_target`](Self::jump_to_target) rests them now. A frozen plate's
    // [`tail`](Self::tail) is [`Tail::Unbounded`], and its [`network`](Self::network) is that of the
    // controls taken, which cannot say a loop gain of one.
    //
    // The tank keeps its energy exactly when the modulation depth is zero: a modulated read
    // interpolates and loses a little.
    /// Freezes the plate, so that what is in it rings for ever, or thaws it again.
    ///
    /// While frozen the input is muted and nothing is damped. Settings you send meanwhile apply
    /// when it thaws. The change glides over 20 ms.
    ///
    /// A wavering delay (a [`depth`](PlateControls::depth) above 0) loses a little, so it is only
    /// exactly endless without it. [`network`](Self::network) cannot show a frozen loop.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::{PlateLayout, PlateReverb};
    /// use tutti_units::{SampleRate, Tail};
    ///
    /// let mut plate = PlateReverb::<f32>::new(&PlateLayout::DEFAULT, SampleRate::HZ_48000);
    /// plate.set_frozen(true);
    /// assert!(plate.is_frozen());
    /// assert_eq!(plate.tail(TAIL_FLOOR), Tail::Unbounded);
    /// ```
    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
        self.aim();
    }

    /// Returns `true` if [`set_frozen`](Self::set_frozen) was last given `true`.
    #[must_use]
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Aims the ramps at the controls last taken, or at the frozen loop and the muted input.
    fn aim(&mut self) {
        let (gain, damping) = if self.frozen {
            (1.0, 0.0)
        } else {
            (self.taken.gain, self.taken.damping)
        };
        let aims = [
            gain,
            self.taken.band,
            damping,
            self.taken.diffusion,
            self.taken.depth,
        ];
        let before = [
            self.decay.target(),
            self.band.target(),
            self.damping.target(),
            self.diffusion.target(),
            self.depth.target(),
        ];
        let now = [
            self.decay.now(),
            self.band.now(),
            self.damping.now(),
            self.diffusion.now(),
            self.depth.now(),
        ];
        for (((ramp, to), (&was, &at)), left) in [
            &mut self.decay,
            &mut self.band,
            &mut self.damping,
            &mut self.diffusion,
            &mut self.depth,
        ]
        .into_iter()
        .zip(aims)
        .zip(before.iter().zip(&now))
        .zip(&mut self.left)
        {
            ramp.retarget(F::from_design(to));
            if ramp.target() != was {
                *left = at.into();
            }
        }
        self.gate
            .retarget(F::from_design(if self.frozen { 0.0 } else { 1.0 }));
    }

    /// Makes the settings take effect at once, skipping the glide.
    pub fn jump_to_target(&mut self) {
        for ramp in self.ramps_mut() {
            ramp.jump_to_target();
        }
        self.begin_chunk(true);
    }

    /// Takes the chunk's constants from the ramps: every lattice's coefficient at the diffusion,
    /// the modulation a chunk on, and where the two modulated lattices read at the chunk's end.
    fn begin_chunk(&mut self, jump: bool) {
        let (c, diffusion, depth): (f64, f64, f64) = (
            self.decay.now().into(),
            self.diffusion.now().into(),
            self.depth.now().into(),
        );
        // The second lattice of each half is `c + 0.15` clamped to `0.25..=0.5`.
        let g2 = diffusion * (c + 0.15).clamp(0.25, 0.5);
        for (f, (_, g)) in self.input.iter_mut().zip(INPUT_DIFFUSERS) {
            f.retarget(AllPassCoefficient::clamped(diffusion * g));
        }
        for half in &mut self.halves {
            half.lattice1
                .retarget(AllPassCoefficient::clamped(diffusion * DECAY_DIFFUSION_1));
            half.lattice2.retarget(AllPassCoefficient::clamped(g2));
        }
        if !jump {
            self.drift(1);
        }
        let phase = <f64 as Real>::from_phase(self.phase);
        let swing = depth * excursion_frames(self.rate);
        for h in 0..2 {
            let nominal = self.halves[h].lengths[0].get() as f64;
            let at =
                (nominal + swing * <f64 as Real>::sin(TAU * (phase + 0.25 * h as f64))).max(1.0);
            self.start[h] = if jump { at } else { self.end[h] };
            self.end[h] = at;
        }
    }

    /// Silences the plate. Glides end at their targets, and the settings and the wavering carry
    /// on.
    pub fn reset(&mut self) {
        self.jump_to_target();
        self.bandwidth = OnePoleState::ZERO;
        for filter in &mut self.input {
            filter.reset();
        }
        for h in &mut self.halves {
            h.lattice1.reset();
            h.lattice2.reset();
            h.delay1.reset();
            h.delay2.reset();
            h.damped = OnePoleState::ZERO;
        }
        self.fed = Fed::default();
    }

    /// Returns zero: the reverb adds no processing delay.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// The frames a trip round the tank takes at the frequency where it takes longest, with the
    /// decay gain `c`, the diffusion `d` and the modulation's depth `depth`: the four delays that
    /// no lattice touches, and each lattice of `D` frames (the modulated ones with their excursion)
    /// and coefficient `g` at its own largest group delay `D (1 + |g|) / (1 - |g|)`. The four
    /// lattices have their largest at different frequencies, so the sum of the four is a bound of
    /// every frequency's trip, which an all-pass of unit gain at every frequency makes the one that
    /// falls slowest.
    fn effective_loop(&self, c: f64, diffusion: f64, depth: f64) -> usize {
        let g2 = diffusion * (c + 0.15).clamp(0.25, 0.5);
        let g1 = diffusion * DECAY_DIFFUSION_1;
        let swing = depth * excursion_frames(self.rate);
        let (mut fixed, mut peaks) = (0.0, 0.0);
        for h in &self.halves {
            fixed += (h.lengths[1].get() + h.lengths[3].get()) as f64;
            for (d, g) in [
                (h.lengths[0].get() as f64 + swing, g1),
                (h.lengths[2].get() as f64, g2),
            ] {
                let g = g.abs();
                peaks += d * (1.0 + g) / (1.0 - g);
            }
        }
        <f64 as Real>::ceil(fixed + peaks) as usize
    }

    /// The reverb as a [`Network`] at the decay gain `c` (a loop of `c^4`), the diffusion and the
    /// depth given: the input diffusers as an all-pass stage and the tank as one line of its
    /// [effective](Self::effective_loop) length. Allocates.
    fn model(&self, c: f64, diffusion: f64, depth: f64) -> Network {
        let diffusers = self
            .input
            .iter()
            .zip(INPUT_DIFFUSERS)
            .map(|(f, (_, g))| AllPass {
                delay: f.delay(),
                gain: AllPassCoefficient::clamped(diffusion * g),
            })
            .collect();
        let loop_gain = PerTripDecay::clamped(c * c * c * c);
        let tank = Fdn::new(
            alloc::vec![Line::new(
                NonZeroUsize::new(self.effective_loop(c, diffusion, depth))
                    .unwrap_or(NonZeroUsize::MIN),
                Absorption::new(loop_gain, Pole::ZERO),
            )],
            Matrix::Identity,
        );
        Network {
            sample_rate: self.rate,
            stages: alloc::vec![Stage::AllPass(diffusers), Stage::Fdn(tank)],
        }
    }

    /// Returns the plate as a [`Network`], at the settings it was last given.
    ///
    /// It allocates, so it is not for an audio callback.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{PlateLayout, PlateReverb};
    /// use tutti_units::SampleRate;
    ///
    /// let plate = PlateReverb::<f32>::new(&PlateLayout::DEFAULT, SampleRate::HZ_48000);
    /// // Four input all-passes, then the figure-eight loop.
    /// assert_eq!(plate.network().stages.len(), 2);
    /// ```
    #[must_use]
    pub fn network(&self) -> Network {
        self.model(self.taken.gain, self.taken.diffusion, self.taken.depth)
    }

    // Returns how long it rings after its input stops, until it is `floor` below the input's peak
    // ([`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) is the usual one). The result may be longer than
    // the true ring-out but never shorter, for any input: it bounds the sum of the absolute values
    // of the response from a frame on, which is what the input that follows the response's signs
    // backwards rings to. It is for the controls it was last given and the ones it is leaving,
    // whichever are longer: while a ramp moves, a control counts as the larger of its target and the
    // value it left when it got that target, so the answer is the same all the way to the target.
    // Until the tank is silent ([at rest](Self::is_at_rest) or [reset](Self::reset)) it also carries
    // what earlier frames fed it, so each control counts at the largest value a frame has run where
    // that is larger, and after a freeze the figure is [`Tail::Unknown`] until then: the lossless
    // tank mixes what it holds, which no figure from the input bounds. It follows the decay and the
    // damping.
    //
    // The figure is computed once for the controls, the ramps' state and the floor asked at; the
    // same question again is a comparison, and a changed one is a bounded computation without
    // allocation, so a node may ask once a block.
    /// Returns how long the plate keeps ringing after its input stops, until it is `floor` down.
    ///
    /// The result may be longer than the true ring-out, never shorter, for any input.
    ///
    /// While settings glide, the longer is used. Until the plate is silent, earlier and longer
    /// settings count too. [`Tail::Unknown`] after a freeze until it is silent, because what it
    /// then holds has no provable length.
    ///
    /// The answer is remembered, so asking once a block is cheap and never allocates.
    ///
    /// # Examples
    ///
    /// A longer decay, a longer tail:
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::{PlateControls, PlateLayout, PlateReverb};
    /// use tutti_units::{SampleRate, Seconds};
    ///
    /// let mut plate = PlateReverb::<f32>::new(&PlateLayout::DEFAULT, SampleRate::HZ_48000);
    /// let short = plate.tail(TAIL_FLOOR).samples().unwrap();
    /// let long = PlateControls { decay: Some(Seconds::new(5.0)), ..PlateControls::DEFAULT };
    /// plate.retarget(&long).unwrap();
    /// plate.jump_to_target();
    /// assert!(plate.tail(TAIL_FLOOR).samples().unwrap() > short);
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let larger = |ramp: &Ramp<F>, left: f64| -> f64 {
            let target: f64 = ramp.target().into();
            if ramp.is_moving() {
                left.max(target)
            } else {
                target
            }
        };
        let ring = Ring {
            c: larger(&self.decay, self.left[0]),
            band: larger(&self.band, self.left[1]),
            damping: larger(&self.damping, self.left[2]),
            diffusion: larger(&self.diffusion, self.left[3]),
            depth: larger(&self.depth, self.left[4]),
        };
        self.ring_with_fed(ring, floor)
    }

    /// The tail at the controls of `ring`, each at what the tank was fed at where that is larger
    /// and the tank is not silent.
    fn ring_with_fed(&self, mut ring: Ring, floor: Db) -> Tail {
        let fed = if self.is_at_rest() {
            Fed::default()
        } else {
            self.fed
        };
        // A loop that never decays says so; what a freeze left has no figure.
        if fed.frozen && ring.c < 1.0 {
            return Tail::Unknown;
        }
        ring.c = ring.c.max(fed.c);
        ring.band = ring.band.max(fed.band);
        ring.damping = ring.damping.max(fed.damping);
        ring.diffusion = ring.diffusion.max(fed.diffusion);
        ring.depth = ring.depth.max(fed.depth);
        match self.memo.get() {
            Some(memo) if memo.ring == ring && memo.floor == floor => memo.tail,
            _ => {
                let tail = self.ring(ring, floor);
                self.memo.set(Some(TailMemo { ring, floor, tail }));
                tail
            }
        }
    }

    /// Returns the [`tail`](Self::tail) the plate would have after gliding to `controls`.
    ///
    /// It changes nothing. Settings that `retarget` would refuse give
    /// [`tail_ceiling`](Self::tail_ceiling). It does not fall as the decay, damping, diffusion or
    /// depth rises, or the bandwidth falls.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::{PlateControls, PlateLayout, PlateReverb};
    /// use tutti_units::{SampleRate, Seconds};
    ///
    /// let mut plate = PlateReverb::<f32>::new(&PlateLayout::DEFAULT, SampleRate::HZ_48000);
    /// let long = PlateControls { decay: Some(Seconds::new(4.0)), ..PlateControls::DEFAULT };
    /// let asked = plate.tail_at(&long, TAIL_FLOOR);
    /// plate.retarget(&long).unwrap();
    /// plate.jump_to_target();
    /// assert_eq!(plate.tail(TAIL_FLOOR), asked);
    /// ```
    #[must_use]
    pub fn tail_at(&self, controls: &PlateControls, floor: Db) -> Tail {
        let Ok(clamped) = self.clamp_controls(controls) else {
            return self.tail_ceiling(floor);
        };
        if self.frozen {
            return Tail::Unbounded;
        }
        let through = |x: f64| -> f64 { F::from_design(x).into() };
        self.ring_with_fed(
            Ring {
                c: through(clamped.gain),
                band: through(clamped.band),
                damping: through(clamped.damping),
                diffusion: through(clamped.diffusion),
                depth: through(clamped.depth),
            },
            floor,
        )
    }

    /// Returns the longest [`tail`](Self::tail) any settings can give, ignoring freezing.
    ///
    /// Use it to report a worst case before you know the settings.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::{PlateLayout, PlateReverb};
    /// use tutti_units::SampleRate;
    ///
    /// let plate = PlateReverb::<f32>::new(&PlateLayout::DEFAULT, SampleRate::HZ_48000);
    /// let worst = plate.tail_ceiling(TAIL_FLOOR).samples().unwrap();
    /// assert!(worst >= plate.tail(TAIL_FLOOR).samples().unwrap());
    /// ```
    #[must_use]
    pub fn tail_ceiling(&self, floor: Db) -> Tail {
        let c = self.gain_for(self.max_decay.get().get());
        let slowest = OnePole::<f64>::from_cutoff(MIN_BANDWIDTH, self.rate).decay();
        self.ring(
            Ring {
                c,
                band: slowest,
                damping: MAX_DAMPING,
                diffusion: 1.0,
                depth: 1.0,
            },
            floor,
        )
    }

    fn ring(&self, at: Ring, floor: Db) -> Tail {
        if at.c >= 1.0 {
            return Tail::Unbounded;
        }
        self.path_frames(at, floor)
            .map_or(Tail::Unknown, |frames| Tail::Finite(Samples::new(frames)))
    }

    /// The frames after which the plate's output is under `floor` of its input's peak, by a bound
    /// on the size of its impulse response `h` from input to output: `sum |h[j]| s^j <= C(s)` for
    /// any `s = e^w` over one, so the part of `h` from `n` on is under `s^-n C(s)`.
    ///
    /// `C` follows from the paths. A lattice of `D` frames and coefficient `g` has the impulse
    /// response `-g` at 0 and `(1 - g^2) g^(k-1)` at `k D`, so
    /// `sum |h| s^j = |g| + (1 - g^2) u / (1 - |g| u)` for `u = s^D` and `|g| u < 1`; a delay of
    /// `D` frames is `u`, and a pole `p` is `(1 - p) / (1 - p s)`. The bandwidth's pole and the
    /// four input lattices are the front `B`. A half-pass of the tank (lattice 1 with its
    /// excursion, delay 1, the damping, lattice 2, delay 2) has the product `P` of these, and the
    /// gain `c^2` is the decay of each half-pass, so `E = c^2 P`. The response is the sum over the
    /// number `k` of half-passes before a tap, `k = 0, 1, ..`, each half-pass the other half's: a
    /// tap of the half `h` is reached by the half's own path (to the point it reads, a frame longer
    /// than the read) after `k` half-passes, which multiply `E_(1-h)`, `E_h`, `E_(1-h)` and so on,
    /// and the seven taps of 0.6 of an output side add: `C_k = B sum_taps 0.6 T E..E`, with each
    /// factor in two norms (the sum of the absolute values, and the supremum on the circle of
    /// radius `1 / s`, through which a loop of all-passes stays under one while `c^4 s^T` is) and a
    /// term the less of the two bounds. The `BOUND_PASSES` first terms each have their own `w`, so
    /// a plate whose loop is too slow for one `w` that sums every pass (`G = E_0 E_1` under one)
    /// still has the first pass at the `w` of its own lattices; the passes after them sum to
    /// `(C_K + C_(K+1)) / (1 - G)` at one `w` with `G < 1`. The tail of the sum from `n` on is the
    /// sum of the terms' tails, so `n` is the least frame where it is under the floor, found by
    /// bisection; the least is over a fixed grid of `w` for each term, and the grid is the same
    /// whatever the controls, so every term is a bound for any `w` where its factors are finite,
    /// and none falls as `c`, the damping, the diffusion, the depth or the bandwidth's pole rises.
    /// `None` when no `w` of the grid is allowed for the passes after the first ones: the loop is
    /// too slow for it.
    fn path_frames(&self, at: Ring, floor: Db) -> Option<usize> {
        #[cfg(test)]
        PATH_BOUND_COMPUTATIONS.with(|count| count.set(count.get() + 1));
        let Ring {
            c,
            band,
            damping,
            diffusion,
            depth,
            ..
        } = at;
        let g1 = (diffusion * DECAY_DIFFUSION_1).abs();
        let g2 = diffusion * (c + 0.15).clamp(0.25, 0.5);
        // A modulated lattice reads up to this many frames further back.
        let swing = <f64 as Real>::ceil(depth * excursion_frames(self.rate));
        // The fastest the modulated read's position moves against the frame, `slope`, and what its
        // linear interpolation gains by it: a frame is read by at most `1 + 2 slope` outputs, so the
        // gain of the read on a signal is under its square root.
        let slope =
            depth * excursion_frames(self.rate) * core::f64::consts::TAU * MODULATION_RATES.1.get()
                / self.rate.get();
        let moves_by = <f64 as Real>::sqrt(1.0 + 2.0 * slope);
        // `ln` of each term's bound at each `w`, per output side: the passes, then the rest.
        let mut logs = [[[f64::INFINITY; BOUND_GRID_POINTS]; BOUND_PASSES + 1]; 2];
        let mut rates = [0.0; BOUND_GRID_POINTS];
        for (i, (rate, point)) in rates.iter_mut().zip(&self.grid).enumerate() {
            let w = point.w;
            *rate = w;
            let grow = |frames: f64| <f64 as Real>::exp(w * frames);
            let one_pole = |p: f64| (p * point.s < 1.0).then(|| (1.0 - p) / (1.0 - p * point.s));
            let (Some(pole), Some(band_pole)) = (one_pole(damping), one_pole(band)) else {
                continue;
            };
            // The least bound of the two norms of each term, `ln` taken once.
            let mut least = [[[f64::INFINITY; 1]; BOUND_PASSES + 1]; 2];
            // Two norms of the same paths, and a term takes the least of the two bounds: the sum of
            // the absolute impulse response (`sum |h| s^j`), and the supremum of the response on the
            // circle of radius `1 / s` (`H_s`), which bounds the sum through Cauchy-Schwarz:
            // `sum_(j >= n) |h[j]| <= |H_s|_2 s^-n / sqrt(1 - s^-2)`. A lattice is all-pass, so its
            // supremum grows with the delay it adds and not with the sum of its echoes, and a loop of
            // them is under one while `c^4 s^T < 1`. The modulated lattice's norm is the sum's, which
            // bounds an operator whose delay moves.
            for sup in [false, true] {
                let spread = if sup { point.spread } else { 1.0 };
                let lattice = |u: f64, g: f64, moves: bool| {
                    // A moving read is a contraction times `moves_by`, and Von Neumann's inequality
                    // bounds the all-pass of it by the same supremum.
                    let u = if moves { u * moves_by } else { u };
                    (g * u < 1.0).then(|| {
                        if sup {
                            ((u - g) / (1.0 - g * u)).max((u + g) / (1.0 + g * u))
                        } else {
                            g + (1.0 - g * g) * u / (1.0 - g * u)
                        }
                    })
                };
                let mut front = band_pole * spread;
                for (u, (_, g)) in point.input.iter().zip(INPUT_DIFFUSERS) {
                    let Some(l) = lattice(*u, diffusion * g, false) else {
                        front = f64::NAN;
                        break;
                    };
                    front *= l;
                }
                if front.is_nan() {
                    continue;
                }
                let halves = [0, 1].map(|h| {
                    let [_, u1, u2, u3] = point.halves[h];
                    let l1 = lattice(
                        grow(
                            self.halves[h].lengths[0].get() as f64
                                + swing
                                + f64::from(u8::from(swing > 0.0)),
                        ),
                        g1,
                        swing > 0.0,
                    )?;
                    let l2 = lattice(u2, g2, false)?;
                    let to_damper = l1 * u1 * pole;
                    // The path to the end of the half, and the inner line of lattice 2.
                    Some((
                        to_damper * l2 * u3,
                        l1,
                        to_damper,
                        l2,
                        1.0 / (1.0 - g2 * u2),
                    ))
                });
                let [Some(h0), Some(h1)] = halves else {
                    continue;
                };
                let halves = [h0, h1];
                let e = [c * c * h0.0, c * c * h1.0];
                // The product of `k` half-passes before a tap of the half `h`: the other half's first.
                let mut passes = [[1.0; BOUND_PASSES + 2]; 2];
                for (h, row) in passes.iter_mut().enumerate() {
                    for k in 1..row.len() {
                        row[k] = row[k - 1] * e[if (k - 1) % 2 == 0 { 1 - h } else { h }];
                    }
                }
                // A tap's path from its half's input, a frame longer than the read says.
                let reaches = [0, 1].map(|side| {
                    let mut at = [0.0; 7];
                    for ((r, t), grown) in
                        at.iter_mut().zip(&OUTPUT_TAPS[side]).zip(&point.taps[side])
                    {
                        let (_, l1, to_damper, l2, line) = halves[t.half];
                        *r = match t.point {
                            Point::Delay1 => l1 * grown,
                            Point::Lattice2 => to_damper * grown * line,
                            Point::Delay2 => to_damper * l2 * grown,
                        };
                    }
                    at
                });
                let loop_gain = e[0] * e[1];
                for (side, terms) in least.iter_mut().enumerate() {
                    let sum = |k: usize| -> f64 {
                        OUTPUT_TAPS[side]
                            .iter()
                            .zip(&reaches[side])
                            .map(|(t, reach)| OUTPUT_GAIN * reach * passes[t.half][k])
                            .sum()
                    };
                    let mut smaller = |k: usize, bound: f64| {
                        let at = &mut terms[k][0];
                        *at = at.min(bound);
                    };
                    for k in 0..BOUND_PASSES {
                        smaller(k, front * sum(k));
                    }
                    if loop_gain < 1.0 {
                        smaller(
                            BOUND_PASSES,
                            front * (sum(BOUND_PASSES) + sum(BOUND_PASSES + 1)) / (1.0 - loop_gain),
                        );
                    }
                }
            }
            for (side, terms) in least.iter().enumerate() {
                for (k, term) in terms.iter().enumerate() {
                    logs[side][k][i] = <f64 as Real>::ln(term[0]);
                }
            }
        }
        let floor = floor.to_amplitude().get();
        // The sum over the terms of the least over `w` of `C s^-n`, at `n` frames.
        let beyond = |side: usize, n: f64| -> f64 {
            logs[side]
                .iter()
                .map(|term| {
                    // Eight running lowest values, which the compiler computes side by side.
                    let mut lowest = [f64::INFINITY; 8];
                    for (ln_c, w) in term.as_chunks::<8>().0.iter().zip(rates.as_chunks::<8>().0) {
                        for ((low, ln_c), w) in lowest.iter_mut().zip(ln_c).zip(w) {
                            let line = ln_c - w * n;
                            *low = if line < *low { line } else { *low };
                        }
                    }
                    let least = lowest.into_iter().fold(f64::INFINITY, f64::min);
                    <f64 as Real>::exp(least)
                })
                .sum::<f64>()
        };
        let (mut low, mut high) = (0.0, f64::from(1u32 << 26));
        let under = |n: f64| (0..2).all(|side| beyond(side, n) <= floor);
        if !under(high) {
            return None;
        }
        while high - low > 1.0 {
            let mid = <f64 as Real>::floor((low + high) / 2.0);
            if under(mid) {
                high = mid;
            } else {
                low = mid;
            }
        }
        Some(high as usize)
    }

    /// Processes a block: reads the input and writes two channels of echoes.
    ///
    /// The input's channels are averaged. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] if the block's output is not two channels wide. Nothing is
    /// processed then.
    ///
    /// See [`PlateReverb`](Self#examples) for an example.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_output(ChannelCount::STEREO)?;
        let scale = F::from_design(1.0 / block.input().channels().count().max(1) as f64);
        // A silent tank carries nothing of what fed it.
        if self.is_at_rest() {
            self.fed = Fed::default();
        }
        let mut chunks = self.chunks;
        chunks.each(block, |starts, into, part| {
            if starts {
                for ramp in self.ramps_mut() {
                    ramp.advance(Samples::new(1));
                }
                self.begin_chunk(false);
            }
            let (c, damping, band) = (self.decay.now(), self.damping.now(), self.band.now());
            let frames = part.frames().get();
            let (input, mut output) = part.split();
            let mut x = [F::ZERO; CHUNK];
            mix_down(&input, scale, &mut x[..frames]);
            let gate = self.gate.now();
            for v in &mut x[..frames] {
                *v *= gate;
            }
            self.fed = Fed {
                c: self.fed.c.max(c.into()),
                band: self.fed.band.max(band.into()),
                damping: self.fed.damping.max(damping.into()),
                diffusion: self.fed.diffusion.max(self.diffusion.now().into()),
                depth: self.fed.depth.max(self.depth.now().into()),
                frozen: self.fed.frozen || self.frozen,
            };
            for (k, &x) in x[..frames].iter().enumerate() {
                let across = (into + k + 1) as f64 / CHUNK as f64;
                let (left, right) = self.frame(x, c, damping, band, across);
                output.plane_mut(0)[k] = left;
                output.plane_mut(1)[k] = right;
            }
        });
        self.chunks = chunks;
        let finite = self.halves.iter().all(|h| {
            h.lattice1.is_finite()
                && h.delay1.is_finite()
                && h.lattice2.is_finite()
                && h.delay2.is_finite()
        }) && self.input.iter().all(AllPassFilter::is_finite);
        if !finite {
            self.reset();
        }
        Ok(())
    }

    /// One frame: `x` through the bandwidth, the input diffusers and the tank, and the left and
    /// right taps. `across` is how far through the chunk the frame is, `(0, 1]`.
    #[inline]
    fn frame(&mut self, x: F, c: F, damping: F, band: F, across: f64) -> (F, F) {
        // The bandwidth filter ignores a value that is not finite, so one is passed on around it.
        let smoothed = if x.is_finite() {
            OnePole::Decay(band).step(&mut self.bandwidth, x)
        } else {
            x
        };
        let u = self.input.iter_mut().fold(smoothed, |u, f| f.tick(u));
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
            let delay = self.start[h] + (self.end[h] - self.start[h]) * across;
            let half = &mut self.halves[h];
            let d_1 = ReadPosition::from_samples(Samples::new(half.lengths[1].get()));
            let input = u + c * ends[1 - h];
            let y = half
                .lattice1
                .tick_at(input, ReadPosition::from_span(SampleSpan::clamped(delay)));
            let z = half.delay1.loop_tap(d_1, InterpolationMode::Nearest);
            half.delay1.push(y);
            let damped = OnePole::Decay(damping).step(&mut half.damped, z);
            let y = half.lattice2.tick(c * damped);
            half.delay2.push(y);
        }
        let [left, right] = self.taps.map(|side| {
            side.iter().fold(F::ZERO, |sum, &(h, point, at, gain)| {
                let half = &self.halves[h];
                let read = match point {
                    Point::Delay1 => half.delay1.read(at, InterpolationMode::Nearest),
                    Point::Lattice2 => half.lattice2.read(at, InterpolationMode::Nearest),
                    Point::Delay2 => half.delay2.read(at, InterpolationMode::Nearest),
                };
                sum + gain * read
            })
        });
        (left, right)
    }
}

// How many times the path bound was computed on this thread.
#[cfg(test)]
thread_local! {
    static PATH_BOUND_COMPUTATIONS: Cell<usize> = const { Cell::new(0) };
}

impl<F: Float> StatefulProcessor for PlateReverb<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        [
            &self.decay,
            &self.damping,
            &self.band,
            &self.diffusion,
            &self.depth,
            &self.gate,
        ]
        .into_iter()
        .any(Ramp::is_moving)
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        Self::is_at_rest(self)
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
