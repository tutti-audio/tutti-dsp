//! [`PlateReverb`]: Dattorro's plate (Jon Dattorro, "Effect Design, Part 1: Reverberator and Other
//! Filters", *Journal of the Audio Engineering Society* 45(9), 1997).

use alloc::vec::Vec;
use core::f64::consts::TAU;
use core::num::NonZeroUsize;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::{
    AllPassFilter, AllPassForm, DelayLine, InterpolationMode, echo_train, loop_gain,
};
use tutti_dsp_interpolation::{Lerp, Ramp};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::{OnePole, OnePoleState, Pole, ring};
use tutti_units::{
    AllPassCoefficient, Hz, Latency, Mix, PerTripDecay, ReadPosition, Real, SampleRate, SampleSpan,
    Samples, Seconds, Tail,
};

use crate::absorption::check_decay;
use crate::chunk::{CHUNK, Chunks, mix_down, ramp_chunks};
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

/// The deepest excursion of the modulated lattices, in frames at 29761 Hz and scaled to the rate, at a
/// depth of one: the paper's 16.
const EXCURSION: f64 = 16.0;

/// The rates of the modulation, in hertz: Dattorro's "of the order of 1 Hz", clamped to 0.05 to 5.
const MODULATION_RATES: (Hz, Hz) = (Hz::new(0.05), Hz::new(5.0));

/// A paper length scaled to `rate`: `max(1, round(n * rate / 29761))` frames.
fn scaled(paper: usize, rate: SampleRate) -> NonZeroUsize {
    let frames = <f64 as Real>::round(paper as f64 * rate.get() / PAPER_RATE) as usize;
    NonZeroUsize::new(frames.min(1 << 20)).unwrap_or(NonZeroUsize::MIN)
}

/// The most frames the modulation moves a lattice's delay, either way, at `rate`.
fn excursion_frames(rate: SampleRate) -> f64 {
    EXCURSION * rate.get() / PAPER_RATE
}

/// Why a [`PlateReverb`] cannot take its controls.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PlateError {
    /// The decay time is not above zero.
    #[error(transparent)]
    Decay(#[from] AbsorptionError),
    /// The bandwidth is not a finite frequency.
    #[error("the bandwidth {0:?} is not finite")]
    Bandwidth(Hz),
    /// The modulation rate is not finite.
    #[error("the modulation rate {0:?} is not finite")]
    Rate(Hz),
}

/// The settings fixed when a [`PlateReverb`] is built: the longest decay it will accept, which sizes
/// its lines.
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
    /// The default longest decay, 8 s.
    pub const DEFAULT: Self = Self {
        max_decay: MaxDecay::DEFAULT,
    };

    /// Creates a layout whose controls may ask for decays up to `max_decay`.
    #[must_use]
    pub const fn new(max_decay: MaxDecay) -> Self {
        Self { max_decay }
    }

    /// Returns the longest decay the controls may ask for.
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

/// What a [`PlateReverb`] is told.
///
/// With the `serde` feature the controls save as their fields, a `decay` of `None` as `null`; a
/// field that is missing is an error, not `None`. A read keeps each field as written: the
/// reverb's `retarget` refuses a value it cannot take.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlateControls {
    /// The reverberation time of the tank's loop of the eight delays, `T` frames, at the gain the decay
    /// asks for: from 50 ms to the reverb's [`MaxDecay`], clamped to them; `None` for no limit,
    /// which is the reverb's [`MaxDecay`] (the plate's loop is bounded by its layout; freeze it for a
    /// loop that never decays). The lattices lengthen each
    /// trip at some frequencies, so the slowest frequency can take up to the
    /// stretch [`PlateReverb`] states (1.75 at the paper's coefficients) times as long, and the network says
    /// by how much; the damping shortens it.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub decay: Option<Seconds>,
    /// The damping: the pole of the one-pole low-pass in each half, `damping * 0.999`.
    pub damping: Mix,
    /// The input bandwidth: the cutoff of the one-pole low-pass the input goes through, clamped to
    /// 10 Hz to 0.9 of Nyquist.
    pub bandwidth: Hz,
    /// How diffuse the lattices are, `0` to `1`: every lattice's coefficient is the paper's times this
    /// (decay diffusion 2 after its `c + 0.15` rule), so `1` is the paper's table 1 and `0` makes every
    /// lattice a plain delay.
    pub diffusion: Mix,
    /// The depth of the modulation of the two decay-diffusion-1 lattices' delays: the paper's
    /// excursion of 16 frames at 29761 Hz (scaled to the rate) at `1`, none at `0`. The lattices read
    /// between frames while it is above zero.
    pub depth: Mix,
    /// The rate of that modulation, clamped to 0.05 Hz to 5 Hz.
    pub rate: Hz,
}

impl PlateControls {
    /// The paper's table 1 where it names a figure: the T60 of the paper's decay coefficient 0.5
    /// (1.8 s), a damping of 0.0005 and a bandwidth of 20 kHz (the paper's 0.9995 is nearly
    /// transparent), its diffusion, and no modulation (`depth` is zero, so the rate of 1 Hz has no
    /// effect until a depth is set; at depth 1 it would move the lattices by 16 frames at 29761 Hz).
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

/// A plate reverb after Dattorro (1997): the input is mixed to mono, diffused, and fed into a
/// figure-eight tank of two coupled loops, from which a stereo output is tapped.
///
/// In detail: the mean of the input's channels goes through a one-pole low-pass (the bandwidth) and four
/// lattice all-passes in series (the input diffusers) into a tank of two halves wired in a figure
/// eight, and seven taps inside the tank on each of two output channels.
///
/// A half is a lattice all-pass (decay diffusion 1, modulated), a delay, a one-pole damping low-pass, the
/// decay gain, a second lattice (decay diffusion 2), a delay and the decay gain again, each half fed
/// the diffused input and the other half's output. The lengths and the output taps are the paper's
/// tables 1 and 2, scaled from 29761 Hz to the rate. A trip round the loop passes the decay gain four
/// times, so the loop gain is `c^4` and the loop is `T` frames, the sum of the eight delays: the decay
/// control is the time `-3 T / (fs log10 c^4)`, and `c` follows from it, with decay diffusion 2 at
/// `c + 0.15` clamped to `0.25..=0.5` as the paper says.
///
/// A lattice is `v[n] = x[n] + g v[n - D]`, `y[n] = v[n - D] - g v[n]` (PASP, "Allpass Filters"), a
/// damping `y[n] = (1 - p) x[n] + p y[n - 1]`. The decay, damping, bandwidth, diffusion and depth move on
/// ramps the reverb owns, 20 ms in chunks of 32 frames. The **diffusion** scales every lattice's
/// coefficient (the four input diffusers' and the tank's) and the **modulation** moves the two
/// decay-diffusion-1 lattices' delays by a sine of the depth and rate, a quarter of a turn
/// apart between the halves, linearly across each chunk, read with linear interpolation. A NaN or an
/// infinity in the input is passed on, as [`FdnReverb`](crate::FdnReverb) does: it goes round the
/// diffusers and the tank in the block that wrote it, and everything (the bandwidth filter included)
/// is reset after that block, so the next block starts from silence. A finite input large enough to
/// overflow the tank to infinity is treated the same way. A pre-delay, a width and a wet level are
/// not here.
///
/// The plate's decay and tail are those of a [`Network`] ([`network`](Self::network)): the input
/// diffusers as an all-pass stage and the tank as one loop at the gain `c^4` whose length is the
/// longest trip any frequency takes: `T` plus what the lattices add to it at their own longest
/// group delay. A lattice of `D` frames and coefficient `g` has the group delay `D (1 - g^2) / (1 + g^2 - 2 g
/// cos(w D))`, which is greatest, `D (1 + |g|) / (1 - |g|)`, where `cos(w D)` is `1` (or `-1` for a negative
/// `g`), and each of the four lattices has it at its own frequency, so the trip is bounded by the sum
/// of the four peaks, whichever frequency has the longest (an all-pass has unit gain at every
/// frequency, so the one with the longest trip falls slowest, and the damping only shortens it). The
/// decay control names the time of the loop of `T` frames, and the slowest frequency falls in up to
/// 1.75 times that at the paper's coefficients and the full diffusion.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_reverb::{PlateControls, PlateLayout, PlateReverb};
/// use tutti_units::SampleRate;
///
/// let mut plate = PlateReverb::<f32>::new(&PlateLayout::DEFAULT, SampleRate::HZ_48000);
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
    input: Vec<AllPassFilter<F>>,
    halves: [TankHalf<F>; 2],
    /// The output taps at the rate, `(half, point, delay, sign)`.
    taps: [[(usize, Point, ReadPosition, F); 7]; 2],
    /// The decay gain `c`, the damping pole, the bandwidth pole's decay, the diffusion and the depth,
    /// stepped once a chunk.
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
    /// Where each half's modulated lattice reads at the start and at the end of the chunk, in frames.
    start: [f64; 2],
    end: [f64; 2],
    /// The modulation's phase in turns.
    phase: f64,
    chunks: Chunks,
    /// The loop length `T` in frames.
    loop_frames: usize,
}

impl<F: Float + Lerp> PlateReverb<F> {
    /// A silent plate of `layout` at `rate` on the default controls and starting on them. Allocates
    /// the lines.
    #[must_use]
    pub fn new(layout: &PlateLayout, rate: SampleRate) -> Self {
        // The modulated lattice's line has room for its excursion and two frames of interpolation.
        let room = <f64 as Real>::ceil(excursion_frames(rate)) as usize + 2;
        let input = INPUT_DIFFUSERS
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
        let steps = Samples::new(ramp_chunks(rate));
        let mut plate = Self {
            rate,
            max_decay: layout.max_decay(),
            bandwidth: OnePoleState::ZERO,
            input,
            halves,
            taps,
            decay: Ramp::new(F::ZERO).steps(steps),
            damping: Ramp::new(F::ZERO).steps(steps),
            band: Ramp::new(F::ZERO).steps(steps),
            diffusion: Ramp::new(F::ZERO).steps(steps),
            depth: Ramp::new(F::ZERO).steps(steps),
            frozen: false,
            gate: Ramp::new(F::ONE).steps(steps),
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
            phase: 0.0,
            chunks: Chunks::new(),
            loop_frames,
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

    /// The controls clamped to their ranges: the decay from 50 ms to [`MaxDecay`], the bandwidth from 10 Hz
    /// to 0.9 of Nyquist and the modulation rate from 0.05 Hz to 5 Hz.
    fn clamp_controls(&self, controls: &PlateControls) -> Result<Clamped, PlateError> {
        check_decay(controls.decay)?;
        if !controls.bandwidth.get().is_finite() {
            return Err(PlateError::Bandwidth(controls.bandwidth));
        }
        if !controls.rate.get().is_finite() {
            return Err(PlateError::Rate(controls.rate));
        }
        // `None` is the longest decay the layout takes.
        let decay = controls.decay.map_or(self.max_decay.get().get(), |t| {
            t.get()
                .clamp(MaxDecay::MIN.get(), self.max_decay.get().get())
        });
        let cutoff = controls
            .bandwidth
            .get()
            .clamp(MIN_BANDWIDTH.get(), 0.9 * self.rate.get() / 2.0);
        Ok(Clamped {
            gain: self.gain_for(decay),
            damping: (controls.damping.get() * MAX_DAMPING).min(MAX_DAMPING),
            band: OnePole::<f64>::from_cutoff(Hz::new(cutoff), self.rate).decay(),
            diffusion: controls.diffusion.get(),
            depth: controls.depth.get(),
            rate: controls
                .rate
                .get()
                .clamp(MODULATION_RATES.0.get(), MODULATION_RATES.1.get()),
        })
    }

    /// Sets the targets of the decay, damping, bandwidth, diffusion and modulation from `controls`,
    /// each ramp moving in a line over 20 ms and one already at its target left as it is. The decay is clamped to
    /// 50 ms to [`MaxDecay`], the bandwidth from 10 Hz to 0.9 of Nyquist and the modulation rate from
    /// 0.05 Hz to 5 Hz.
    ///
    /// # Errors
    ///
    /// [`PlateError`] for a decay that is not finite and above zero, and a bandwidth or a modulation
    /// rate that is not finite; the plate is left as it was.
    pub fn retarget(&mut self, controls: &PlateControls) -> Result<(), PlateError> {
        self.taken = self.clamp_controls(controls)?;
        self.aim();
        Ok(())
    }

    /// Freezes the plate or thaws it: a frozen plate has the decay gain `c` at one and no damping,
    /// so the tank is a lossless loop of all-passes and delays, and the input is muted: what is in the
    /// tank goes round for ever (the freeze mode of Jezar's Freeverb: room size 1, damping 0 and the
    /// input gain 0, as its `revmodel.cpp` sets them; Dattorro's paper has no freeze). The
    /// controls [`retarget`](Self::retarget) takes while frozen are kept and apply when it thaws.
    /// The gain, the damping and the input's gain move on 20 ms ramps;
    /// [`jump_to_target`](Self::jump_to_target) rests them now. A frozen plate's
    /// [`tail`](Self::tail) is [`Tail::Unbounded`], and its [`network`](Self::network) is that of the
    /// controls taken, which cannot say a loop gain of one.
    ///
    /// The tank keeps its energy exactly when the modulation depth is zero: a modulated read
    /// interpolates and loses a little.
    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
        self.aim();
    }

    /// Whether the plate is frozen: what [`set_frozen`](Self::set_frozen) was given.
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
        for (ramp, to) in [
            (&mut self.decay, gain),
            (&mut self.damping, damping),
            (&mut self.band, self.taken.band),
            (&mut self.diffusion, self.taken.diffusion),
            (&mut self.depth, self.taken.depth),
            (&mut self.gate, if self.frozen { 0.0 } else { 1.0 }),
        ] {
            ramp.retarget(F::from_design(to));
        }
    }

    /// Rests the controls on their targets now, so a first design starts at its settings.
    pub fn jump_to_target(&mut self) {
        for ramp in [
            &mut self.decay,
            &mut self.damping,
            &mut self.band,
            &mut self.diffusion,
            &mut self.depth,
            &mut self.gate,
        ] {
            ramp.jump_to_target();
        }
        self.begin_chunk(true);
    }

    /// Takes the chunk's constants from the ramps: every lattice's coefficient at the diffusion, the
    /// modulation a chunk on, and where the two modulated lattices read at the chunk's end.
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
            self.phase += self.taken.rate * CHUNK as f64 / self.rate.get();
            self.phase -= <f64 as Real>::floor(self.phase);
        }
        let swing = depth * excursion_frames(self.rate);
        for h in 0..2 {
            let nominal = self.halves[h].lengths[0].get() as f64;
            let at = (nominal + swing * <f64 as Real>::sin(TAU * (self.phase + 0.25 * h as f64)))
                .max(1.0);
            self.start[h] = if jump { at } else { self.end[h] };
            self.end[h] = at;
        }
    }

    /// Silences the lines and the filters, and counts the chunks from here: the modulation starts again
    /// at its phase 0. The controls keep their targets.
    pub fn reset(&mut self) {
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
        self.chunks.reset();
        self.phase = 0.0;
        let depth: f64 = self.depth.now().into();
        let swing = depth * excursion_frames(self.rate);
        for h in 0..2 {
            let nominal = self.halves[h].lengths[0].get() as f64;
            let at = (nominal + swing * <f64 as Real>::sin(TAU * 0.25 * h as f64)).max(1.0);
            self.start[h] = at;
            self.end[h] = at;
        }
    }

    /// The processing latency: none, the reverb is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// The frames a trip round the tank takes at the frequency where it takes longest, with the decay
    /// gain `c`, the diffusion `d` and the modulation's depth `depth`: the four delays that no lattice
    /// touches, and each lattice of `D` frames (the modulated ones with their excursion) and coefficient
    /// `g` at its own largest group delay `D (1 + |g|) / (1 - |g|)`. The four lattices have their
    /// largest at different frequencies, so the sum of the four is a bound of every frequency's
    /// trip, which an all-pass of unit gain at every frequency makes the one that falls slowest.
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

    /// The reverb as a [`Network`] at the decay gain `c` (a loop of `c^4`), the diffusion and the depth
    /// given: the input diffusers as an all-pass stage and the tank as one line of its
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
            rate: self.rate,
            stages: alloc::vec![Stage::AllPass(diffusers), Stage::Fdn(tank)],
        }
    }

    /// The reverb as a [`Network`], at the controls it was last given. Allocates, so it is not for a
    /// real-time audio callback.
    #[must_use]
    pub fn network(&self) -> Network {
        self.model(self.taken.gain, self.taken.diffusion, self.taken.depth)
    }

    /// Returns how long it rings after its input stops, until it is [`TAIL_FLOOR`] down. The result
    /// may be longer than the true ring-out but never shorter. It is for the controls it was last given
    /// and the ones it is leaving, whichever are longer: the [`Network`]'s tail and the bandwidth
    /// low-pass's ring.
    #[must_use]
    pub fn tail(&self) -> Tail {
        let larger = |ramp: &Ramp<F>| -> f64 {
            let (now, target): (f64, f64) = (ramp.now().into(), ramp.target().into());
            now.max(target)
        };
        self.ring(
            larger(&self.decay),
            larger(&self.band),
            larger(&self.diffusion),
            larger(&self.depth),
        )
    }

    /// Returns what [`tail`](Self::tail) would return after [`retarget`](Self::retarget) with
    /// `controls` and the ramps had reached steady state, without changing the plate. The controls are clamped as
    /// `retarget` clamps them, and ones it would refuse answer the [ceiling](Self::tail_ceiling). It
    /// does not fall as the decay, the diffusion or the depth rises or the bandwidth falls.
    #[must_use]
    pub fn tail_at(&self, controls: &PlateControls) -> Tail {
        let Ok(clamped) = self.clamp_controls(controls) else {
            return self.tail_ceiling();
        };
        if self.frozen {
            return Tail::Unbounded;
        }
        let through = |x: f64| -> f64 { F::from_design(x).into() };
        self.ring(
            through(clamped.gain),
            through(clamped.band),
            through(clamped.diffusion),
            through(clamped.depth),
        )
    }

    /// Returns the longest finite [`tail`](Self::tail) any controls make: the layout's [`MaxDecay`]
    /// with the bandwidth at its lowest, the full diffusion and the deepest modulation. Use it to report
    /// a worst case before the controls are known.
    #[must_use]
    pub fn tail_ceiling(&self) -> Tail {
        let c = self.gain_for(self.max_decay.get().get());
        let slowest = OnePole::<f64>::from_cutoff(MIN_BANDWIDTH, self.rate).decay();
        self.ring(c, slowest, 1.0, 1.0)
    }

    fn ring(&self, c: f64, band: f64, diffusion: f64, depth: f64) -> Tail {
        if c >= 1.0 {
            return Tail::Unbounded;
        }
        // The tank's loop of `T` frames and `c^4` a trip, and the input diffusers before it.
        let chain = self
            .input
            .iter()
            .zip(INPUT_DIFFUSERS)
            .map(|(f, (_, g))| echo_train(f.delay().get(), diffusion * g))
            .fold(Samples::ZERO, |sum, t| sum + t);
        let tank = echo_train(self.effective_loop(c, diffusion, depth), c * c * c * c);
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
        let scale = F::from_design(1.0 / block.input().channels().count().max(1) as f64);
        let mut chunks = self.chunks;
        chunks.each(block, |starts, into, part| {
            if starts {
                for ramp in [
                    &mut self.decay,
                    &mut self.damping,
                    &mut self.band,
                    &mut self.diffusion,
                    &mut self.depth,
                    &mut self.gate,
                ] {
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

    /// One frame: `x` through the bandwidth, the input diffusers and the tank, and the left and right
    /// taps. `across` is how far through the chunk the frame is, `(0, 1]`.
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
            let y = half.lattice1.tick_at(
                input,
                ReadPosition::from_span(SampleSpan::clamped(delay)),
                InterpolationMode::Linear,
            );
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

#[cfg(test)]
mod tests;
