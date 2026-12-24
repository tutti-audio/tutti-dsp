use core::num::NonZeroU32;

use tutti_units::{
    Bipolar, FrequencyRatio, Hz, Normalized, Phase, PhaseIncrement, PhaseStep, Real, RunningPhase,
    SampleRate, Samples, Seconds,
};

use crate::oscillator::{HALF, blep, near, sine};

/// The wave of an [`Lfo`].
///
/// A wave is a function of the phase `p` in cycles. The sine and the triangle start at zero and
/// rise; the square, the pulse and the saws start at the end of a jump.
///
/// # Random waves
///
/// [`SampleAndHold`](LfoWave::SampleAndHold) and [`SmoothRandom`](LfoWave::SmoothRandom) take a new
/// random value in `-1..1` at the start of every cycle, and
/// [`SampleAndHoldTwice`](LfoWave::SampleAndHoldTwice) at the start of every half cycle. The value
/// number `n` (of cycle `n`, or of half cycle `n`) is a hash of `n` and the wave's seed: the `n + 1`th output of the SplitMix64 generator (G. Steele, D. Lea and C.
/// Flood, "Fast Splittable Pseudorandom Number Generators", OOPSLA 2014) started from the seed,
/// read at that position and not stepped to it. So the wave is a function of the clock like the
/// others, with no state: the same value after a [`locate`](Lfo::locate), in a copy, at any block
/// size and when the phase runs backwards, and it needs no random source beyond this function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum LfoWave {
    /// `sin(2 pi p)`: zero at the start of a cycle, rising.
    Sine,
    /// Zero at the start of a cycle, rising linearly to 1 at a quarter, falling to -1 at three
    /// quarters, and rising to zero at the end (after the SoundFont 2.04 specification, section
    /// 9.1.6, "Low Frequency Oscillators": a triangular waveshape ramping linearly to positive one,
    /// then down to negative one, from zero value, as in the delay generators of section 8.1.2).
    Triangle,
    /// 1 for the first half of the cycle and -1 for the second: jumps at the start of a cycle and
    /// at the half.
    Square,
    /// 1 for the first `width` of the cycle and -1 for the rest: jumps at the start of a cycle and
    /// at `width`. A width of one half is [`Square`](Self::Square).
    Pulse {
        /// The part of the cycle spent at 1, the duty cycle.
        width: PulseWidth,
    },
    /// `2 p - 1`: a rising ramp from -1 at the start of a cycle to 1 at its end, where it jumps
    /// back.
    Sawtooth,
    /// `1 - 2 p`: [`Sawtooth`](Self::Sawtooth) reversed, a falling ramp from 1 to -1.
    SawtoothDown,
    /// Sample and hold: a random value in `-1..1` that stays constant for each cycle and jumps to a new one
    /// at the start of the next. The value of cycle `n` is a hash of `n` and `seed`, as the
    /// "Random waves" section says; the same seed gives the same sequence. It starts at the value
    /// of cycle 0.
    SampleAndHold {
        /// Which sequence of random values: any number, 0 included.
        seed: u64,
    },
    /// Sample and hold at twice the rate: a new value in `-1..1` at the start of each half cycle,
    /// so two a cycle. The values are those of [`SampleAndHold`](Self::SampleAndHold) under the
    /// same seed at twice the rate.
    SampleAndHoldTwice {
        /// Which sequence of random values: any number, 0 included.
        seed: u64,
    },
    /// Smooth random: the random values of [`SampleAndHold`](Self::SampleAndHold), joined by straight
    /// lines. Cycle `n` runs from the value of cycle `n - 1` at its start to that of cycle `n` at
    /// its end, so the wave is continuous, and it starts at the value of cycle -1.
    SmoothRandom {
        /// Which sequence of random values: any number, 0 included.
        seed: u64,
    },
}

/// The part of a cycle a [`LfoWave::Pulse`] spends at 1, its duty cycle, exact to `2^-64` of a
/// cycle. A width of 0 is -1 for the whole cycle, and the widest is one `2^-64` short of a whole
/// one.
///
/// # Examples
///
/// ```
/// use tutti_dsp_oscillator::PulseWidth;
/// use tutti_units::Normalized;
///
/// assert_eq!(PulseWidth::new(Normalized::new(0.25).unwrap()), PulseWidth::QUARTER);
/// assert_eq!(PulseWidth::EIGHTH.get().get(), 0.125);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct PulseWidth(u64);

impl PulseWidth {
    /// An eighth of the cycle, 12.5 %.
    pub const EIGHTH: Self = Self(1 << 61);
    /// A quarter of the cycle, 25 %.
    pub const QUARTER: Self = Self(1 << 62);
    /// Half the cycle, 50 %: a square.
    pub const HALF: Self = Self(1 << 63);
    /// Three quarters of the cycle, 75 %.
    pub const THREE_QUARTERS: Self = Self(3 << 62);

    /// The width `width` of a cycle.
    #[must_use]
    pub fn new(width: Normalized) -> Self {
        // The cast saturates, so a width of 1 is the widest.
        Self((width.get() * CYCLE_COUNTS) as u64)
    }

    /// The width as a part of a cycle.
    #[must_use]
    pub fn get(self) -> Normalized {
        Normalized::clamped(self.0 as f64 / CYCLE_COUNTS)
    }
}

/// `2^64`, the phase counts of a cycle.
const CYCLE_COUNTS: f64 = 18_446_744_073_709_551_616.0;

/// A wave summed into an [`Lfo`]'s output by [`Lfo::mix`]: `offset + scale * wave` with the wave
/// read at `ratio` times the LFO's rate.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SubWave {
    /// The wave.
    pub wave: LfoWave,
    /// The wave's frequency over the LFO's, taken to the nearest `2^-32`.
    pub ratio: FrequencyRatio,
    /// A constant added to the wave after the scale. A value that is not finite is 0.
    pub offset: f64,
    /// The factor on the wave. A value that is not finite is 0; a negative one inverts it.
    pub scale: f64,
}

impl SubWave {
    /// `wave` at the LFO's own rate, unscaled and with no offset.
    #[must_use]
    pub fn new(wave: LfoWave) -> Self {
        Self {
            wave,
            ratio: FrequencyRatio::UNISON,
            offset: 0.0,
            scale: 1.0,
        }
    }

    /// `offset + scale * value`, with a figure that is not finite taken as 0.
    fn apply(&self, value: f64) -> f64 {
        let finite = |x: f64| if x.is_finite() { x } else { 0.0 };
        finite(self.offset) + finite(self.scale) * value
    }

    /// The position of this wave when the LFO's is `cycle` whole cycles and `phase`: the product by
    /// the ratio in fixed point of 32 fraction bits, so it neither drifts nor depends on how the
    /// frames were cut into blocks.
    fn position(
        &self,
        cycle: i64,
        phase: RunningPhase,
        step: PhaseStep,
    ) -> (i64, RunningPhase, PhaseStep) {
        // The ratio is positive; the cast saturates.
        let ratio = <f64 as Real>::round_ties_even(self.ratio.get() * 4_294_967_296.0) as u64;
        let low = u128::from(phase.get()) * u128::from(ratio);
        // In units of `2^-32` of a cycle.
        let total = i128::from(cycle) * i128::from(ratio) + (low >> 64) as i128;
        let count = ((total as u128) << 32) as u64 | ((low as u64) >> 32);
        let sub_cycle = (total >> 32).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        let sub_step = (i128::from(step.get() as i64) * i128::from(ratio)) >> 32;
        let most = i128::from(i64::MAX);
        let sub_step = PhaseStep::new(sub_step.clamp(-most, most) as u64);
        (
            sub_cycle,
            RunningPhase::ZERO.wrapping_add(PhaseStep::new(count)),
            sub_step,
        )
    }
}

/// The golden-ratio increment of SplitMix64's state.
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// The random value in `-1..1` of cycle `cycle` under `seed`: the `cycle + 1`th output of SplitMix64
/// started from `seed`, whose state after `k` steps is `seed + k GAMMA`, mapped by its top 53 bits.
/// Cycles are signed so a phase that runs backwards has values too; they wrap in 64 bits.
fn random_of_cycle(cycle: i64, seed: u64) -> f64 {
    let mut z = seed.wrapping_add((cycle as u64).wrapping_add(1).wrapping_mul(GAMMA));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / 9_007_199_254_740_992.0 * 2.0 - 1.0
}

/// The number of the half cycle that `cycle` and `phase` are in.
fn half_cycle(cycle: i64, phase: RunningPhase) -> i64 {
    cycle
        .wrapping_mul(2)
        .wrapping_add(i64::from(phase.get() >= HALF))
}

impl LfoWave {
    /// The value at the start of a cycle: zero for the sine and the triangle, 1 for the square, a
    /// pulse and the falling saw, -1 for the rising saw. An [`Lfo`] gives it during its delay.
    #[must_use]
    pub fn start(self) -> Bipolar {
        self.value_at(RunningPhase::ZERO)
    }

    /// The closed form of the wave at `phase` of its first cycle, in `-1..=1`: the ideal curve, with
    /// its jumps exact. [`Lfo::value`] band-limits the jumps. A random wave has a value for each
    /// cycle: this is cycle 0's, and [`value_in_cycle`](Self::value_in_cycle) the others'.
    #[must_use]
    pub fn value_at(self, phase: RunningPhase) -> Bipolar {
        self.value_in_cycle(0, phase)
    }

    /// The closed form of the wave at `phase` of cycle `cycle`, counted from the start of the first
    /// cycle (negative before it), in `-1..=1`. Every wave but the random ones repeats, so the cycle
    /// does not matter to them.
    #[must_use]
    pub fn value_in_cycle(self, cycle: i64, phase: RunningPhase) -> Bipolar {
        let p = <f64 as Real>::from_phase(phase);
        let value = match self {
            Self::Sine => sine::<f64>(phase),
            Self::Triangle => {
                if p < 0.25 {
                    4.0 * p
                } else if p < 0.75 {
                    4.0 * (0.5 - p)
                } else {
                    4.0 * (p - 1.0)
                }
            }
            Self::Square => {
                if phase.get() < HALF {
                    1.0
                } else {
                    -1.0
                }
            }
            Self::Pulse { width } => {
                if phase.get() < width.0 {
                    1.0
                } else {
                    -1.0
                }
            }
            Self::Sawtooth => 2.0 * p - 1.0,
            Self::SawtoothDown => 1.0 - 2.0 * p,
            Self::SampleAndHold { seed } => random_of_cycle(cycle, seed),
            Self::SampleAndHoldTwice { seed } => random_of_cycle(half_cycle(cycle, phase), seed),
            Self::SmoothRandom { seed } => {
                let (from, to) = (
                    random_of_cycle(cycle.wrapping_sub(1), seed),
                    random_of_cycle(cycle, seed),
                );
                from + (to - from) * p
            }
        };
        Bipolar::clamped(value)
    }

    /// [`value_in_cycle`](Self::value_in_cycle) with each jump replaced by its PolyBLEP step when
    /// `phase` is within one `step` of it (the distance is read exactly from the integer phase), as
    /// [`Oscillator`](crate::Oscillator) does. It can leave `-1..=1` by a little; the caller clamps.
    fn banded_at(self, cycle: i64, phase: RunningPhase, step: PhaseStep) -> f64 {
        let ideal = self.value_in_cycle(cycle, phase).get();
        // The correction is a function of the distance to the jump in steps, so a phase that runs
        // backwards is corrected by the magnitude of its step.
        let step = PhaseStep::new((step.get() as i64).unsigned_abs());
        let jump = |edge: u64| near::<f64>(phase, edge, step).map(blep);
        match self {
            Self::Sine | Self::Triangle | Self::SmoothRandom { .. } => ideal,
            // The jump at the start is +2, the one at the half -2.
            Self::Square => ideal + 2.0 * jump(0).unwrap_or(0.0) - 2.0 * jump(HALF).unwrap_or(0.0),
            // A width of 0 has no jumps.
            Self::Pulse {
                width: PulseWidth(0),
            } => ideal,
            Self::Pulse { width } => {
                ideal + 2.0 * jump(0).unwrap_or(0.0) - 2.0 * jump(width.0).unwrap_or(0.0)
            }
            // The ramp falls by 2 at the wrap.
            Self::Sawtooth => ideal - 2.0 * jump(0).unwrap_or(0.0),
            Self::SawtoothDown => ideal + 2.0 * jump(0).unwrap_or(0.0),
            // The value jumps at the start of a cycle from the last cycle's to this one's: a phase
            // just before the wrap (a distance under 0) is in the last cycle, about to take the next.
            Self::SampleAndHold { seed } => {
                let wrap = near::<f64>(phase, 0, step);
                let jump =
                    |from: i64, to: i64| random_of_cycle(to, seed) - random_of_cycle(from, seed);
                match wrap {
                    Some(x) if x < 0.0 => ideal + jump(cycle, cycle.wrapping_add(1)) * blep(x),
                    Some(x) => ideal + jump(cycle.wrapping_sub(1), cycle) * blep(x),
                    None => ideal,
                }
            }
            // The same, with a value and a jump every half cycle.
            Self::SampleAndHoldTwice { seed } => {
                let at = half_cycle(cycle, phase);
                let jump =
                    |from: i64, to: i64| random_of_cycle(to, seed) - random_of_cycle(from, seed);
                match near::<f64>(phase, 0, step).or_else(|| near(phase, HALF, step)) {
                    Some(x) if x < 0.0 => ideal + jump(at, at.wrapping_add(1)) * blep(x),
                    Some(x) => ideal + jump(at.wrapping_sub(1), at) * blep(x),
                    None => ideal,
                }
            }
        }
    }
}

/// A low-frequency oscillator: a sine, triangle, square, pulse, saw or random wave read at a rate far
/// below hearing, to modulate a parameter, with an optional delay and fade-in, moved on by a block
/// of frames and read once per block or frame.
///
/// An `Lfo` is a control signal, not audio, so [`LfoWave::value_at`] is the ideal curve. The jumps
/// of the square and the saws are band-limited by PolyBLEP in [`Lfo::value`]. The phase is a
/// [`RunningPhase`] that adds a step a frame (or a count of steps for a block of frames) with a
/// wrapping add, so it does not drift however long the LFO runs, and the value after `n` frames is
/// the closed form of the wave at `n` steps whether `n` came as one block or as frames of one.
///
/// Move it forward with [`advance`](Self::advance) and read it with [`value`](Self::value).
/// `Lfo` is `Copy` and holds no allocation, so every method is safe to call on the audio thread.
/// It flushes no denormals: its value is a wave of an exact phase and a gain between 0 and 1.
///
/// # Delay and fade-in
///
/// During the delay the LFO gives [`LfoWave::start`], the wave's value at the start of a cycle
/// (zero for the sine and the triangle). The cycle starts when the delay ends, which may fall
/// between two frames: the phase is then the exact fraction of a frame past it. A fade-in scales
/// the wave by a gain that rises linearly from zero to one over its time, from the end of the
/// delay.
///
/// # A count of cycles
///
/// With [`with_cycles`](Self::with_cycles) the LFO stops after that many cycles from the end of the
/// delay and gives 0 from then on. The jump to 0 is band-limited like the wave's own jumps. A phase
/// that runs backwards stops after the same count. The clock runs on: [`cycles`](Self::cycles) and
/// [`advance`](Self::advance) are as without a count.
///
/// # Steps and sub-waves
///
/// The same clock, delay, fade and count drive two other shapes: [`stepped`](Self::stepped), a
/// cycle of levels taken in turn (a step sequencer), and [`mix`](Self::mix), a sum of waves at
/// ratios of the rate. Both take the shape from the caller at each read, so the levels and figures
/// may move at any frame without the LFO allocating. [`wave`](Self::new) is not read by either.
///
/// # Examples
///
/// A 1 Hz triangle at 4 frames a second reaches its peak after one frame:
///
/// ```
/// use tutti_dsp_oscillator::{Lfo, LfoWave};
/// use tutti_units::{Hz, SampleRate, Samples};
///
/// let mut lfo = Lfo::new(LfoWave::Triangle, Hz::new(1.0), SampleRate::new(4.0).unwrap());
/// assert_eq!(lfo.value().get(), 0.0);
/// lfo.advance(Samples::new(1));
/// assert_eq!(lfo.value().get(), 1.0);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Lfo {
    wave: LfoWave,
    sample_rate: SampleRate,
    step: PhaseIncrement,
    /// The phase the running count has at the end of the delay, taken away from it.
    zero: RunningPhase,
    /// The whole cycles the running clock has completed at the end of the delay, taken away from
    /// [`cycle`](Self::cycle): with `zero`, the position since the end of the delay.
    origin: i64,
    phase: RunningPhase,
    delay: f64,
    fade_in: f64,
    elapsed: u64,
    /// The whole cycles the phase has completed since the start (negative when it runs
    /// backwards).
    cycle: i64,
    /// The cycles after which the output is 0.
    count: Option<NonZeroU32>,
}

/// The largest position [`Lfo::locate`] takes, in cycles: `2^62`, a quarter of what the count of
/// whole cycles holds.
const MOST_CYCLES: f64 = 4_611_686_018_427_387_904.0;

/// `time` at `rate` as a count of frames, exactly and so possibly fractional; a negative or
/// non-finite time is none.
fn exact_frames(time: Seconds, rate: SampleRate) -> f64 {
    let frames = time.get() * rate.get();
    if frames.is_finite() {
        frames.max(0.0)
    } else {
        0.0
    }
}

/// The step of `rate` at `sample_rate`, its magnitude kept strictly below half a cycle: a step of
/// half a cycle or more reads as a step back in the phase's two's complement. A rate that is not
/// finite is none.
fn step_of(rate: Hz, sample_rate: SampleRate) -> PhaseIncrement {
    let most = 0.5_f64.next_down();
    let per_sample =
        PhaseIncrement::from_frequency(Hz::finite(rate.get()).unwrap_or(Hz::ZERO), sample_rate)
            .get();
    PhaseIncrement::new(per_sample.clamp(-most, most))
}

impl Lfo {
    /// Returns an LFO of `wave` at `rate`, at the start of its first cycle, with no delay and no
    /// fade-in.
    ///
    /// A negative `rate` runs the phase backwards, a `rate` that is NaN or infinite stops it, and
    /// the step is kept below half a cycle a frame, so `rate` is at most just under half
    /// `sample_rate`.
    #[must_use]
    pub fn new(wave: LfoWave, rate: Hz, sample_rate: SampleRate) -> Self {
        Self {
            wave,
            sample_rate,
            step: step_of(rate, sample_rate),
            zero: RunningPhase::ZERO,
            origin: 0,
            phase: RunningPhase::ZERO,
            delay: 0.0,
            fade_in: 0.0,
            elapsed: 0,
            cycle: 0,
            count: None,
        }
    }

    /// Sets `zero` and `origin`, the running phase and the whole cycles of the clock at the end of
    /// the delay: where the clock is now plus what it adds, at the current step, over the frames of
    /// the delay still to come.
    fn place_start_of_cycle(&mut self) {
        let to_come = (self.delay - self.elapsed as f64).max(0.0);
        let added = self.step * to_come;
        // The whole cycles of the sum and the fraction `PhaseStep` keeps of it; the phase's carry
        // out of (or borrow into) the cycle counted is the whole cycles' remainder.
        let whole = added.get() as i64;
        // `|fraction| < 1`, so the count fits an `i128`; a NaN is 0, as in `PhaseStep::from`.
        let fraction = ((added.get() - whole as f64) * 18_446_744_073_709_551_616.0) as i128;
        let total = i128::from(self.phase.get()) + fraction;
        self.zero = RunningPhase::ZERO.wrapping_add(PhaseStep::new(total as u64));
        self.origin = self
            .cycle
            .saturating_add(whole)
            .saturating_add((total >> 64) as i64);
    }

    /// Returns the LFO giving the start value for `delay` before the first cycle begins. A negative
    /// or non-finite time is no delay.
    #[must_use]
    pub fn with_delay(mut self, delay: Seconds) -> Self {
        self.delay = exact_frames(delay, self.sample_rate);
        self.place_start_of_cycle();
        self
    }

    /// Returns the LFO with the wave fading in over `fade_in`, linearly from the end of the delay.
    /// A negative or non-finite time is no fade-in.
    #[must_use]
    pub fn with_fade_in(mut self, fade_in: Seconds) -> Self {
        self.fade_in = exact_frames(fade_in, self.sample_rate);
        self
    }

    /// Returns the LFO stopping after `count` cycles from the end of the delay: from then on it
    /// gives 0, as the "A count of cycles" section says.
    #[must_use]
    pub fn with_cycles(mut self, count: NonZeroU32) -> Self {
        self.count = Some(count);
        self
    }

    /// Changes the rate to `rate` hertz and the sample rate to `sample_rate`, keeping the phase.
    /// As in [`new`](Self::new), a negative rate runs the phase backwards, a rate that is not
    /// finite stops it, and the step is kept below half a cycle a frame. A delay or fade-in already
    /// set keeps the number of frames it was set to, and a delay still running ends where it did,
    /// in frames, with its cycle starting there at the new rate.
    pub fn retarget(&mut self, rate: Hz, sample_rate: SampleRate) {
        self.sample_rate = sample_rate;
        self.step = step_of(rate, sample_rate);
        if (self.elapsed as f64) < self.delay {
            self.place_start_of_cycle();
        }
    }

    /// Sets the position to `cycles` cycles since the start, counting whole cycles (negative when
    /// running backwards): [`cycles`](Self::cycles) then reads `cycles` to the phase's `2^-64`
    /// quantum, and [`advance`](Self::advance) carries on from there. The step, the delay, the
    /// fade-in and the frames counted are kept.
    ///
    /// A `cycles` that is not finite is ignored. A `cycles` beyond `2^62` either way is taken as
    /// `2^62`, so the count of whole cycles cannot overflow; running on from there it stops at
    /// `i64::MAX`, rather than wrapping.
    pub fn locate(&mut self, cycles: f64) {
        if !cycles.is_finite() {
            return;
        }
        let cycles = cycles.clamp(-MOST_CYCLES, MOST_CYCLES);
        let whole = cycles.floor();
        self.cycle = whole as i64;
        self.phase = RunningPhase::at(Phase::wrapped(cycles - whole).unwrap_or(Phase::START));
    }

    /// Restarts the LFO: the delay and then the first cycle begin again.
    pub fn restart(&mut self) {
        self.phase = RunningPhase::ZERO;
        self.elapsed = 0;
        self.cycle = 0;
    }

    /// Advances the LFO by `frames` frames. The result is the same as `frames` calls with 1: the
    /// phase adds `frames` steps in one wrapping product.
    pub fn advance(&mut self, frames: Samples) {
        let count = frames.get() as u64;
        let step = PhaseStep::from(self.step);
        // The step is a signed count of `2^-64` cycles: a carry out of the add is a cycle
        // completed, a borrow one undone.
        let total =
            i128::from(self.phase.get()) + i128::from(step.get() as i64) * i128::from(count);
        self.cycle = self.cycle.saturating_add((total >> 64) as i64);
        self.phase = self
            .phase
            .wrapping_add(PhaseStep::new(step.get().wrapping_mul(count)));
        self.elapsed = self.elapsed.saturating_add(count);
    }

    /// Returns the position in cycles since the start, counting whole cycles (negative when
    /// running backwards): 2.25 is a quarter of the way into the third cycle. The delay and the
    /// fade-in are not applied: it is the running clock that [`value`](Self::value) reads. The
    /// whole cycles are exact for as long as it runs; the sum is as exact as an `f64` is.
    #[must_use]
    pub fn cycles(&self) -> f64 {
        self.cycle as f64 + <f64 as Real>::from_phase(self.phase)
    }

    /// Returns the value now, in `-1..=1`: the wave's start value during the delay, then the wave
    /// at its phase times the fade-in gain.
    ///
    /// The jumps of a [`Square`](LfoWave::Square) or a saw are smoothed with PolyBLEP (after V.
    /// Välimäki and A. Huovilainen, "Antialiasing Oscillators in Subtractive Synthesis", IEEE
    /// Signal Processing Magazine, 2007), over the frame in which the phase moves a step, the
    /// correction [`Oscillator`](crate::Oscillator) applies, so an edge is one to two frames wide
    /// at a rate far below the sample rate. On the frame of a jump the value is halfway across it.
    /// The result is cut to `-1..=1`, which trims the polynomial's overshoot. [`LfoWave::value_at`]
    /// gives the curve with its jumps exact.
    #[must_use]
    pub fn value(&self) -> Bipolar {
        let wave = self.wave;
        Bipolar::clamped(self.read(
            wave.start().get(),
            |cycle, phase| wave.value_in_cycle(cycle, phase).get(),
            |cycle, phase, step| wave.banded_at(cycle, phase, step),
        ))
    }

    /// Returns the level of the step the LFO is in, for a cycle cut into `levels.len()` equal
    /// steps, the first at the start of the cycle: a step sequencer on this LFO's clock. The delay
    /// gives the first level, the fade-in and the count of cycles apply, and each jump between
    /// levels is band-limited as in [`value`](Self::value). No levels are 0.
    ///
    /// The levels are read at each call, so they may move at any time. The work is the same for any
    /// number of them.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::{Lfo, LfoWave};
    /// use tutti_units::{Bipolar, Hz, SampleRate, Samples};
    ///
    /// let mut lfo = Lfo::new(LfoWave::Sine, Hz::new(1.0), SampleRate::new(8.0).unwrap());
    /// let levels = [Bipolar::clamped(0.5), Bipolar::clamped(-1.0)];
    /// lfo.advance(Samples::new(2));
    /// assert_eq!(lfo.stepped(&levels).get(), 0.5);
    /// lfo.advance(Samples::new(4));
    /// assert_eq!(lfo.stepped(&levels).get(), -1.0);
    /// ```
    #[must_use]
    pub fn stepped(&self, levels: &[Bipolar]) -> Bipolar {
        let n = levels.len();
        if n == 0 {
            return Bipolar::clamped(0.0);
        }
        // The step a phase is in, and the count at which step `k` begins (the first at or after
        // `k / n` of a cycle).
        let index = |phase: RunningPhase| ((u128::from(phase.get()) * n as u128) >> 64) as usize;
        let edge = |k: usize| ((k as u128) << 64).div_ceil(n as u128) as u64;
        let level = |k: usize| levels[k % n].get();
        Bipolar::clamped(self.read(
            level(0),
            |_, phase| level(index(phase)),
            |_, phase, step| {
                let k = index(phase);
                let step = PhaseStep::new((step.get() as i64).unsigned_abs());
                let mut y = level(k);
                if let Some(x) = near::<f64>(phase, edge(k), step).filter(|&x| x >= 0.0) {
                    y += (level(k) - level(k + n - 1)) * blep(x);
                }
                if let Some(x) = near::<f64>(phase, edge(k + 1), step).filter(|&x| x < 0.0) {
                    y += (level(k + 1) - level(k)) * blep(x);
                }
                y
            },
        ))
    }

    /// Returns the sum of `waves` on this LFO's clock, each `offset + scale * wave` with the wave
    /// at `ratio` times the LFO's rate, from the end of the delay. The delay gives the sum at the
    /// start of each wave, the fade-in gain and the count of cycles (of the LFO's own rate, not of
    /// a wave's) apply to the sum, and each wave's jumps are band-limited as in
    /// [`value`](Self::value). The sum is not clamped, and no waves are 0.
    ///
    /// The waves are read at each call, so their figures may move at any time. The work grows with
    /// the number of waves alone.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::{Lfo, LfoWave, SubWave};
    /// use tutti_units::{FrequencyRatio, Hz, SampleRate, Samples};
    ///
    /// let mut lfo = Lfo::new(LfoWave::Sine, Hz::new(1.0), SampleRate::new(16.0).unwrap());
    /// let waves = [
    ///     SubWave::new(LfoWave::Triangle),
    ///     SubWave {
    ///         ratio: FrequencyRatio::new(2.0).unwrap(),
    ///         scale: 0.5,
    ///         ..SubWave::new(LfoWave::Triangle)
    ///     },
    /// ];
    /// lfo.advance(Samples::new(2));
    /// // An eighth of a cycle: the first wave is at 0.5, the second at its peak, 1.
    /// assert_eq!(lfo.mix(&waves), 1.0);
    /// ```
    #[must_use]
    pub fn mix(&self, waves: &[SubWave]) -> f64 {
        let start = waves.iter().map(|w| w.apply(w.wave.start().get())).sum();
        self.read(
            start,
            |cycle, phase| {
                waves
                    .iter()
                    .map(|w| {
                        let (cycle, phase, _) = w.position(cycle, phase, PhaseStep::new(0));
                        w.apply(w.wave.value_in_cycle(cycle, phase).get())
                    })
                    .sum()
            },
            |cycle, phase, step| {
                waves
                    .iter()
                    .map(|w| {
                        let (cycle, phase, step) = w.position(cycle, phase, step);
                        w.apply(w.wave.banded_at(cycle, phase, step))
                    })
                    .sum()
            },
        )
    }

    /// The delay, the fade-in and the count of cycles around a shape: `ideal` is the shape at a
    /// position since the end of the delay with its jumps exact, `banded` with its jumps
    /// band-limited over one `step`, and `start` what the delay gives.
    #[inline]
    fn read(
        &self,
        start: f64,
        ideal: impl Fn(i64, RunningPhase) -> f64,
        banded: impl Fn(i64, RunningPhase, PhaseStep) -> f64,
    ) -> f64 {
        let past = self.elapsed as f64 - self.delay;
        if past < 0.0 {
            return start;
        }
        let behind = PhaseStep::new(0_u64.wrapping_sub(self.zero.get()));
        // The whole cycles since the end of the delay: the clock's less its count then, one fewer
        // when the phase has not yet reached the phase the delay ended at.
        let cycle = self
            .cycle
            .saturating_sub(self.origin)
            .saturating_sub(i64::from(self.phase.get() < self.zero.get()));
        let phase = self.phase.wrapping_add(behind);
        let step = PhaseStep::from(self.step);
        let gain = if self.fade_in > 0.0 {
            (past / self.fade_in).min(1.0)
        } else {
            1.0
        };
        let value = match self.count {
            Some(count) => ended(i64::from(count.get()), cycle, phase, step, &ideal)
                .unwrap_or_else(|| banded(cycle, phase, step)),
            None => banded(cycle, phase, step),
        };
        value * gain
    }
}

/// The value of a shape that stops after `count` cycles either way, where it is not the shape's
/// own: 0 past the stop, and within a step of it the PolyBLEP step between the shape and 0.
fn ended(
    count: i64,
    cycle: i64,
    phase: RunningPhase,
    step: PhaseStep,
    ideal: &impl Fn(i64, RunningPhase) -> f64,
) -> Option<f64> {
    let magnitude = PhaseStep::new((step.get() as i64).unsigned_abs());
    if let Some(x) = near::<f64>(phase, 0, magnitude) {
        // The whole-cycle boundary the phase is near.
        let boundary = cycle.saturating_add(i64::from(x < 0.0));
        if boundary == count {
            // The shape below, 0 above.
            let last = ideal(
                count - 1,
                RunningPhase::ZERO.wrapping_add(PhaseStep::new(u64::MAX)),
            );
            let below = if x < 0.0 { ideal(cycle, phase) } else { 0.0 };
            return Some(below - last * blep(x));
        }
        if boundary == -count {
            // 0 below, the shape above.
            let first = ideal(-count, RunningPhase::ZERO);
            let base = if x < 0.0 { 0.0 } else { ideal(cycle, phase) };
            return Some(base + first * blep(x));
        }
    }
    (cycle >= count || cycle < -count).then_some(0.0)
}

#[cfg(test)]
mod tests;
