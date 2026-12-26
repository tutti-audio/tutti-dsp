use core::num::NonZeroU32;

use tutti_units::{
    Bipolar, FrequencyRatio, Hz, Normalized, Phase, PhaseIncrement, PhaseStep, Real, RunningPhase,
    SampleRate, Samples, Seconds,
};

use crate::oscillator::{HALF, blep, near, sine};

/// The shape an [`Lfo`] repeats.
///
/// Each shape is a function of the phase `p` in cycles. The sine and triangle start at zero and
/// rise. The square, pulse and saws start right after a jump.
///
/// # Random waves
///
/// [`SampleAndHold`](Self::SampleAndHold) and [`SmoothRandom`](Self::SmoothRandom) take a new
/// random value in `-1..1` each cycle, and [`SampleAndHoldTwice`](Self::SampleAndHoldTwice) each
/// half cycle.
///
/// Value number `n` is computed from `n` and a `seed`, not stepped to. So a seed always gives the
/// same sequence, after a [`locate`](Lfo::locate), in a copy, at any block size and running
/// backwards.
///
/// It is output `n + 1` of the SplitMix64 generator started from the seed: G. Steele, D. Lea and
/// C. Flood, "Fast Splittable Pseudorandom Number Generators", OOPSLA 2014.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum LfoWave {
    /// `sin(2 pi p)`: zero at the start of a cycle, rising.
    Sine,
    /// Zero at the start, up to 1 at a quarter, down to -1 at three quarters and back to zero.
    ///
    /// This is the triangle of a SoundFont instrument's LFOs: SoundFont 2.04, sections 9.1.6 and
    /// 8.1.2.
    Triangle,
    /// 1 for the first half of a cycle and -1 for the second.
    Square,
    /// 1 for the first `width` of a cycle and -1 for the rest. A width of one half is
    /// [`Square`](Self::Square).
    Pulse {
        /// The part of the cycle spent at 1, the *duty cycle*.
        width: PulseWidth,
    },
    /// A rising ramp, `2 p - 1`, from -1 to 1, then a jump back.
    Sawtooth,
    /// A falling ramp, `1 - 2 p`, from 1 to -1.
    SawtoothDown,
    /// *Sample and hold*: a random value that stays for a whole cycle, then jumps to the next.
    ///
    /// It starts at the value of cycle 0. See [random waves](Self#random-waves).
    SampleAndHold {
        /// Which sequence of random values: any number, 0 included.
        seed: u64,
    },
    /// Sample and hold with a new value every half cycle.
    ///
    /// The values are those of [`SampleAndHold`](Self::SampleAndHold) under the same seed at twice
    /// the rate.
    SampleAndHoldTwice {
        /// Which sequence of random values: any number, 0 included.
        seed: u64,
    },
    /// The random values of [`SampleAndHold`](Self::SampleAndHold), joined by straight lines.
    ///
    /// Cycle `n` runs from the value of cycle `n - 1` to that of cycle `n`, so the wave has no
    /// jumps. It starts at the value of cycle -1.
    SmoothRandom {
        /// Which sequence of random values: any number, 0 included.
        seed: u64,
    },
}

/// The part of each cycle that [`LfoWave::Pulse`] spends at 1, its *duty cycle*.
///
/// It is exact to `2^-64` of a cycle. A width of 0 is -1 for the whole cycle, and the widest is
/// `2^-64` short of a whole one.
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

    /// Creates a width of `width` of a cycle. A width of 1 becomes the widest.
    ///
    /// See [`PulseWidth`] for an example.
    #[must_use]
    pub fn new(width: Normalized) -> Self {
        // The cast saturates, so a width of 1 is the widest.
        Self((width.get() * CYCLE_COUNTS) as u64)
    }

    /// The width in counts of `2^-64` cycles.
    #[inline]
    pub(crate) const fn counts(self) -> u64 {
        self.0
    }

    /// Returns the width as a part of a cycle.
    ///
    /// See [`PulseWidth`] for an example.
    #[must_use]
    pub fn get(self) -> Normalized {
        Normalized::clamped(self.0 as f64 / CYCLE_COUNTS)
    }
}

/// `2^64`, the phase counts of a cycle.
const CYCLE_COUNTS: f64 = 18_446_744_073_709_551_616.0;

/// One wave added into an [`Lfo`]'s output by [`Lfo::mix`].
///
/// It contributes `offset + scale * wave`, with the wave running at `ratio` times the LFO's rate.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SubWave {
    /// The shape.
    pub wave: LfoWave,
    /// The wave's frequency over the LFO's, taken to the nearest `2^-32`.
    pub ratio: FrequencyRatio,
    /// A number added after the scale. One that is not finite counts as 0.
    pub offset: f64,
    /// The factor on the wave. A negative one turns it upside down, and one that is not finite
    /// counts as 0.
    pub scale: f64,
}

impl SubWave {
    /// Creates a sub-wave of `wave` at the LFO's own rate, at full size and with no offset.
    ///
    /// See [`Lfo::mix`] for an example.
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

/// The random value in `-1..1` of cycle `cycle` under `seed`: the `cycle + 1`th output of
/// SplitMix64 started from `seed`, whose state after `k` steps is `seed + k GAMMA`, mapped by its
/// top 53 bits. Cycles are signed so a phase that runs backwards has values too; they wrap in 64
/// bits.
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
    /// Returns the value at the start of a cycle, which an [`Lfo`] gives during its delay.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::LfoWave;
    ///
    /// assert_eq!(LfoWave::Sine.start().get(), 0.0);
    /// assert_eq!(LfoWave::Sawtooth.start().get(), -1.0);
    /// ```
    #[must_use]
    pub fn start(self) -> Bipolar {
        self.value_at(RunningPhase::ZERO)
    }

    /// Returns the wave at `phase` of its first cycle, with its jumps exact.
    ///
    /// [`Lfo::value`] smooths the jumps. A random wave has a value for each cycle; this is cycle
    /// 0's.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::LfoWave;
    /// use tutti_units::{Phase, RunningPhase};
    ///
    /// let quarter = RunningPhase::at(Phase::wrapped(0.25).unwrap());
    /// assert_eq!(LfoWave::Triangle.value_at(quarter).get(), 1.0);
    /// ```
    #[must_use]
    pub fn value_at(self, phase: RunningPhase) -> Bipolar {
        self.value_in_cycle(0, phase)
    }

    /// Returns the wave at `phase` of cycle number `cycle`, counted from the start (negative before
    /// it).
    ///
    /// Only the random waves differ from cycle to cycle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::LfoWave;
    /// use tutti_units::RunningPhase;
    ///
    /// let random = LfoWave::SampleAndHold { seed: 7 };
    /// let first = random.value_in_cycle(0, RunningPhase::ZERO);
    /// assert_eq!(first, random.value_at(RunningPhase::ZERO));
    /// assert_ne!(first, random.value_in_cycle(1, RunningPhase::ZERO));
    /// ```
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
    /// [`Oscillator`](crate::Oscillator) does. It can leave `-1..=1` by a little; the caller
    /// clamps.
    fn banded_at(self, cycle: i64, phase: RunningPhase, step: PhaseStep) -> f64 {
        let ideal = self.value_in_cycle(cycle, phase).get();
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

/// A slow oscillator that moves a setting: pitch for vibrato, volume for tremolo, and the like.
///
/// *LFO* means low-frequency oscillator. It runs far below hearing. Move it on with
/// [`advance`](Self::advance), by one frame or a whole block, and read it with
/// [`value`](Self::value), from -1 to 1.
///
/// An `Lfo` is `Copy`, never allocates and is safe in an audio callback.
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
///
/// # Delay and fade-in
///
/// A [delay](Self::with_delay) holds back the first cycle: until it ends the LFO gives the wave's
/// [start value](LfoWave::start). The delay may end between two frames, and the phase is then the
/// exact fraction of a frame past it.
///
/// A [fade-in](Self::with_fade_in) grows the wave from nothing to full, in a straight line from the
/// end of the delay.
///
/// # A count of cycles
///
/// [`with_cycles`](Self::with_cycles) stops the LFO after that many cycles from the end of the
/// delay; it gives 0 from then on. The jump to 0 is smoothed like the wave's own. Running backwards
/// it stops after the same count. [`cycles`](Self::cycles) and [`advance`](Self::advance) are not
/// affected.
///
/// # Steps and sums of waves
///
/// The same clock, delay, fade and count drive two other shapes. [`stepped`](Self::stepped) takes a
/// list of levels in turn, a step sequencer. [`mix`](Self::mix) adds waves at multiples of the
/// rate. Both take the shape at each read, so it can change at any time. Neither uses the wave
/// given to [`new`](Self::new).
///
/// # Exactness
///
/// The phase is a whole number of `2^-64` cycles, so it does not drift. `n` frames advanced at once
/// or one by one give the same value. The `Lfo` flushes no denormals (tiny numbers that some
/// processors handle slowly).
#[derive(Clone, Copy, Debug)]
pub struct Lfo {
    wave: LfoWave,
    sample_rate: SampleRate,
    step: PhaseIncrement,
    /// [`step`](Self::step) as the phase adds it, converted once here rather than every frame.
    counts: PhaseStep,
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
    /// Creates an LFO of `wave` at `rate` hertz, with no delay and no fade-in.
    ///
    /// A negative rate runs it backwards, and a NaN or infinite one stops it. The rate is kept just
    /// under half the sample rate.
    ///
    /// See [`Lfo`] for an example.
    #[must_use]
    pub fn new(wave: LfoWave, rate: Hz, sample_rate: SampleRate) -> Self {
        Self {
            wave,
            sample_rate,
            step: step_of(rate, sample_rate),
            counts: PhaseStep::from(step_of(rate, sample_rate)),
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

    /// Returns the LFO holding its start value for `delay` before the first cycle. A negative or
    /// non-finite time is no delay.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::{Lfo, LfoWave};
    /// use tutti_units::{Hz, SampleRate, Samples, Seconds};
    ///
    /// let rate = SampleRate::new(4.0).unwrap();
    /// let mut late = Lfo::new(LfoWave::Triangle, Hz::new(1.0), rate).with_delay(Seconds::new(1.0));
    /// late.advance(Samples::new(4));
    /// assert_eq!(late.value().get(), 0.0); // the delay has just ended
    /// late.advance(Samples::new(1));
    /// assert_eq!(late.value().get(), 1.0);
    /// ```
    #[must_use]
    pub fn with_delay(mut self, delay: Seconds) -> Self {
        self.delay = exact_frames(delay, self.sample_rate);
        self.place_start_of_cycle();
        self
    }

    /// Returns the LFO fading in over `fade_in` from the end of the delay. A negative or non-finite
    /// time is no fade-in.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::{Lfo, LfoWave};
    /// use tutti_units::{Hz, SampleRate, Samples, Seconds};
    ///
    /// let rate = SampleRate::new(4.0).unwrap();
    /// let mut lfo = Lfo::new(LfoWave::Triangle, Hz::new(1.0), rate).with_fade_in(Seconds::new(0.5));
    /// lfo.advance(Samples::new(1));
    /// assert_eq!(lfo.value().get(), 0.5); // halfway faded in, at the peak
    /// ```
    #[must_use]
    pub fn with_fade_in(mut self, fade_in: Seconds) -> Self {
        self.fade_in = exact_frames(fade_in, self.sample_rate);
        self
    }

    /// Returns the LFO stopping after `count` cycles, as
    /// [a count of cycles](Self#a-count-of-cycles) says.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroU32;
    /// use tutti_dsp_oscillator::{Lfo, LfoWave};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let rate = SampleRate::new(4.0).unwrap();
    /// let mut once = Lfo::new(LfoWave::Triangle, Hz::new(1.0), rate).with_cycles(NonZeroU32::MIN);
    /// once.advance(Samples::new(5));
    /// assert_eq!(once.value().get(), 0.0);
    /// ```
    #[must_use]
    pub fn with_cycles(mut self, count: NonZeroU32) -> Self {
        self.count = Some(count);
        self
    }

    /// Changes the rate and sample rate, keeping the phase.
    ///
    /// The rate is treated as in [`new`](Self::new). A delay or fade-in already set keeps its
    /// number of frames. A delay still running ends on the same frame, and the first cycle starts
    /// there at the new rate.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::{Lfo, LfoWave};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let rate = SampleRate::new(8.0).unwrap();
    /// let mut lfo = Lfo::new(LfoWave::Sine, Hz::new(1.0), rate);
    /// lfo.advance(Samples::new(2));
    /// lfo.retarget(Hz::new(2.0), rate);
    /// assert_eq!(lfo.cycles(), 0.25); // the same place, now moving twice as fast
    /// ```
    pub fn retarget(&mut self, rate: Hz, sample_rate: SampleRate) {
        self.sample_rate = sample_rate;
        self.step = step_of(rate, sample_rate);
        self.counts = PhaseStep::from(self.step);
        if (self.elapsed as f64) < self.delay {
            self.place_start_of_cycle();
        }
    }

    /// Jumps to `cycles` cycles from the start, for following a transport to a new position.
    ///
    /// Whole cycles count, and negative means backwards. [`cycles`](Self::cycles) then reads it to
    /// within `2^-64`. The rate, delay, fade-in and frames counted are kept.
    ///
    /// A value that is not finite is ignored. One beyond `2^62` either way is taken as `2^62`;
    /// running on from there the count of cycles stops at `i64::MAX` rather than wrapping.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::{Lfo, LfoWave};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let mut lfo = Lfo::new(LfoWave::Triangle, Hz::new(1.0), SampleRate::HZ_48000);
    /// lfo.locate(2.25);
    /// assert_eq!((lfo.cycles(), lfo.value().get()), (2.25, 1.0));
    /// ```
    pub fn locate(&mut self, cycles: f64) {
        if !cycles.is_finite() {
            return;
        }
        let cycles = cycles.clamp(-MOST_CYCLES, MOST_CYCLES);
        let whole = cycles.floor();
        self.cycle = whole as i64;
        self.phase = RunningPhase::at(Phase::wrapped(cycles - whole).unwrap_or(Phase::START));
    }

    /// Starts again: the delay and then the first cycle.
    pub fn restart(&mut self) {
        self.phase = RunningPhase::ZERO;
        self.elapsed = 0;
        self.cycle = 0;
    }

    /// Moves on by `frames` frames, with the same result as that many steps of one.
    ///
    /// See [`Lfo`] for an example.
    pub fn advance(&mut self, frames: Samples) {
        let count = frames.get() as u64;
        let step = self.counts;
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

    /// Returns how far it has run, in cycles: 2.25 is a quarter into the third.
    ///
    /// Negative means backwards. The delay and fade-in do not change it. Whole cycles are exact;
    /// the sum is as exact as an `f64`.
    #[must_use]
    pub fn cycles(&self) -> f64 {
        self.cycle as f64 + <f64 as Real>::from_phase(self.phase)
    }

    /// Returns the value now, from -1 to 1.
    ///
    /// During the delay it is the wave's start value; after it, the wave times the fade-in gain.
    ///
    /// The jumps of a [`Square`](LfoWave::Square), pulse, saw or sample and hold are smoothed with
    /// PolyBLEP over the frame the phase moves, so an edge is one to two frames wide. On the frame
    /// of a jump the value is halfway across it. The result is cut to `-1..=1`.
    /// [`LfoWave::value_at`] gives the exact curve.
    ///
    /// See [`Lfo`] for an example. The smoothing is that of
    /// [`Oscillator`](crate::Oscillator#antialiasing).
    #[must_use]
    pub fn value(&self) -> Bipolar {
        let wave = self.wave;
        Bipolar::clamped(self.read(
            || wave.start().get(),
            |cycle, phase| wave.value_in_cycle(cycle, phase).get(),
            |cycle, phase, step| wave.banded_at(cycle, phase, step),
        ))
    }

    /// Returns the level of the current step, for a cycle cut into `levels.len()` equal steps.
    ///
    /// This is a step sequencer on the LFO's clock, the first step at the start of a cycle. The
    /// delay gives the first level; the fade-in and count of cycles apply. Jumps between levels are
    /// smoothed as in [`value`](Self::value). No levels give 0.
    ///
    /// The levels are read at each call and may change at any time. The work is the same for any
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
            || level(0),
            |_, phase| level(index(phase)),
            |_, phase, step| {
                let k = index(phase);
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

    /// Returns the sum of `waves`, all on this LFO's clock.
    ///
    /// Each adds `offset + scale * wave` at `ratio` times the LFO's rate. The delay gives the sum
    /// of their start values. The fade-in and the count of cycles (of the LFO's own rate) apply to
    /// the sum. Jumps are smoothed as in [`value`](Self::value).
    ///
    /// The sum is not clamped, and no waves give 0. The waves are read at each call and may change
    /// at any time. The work grows with their number.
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
        self.read(
            || waves.iter().map(|w| w.apply(w.wave.start().get())).sum(),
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
        start: impl FnOnce() -> f64,
        ideal: impl Fn(i64, RunningPhase) -> f64,
        banded: impl Fn(i64, RunningPhase, PhaseStep) -> f64,
    ) -> f64 {
        let past = self.elapsed as f64 - self.delay;
        if past < 0.0 {
            return start();
        }
        let behind = PhaseStep::new(0_u64.wrapping_sub(self.zero.get()));
        // The whole cycles since the end of the delay: the clock's less its count then, one fewer
        // when the phase has not yet reached the phase the delay ended at.
        let cycle = self
            .cycle
            .saturating_sub(self.origin)
            .saturating_sub(i64::from(self.phase.get() < self.zero.get()));
        let phase = self.phase.wrapping_add(behind);
        let step = self.counts;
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
    if let Some(x) = near::<f64>(phase, 0, step) {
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
