//! A low-frequency oscillator: a sine, triangle, square or saw read at the control rate, with a
//! delay and a fade-in.
//!
//! An [`Lfo`] is a control signal, not audio, so [`LfoWave::value_at`] is the ideal curve. The
//! jumps of the square and the saws are band-limited by PolyBLEP in [`Lfo::value`], as the old
//! tremolo and auto-pan did through the oscillator they read (see [`Lfo::value`]). The phase is a [`RunningPhase`] that adds a step a frame (or a count of
//! steps a chunk) with a wrapping add, so it does not drift however long the LFO runs, and the
//! value after `n` frames is the closed form of the wave at `n` steps whether `n` came as one
//! chunk or as frames of one.
//!
//! # Delay and fade-in
//!
//! For the delay the LFO holds [`LfoWave::start`], the wave's value at the start of a cycle
//! (zero for the sine and the triangle). The cycle starts when the delay ends, which may fall between two
//! frames: the phase is then the exact fraction of a frame past it. A fade-in scales the wave
//! by a gain that rises linearly from zero to one over its time, from the end of the delay.

use tutti_units::{
    Bipolar, Hz, Phase, PhaseIncrement, PhaseStep, Real, RunningPhase, SampleRate, Samples, Seconds,
};

use crate::oscillator::{blep, near, sine};

/// The wave of an [`Lfo`].
///
/// A wave is a function of the phase `p` in cycles. The sine and the triangle start at zero and
/// rise; the square and the saws start at the end of a jump.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LfoWave {
    /// `sin(2 pi p)`: zero at the start of a cycle, rising.
    Sine,
    /// Zero at the start of a cycle, rising linearly to 1 at a quarter, falling to -1 at three
    /// quarters, and rising to zero at the end (SF2 2.04 section 8.1.2, generators 21 to 24).
    Triangle,
    /// 1 for the first half of the cycle and -1 for the second: jumps at the start of a cycle and
    /// at the half.
    Square,
    /// `2 p - 1`: a rising ramp from -1 at the start of a cycle to 1 at its end, where it jumps
    /// back.
    Sawtooth,
    /// `1 - 2 p`: [`Sawtooth`](Self::Sawtooth) reversed, a falling ramp from 1 to -1.
    SawtoothDown,
}

impl LfoWave {
    /// The value at the start of a cycle: zero for the sine and the triangle, 1 for the square and
    /// the falling saw, -1 for the rising saw. The delay of an [`Lfo`] holds it.
    #[must_use]
    pub fn start(self) -> Bipolar {
        self.value_at(RunningPhase::ZERO)
    }

    /// The closed form of the wave at `phase`, in `-1..=1`: the ideal curve, with its jumps
    /// exact. [`Lfo::value`] band-limits the jumps.
    #[must_use]
    pub fn value_at(self, phase: RunningPhase) -> Bipolar {
        let p = phase.get() as f64 / CYCLE;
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
            Self::Sawtooth => 2.0 * p - 1.0,
            Self::SawtoothDown => 1.0 - 2.0 * p,
        };
        Bipolar::clamped(value)
    }

    /// [`value_at`](Self::value_at) with each jump replaced by its PolyBLEP step when `phase` is
    /// within one `step` of it (the distance is read exactly from the integer phase), as
    /// [`Oscillator`](crate::Oscillator) does. It can leave `-1..=1` by a little; the caller clamps.
    fn banded_at(self, phase: RunningPhase, step: PhaseStep) -> f64 {
        let ideal = self.value_at(phase).get();
        // The correction is a function of the distance to the jump in steps, so a phase that runs
        // backwards is corrected by the magnitude of its step.
        let step = PhaseStep::new((step.get() as i64).unsigned_abs());
        let jump = |edge: u64| near::<f64>(phase, edge, step).map(blep);
        match self {
            Self::Sine | Self::Triangle => ideal,
            // The jump at the start is +2, the one at the half -2.
            Self::Square => ideal + 2.0 * jump(0).unwrap_or(0.0) - 2.0 * jump(HALF).unwrap_or(0.0),
            // The ramp falls by 2 at the wrap.
            Self::Sawtooth => ideal - 2.0 * jump(0).unwrap_or(0.0),
            Self::SawtoothDown => ideal + 2.0 * jump(0).unwrap_or(0.0),
        }
    }
}

/// `2^64`, the count of phase quanta in a cycle.
const CYCLE: f64 = 18_446_744_073_709_551_616.0;

/// The phase count of the half cycle.
const HALF: u64 = 1 << 63;

/// A low-frequency oscillator at a rate, after a delay, fading in.
///
/// Built on the control side; nothing it holds grows. [`advance`](Self::advance) moves it
/// on by a chunk of frames (or one) and [`value`](Self::value) reads where it is.
#[derive(Clone, Copy, Debug)]
pub struct Lfo {
    wave: LfoWave,
    sample_rate: SampleRate,
    step: PhaseIncrement,
    /// The phase the running count has at the end of the delay, taken away from it.
    zero: RunningPhase,
    phase: RunningPhase,
    delay: f64,
    fade_in: f64,
    elapsed: u64,
    /// The whole cycles the phase has completed since the start (negative when it runs
    /// backwards).
    cycle: i64,
}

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

/// The step of `rate` at `sample_rate`, its magnitude held strictly below half a cycle: a
/// step of half a cycle or more reads as a step back in the phase's two's complement.
fn step_of(rate: Hz, sample_rate: SampleRate) -> PhaseIncrement {
    let most = 0.5_f64.next_down();
    let per_sample = PhaseIncrement::from_frequency(rate, sample_rate).get();
    PhaseIncrement::new(per_sample.clamp(-most, most))
}

impl Lfo {
    /// An LFO of `wave` at `rate`, at the start of its first cycle, with no delay and no
    /// fade-in.
    #[must_use]
    pub fn new(wave: LfoWave, rate: Hz, sample_rate: SampleRate) -> Self {
        Self {
            wave,
            sample_rate,
            step: step_of(rate, sample_rate),
            zero: RunningPhase::ZERO,
            phase: RunningPhase::ZERO,
            delay: 0.0,
            fade_in: 0.0,
            elapsed: 0,
            cycle: 0,
        }
    }

    /// Holds the start value for `delay` before the first cycle begins.
    #[must_use]
    pub fn delay(mut self, delay: Seconds) -> Self {
        self.delay = exact_frames(delay, self.sample_rate);
        let at_end = PhaseStep::from(self.step * self.delay);
        self.zero = RunningPhase::ZERO.wrapping_add(at_end);
        self
    }

    /// Fades the wave in over `fade_in`, linearly from the end of the delay.
    #[must_use]
    pub fn fade_in(mut self, fade_in: Seconds) -> Self {
        self.fade_in = exact_frames(fade_in, self.sample_rate);
        self
    }

    /// Runs at `rate` against `sample_rate` from here on, its step held strictly below half a
    /// cycle a frame (a negative rate runs the phase backwards, and 0 holds it); the phase is kept, and the delay
    /// and the fade-in, counted in frames when they were set, keep their frames.
    pub fn retarget(&mut self, rate: Hz, sample_rate: SampleRate) {
        self.sample_rate = sample_rate;
        self.step = step_of(rate, sample_rate);
    }

    /// Puts the clock at `cycles` unwrapped cycles since the start (negative running
    /// backwards): [`cycles`](Self::cycles) then reads `cycles` to the phase's `2^-64` quantum,
    /// and [`advance`](Self::advance) carries on from there. The step, the delay, the fade-in
    /// and the frames counted are kept. A `cycles` that is not finite is not taken.
    pub fn locate(&mut self, cycles: f64) {
        if !cycles.is_finite() {
            return;
        }
        let whole = cycles.floor();
        self.cycle = whole as i64;
        self.phase = RunningPhase::at(Phase::wrapped(cycles - whole).unwrap_or(Phase::START));
    }

    /// Back to the start: the delay again, and the first cycle after it.
    pub fn reset(&mut self) {
        self.phase = RunningPhase::ZERO;
        self.elapsed = 0;
        self.cycle = 0;
    }

    /// Moves on by `frames`: the same as `frames` calls with one, as the phase adds
    /// `frames` steps in one wrapping product.
    pub fn advance(&mut self, frames: Samples) {
        let count = frames.get() as u64;
        let step = PhaseStep::from(self.step);
        // The step is a signed count of `2^-64` cycles: a carry out of the add is a cycle
        // completed, a borrow one undone.
        let total =
            i128::from(self.phase.get()) + i128::from(step.get() as i64) * i128::from(count);
        self.cycle += (total >> 64) as i64;
        self.phase = self
            .phase
            .wrapping_add(PhaseStep::new(step.get().wrapping_mul(count)));
        self.elapsed = self.elapsed.saturating_add(count);
    }

    /// The clock position in unwrapped cycles since the start (negative running backwards):
    /// the whole cycles completed plus the phase, exact for as long as it runs, so a stepped
    /// shape can address its step by the cycle index. The delay and the fade-in are not
    /// applied: it is the running clock, [`value`](Self::value)'s input.
    #[must_use]
    pub fn cycles(&self) -> f64 {
        self.cycle as f64 + <f64 as Real>::from_phase(self.phase)
    }

    /// The value now: the start value during the delay, then the wave at its phase, scaled by
    /// the fade-in.
    ///
    /// The jumps of a [`Square`](LfoWave::Square) or a saw are band-limited with PolyBLEP (Välimäki
    /// and Huovilainen, "Antialiasing Oscillators in Subtractive Synthesis", 2007) over the frame
    /// the phase moves a step, the correction [`Oscillator`](crate::Oscillator) applies, so an edge
    /// is one to two frames wide at a sub-audio rate; the value is cut to `-1..=1`, which trims the
    /// polynomial's overshoot. The old tremolo and auto-pan read the band-limited oscillator, so
    /// this is what they gave; the old LFO node's shapes were the ideal curves, which
    /// [`LfoWave::value_at`] still gives.
    #[must_use]
    pub fn value(&self) -> Bipolar {
        let past = self.elapsed as f64 - self.delay;
        if past < 0.0 {
            return self.wave.start();
        }
        let behind = PhaseStep::new(0_u64.wrapping_sub(self.zero.get()));
        let wave = self
            .wave
            .banded_at(self.phase.wrapping_add(behind), PhaseStep::from(self.step));
        let gain = if self.fade_in > 0.0 {
            (past / self.fade_in).min(1.0)
        } else {
            1.0
        };
        Bipolar::clamped(wave * gain)
    }
}

#[cfg(test)]
mod tests;
