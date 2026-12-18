//! [`MinBlepOscillator`] and [`MinBlepSynced`]: a saw and a square whose jumps carry a
//! [`MinBlep`] correction (E. Brandt, "Hard Sync Without Aliasing", ICMC 2001, section 6.3).

use alloc::sync::Arc;

use tutti_units::{Normalized, Real, RunningPhase};

use crate::minblep::{MinBlep, MinBlepTable};
use crate::oscillator::{HALF, OscillatorStep, at_count};

/// The phase count of a full cycle, `2^64`.
const CYCLE: u128 = 1 << 64;

/// The wave of a [`MinBlepOscillator`] or a [`MinBlepSynced`], as a function of the phase `p` in
/// cycles, with the phase and level of [`OscillatorWave`](crate::OscillatorWave).
///
/// More waves may be added, so a `match` on it needs a wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum MinBlepWave {
    /// `2p - 1`: a rising ramp from -1 that jumps down by 2 at phase 0.
    Saw,
    /// `+1` for the first half cycle and `-1` for the second: a jump of 2 up at phase 0 and of 2
    /// down at the half.
    Square,
}

/// The wave at the phase count `count`, without correction.
fn naive(wave: MinBlepWave, count: u64) -> f64 {
    match wave {
        MinBlepWave::Saw => 2.0 * (count as f64 / CYCLE as f64) - 1.0,
        MinBlepWave::Square => {
            if count < HALF {
                1.0
            } else {
                -1.0
            }
        }
    }
}

/// Adds to `blep` the jumps of `wave` that a phase makes in moving `len` counts on from `start`,
/// at `inc` counts a sample, the move beginning `time0` samples after the previous sample. The
/// jump is the one at phase 0 (or at the half) crossed after `start` and no later than the end.
/// Its age is measured back from the sample the move ends at, which is one sample after the
/// previous one.
fn jumps(wave: MinBlepWave, start: u64, len: u64, inc: u64, time0: f64, blep: &mut MinBlep) {
    let start = u128::from(start);
    let end = start + u128::from(len);
    let mut jump = |edge: u128, height: f64| {
        if start < edge && edge <= end {
            let time = time0 + (edge - start) as f64 / inc as f64;
            blep.add_step(Normalized::clamped(1.0 - time), height);
        }
    };
    match wave {
        MinBlepWave::Saw => jump(CYCLE, -2.0),
        MinBlepWave::Square => {
            jump(u128::from(HALF), -2.0);
            jump(CYCLE, 2.0);
        }
    }
}

/// A free-running saw or square whose jumps are corrected by a [`MinBlep`] after E. Brandt, "Hard
/// Sync Without Aliasing", ICMC 2001, section 6.3: "don't just jump to the new level, mix in a
/// MinBLEP instead", valid where the wave's derivatives are continuous across the jump, as the
/// saw's and the square's are (section 6.3, "C1 continuity").
///
/// The output is the naive wave, `2p - 1` or `+1`/`-1` at the sample's phase `p`, plus the
/// pending corrections. The corrections are zero except in the [`MinBlepTable::span`] samples
/// that follow a jump, so everywhere else the output is the naive wave exactly, and the wave
/// keeps its phase: a minimum-phase step is causal, so the correction needs no look-ahead and adds no
/// latency (section 6.2). At a jump the samples from the one that holds it on follow the
/// band-limited step, not the ideal one: the saw's wrap, which the naive wave takes in one
/// sample, takes the table's span, a transient of ringing from the band limit.
///
/// A jump's position within the sample comes from the exact integer phase, so it carries no
/// rounding however long the oscillator runs. The frequency may change on every sample, because
/// each call takes its own [`OscillatorStep`]; a jump is placed with the step of the sample
/// before it. The cost is the table's span, a few dozen multiply-adds, at each jump, and
/// nothing between them but a ring read.
///
/// The oscillator is `Clone` and a clone continues from the same phase and pending corrections.
///
/// # Examples
///
/// A saw at a quarter of the sample rate is the naive saw -1, -1/2, 0, 1/2 until its first
/// jump, the sample at phase 0 having nothing pending:
///
/// ```
/// use core::num::NonZeroUsize;
/// use std::sync::Arc;
/// use tutti_dsp_oscillator::{MinBlepOscillator, MinBlepTable, MinBlepWave, OscillatorStep};
/// use tutti_units::{Hz, SampleRate};
///
/// let table = MinBlepTable::new(&[0.0, 0.5, 1.0], NonZeroUsize::MIN).unwrap();
/// let mut saw = MinBlepOscillator::new(MinBlepWave::Saw, Arc::new(table));
/// let step = OscillatorStep::<f64>::new(Hz::new(12_000.0), SampleRate::HZ_48000);
/// let first: Vec<f64> = (0..4).map(|_| saw.tick(step)).collect();
/// assert_eq!(first, [-1.0, -0.5, 0.0, 0.5]);
/// ```
#[derive(Clone, Debug)]
pub struct MinBlepOscillator {
    wave: MinBlepWave,
    phase: RunningPhase,
    blep: MinBlep,
}

impl MinBlepOscillator {
    /// An oscillator of `wave` at phase 0 that corrects its jumps with `table`.
    #[must_use]
    pub fn new(wave: MinBlepWave, table: Arc<MinBlepTable>) -> Self {
        Self {
            wave,
            phase: RunningPhase::ZERO,
            blep: MinBlep::new(table),
        }
    }

    /// The wave.
    #[must_use]
    pub const fn wave(&self) -> MinBlepWave {
        self.wave
    }

    /// Sets the phase back to 0 and drops the pending corrections.
    pub fn reset(&mut self) {
        self.phase = RunningPhase::ZERO;
        self.blep.reset();
    }

    /// Returns the next sample and advances the phase by `step`, in `F`.
    #[inline]
    pub fn tick<F: Real>(&mut self, step: OscillatorStep<F>) -> F {
        let phase = self.phase;
        let y = naive(self.wave, phase.get()) + self.blep.tick();
        let inc = step.step.get();
        jumps(self.wave, phase.get(), inc, inc, 0.0, &mut self.blep);
        self.phase = phase.wrapping_add(step.step);
        F::from_design(y)
    }

    /// Writes `out.len()` samples at `step`: the same as that many calls of [`tick`](Self::tick),
    /// whichever way a stretch of samples is split into blocks.
    pub fn fill<F: Real>(&mut self, out: &mut [F], step: OscillatorStep<F>) {
        for sample in out {
            *sample = self.tick(step);
        }
    }
}

/// A [`MinBlepOscillator`] that a master resets: hard sync, with the reset corrected as a jump
/// (E. Brandt, "Hard Sync Without Aliasing", ICMC 2001, sections 1 and 6.3).
///
/// A master phase runs at its own [`OscillatorStep`]; each time it wraps, the slave's phase is
/// set to 0 at the fraction of a sample where the master wrapped. The reset moves the wave from
/// its value at the slave's phase to its value at 0, a jump of height `naive(0) - naive(from)`
/// that is a [`MinBlep`] step like the wave's own jumps. The saw and the square have no slope
/// to change at the reset, so the step is all of it (section 6.3: the saw and the square, and
/// their hard-synced forms, "can be corrected simply by replacing steps with MinBLEPs"); the
/// triangle would need a ramp too, and is not offered. A reset that leaves the phase where it
/// was, or at the other side of an edge that the slave's own phase crossed in the same sample,
/// is the sum of the jumps in order of time, which is the naive wave's jump from the slave's
/// value before to its value after.
///
/// Both steps are arguments of each [`tick`](Self::tick); either frequency may change on every
/// sample. The wave's samples away from any jump are the naive hard-synced wave.
///
/// # Examples
///
/// A master at 1 kHz and a slave at 2.5 kHz at 48 kHz: the saw restarts every 48 samples, and
/// away from the corrections it is the naive wave, whose slave phase after a reset is
/// restarted:
///
/// ```
/// use core::num::NonZeroUsize;
/// use std::sync::Arc;
/// use tutti_dsp_oscillator::{MinBlepSynced, MinBlepTable, MinBlepWave, OscillatorStep};
/// use tutti_units::{Hz, SampleRate};
///
/// let table = MinBlepTable::new(&[0.0, 1.0], NonZeroUsize::MIN).unwrap();
/// let mut osc = MinBlepSynced::new(MinBlepWave::Saw, Arc::new(table));
/// let rate = SampleRate::HZ_48000;
/// let master = OscillatorStep::<f64>::new(Hz::new(1_000.0), rate);
/// let slave = OscillatorStep::<f64>::new(Hz::new(2_500.0), rate);
/// let out: Vec<f64> = (0..96).map(|_| osc.tick(master, slave)).collect();
/// assert!((out[49] - out[1]).abs() < 1e-9);
/// ```
#[derive(Clone, Debug)]
pub struct MinBlepSynced {
    wave: MinBlepWave,
    slave: RunningPhase,
    master: RunningPhase,
    blep: MinBlep,
}

impl MinBlepSynced {
    /// An oscillator of `wave` with both phases at 0 that corrects its jumps with `table`.
    #[must_use]
    pub fn new(wave: MinBlepWave, table: Arc<MinBlepTable>) -> Self {
        Self {
            wave,
            slave: RunningPhase::ZERO,
            master: RunningPhase::ZERO,
            blep: MinBlep::new(table),
        }
    }

    /// The wave.
    #[must_use]
    pub const fn wave(&self) -> MinBlepWave {
        self.wave
    }

    /// Sets both phases back to 0 and drops the pending corrections.
    pub fn reset(&mut self) {
        self.slave = RunningPhase::ZERO;
        self.master = RunningPhase::ZERO;
        self.blep.reset();
    }

    /// Returns the next sample and advances the master by `master` and the slave by `slave`, in
    /// `F`.
    #[inline]
    pub fn tick<F: Real>(&mut self, master: OscillatorStep<F>, slave: OscillatorStep<F>) -> F {
        let from = self.slave.get();
        let y = naive(self.wave, from) + self.blep.tick();
        let inc = slave.step.get();
        let to_wrap = CYCLE - u128::from(self.master.get());
        let master_inc = u128::from(master.step.get());
        if master_inc >= to_wrap {
            // The master wraps `time` of a sample after this one: the slave runs on from `from`
            // for the part of its step that the master's remaining phase takes, then restarts.
            let time = to_wrap as f64 / master_inc as f64;
            let run = (to_wrap * u128::from(inc) / master_inc) as u64;
            jumps(self.wave, from, run, inc, 0.0, &mut self.blep);
            let before = from.wrapping_add(run);
            let jump = naive(self.wave, 0) - naive(self.wave, before);
            self.blep.add_step(Normalized::clamped(1.0 - time), jump);
            jumps(self.wave, 0, inc - run, inc, time, &mut self.blep);
            self.slave = at_count(inc - run);
        } else {
            jumps(self.wave, from, inc, inc, 0.0, &mut self.blep);
            self.slave = self.slave.wrapping_add(slave.step);
        }
        self.master = self.master.wrapping_add(master.step);
        F::from_design(y)
    }
}

#[cfg(test)]
mod tests;
