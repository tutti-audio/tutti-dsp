use alloc::sync::Arc;

use tutti_units::{Normalized, Real, RunningPhase};

use crate::minblep::{MinBlep, MinBlepTable};
use crate::oscillator::{HALF, OscillatorStep, at_count};

/// The phase count of a full cycle, `2^64`.
const CYCLE: u128 = 1 << 64;

/// The shape of a [`MinBlepOscillator`] or a [`MinBlepSynced`].
///
/// It has the phase and level of [`OscillatorWave`](crate::OscillatorWave). `p` is the phase in
/// cycles. More shapes may be added, so a `match` needs a wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum MinBlepWave {
    /// `2p - 1`: a rising ramp from -1 that drops by 2 at phase 0.
    Saw,
    /// `+1` for the first half cycle and `-1` for the second.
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

/// A saw or square wave whose jumps are rounded off with a minBLEP (a smooth step from a table).
///
/// Away from a jump the output is the plain wave exactly. After each jump it follows the smooth
/// step for [`MinBlepTable::span`] samples, with a little ringing. It adds no delay.
///
/// The pitch may change on every sample. A clone continues from the same phase and corrections.
///
/// # Examples
///
/// A saw at a quarter of the sample rate is the plain saw until its first jump:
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
///
/// # Cost and exactness
///
/// A jump costs a few dozen multiply-adds, over the table's span; between jumps it only reads a
/// ring buffer. A jump's place within a sample comes from the exact phase, so it does not get less
/// exact with time. It is placed using the step of the sample before it.
///
/// # Background
///
/// E. Brandt, "Hard Sync Without Aliasing", ICMC 2001, section 6.3: mix in a minBLEP rather than
/// jump to the new level. That is valid where the slope does not jump too, as for the saw and the
/// square.
#[derive(Clone, Debug)]
pub struct MinBlepOscillator {
    wave: MinBlepWave,
    phase: RunningPhase,
    blep: MinBlep,
}

impl MinBlepOscillator {
    /// Creates an oscillator of `wave` at phase 0, rounding jumps with `table`.
    ///
    /// See [`MinBlepOscillator`] for an example.
    #[must_use]
    pub fn new(wave: MinBlepWave, table: Arc<MinBlepTable>) -> Self {
        Self {
            wave,
            phase: RunningPhase::ZERO,
            blep: MinBlep::new(table),
        }
    }

    /// Returns the wave shape.
    #[must_use]
    pub const fn wave(&self) -> MinBlepWave {
        self.wave
    }

    /// Returns the phase to 0 and drops the pending corrections.
    pub fn restart(&mut self) {
        self.phase = RunningPhase::ZERO;
        self.blep.reset();
    }

    /// Returns the next sample and moves the phase on by `step`.
    ///
    /// See [`MinBlepOscillator`] for an example.
    #[inline]
    pub fn tick<F: Real>(&mut self, step: OscillatorStep<F>) -> F {
        let step = step.forward();
        let phase = self.phase;
        let y = naive(self.wave, phase.get()) + self.blep.tick();
        let inc = step.step.get();
        jumps(self.wave, phase.get(), inc, inc, 0.0, &mut self.blep);
        self.phase = phase.wrapping_add(step.step);
        F::from_design(y)
    }

    /// Writes `out.len()` samples at `step`, the same as that many [`tick`](Self::tick) calls.
    ///
    /// # Examples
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
    /// let mut out = [0.0; 4];
    /// saw.fill(&mut out, step);
    /// assert_eq!(out, [-1.0, -0.5, 0.0, 0.5]);
    /// ```
    pub fn fill<F: Real>(&mut self, out: &mut [F], step: OscillatorStep<F>) {
        for sample in out {
            *sample = self.tick(step);
        }
    }
}

/// *Hard sync* with minBLEPs: a saw or square that a second, "master" oscillator keeps restarting.
///
/// You hear the master's pitch, and the "slave" oscillator's pitch changes the colour.
/// [`SyncedOscillator`](crate::SyncedOscillator) does the same without a table.
///
/// # Examples
///
/// A master at 1 kHz and a slave at 2.5 kHz: the saw restarts every 48 samples.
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
///
/// # How the restart is smoothed
///
/// When the master wraps, the slave returns to phase 0 at that fraction of a sample. The jump from
/// its value before to its value at 0 gets a minBLEP, like the wave's own jumps (Brandt, sections 1
/// and 6.3). The saw and square have no change of slope there, so the step is all of it; a triangle
/// would need a ramp too and is not offered.
///
/// If the restart and a jump of the slave fall in the same sample, they are added in order of time.
/// Away from any jump the samples are the plain hard-synced wave. Either pitch may change on every
/// sample.
#[derive(Clone, Debug)]
pub struct MinBlepSynced {
    wave: MinBlepWave,
    slave: RunningPhase,
    master: RunningPhase,
    blep: MinBlep,
}

impl MinBlepSynced {
    /// Creates an oscillator of `wave` with both phases at 0, rounding jumps with `table`.
    ///
    /// See [`MinBlepSynced`] for an example.
    #[must_use]
    pub fn new(wave: MinBlepWave, table: Arc<MinBlepTable>) -> Self {
        Self {
            wave,
            slave: RunningPhase::ZERO,
            master: RunningPhase::ZERO,
            blep: MinBlep::new(table),
        }
    }

    /// Returns the wave shape.
    #[must_use]
    pub const fn wave(&self) -> MinBlepWave {
        self.wave
    }

    /// Returns both phases to 0 and drops the pending corrections.
    pub fn restart(&mut self) {
        self.slave = RunningPhase::ZERO;
        self.master = RunningPhase::ZERO;
        self.blep.reset();
    }

    /// Returns the next sample and moves the master on by `master` and the slave by `slave`.
    ///
    /// See [`MinBlepSynced`] for an example.
    #[inline]
    pub fn tick<F: Real>(&mut self, master: OscillatorStep<F>, slave: OscillatorStep<F>) -> F {
        let (master, slave) = (master.forward(), slave.forward());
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
