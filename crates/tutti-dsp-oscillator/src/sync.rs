use tutti_units::{PhaseStep, Real, RunningPhase};

use crate::oscillator::{
    OscillatorStep, OscillatorWave, at_count, blamp, blep, corrected_edges, naive, near, slope,
};

/// The phase count of a full cycle, `2^64`.
const CYCLE: u128 = 1 << 64;

/// *Hard sync*: a wave that a second, "master" oscillator keeps restarting.
///
/// You hear the master's pitch. The other oscillator, the "slave", changes the colour of the sound
/// as you move its pitch, the sharp sweep of analogue synthesizers.
///
/// # Examples
///
/// ```
/// use tutti_dsp_oscillator::{OscillatorStep, OscillatorWave, SyncedOscillator};
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let mut osc = SyncedOscillator::new(OscillatorWave::Saw);
/// let master = OscillatorStep::<f32>::new(Hz::new(1_000.0), rate);
/// let slave = OscillatorStep::<f32>::new(Hz::new(2_500.0), rate);
/// // The saw is restarted every 48 samples, so the second period is the first.
/// let out: Vec<f32> = (0..96).map(|_| osc.tick(master, slave)).collect();
/// assert!((out[49] - out[1]).abs() < 1e-3);
/// ```
///
/// # How it is smoothed
///
/// Each time the master's phase wraps, the slave's phase returns to 0, at the fraction of a sample
/// where the master wrapped. That makes a jump and a change of slope, and each is corrected, scaled
/// by its size, with PolyBLEP and PolyBLAMP (see [`Oscillator`](crate::Oscillator#antialiasing)).
///
/// The slave's own edges keep their corrections. A restart within a sample of one of those edges
/// adds both corrections, so that sample is approximate.
///
/// A master that does not move never restarts the slave, which then is a plain oscillator. Either
/// pitch may change on every sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SyncedOscillator {
    wave: OscillatorWave,
    slave: RunningPhase,
    master: RunningPhase,
    /// The phase the slave was at when the master last wrapped, until the sample after it has been
    /// corrected.
    reset_from: Option<RunningPhase>,
}

impl SyncedOscillator {
    /// Creates an oscillator of `wave` with both phases at 0.
    ///
    /// See [`SyncedOscillator`] for an example.
    #[must_use]
    pub const fn new(wave: OscillatorWave) -> Self {
        Self {
            wave,
            slave: RunningPhase::ZERO,
            master: RunningPhase::ZERO,
            reset_from: None,
        }
    }

    /// Returns the slave's wave shape.
    #[must_use]
    pub const fn wave(&self) -> OscillatorWave {
        self.wave
    }

    /// Returns both phases to 0.
    pub fn restart(&mut self) {
        *self = Self::new(self.wave);
    }

    /// Returns the next sample and moves the master on by `master` and the slave by `slave`.
    ///
    /// See [`SyncedOscillator`] for an example.
    #[inline]
    pub fn tick<F: Real>(&mut self, master: OscillatorStep<F>, slave: OscillatorStep<F>) -> F {
        let (master, slave) = (master.forward(), slave.forward());
        // The reset is a step of height `to - from` and a corner of the slope's change, at the
        // master's wrap: `x` samples after it (negative before it).
        let wrap = near::<F>(self.master, 0, master.step);
        // The slave's phase just after a reset is near 0 without a wrap of its own: the reset's
        // correction below stands for it.
        let after_reset = self.reset_from.is_some() && wrap.is_some_and(|x| x >= F::ZERO);
        let mut y = corrected_edges(self.wave, self.slave, slave, !after_reset);
        let from = match wrap {
            Some(x) if x < F::ZERO => Some(self.slave_at_wrap(master, slave)),
            Some(_) => self.reset_from,
            None => None,
        };
        if let (Some(x), Some(from)) = (wrap, from) {
            let origin = RunningPhase::ZERO;
            let jump = naive::<F>(self.wave, origin) - naive::<F>(self.wave, from);
            let corner = slope::<F>(self.wave, origin) - slope::<F>(self.wave, from);
            y += jump * blep(x) + corner * slave.cycles * blamp(x);
        }

        let master_next = self.master.wrapping_add(master.step);
        let wrapped = master_next.get() < self.master.get();
        if wrapped {
            // The wrap was `x` of a sample ago, `x` the master's new phase over its step; the slave
            // has run since it from 0.
            let since = u128::from(master_next.get()) * u128::from(slave.step.get())
                / u128::from(master.step.get().max(1));
            self.reset_from = Some(self.slave_at_wrap(master, slave));
            self.slave = at_count(since as u64);
        } else {
            self.reset_from = None;
            self.slave = self.slave.wrapping_add(slave.step);
        }
        self.master = master_next;
        y
    }

    /// The phase the slave reaches when the master next wraps, if it wraps within a sample: the
    /// slave's phase and the part of its step the master's remaining phase takes.
    fn slave_at_wrap<F: Real>(
        &self,
        master: OscillatorStep<F>,
        slave: OscillatorStep<F>,
    ) -> RunningPhase {
        let remaining = CYCLE - u128::from(self.master.get());
        let run = remaining * u128::from(slave.step.get()) / u128::from(master.step.get().max(1));
        self.slave.wrapping_add(PhaseStep::new(run as u64))
    }
}

#[cfg(test)]
mod tests;
