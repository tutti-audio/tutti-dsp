use tutti_units::{PhaseStep, Real, RunningPhase};

use crate::oscillator::{
    OscillatorStep, OscillatorWave, at_count, blamp, blep, corrected_edges, naive, near, slope,
};

/// The phase count of a full cycle, `2^64`.
const CYCLE: u128 = 1 << 64;

/// An [`OscillatorWave`] that a master oscillator resets: hard sync, as of analogue oscillators,
/// with the reset antialiased.
///
/// A master phase runs at its own [`OscillatorStep`]; each time it wraps, the phase of the wave (the
/// slave) is set back to 0, at the fraction of a sample where the master wrapped. The output is
/// the slave's wave, so it repeats at the master's period whatever the slave's frequency, and
/// the slave's own period shows as the number of its cycles that fit in one of the master's.
///
/// The reset is a jump of the wave from its value at the phase it was at to its value at 0, and a
/// change of its slope. Each is corrected where it falls, as the plain oscillator corrects its own
/// edges: the jump by PolyBLEP, scaled by its height, and the change of slope by PolyBLAMP, scaled by
/// its size, in the samples either side of the reset (after V. Välimäki and A. Huovilainen,
/// "Antialiasing Oscillators in Subtractive Synthesis", IEEE Signal Processing Magazine, 2007, and
/// F. Esqueda, V. Välimäki and S. Bilbao, "Rounding Corners with BLAMP", DAFx-16, 2016). The
/// slave's own edges keep their corrections. A reset that lands within a sample of one of those
/// edges adds the two corrections although the reset takes the edge's place, so that sample is
/// approximate.
///
/// A master that does not move never resets, and the output is the plain oscillator's. Both
/// steps are arguments of each [`tick`](Self::tick), so either frequency may change on every
/// sample. The oscillator is `Copy`, so a copy continues from the same phases.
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
/// // The saw is reset every 48 samples: it climbs 2.5 cycles in each period and starts again at -1,
/// // so the second period is the first.
/// let out: Vec<f32> = (0..96).map(|_| osc.tick(master, slave)).collect();
/// assert!((out[49] - out[1]).abs() < 1e-3);
/// ```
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
    /// An oscillator of `wave` with both phases at 0.
    #[must_use]
    pub const fn new(wave: OscillatorWave) -> Self {
        Self {
            wave,
            slave: RunningPhase::ZERO,
            master: RunningPhase::ZERO,
            reset_from: None,
        }
    }

    /// The waveform.
    #[must_use]
    pub const fn wave(&self) -> OscillatorWave {
        self.wave
    }

    /// Sets both phases back to 0.
    pub fn restart(&mut self) {
        *self = Self::new(self.wave);
    }

    /// Returns the next sample and advances the master by `master` and the slave by `slave`, in
    /// `F`.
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
