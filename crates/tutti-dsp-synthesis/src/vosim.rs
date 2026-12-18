//! Vosim: a formant as a burst of squared-sine pulses, repeated at the fundamental.

use tutti_units::{Hz, Normalized, Real, SampleRate, Unit};

/// How many pulses a [`Vosim`] event holds: `1..=64`.
///
/// `new` refuses a count outside the range and never clamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 64))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct PulseCount(u8);

/// The formant of a [`Vosim`]: where its spectral envelope peaks, how many pulses an event holds
/// and how fast they fall.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VosimControls {
    /// The formant frequency, the inverse of the pulse width `T`. One that is not finite, not above
    /// 0 Hz or not below the Nyquist frequency is refused by [`Vosim::retarget`], which keeps the
    /// formant it had.
    pub formant: Hz,
    /// The pulses in an event.
    pub pulses: PulseCount,
    /// The factor `b` each pulse's amplitude is of the one before: 1 keeps them level, 0 leaves only
    /// the first.
    pub decay: Normalized,
}

/// The formant as the quantities the sample loop reads.
#[derive(Clone, Copy, Debug)]
struct Design {
    /// The pulse width `T`, in frames.
    width: f64,
    pulses: u8,
    decay: f64,
}

/// A VOSIM oscillator: the formant synthesis of Kaegi and Tempelaars (1978), run a sample at a time.
///
/// Each event is `N` pulses of width `T` frames followed by silence until the event's period
/// `rate / fundamental` ends. Pulse `k` (counted from 0) is
///
/// ```text
/// y(t) = b^k sin^2(pi (t - k T) / T),   k T <= t < (k + 1) T
/// ```
///
/// so every pulse is non-negative, peaks at `b^k` and has the energy `3 T b^(2k) / 8` (the integral
/// of `sin^4` over a period is `3 T / 8`). The spectrum of an event has its envelope peak near
/// `1 / T`, the formant, and the events repeat at the fundamental, so the output is harmonic at it.
/// With one pulse and a fundamental equal to the formant the output is the train `sin^2(pi t / T)`.
/// An event whose burst is longer than its period is cut where the next event starts.
///
/// The fundamental is an argument of each [`tick`](Self::tick), so it can glide; the formant is a
/// block control. A pulse already started keeps the width it began with, and a change of the
/// fundamental changes only when the current event ends. The pulses carry a direct component (they
/// are `sin^2`), which a caller that wants the formant alone removes.
///
/// This is a description of the algorithm from its parts as the Csound manual's `vosim` opcode
/// documents them (a burst of squared sine pulses, then silence; the pulse length is the inverse of
/// the formant). The paper itself was not read, and the pulse-to-pulse factor here is geometric,
/// where Csound subtracts a decay from the amplitude.
///
/// Nothing allocates. A fundamental that is not finite, not above 0 Hz or above the sample rate
/// gives silence and restarts the event, and no state keeps a non-finite value.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::{PulseCount, Vosim, VosimControls};
/// use tutti_units::{Hz, Normalized, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let mut vosim = Vosim::new(
///     rate,
///     &VosimControls {
///         formant: Hz::new(1_000.0),
///         pulses: PulseCount::new(3).unwrap(),
///         decay: Normalized::new(0.7).unwrap(),
///     },
/// );
/// let block: Vec<f32> = (0..480).map(|_| vosim.tick(Hz::new(100.0))).collect();
/// assert!(block.iter().all(|&y| (0.0..=1.0).contains(&y)));
/// ```
#[derive(Clone, Debug)]
pub struct Vosim {
    rate: SampleRate,
    design: Option<Design>,
    /// Frames since the event began.
    clock: f64,
    /// The pulse the clock is in, counted from 0.
    pulse: u8,
    /// Where that pulse began, in frames since the event began.
    pulse_start: f64,
    /// That pulse's peak.
    amplitude: f64,
}

impl Vosim {
    /// An oscillator at `rate` with the formant `controls` name, at the start of an event. Controls
    /// [`retarget`](Self::retarget) refuses leave it silent.
    #[must_use]
    pub fn new(rate: SampleRate, controls: &VosimControls) -> Self {
        let mut vosim = Self {
            rate,
            design: None,
            clock: 0.0,
            pulse: 0,
            pulse_start: 0.0,
            amplitude: 1.0,
        };
        vosim.retarget(controls);
        vosim
    }

    /// Moves the formant to `controls`, from the next sample. Controls whose formant is refused (see
    /// [`VosimControls::formant`]) leave the oscillator as it was. Allocates nothing.
    pub fn retarget(&mut self, controls: &VosimControls) {
        let formant = controls.formant.get();
        if formant.is_finite() && formant > 0.0 && formant < self.rate.get() / 2.0 {
            self.design = Some(Design {
                width: self.rate.get() / formant,
                pulses: controls.pulses.get(),
                decay: controls.decay.get(),
            });
        }
    }

    /// Back to the start of an event. Allocates nothing.
    pub fn reset(&mut self) {
        self.clock = 0.0;
        self.pulse = 0;
        self.pulse_start = 0.0;
        self.amplitude = 1.0;
    }

    /// The next sample, with events `rate / fundamental` frames long. Allocates nothing.
    #[inline]
    pub fn tick<F: Real>(&mut self, fundamental: Hz) -> F {
        F::from_design(self.next(fundamental.get()))
    }

    fn next(&mut self, fundamental: f64) -> f64 {
        let Some(design) = self.design else {
            return 0.0;
        };
        if !(fundamental.is_finite() && fundamental > 0.0 && fundamental <= self.rate.get()) {
            self.reset();
            return 0.0;
        }
        let period = self.rate.get() / fundamental;
        if self.clock >= period {
            let rest = self.clock - period;
            self.reset();
            self.clock = if rest < period { rest } else { 0.0 };
        }
        // At most `pulses` steps: the pulse index only grows within an event.
        while self.pulse < design.pulses && self.clock - self.pulse_start >= design.width {
            self.pulse_start += design.width;
            self.pulse += 1;
            self.amplitude *= design.decay;
        }
        let y = if self.pulse < design.pulses {
            let s = <f64 as Real>::sin(
                core::f64::consts::PI * (self.clock - self.pulse_start) / design.width,
            );
            self.amplitude * s * s
        } else {
            0.0
        };
        self.clock += 1.0;
        y
    }
}

#[cfg(test)]
mod tests;
