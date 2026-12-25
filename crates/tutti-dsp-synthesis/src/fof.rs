use alloc::vec;
use alloc::vec::Vec;

use tutti_units::{Hz, Losses, Real, SampleRate, Seconds};

use crate::granular::MaxGrains;

/// The formant of a [`Fof`]: the grain each period starts.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FofControls {
    /// The formant's centre frequency, the grain's sinusoid. One that is not finite, not above 0 Hz
    /// or not below the Nyquist frequency is refused by [`Fof::retarget`], which keeps the design it
    /// had.
    pub formant: Hz,
    /// The formant's width: the distance between its half-power (-3 dB) points, which sets the
    /// grain's exponential decay `alpha = pi bandwidth`; a decay past 1000 per frame, silent from a
    /// grain's first frame, is taken as 1000. One that is not finite and above 0 Hz is
    /// refused like the formant.
    pub bandwidth: Hz,
    /// The time `beta` the raised-cosine onset takes. One that is not finite and above zero is
    /// refused like the formant.
    pub rise: Seconds,
    /// How long a grain lasts: it is cut off when its age reaches it. One that is not finite and
    /// above zero is refused like the formant. A grain that has fallen 60 dB, `ln(1000) / alpha`
    /// seconds, is cut off with nothing audible lost.
    pub duration: Seconds,
}

/// The grain the controls describe, in frames.
#[derive(Clone, Copy, Debug)]
struct Design {
    /// The sinusoid's angle per frame, `2 pi formant / rate`.
    omega: f64,
    /// The decay per frame, `pi bandwidth / rate`.
    alpha: f64,
    /// The onset's length.
    rise: f64,
    /// The grain's length.
    length: f64,
}

/// One grain sounding: its design and its age in frames.
#[derive(Clone, Copy, Debug)]
struct Grain {
    design: Design,
    age: f64,
}

impl Grain {
    /// `e^(-alpha n) sin(omega n)` under the onset `(1 - cos(pi n / rise)) / 2` for `n` below
    /// `rise`, at age `n`.
    fn sample(&self) -> f64 {
        let Design {
            omega, alpha, rise, ..
        } = self.design;
        let n = self.age;
        let onset = if n < rise {
            0.5 * (1.0 - <f64 as Real>::cos(core::f64::consts::PI * n / rise))
        } else {
            1.0
        };
        onset * <f64 as Real>::exp(-alpha * n) * <f64 as Real>::sin(omega * n)
    }
}

/// A formant-wave-function (FOF) oscillator: a formant as a train of overlapping sinusoidal grains
/// (Rodet), a sample at a time.
///
/// A grain starts every period `rate / fundamental` frames and is the formant's impulse response,
/// a damped sinusoid with a raised-cosine onset (Xavier Rodet, "Time-domain formant-wave-function
/// synthesis", *Computer Music Journal* 8(3), 1984; the grain follows the description in the
/// Csound manual's `fof` opcode and Julius O. Smith, *Physical Audio Signal Processing*, "Formant
/// Synthesis Models"), at age `t` seconds:
///
/// ```text
/// g(t) = (1 - cos(pi t / beta)) / 2 * e^(-alpha t) * sin(omega t)   for t < beta
/// g(t) = e^(-alpha t) * sin(omega t)                                 for t >= beta
/// ```
///
/// with `omega = 2 pi formant`, `alpha = pi bandwidth` and `beta` the rise. The transform of the
/// decaying sinusoid `e^(-alpha t) sin(omega t)` peaks at `omega` and falls to half-power
/// (-3 dB) at `omega +- alpha`, so the formant's -3 dB bandwidth is `alpha / pi` Hz (the -6 dB
/// width is `sqrt(3)` times it); the onset widens the skirts of the formant, a shorter one more.
/// The grains overlap and add: the output is their sum, the formant filter's response to a pulse
/// train at the fundamental.
///
/// A grain keeps the design it started with, so a [`retarget`](Self::retarget) takes effect from
/// the next grain; the fundamental is an argument of each [`tick`](Self::tick) and can glide. The
/// grains alive at once are at most the [`MaxGrains`] given to [`new`](Self::new), which allocates
/// their slots; a grain that finds none free is not started and is counted in
/// [`losses`](Self::losses). The output is not normalised: the grain's peak is below 1 and the
/// sum of the grains of a low fundamental is larger.
///
/// A fundamental that is not finite, not above 0 Hz or above the sample rate gives silence, ends
/// every grain and restarts the period. Nothing after `new` allocates.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::{Fof, FofControls, MaxGrains};
/// use tutti_units::{Hz, Losses, SampleRate, Seconds};
///
/// let rate = SampleRate::HZ_48000;
/// let mut fof = Fof::new(
///     rate,
///     MaxGrains::new(8).unwrap(),
///     &FofControls {
///         formant: Hz::new(800.0),
///         bandwidth: Hz::new(80.0),
///         rise: Seconds::new(0.002),
///         duration: Seconds::new(0.02),
///     },
/// );
/// let block: Vec<f32> = (0..480).map(|_| fof.tick(Hz::new(110.0))).collect();
/// assert!(block.iter().any(|&y| y != 0.0));
/// assert_eq!(fof.losses(), Losses::ZERO);
/// ```
#[derive(Clone, Debug)]
pub struct Fof {
    rate: SampleRate,
    design: Option<Design>,
    /// Frames since the last grain started, `None` before the first.
    clock: Option<f64>,
    slots: Vec<Option<Grain>>,
    losses: Losses,
}

impl Fof {
    /// An oscillator at `rate` with at most `max` grains alive, designed by `controls`. Controls
    /// [`retarget`](Self::retarget) refuses leave it silent. Allocates the slots.
    #[must_use]
    pub fn new(rate: SampleRate, max: MaxGrains, controls: &FofControls) -> Self {
        let mut fof = Self {
            rate,
            design: None,
            clock: None,
            slots: vec![None; usize::from(max.get())],
            losses: Losses::ZERO,
        };
        fof.retarget(controls);
        fof
    }

    /// The grains of the next periods follow `controls`; a grain sounding finishes as it began. See
    /// the fields of [`FofControls`] for what is refused, which leaves the design as it was. No
    /// allocation.
    pub fn retarget(&mut self, controls: &FofControls) {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let rate = self.rate.get();
        let formant = controls.formant.get();
        if positive(formant)
            && formant < rate / 2.0
            && positive(controls.bandwidth.get())
            && positive(controls.rise.get())
            && positive(controls.duration.get())
        {
            self.design = Some(Design {
                omega: core::f64::consts::TAU * formant / rate,
                // `e^(-1000 n)` is 0 from the second frame on, as for any wider formant, and
                // the product with the age 0 stays a number.
                alpha: (core::f64::consts::PI * controls.bandwidth.get() / rate).min(1_000.0),
                rise: controls.rise.get() * rate,
                length: controls.duration.get() * rate,
            });
        }
    }

    /// Returns the grains that found every slot busy and were not started, as refused events, since the
    /// start or the last [`restart`](Self::restart), which clears the count.
    #[must_use]
    pub const fn losses(&self) -> Losses {
        self.losses
    }

    /// The grains sounding now.
    #[must_use]
    pub fn active(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    /// Back to the start: no grain sounding, the period restarted, the count cleared. No
    /// allocation.
    pub fn restart(&mut self) {
        self.slots.fill(None);
        self.clock = None;
        self.losses = Losses::ZERO;
    }

    /// The next sample, with a grain every `rate / fundamental` frames. Allocates nothing.
    #[inline]
    pub fn tick<F: Real>(&mut self, fundamental: Hz) -> F {
        F::from_design(self.next(fundamental.get()))
    }

    fn next(&mut self, fundamental: f64) -> f64 {
        let Some(design) = self.design else {
            return 0.0;
        };
        if !(fundamental.is_finite() && fundamental > 0.0 && fundamental <= self.rate.get()) {
            self.reset_grains();
            return 0.0;
        }
        let period = self.rate.get() / fundamental;
        let born = match self.clock {
            None => Some(0.0),
            Some(clock) if clock >= period => {
                let rest = clock - period;
                Some(if rest < period { rest } else { 0.0 })
            }
            Some(_) => None,
        };
        if let Some(age) = born {
            self.clock = Some(age);
            match self.slots.iter_mut().find(|s| s.is_none()) {
                Some(slot) => *slot = Some(Grain { design, age }),
                None => self.losses += Losses::refused(1),
            }
        }
        let mut y = 0.0;
        for slot in &mut self.slots {
            let Some(grain) = slot else { continue };
            y += grain.sample();
            grain.age += 1.0;
            if grain.age >= grain.design.length {
                *slot = None;
            }
        }
        if let Some(clock) = &mut self.clock {
            *clock += 1.0;
        }
        y
    }

    /// Ends every grain and restarts the period, keeping the count of the dropped.
    fn reset_grains(&mut self) {
        self.slots.fill(None);
        self.clock = None;
    }
}

#[cfg(test)]
mod tests;
