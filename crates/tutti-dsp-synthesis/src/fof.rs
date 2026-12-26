use alloc::vec;
use alloc::vec::Vec;

use tutti_units::{Hz, Losses, Real, SampleRate, Seconds};

use crate::granular::MaxGrains;

/// The formant of a [`Fof`]: the little ringing burst, or *grain*, that each period starts.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FofControls {
    /// The pitch the grain rings at.
    ///
    /// One that is not finite, not above 0 Hz or not below the Nyquist frequency is refused by
    /// [`Fof::retarget`], which keeps the design it had.
    pub formant: Hz,
    /// The width of the formant between its half-power (-3 dB) points. It sets how fast the grain
    /// dies: `alpha = pi bandwidth`.
    ///
    /// A decay past 1000 per frame, silent from a grain's first frame, is taken as 1000. A
    /// bandwidth that is not finite and above 0 Hz is refused like the formant.
    pub bandwidth: Hz,
    /// How long the grain takes to fade in, `beta`, along a raised cosine.
    ///
    /// One that is not finite and above zero is refused like the formant.
    pub rise: Seconds,
    /// How long a grain lasts before it is cut off.
    ///
    /// One that is not finite and above zero is refused like the formant. A grain that has fallen
    /// 60 dB, after `ln(1000) / alpha` seconds, loses nothing you can hear.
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

/// A vowel-like tone made of overlapping ringing grains.
///
/// Every period of the fundamental a grain starts, rings at the formant frequency and dies away.
/// The fundamental is the pitch you hear and the formant its colour. This is FOF, Rodet's
/// formant-wave-function synthesis.
///
/// # Examples
///
/// A 110 Hz voice with a formant at 800 Hz:
///
/// ```
/// use tutti_dsp_synthesis::{Fof, FofControls, MaxGrains};
/// use tutti_units::{Hz, Losses, SampleRate, Seconds};
///
/// let controls = FofControls {
///     formant: Hz::new(800.0),
///     bandwidth: Hz::new(80.0),
///     rise: Seconds::new(0.002),
///     duration: Seconds::new(0.02),
/// };
/// let mut fof = Fof::new(SampleRate::HZ_48000, MaxGrains::new(8).unwrap(), &controls);
/// let block: Vec<f32> = (0..480).map(|_| fof.tick(Hz::new(110.0))).collect();
/// assert!(block.iter().any(|&y| y != 0.0));
/// assert_eq!(fof.losses(), Losses::ZERO); // eight slots were enough
/// ```
///
/// # Settings and limits
///
/// A grain keeps the design it started with, so [`retarget`](Self::retarget) takes effect from the
/// next grain. The fundamental is given to each [`tick`](Self::tick) and can glide.
///
/// At most as many grains are alive as the [`MaxGrains`] given to [`new`](Self::new). A grain that
/// finds no free slot is not started and is counted in [`losses`](Self::losses).
///
/// The output is not normalised. One grain peaks below 1, and at a low fundamental the sum of
/// grains is larger.
///
/// A fundamental that is not finite, not above 0 Hz or above the sample rate gives silence, ends
/// every grain and restarts the period. Nothing after `new` allocates.
///
/// # Algorithm
///
/// At age `t` seconds a grain is
///
/// ```text
/// g(t) = (1 - cos(pi t / beta)) / 2 * e^(-alpha t) * sin(omega t)   for t < beta
/// g(t) = e^(-alpha t) * sin(omega t)                                 for t >= beta
/// ```
///
/// with `omega = 2 pi formant`, `alpha = pi bandwidth` and `beta` the rise. The transform of the
/// decaying sinusoid peaks at `omega` and falls to half power at `omega +- alpha`, so the -3 dB
/// bandwidth is `alpha / pi` Hz. The -6 dB width is `sqrt(3)` times it. The onset widens the skirts
/// of the formant, a shorter one more.
///
/// # Background
///
/// Xavier Rodet, "Time-domain formant-wave-function synthesis", *Computer Music Journal* 8(3),
/// 1984. The grain follows the description in the Csound manual's `fof` opcode and Julius O. Smith,
/// *Physical Audio Signal Processing*, "Formant Synthesis Models".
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
    /// Creates an oscillator at `rate` with at most `max` grains alive, shaped by `controls`.
    ///
    /// Controls that [`retarget`](Self::retarget) refuses leave it silent. This allocates the grain
    /// slots.
    ///
    /// See [`Fof`] for an example.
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

    /// Changes the grains started from now on. A grain already sounding finishes as it began.
    ///
    /// The fields of [`FofControls`] say what is refused, which leaves the design as it was. This
    /// never allocates.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{Fof, FofControls, MaxGrains};
    /// use tutti_units::{Hz, SampleRate, Seconds};
    ///
    /// let mut controls = FofControls {
    ///     formant: Hz::new(800.0),
    ///     bandwidth: Hz::new(80.0),
    ///     rise: Seconds::new(0.002),
    ///     duration: Seconds::new(0.02),
    /// };
    /// let mut fof = Fof::new(SampleRate::HZ_48000, MaxGrains::new(8).unwrap(), &controls);
    /// controls.formant = Hz::new(1_100.0);
    /// fof.retarget(&controls);
    /// ```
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

    /// Returns how many grains found every slot busy and were not started.
    ///
    /// The count is since the start or the last [`restart`](Self::restart), which clears it.
    #[must_use]
    pub const fn losses(&self) -> Losses {
        self.losses
    }

    /// Returns how many grains are sounding now.
    #[must_use]
    pub fn active(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    /// Returns to the start: no grain sounding, the period restarted, the count cleared.
    pub fn restart(&mut self) {
        self.slots.fill(None);
        self.clock = None;
        self.losses = Losses::ZERO;
    }

    /// Returns the next sample, with a grain every `rate / fundamental` frames. This never
    /// allocates.
    ///
    /// See [`Fof`] for an example.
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
