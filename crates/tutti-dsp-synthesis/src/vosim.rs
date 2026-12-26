use tutti_units::{Hz, Normalized, Real, SampleRate, Unit};

/// How many pulses a [`Vosim`] burst holds, from 1 to 64.
///
/// `new` returns `None` outside the range and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::PulseCount;
///
/// assert!(PulseCount::new(3).is_some());
/// assert!(PulseCount::new(65).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 64))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct PulseCount(u8);

/// The colour of a [`Vosim`] tone: its formant, and the pulses that make it.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VosimControls {
    /// The *formant* frequency, the band that comes out loudest. It is one over the pulse width
    /// `T`.
    ///
    /// One that is not finite, not above 0 Hz or not below the Nyquist frequency is refused by
    /// [`Vosim::retarget`], which keeps the formant it had.
    pub formant: Hz,
    /// The pulses in a burst.
    pub pulses: PulseCount,
    /// Each pulse's height as a fraction of the one before: 1 keeps them level, 0 leaves only the
    /// first.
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

/// A vowel-like tone made of short bursts of rounded pulses.
///
/// The *fundamental* sets how often a burst starts, so it is the pitch you hear. The *formant* sets
/// the width of the pulses, so it colours the tone. This is VOSIM, the method of Kaegi and
/// Tempelaars.
///
/// # Examples
///
/// A 100 Hz tone with a formant at 1 kHz:
///
/// ```
/// use tutti_dsp_synthesis::{PulseCount, Vosim, VosimControls};
/// use tutti_units::{Hz, Normalized, SampleRate};
///
/// let controls = VosimControls {
///     formant: Hz::new(1_000.0),
///     pulses: PulseCount::new(3).unwrap(),
///     decay: Normalized::new(0.7).unwrap(),
/// };
/// let mut vosim = Vosim::new(SampleRate::HZ_48000, &controls);
/// let block: Vec<f32> = (0..480).map(|_| vosim.tick(Hz::new(100.0))).collect();
/// // Pulses are never negative.
/// assert!(block.iter().all(|&y| (0.0..=1.0).contains(&y)));
/// ```
///
/// # The pulses
///
/// A burst is `N` pulses of width `T` frames, then silence until the period `rate / fundamental`
/// ends. Pulse `k`, counted from 0, is
///
/// ```text
/// y(t) = b^k sin^2(pi (t - k T) / T),   k T <= t < (k + 1) T
/// ```
///
/// So each pulse is never negative, peaks at `b^k` and has the energy `3 T b^(2k) / 8`. The
/// spectrum of a burst peaks near `1 / T`. With one pulse and a fundamental equal to the formant,
/// the output is the train `sin^2(pi t / T)`.
///
/// A burst longer than its period is cut where the next one starts. The pulses have a constant
/// (DC) part; remove it if you want the formant alone.
///
/// # Changing the pitch
///
/// The fundamental is given to each [`tick`](Self::tick), so it can glide. A change of it only
/// moves when the current burst ends. A pulse already started keeps its width.
///
/// A fundamental that is not finite, not above 0 Hz or above the sample rate gives silence and
/// restarts the burst. Nothing allocates.
///
/// # Background
///
/// W. Kaegi and S. Tempelaars (1978). This follows the parts as the Csound manual's `vosim` opcode
/// describes them: a burst of squared sine pulses, then silence, the pulse length being the inverse
/// of the formant. Here each pulse is a fraction of the one before, where Csound subtracts a decay
/// from the height.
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
    /// Creates an oscillator at `rate` with `controls`, at the start of a burst.
    ///
    /// Controls that [`retarget`](Self::retarget) refuses leave it silent.
    ///
    /// See [`Vosim`] for an example.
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

    /// Changes the formant from the next sample. This never allocates.
    ///
    /// Controls whose [`formant`](VosimControls::formant) is refused leave the oscillator as it
    /// was.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{PulseCount, Vosim, VosimControls};
    /// use tutti_units::{Hz, Normalized, SampleRate};
    ///
    /// let mut controls = VosimControls {
    ///     formant: Hz::new(800.0),
    ///     pulses: PulseCount::new(1).unwrap(),
    ///     decay: Normalized::MAX,
    /// };
    /// let mut vosim = Vosim::new(SampleRate::HZ_48000, &controls);
    /// controls.formant = Hz::new(1_200.0);
    /// vosim.retarget(&controls);
    /// ```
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

    /// Returns to the start of a burst.
    pub fn restart(&mut self) {
        self.clock = 0.0;
        self.pulse = 0;
        self.pulse_start = 0.0;
        self.amplitude = 1.0;
    }

    /// Returns the next sample, with a burst every `rate / fundamental` frames. This never
    /// allocates.
    ///
    /// See [`Vosim`] for an example.
    #[inline]
    pub fn tick<F: Real>(&mut self, fundamental: Hz) -> F {
        F::from_design(self.next(fundamental.get()))
    }

    fn next(&mut self, fundamental: f64) -> f64 {
        let Some(design) = self.design else {
            return 0.0;
        };
        if !(fundamental.is_finite() && fundamental > 0.0 && fundamental <= self.rate.get()) {
            self.restart();
            return 0.0;
        }
        let period = self.rate.get() / fundamental;
        if self.clock >= period {
            let rest = self.clock - period;
            self.restart();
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
