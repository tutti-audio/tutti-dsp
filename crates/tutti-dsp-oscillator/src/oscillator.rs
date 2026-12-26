use tutti_units::{Hz, Phase, PhaseIncrement, PhaseStep, Real, RunningPhase, SampleRate, Samples};

/// The shape an [`Oscillator`] repeats.
///
/// A sine is a pure tone. A saw is bright, a square hollow and a triangle soft. In the variants,
/// `p` is the phase in cycles, from 0 to 1.
///
/// More waves may be added, so a `match` on it needs a wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum OscillatorWave {
    /// `sin(2πp)`: starts at 0, rising.
    Sine,
    /// A rising ramp, `2p - 1`, from -1 up to 1 and back.
    Saw,
    /// `+1` for the first half of a cycle and `-1` for the second.
    Square,
    /// `1 - 4|p - 1/2|`: -1 at the start of a cycle and +1 at the half.
    Triangle,
}

/// The correction a jump of unit height adds to the naive step `x` samples
/// from the jump (`x` in `[-1, 1)`): PolyBLEP, `(x + 1)^2 / 2` before it and
/// `-(1 - x)^2 / 2` after.
#[inline]
pub(crate) fn blep<F: Real>(x: F) -> F {
    let half = F::lit(0.5);
    if x < F::ZERO {
        let u = x + F::ONE;
        half * u * u
    } else {
        let u = F::ONE - x;
        -half * u * u
    }
}

/// The correction a slope change of one sample's rise per sample adds to the
/// naive corner `x` samples from it (`x` in `[-1, 1)`): PolyBLAMP, the integral
/// of [`blep`], `(1 + x)^3 / 6` before the corner and `(1 - x)^3 / 6` after.
#[inline]
pub(crate) fn blamp<F: Real>(x: F) -> F {
    let u = if x < F::ZERO { F::ONE + x } else { F::ONE - x };
    u * u * u / F::lit(6.0)
}

/// The size of a step, whichever way it goes: a [`PhaseStep`] above half a cycle is one that runs
/// backwards by the rest of the cycle.
#[inline]
pub(crate) fn magnitude(step: PhaseStep) -> u64 {
    (step.get() as i64).unsigned_abs()
}

/// How far `phase` is from the discontinuity at the phase count `edge`, in steps of the size of
/// `step` (`-1..1`), when it is within one step of it. The correction of an edge is a function of
/// that distance alone, since the kernel is symmetric in time, so a phase that runs backwards is
/// corrected as one that runs forwards. The distance is the wrapping difference of two
/// exact counts and the quotient is formed from counts, so the position is exact whatever
/// the width of `F`, to which it is converted once.
#[inline]
pub(crate) fn near<F: Real>(phase: RunningPhase, edge: u64, step: PhaseStep) -> Option<F> {
    let distance = i128::from(phase.get().wrapping_sub(edge) as i64);
    let step = i128::from(magnitude(step));
    (-step <= distance && distance < step).then(|| F::from_design(distance as f64 / step as f64))
}

/// `sin(2πp)` for the running phase `p`, in `F`: the phase is reduced to the nearest quarter
/// cycle and the offset from it, a signed count, is converted to `F` as an angle in `-π/4..π/4`
/// with full relative precision, so the sine's zeros are exact to the width of `F` at any
/// phase.
#[inline]
pub(crate) fn sine<F: Real>(phase: RunningPhase) -> F {
    const RADIANS_PER_COUNT: f64 = core::f64::consts::TAU / 18_446_744_073_709_551_616.0;
    let count = phase.get();
    let quarter = count.wrapping_add(1 << 61) >> 62;
    let offset = count.wrapping_sub(quarter << 62) as i64;
    let angle = F::from_design(offset as f64 * RADIANS_PER_COUNT);
    match quarter {
        0 => angle.sin(),
        1 => angle.cos(),
        2 => -angle.sin(),
        _ => -angle.cos(),
    }
}

/// The running phase at `count` times `2^-64` cycles.
#[inline]
pub(crate) fn at_count(count: u64) -> RunningPhase {
    RunningPhase::ZERO.wrapping_add(PhaseStep::new(count))
}

/// The phase counts in a cycle.
const CYCLE: f64 = 18_446_744_073_709_551_616.0;

/// The phase count of the half cycle.
pub(crate) const HALF: u64 = 1 << 63;

/// How far the phase moves each sample, for one frequency and sample rate.
///
/// Make one per block while the pitch holds, or one per sample while it moves.
///
/// `F` is `f32` or `f64`, the type of the samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OscillatorStep<F: Real> {
    /// The advance, wrapping: a step backwards is a cycle less its size.
    pub(crate) step: PhaseStep,
    /// The size of the advance in cycles, never negative.
    pub(crate) cycles: F,
}

impl<F: Real> OscillatorStep<F> {
    /// Returns the step for `frequency` at `rate`.
    ///
    /// A frequency below 0 Hz, NaN or infinite stops the phase. One above half the sample rate (the
    /// Nyquist frequency) is limited to it. For a pitch that goes below 0 Hz use
    /// [`signed`](Self::signed).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::OscillatorStep;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let fast = OscillatorStep::<f32>::new(Hz::new(30_000.0), rate);
    /// assert_eq!(fast, OscillatorStep::new(Hz::new(24_000.0), rate));
    /// assert_eq!(
    ///     OscillatorStep::<f32>::new(Hz::new(f64::NAN), rate),
    ///     OscillatorStep::new(Hz::ZERO, rate),
    /// );
    /// ```
    #[inline]
    #[must_use]
    pub fn new(frequency: Hz, rate: SampleRate) -> Self {
        let cycles =
            PhaseIncrement::from_frequency(Hz::finite(frequency.get()).unwrap_or(Hz::ZERO), rate)
                .clamp(PhaseIncrement::ZERO, PhaseIncrement::NYQUIST);
        Self {
            step: PhaseStep::from(cycles),
            cycles: F::from_unit(cycles),
        }
    }

    /// Returns the step for a frequency that may be negative, which runs the phase backwards.
    ///
    /// *Linear FM* (frequency modulation), which moves the pitch by another signal, can pass
    /// through 0 Hz. A frequency beyond half the sample rate either way is limited to it, and NaN
    /// or infinite stops the phase. From 0 Hz up it is [`new`](Self::new).
    ///
    /// [`Oscillator`] and [`PulseOscillator`](crate::PulseOscillator) run either way. The impulse
    /// train, hard sync and minBLEP oscillators run forwards only: a step backwards stops them.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let back = OscillatorStep::<f64>::signed(Hz::new(-12_000.0), rate);
    /// let mut sine = Oscillator::new(OscillatorWave::Sine);
    /// assert_eq!(sine.tick(back), 0.0);
    /// // A quarter cycle before the start: the trough.
    /// assert!((sine.tick(back) + 1.0).abs() < 1e-12);
    /// ```
    #[inline]
    #[must_use]
    pub fn signed(frequency: Hz, rate: SampleRate) -> Self {
        let cycles =
            PhaseIncrement::from_frequency(Hz::finite(frequency.get()).unwrap_or(Hz::ZERO), rate)
                .clamp(-PhaseIncrement::NYQUIST, PhaseIncrement::NYQUIST);
        Self {
            step: PhaseStep::from(cycles),
            cycles: F::from_design(cycles.get().abs()),
        }
    }

    /// This step, or a stopped one for a step backwards: what an oscillator that runs forwards
    /// only takes.
    #[inline]
    pub(crate) fn forward(self) -> Self {
        if self.step.get() > HALF {
            Self {
                step: PhaseStep::ZERO,
                cycles: F::ZERO,
            }
        } else {
            self
        }
    }
}

/// A sine, saw, square or triangle wave, one sample at a time, in about `-1..=1`.
///
/// Call [`tick`](Self::tick) once per sample. Each call takes an [`OscillatorStep`], so the pitch
/// can change on every sample. A copy continues the same wave from the same phase.
///
/// # Examples
///
/// ```
/// use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
/// use tutti_units::{Hz, SampleRate};
///
/// let mut osc = Oscillator::new(OscillatorWave::Sine);
/// let step = OscillatorStep::<f32>::new(Hz::new(12_000.0), SampleRate::HZ_48000);
/// assert_eq!(osc.tick(step), 0.0);
/// // 12 kHz at 48 kHz is a quarter cycle per sample, so the next sample is the peak.
/// assert!((osc.tick(step) - 1.0).abs() < 1e-6);
/// ```
///
/// # Antialiasing
///
/// The saw, square and triangle are the plain shapes with a small polynomial correction, within one
/// sample of each sharp point. This removes most of the harmonics that would come back as wrong
/// pitches (aliasing). Near a jump the output can leave `-1..=1` by a little.
///
/// A jump of the signal (the saw's wrap, the square's edges) is corrected with *PolyBLEP*, the
/// polynomial band-limited step: V. Välimäki and A. Huovilainen, "Antialiasing Oscillators in
/// Subtractive Synthesis", IEEE Signal Processing Magazine, 2007.
///
/// A jump of the slope (the triangle's corners) is corrected with its integral, *PolyBLAMP*:
/// F. Esqueda, V. Välimäki and S. Bilbao, "Rounding Corners with BLAMP", DAFx-16, 2016.
///
/// The phase is a whole number of `2^-64` cycles. The sine is computed from it directly, to the
/// precision of the sample type at any phase. The other shapes convert the phase to the sample
/// type, but their distance to each jump is taken exactly from the whole number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Oscillator {
    wave: OscillatorWave,
    phase: RunningPhase,
    /// The offset of the last [`tick_modulated`](Self::tick_modulated), which the next one takes
    /// its speed from.
    offset: Option<PhaseStep>,
}

impl Oscillator {
    /// Creates an oscillator of `wave` at phase 0.
    ///
    /// See [`Oscillator`] for an example.
    #[must_use]
    pub const fn new(wave: OscillatorWave) -> Self {
        Self {
            wave,
            phase: RunningPhase::ZERO,
            offset: None,
        }
    }

    /// Creates an oscillator of `wave` starting at `phase`, in cycles.
    ///
    /// A sine started at 0.25 is a cosine.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
    /// use tutti_units::{Hz, Phase, SampleRate};
    ///
    /// let mut cosine = Oscillator::with_phase(OscillatorWave::Sine, Phase::wrapped(0.25).unwrap());
    /// let step = OscillatorStep::<f64>::new(Hz::ZERO, SampleRate::HZ_48000);
    /// assert_eq!(cosine.tick(step), 1.0);
    /// ```
    #[must_use]
    pub fn with_phase(wave: OscillatorWave, phase: Phase) -> Self {
        Self {
            wave,
            phase: RunningPhase::at(phase),
            offset: None,
        }
    }

    /// Returns the wave shape.
    #[must_use]
    pub const fn wave(&self) -> OscillatorWave {
        self.wave
    }

    /// Returns the phase to 0 and forgets the offset of the last
    /// [`tick_modulated`](Self::tick_modulated).
    pub fn restart(&mut self) {
        self.phase = RunningPhase::ZERO;
        self.offset = None;
    }

    /// Returns the next sample and moves the phase on by `step`.
    ///
    /// See [`Oscillator`] for an example.
    #[inline]
    pub fn tick<F: Real>(&mut self, step: OscillatorStep<F>) -> F {
        let phase = self.phase;
        let y = corrected(self.wave, phase, step);
        self.phase = phase.wrapping_add(step.step);
        y
    }

    /// Like [`tick`](Self::tick), but reads the wave at the phase plus `offset` cycles.
    ///
    /// This is *phase modulation*, the usual way to do FM. `offset` is the modulator's value times
    /// the index over `2π`. It moves what is read and never the phase, so an offset back at 0 is
    /// back on the plain wave. Any size and sign is taken modulo a cycle, and NaN or infinite reads
    /// as 0.
    ///
    /// The corrections of a saw, square or triangle are as wide as the read position moved since
    /// the last call. The first call after [`new`](Self::new) or [`restart`](Self::restart) uses
    /// `step` alone.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
    /// use tutti_units::{Hz, PhaseIncrement, SampleRate};
    ///
    /// let step = OscillatorStep::<f64>::new(Hz::ZERO, SampleRate::HZ_48000);
    /// let mut sine = Oscillator::new(OscillatorWave::Sine);
    /// assert_eq!(sine.tick_modulated(step, PhaseIncrement::new(0.25)), 1.0);
    /// assert_eq!(sine.tick_modulated(step, PhaseIncrement::new(-0.25)), -1.0);
    /// ```
    #[inline]
    pub fn tick_modulated<F: Real>(
        &mut self,
        step: OscillatorStep<F>,
        offset: PhaseIncrement,
    ) -> F {
        let offset = PhaseStep::from(offset);
        let moved = offset
            .get()
            .wrapping_sub(self.offset.map_or(offset.get(), PhaseStep::get));
        let velocity = PhaseStep::new(step.step.get().wrapping_add(moved));
        let read = OscillatorStep {
            step: velocity,
            cycles: F::from_design(magnitude(velocity) as f64 / CYCLE),
        };
        let y = corrected(self.wave, self.phase.wrapping_add(offset), read);
        self.phase = self.phase.wrapping_add(step.step);
        self.offset = Some(offset);
        y
    }

    /// Moves the phase on by `frames` steps without computing samples, in constant time.
    ///
    /// The phase ends where that many [`tick`](Self::tick) calls leave it, bit for bit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let step = OscillatorStep::<f64>::new(Hz::new(12_000.0), SampleRate::HZ_48000);
    /// let mut sine = Oscillator::new(OscillatorWave::Sine);
    /// sine.advance(step, Samples::new(1));
    /// assert_eq!(sine.tick(step), 1.0);
    /// ```
    pub fn advance<F: Real>(&mut self, step: OscillatorStep<F>, frames: Samples) {
        let count = frames.get() as u64;
        self.phase = self
            .phase
            .wrapping_add(PhaseStep::new(step.step.get().wrapping_mul(count)));
    }
}

/// The naive value of `wave` at `phase`, with no correction: the closed forms of [`Oscillator`].
#[inline]
pub(crate) fn naive<F: Real>(wave: OscillatorWave, phase: RunningPhase) -> F {
    let (half, one) = (F::lit(0.5), F::ONE);
    match wave {
        OscillatorWave::Sine => sine(phase),
        OscillatorWave::Saw => F::lit(2.0) * F::from_phase(phase) - one,
        OscillatorWave::Square => {
            if phase.get() < HALF {
                one
            } else {
                -one
            }
        }
        OscillatorWave::Triangle => one - F::lit(4.0) * (F::from_phase(phase) - half).abs(),
    }
}

/// The slope of [`naive`] `wave` at `phase`, per cycle of phase.
#[inline]
pub(crate) fn slope<F: Real>(wave: OscillatorWave, phase: RunningPhase) -> F {
    match wave {
        // The derivative of `sin(2 pi p)`: `2 pi cos(2 pi p)`, the cosine from the sine a quarter
        // cycle on.
        OscillatorWave::Sine => {
            F::from_design(core::f64::consts::TAU)
                * sine::<F>(phase.wrapping_add(PhaseStep::new(1 << 62)))
        }
        OscillatorWave::Saw => F::lit(2.0),
        OscillatorWave::Square => F::ZERO,
        OscillatorWave::Triangle => {
            if phase.get() < HALF {
                F::lit(4.0)
            } else {
                F::lit(-4.0)
            }
        }
    }
}

/// The value of `wave` at `phase` with the correction of each of its own edges within a step.
#[inline]
pub(crate) fn corrected<F: Real>(
    wave: OscillatorWave,
    phase: RunningPhase,
    step: OscillatorStep<F>,
) -> F {
    corrected_edges(wave, phase, step, true)
}

/// [`corrected`], with the edge at phase 0 corrected only when `origin` is true: a phase that a
/// reset has just set to 0 is not a wrap, and the reset's own correction stands for it.
#[inline]
pub(crate) fn corrected_edges<F: Real>(
    wave: OscillatorWave,
    phase: RunningPhase,
    step: OscillatorStep<F>,
    origin: bool,
) -> F {
    let mut y = naive(wave, phase);
    let at_origin = if origin {
        near::<F>(phase, 0, step.step)
    } else {
        None
    };
    match wave {
        OscillatorWave::Sine => {}
        OscillatorWave::Saw => {
            if let Some(x) = at_origin {
                y -= F::lit(2.0) * blep(x);
            }
        }
        OscillatorWave::Square => {
            if let Some(x) = at_origin {
                y += F::lit(2.0) * blep(x);
            }
            if let Some(x) = near(phase, HALF, step.step) {
                y -= F::lit(2.0) * blep(x);
            }
        }
        OscillatorWave::Triangle => {
            // The slope per cycle is -4 before the wrap and +4 after it,
            // +4 before the half and -4 after it: a change of +8 at the
            // wrap and -8 at the half, each `8 * dt` of a sample's rise.
            let rise = F::lit(8.0) * step.cycles;
            if let Some(x) = at_origin {
                y += rise * blamp(x);
            }
            if let Some(x) = near(phase, HALF, step.step) {
                y -= rise * blamp(x);
            }
        }
    }
    y
}

#[cfg(test)]
mod tests;
