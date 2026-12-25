use tutti_units::{Hz, Phase, PhaseIncrement, PhaseStep, Real, RunningPhase, SampleRate, Samples};

/// The waveform an [`Oscillator`] produces, as a function of the phase `p` in cycles.
///
/// More waves may be added, so a `match` on it needs a wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum OscillatorWave {
    /// `sin(2πp)`: starts at 0, rising.
    Sine,
    /// `2p - 1` with PolyBLEP at the wrap: a rising ramp from -1.
    Saw,
    /// `+1` for the first half-cycle and `-1` for the second (a 50% duty cycle), with PolyBLEP at
    /// both edges.
    Square,
    /// `1 - 4|p - 1/2|` with PolyBLAMP at both corners: -1 at the cycle start,
    /// +1 at the half.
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

/// How far the phase moves each sample, for one frequency and sample rate. Pass it to
/// [`Oscillator::tick`].
///
/// Build it once per block when the frequency is constant, or once per sample when the frequency is
/// being modulated, with [`new`](Self::new).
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
    /// A frequency below 0 Hz, or NaN or infinite, stops the phase. A frequency above half the
    /// sample rate (Nyquist) is limited to it. A frequency that may go through 0 Hz, as in linear
    /// FM, takes [`signed`](Self::signed).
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

    /// Returns the step for a frequency with a sign at `rate`: below 0 Hz the phase runs
    /// backwards, as linear FM through 0 Hz asks. A frequency beyond half the sample rate either
    /// way is limited to it, and NaN or infinite stops the phase. From 0 Hz up it is
    /// [`new`](Self::new).
    ///
    /// [`Oscillator`] and [`PulseOscillator`](crate::PulseOscillator) run either way. The
    /// impulse train and the oscillators whose state is a history of the way there (hard sync and
    /// minBLEP) run forwards only, and a step backwards stops them.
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

/// A band-limited oscillator: it generates one waveform a sample at a time, in about `-1..=1`. The
/// frequency may change on every call, because each call to [`tick`](Self::tick) takes its own
/// [`OscillatorStep`].
///
/// The phase is a [`RunningPhase`], a 64-bit integer count of `2^-64` cycles, so it does not
/// accumulate floating-point drift however long the oscillator runs. In the formulas below `p` is
/// the phase in cycles, `0 <= p < 1`, taken from its top bits as far as the float the wave is
/// computed in has digits.
///
/// A sine is `sin(2πp)`, with its argument reduced from the exact count to the nearest quarter
/// cycle. The saw, square and triangle are the plain closed forms (`2p - 1`; `+1` then `-1`;
/// `1 - 4|p - 1/2|`) with a polynomial correction added within one sample of each discontinuity.
/// PolyBLEP, the polynomial band-limited step (after V. Välimäki and A. Huovilainen,
/// "Antialiasing Oscillators in Subtractive Synthesis", IEEE Signal Processing Magazine, 2007),
/// corrects a jump of the signal (the saw's wrap, the square's two edges); PolyBLAMP, the
/// polynomial band-limited ramp (after Esqueda, Välimäki and Bilbao, "Rounding Corners with BLAMP",
/// DAFx-16, 2016), its integral, corrects a jump of the slope (the triangle's two
/// corners). The correction is the difference between the signal band-limited by a two-sample
/// polynomial kernel and the plain one, so it removes the energy that the plain form folds back
/// below Nyquist.
///
/// A saw, square or triangle can leave `[-1, 1]` by a little near a jump, where the polynomial
/// correction is added. The oscillator is `Copy`, so a copy continues the same wave from the same
/// phase.
///
/// # Examples
///
/// ```
/// use tutti_dsp_oscillator::{Oscillator, OscillatorStep, OscillatorWave};
/// use tutti_units::{Hz, SampleRate};
///
/// let mut osc = Oscillator::new(OscillatorWave::Sine);
/// let rate = SampleRate::HZ_48000;
/// let step = OscillatorStep::<f32>::new(Hz::new(12_000.0), rate);
/// assert_eq!(osc.tick(step), 0.0);
/// // 12 kHz at 48 kHz advances a quarter cycle per sample, so the next sample is the peak.
/// assert!((osc.tick(step) - 1.0).abs() < 1e-6);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Oscillator {
    wave: OscillatorWave,
    phase: RunningPhase,
    /// The offset of the last [`tick_modulated`](Self::tick_modulated), which the next one takes
    /// its speed from.
    offset: Option<PhaseStep>,
}

impl Oscillator {
    /// Returns an oscillator that produces `wave`, starting at phase 0.
    #[must_use]
    pub const fn new(wave: OscillatorWave) -> Self {
        Self {
            wave,
            phase: RunningPhase::ZERO,
            offset: None,
        }
    }

    /// Returns an oscillator that produces `wave`, starting at `phase`. The phase is in cycles, so
    /// 0.25 is a quarter turn: a sine started there gives a cosine.
    #[must_use]
    pub fn with_phase(wave: OscillatorWave, phase: Phase) -> Self {
        Self {
            wave,
            phase: RunningPhase::at(phase),
            offset: None,
        }
    }

    /// Returns the waveform.
    #[must_use]
    pub const fn wave(&self) -> OscillatorWave {
        self.wave
    }

    /// Sets the phase back to 0 and forgets the offset of the last
    /// [`tick_modulated`](Self::tick_modulated).
    pub fn restart(&mut self) {
        self.phase = RunningPhase::ZERO;
        self.offset = None;
    }

    /// Returns the next sample and advances the phase by `step`.
    ///
    /// The sample is computed in `F`, the type of `step` (`f32` or `f64`): the sine from the exact phase, reduced to a
    /// quarter cycle, so it is accurate to the precision of `F` at any phase; the saw, square and
    /// triangle from the phase converted to `F`, with the distance to each jump taken exactly from
    /// the integer phase.
    #[inline]
    pub fn tick<F: Real>(&mut self, step: OscillatorStep<F>) -> F {
        let phase = self.phase;
        let y = corrected(self.wave, phase, step);
        self.phase = phase.wrapping_add(step.step);
        y
    }

    /// Returns the sample at the phase plus `offset` cycles and advances the phase by `step`:
    /// phase modulation, with `offset` the modulator's value times the index over `2π`. The offset
    /// moves what is read and never the phase, so an offset back at 0 is back on the carrier. Any
    /// size and sign of offset is taken modulo a cycle; NaN or infinite reads as 0.
    ///
    /// The corrections of a saw, square or triangle are as wide as the way the read phase has
    /// moved since the last call: `step` plus the change of the offset, taken modulo a cycle to
    /// the nearer side. The first call after [`new`](Self::new) or [`restart`](Self::restart)
    /// takes `step` alone. A sine has no edge and is exact.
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

    /// Advances the phase by `frames` frames at `step` without computing a sample, in constant
    /// time. The phase is where `frames` calls of [`tick`](Self::tick) with `step` leave it,
    /// bit for bit: it adds `frames` steps in one wrapping product.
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
