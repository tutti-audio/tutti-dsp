use crate::range::clamp_drive;
use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_dsp_nonlinear::newton;
use tutti_dsp_section::{Decay, DesignError, Section, prewarp, prewarp_clamped};
use tutti_units::{Db, Drive, Hz, Normalized, Real, Resonance, SampleRate, Tail};

/// The feedback gain at a resonance of one: the analog filter's poles are on the imaginary axis
/// from `k = 2` (section 5.8: the transfer function's damping is `2 - k`, "k = 2 is the
/// self-oscillation point").
const SELF_OSCILLATION: f64 = 2.0;

/// The Newton steps of the saturated loop: four, from the closed-form solution of the linear loop.
const NEWTON_STEPS: usize = 4;

/// Which response a Sallen-Key filter has.
///
/// For a quiet signal the three are `1`, `s` and `s^2` over `s^2 + (2 - k) s + 1`.
///
/// See [`SallenKeyControls`] for an example.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SallenKeyMode {
    /// Keeps the lows, falling 12 dB per octave above the cutoff.
    LowPass,
    /// Keeps a band around the cutoff.
    BandPass,
    /// Keeps the highs, falling 12 dB per octave below the cutoff.
    HighPass,
}

/// Whether a Sallen-Key filter rounds off its feedback.
///
/// See [`SallenKeyControls`] for an example.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SallenKeySaturation {
    /// No saturation: a clean filter. At a resonance of 1 it rings forever.
    Linear,
    /// A curve in the feedback path that weakens the feedback at high levels.
    ///
    /// It does not clip the output, and it keeps the filter from blowing up past self-oscillation.
    /// The curve is `a x + (1 - a) asinh x` (Zavalishin, section 6.3), solved with four Newton
    /// steps per sample.
    Asinh {
        /// The share `a` of the curve that stays straight: 1 is no saturation, 0 pure `asinh`.
        linear_part: Normalized,
    },
}

/// The settings of a Sallen-Key filter.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analog_filter::{SallenKeyControls, SallenKeyMode, SallenKeySaturation};
/// use tutti_units::{Drive, Hz, Normalized, Resonance};
///
/// let controls = SallenKeyControls {
///     mode: SallenKeyMode::BandPass,
///     cutoff: Hz::new(800.0),
///     resonance: Resonance::new(0.7).unwrap(),
///     drive: Drive::UNITY,
///     saturation: SallenKeySaturation::Asinh { linear_part: Normalized::new(0.5).unwrap() },
/// };
/// assert_eq!(controls.mode, SallenKeyMode::BandPass);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SallenKeyControls {
    /// Low-pass, band-pass or high-pass.
    pub mode: SallenKeyMode,
    /// The cutoff frequency. It must be above 0 Hz and below half the sample rate.
    pub cutoff: Hz,
    /// How much is fed back, from 0 to 1. At 1 the filter rings on its own at the cutoff.
    ///
    /// The loop gain is `k = 2 * resonance` and the damping `2 - k`. This is not a
    /// [`Q`](tutti_units::Q).
    pub resonance: Resonance,
    /// A multiplier of the input.
    pub drive: Drive,
    /// Where the filter saturates.
    pub saturation: SallenKeySaturation,
}

/// What a Sallen-Key filter remembers for one channel. The default is silence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SallenKeyState<F>([F; 2]);

impl<F: Real> Default for SallenKeyState<F> {
    fn default() -> Self {
        Self([F::ZERO; 2])
    }
}

impl<F: Real> SallenKeyState<F> {
    /// Returns the two stored values.
    #[must_use]
    pub fn get(&self) -> [F; 2] {
        self.0
    }
}

/// The numbers a Sallen-Key filter runs on: a two-pole filter with a saturating resonance.
///
/// It is a [`Section`], so a [`Filter`](tutti_dsp_section::Filter) runs it over blocks, or you call
/// [`tick`](Self::tick) yourself. This is the filter of Zavalishin's book. It makes no claim about
/// the Korg 35 or the MS-20.
///
/// # Examples
///
/// A high-pass removes a constant offset:
///
/// ```
/// use tutti_dsp_analog_filter::{SallenKeyCoefficients, SallenKeyControls};
/// use tutti_dsp_analog_filter::{SallenKeyMode, SallenKeySaturation};
/// use tutti_units::{Drive, Hz, Resonance, SampleRate};
///
/// let controls = SallenKeyControls {
///     mode: SallenKeyMode::HighPass,
///     cutoff: Hz::new(1_000.0),
///     resonance: Resonance::new(0.5).unwrap(),
///     drive: Drive::UNITY,
///     saturation: SallenKeySaturation::Linear,
/// };
/// let filter = SallenKeyCoefficients::<f64>::new(&controls, SampleRate::HZ_48000)?;
/// let mut state = Default::default();
/// let last = (0..4_000).map(|_| filter.tick(&mut state, 1.0)).last().unwrap();
/// assert!(last.abs() < 1e-9);
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
///
/// # Blending
///
/// The fields are public, and a set built by hand still runs. A blend of two sets ([`Lerp`]) moves
/// the numbers in a straight line and takes the target's mode.
///
/// # Tail with saturation
///
/// The tail of [`Section::tail`] is proven for a quiet signal. For a loud one through the saturator
/// it is **measured**: after loud bursts no output rang past it on the settings tried.
///
/// # Algorithm
///
/// Two trapezoidal one-pole low-passes (Zavalishin, section 3.6) and a feedback `k y` that returns
/// as a high-pass (section 5.8). With no saturator the loop is solved in closed form. With one,
/// four Newton steps solve it (section 6.4); the equation has one root for `k <= 2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SallenKeyCoefficients<F> {
    /// `tan(pi * cutoff / rate)`.
    pub g: F,
    /// The loop gain, `2 * resonance`.
    pub k: F,
    /// The multiplier of the input.
    pub drive: F,
    /// Which response is taken.
    pub mode: SallenKeyMode,
    /// The share of the saturator that is linear; 1 is no saturator.
    pub linear_part: F,
}

/// The saturator of the feedback path and its slope: `a y + (1 - a) asinh y`.
#[inline(always)]
fn saturate<F: Real>(a: F, y: F) -> (F, F) {
    let root = (F::ONE + y * y).sqrt();
    (
        a * y + (F::ONE - a) * asinh(y, root),
        a + (F::ONE - a) / root,
    )
}

/// `asinh y` with `root` its `sqrt(1 + y^2)`, within 4 ulp at any size of `y`: the logarithm of
/// `|y| + root`, under 1/2 as `ln_1p(|y| + y^2 / (1 + root))`, given the sign of `y`. Its terms are
/// of one sign. `ln(y + root)` itself cancels near 0 and under 0 (a small `y` gives 0, and a large
/// negative one in `f32` an infinity), and near 0 that sustains a ring.
#[inline(always)]
fn asinh<F: Real>(y: F, root: F) -> F {
    let size = y.abs();
    let asinh = if size < F::lit(0.5) {
        (size + size * (size / (F::ONE + root))).ln_1p()
    } else {
        (size + root).ln()
    };
    if y < F::ZERO { -asinh } else { asinh }
}

impl<F: Real> SallenKeyCoefficients<F> {
    /// The set that passes its input unchanged.
    ///
    /// It has a gain `g` of zero, which no design makes, and [`tick`](Self::tick) reads it as a
    /// wire.
    pub const IDENTITY: Self = Self {
        g: F::ZERO,
        k: F::ZERO,
        drive: F::ONE,
        mode: SallenKeyMode::LowPass,
        linear_part: F::ONE,
    };

    /// Designs the Sallen-Key filter of `controls` at `rate`.
    ///
    /// The drive is moved into range, as by [`clamp_drive`].
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] unless the cutoff is above 0 Hz and below half the sample
    /// rate.
    ///
    /// See [`SallenKeyCoefficients`] for an example.
    pub fn new(controls: &SallenKeyControls, rate: SampleRate) -> Result<Self, DesignError> {
        Ok(Self::from_prewarped(
            prewarp(controls.cutoff, rate)?,
            controls,
        ))
    }

    /// As [`new`](Self::new), but never fails: the cutoff is moved into
    /// [`cutoff_range`](tutti_dsp_section::cutoff_range).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_analog_filter::{SallenKeyCoefficients, SallenKeyControls};
    /// use tutti_dsp_analog_filter::{SallenKeyMode, SallenKeySaturation};
    /// use tutti_units::{Drive, Hz, Resonance, SampleRate};
    ///
    /// let controls = SallenKeyControls {
    ///     mode: SallenKeyMode::LowPass,
    ///     cutoff: Hz::new(1e9),
    ///     resonance: Resonance::MIN,
    ///     drive: Drive::UNITY,
    ///     saturation: SallenKeySaturation::Linear,
    /// };
    /// let rate = SampleRate::HZ_48000;
    /// assert!(SallenKeyCoefficients::<f64>::new(&controls, rate).is_err());
    /// assert!(SallenKeyCoefficients::<f64>::new_clamped(&controls, rate).g > 300.0);
    /// ```
    #[must_use]
    pub fn new_clamped(controls: &SallenKeyControls, rate: SampleRate) -> Self {
        Self::from_prewarped(prewarp_clamped(controls.cutoff, rate), controls)
    }

    /// The set of `controls` at the prewarped gain `g`.
    fn from_prewarped(g: f64, controls: &SallenKeyControls) -> Self {
        Self {
            g: F::from_design(g),
            k: F::from_design(SELF_OSCILLATION * controls.resonance.get()),
            drive: F::from_unit(clamp_drive(controls.drive)),
            mode: controls.mode,
            linear_part: match controls.saturation {
                SallenKeySaturation::Linear => F::ONE,
                SallenKeySaturation::Asinh { linear_part } => F::from_unit(linear_part),
            },
        }
    }

    /// The solved loop: `y = A + B (b + k sat(y))` for the injection `b` into the feedback node,
    /// with `A` and `B` from the states and the input; closed form when the saturator is linear,
    /// else `STEPS` Newton steps from it. Returns `y` and the feedback node `w`.
    #[inline(always)]
    fn output<const STEPS: usize>(&self, s: &[F; 2], x: F) -> (F, F) {
        let one = F::ONE;
        let big = self.g / (one + self.g);
        let keep = one - big;
        let s1 = keep * s[0];
        let s2 = keep * s[1];
        let b = big * keep;
        // The input's share of `y` and of the feedback node, by mode.
        let (a, inject) = match self.mode {
            SallenKeyMode::LowPass => (big * (big * x + s1) + s2, F::ZERO),
            SallenKeyMode::BandPass => (big * s1 + s2, x),
            SallenKeyMode::HighPass => (keep * (keep * x + s1) - s2, F::ZERO),
        };
        let linear = (a + b * inject) / (one - b * self.k);
        let y = if self.linear_part >= one {
            linear
        } else {
            let alpha = self.linear_part;
            newton::<F, STEPS>(
                |y| {
                    let (saturated, slope) = saturate(alpha, y);
                    (
                        y - a - b * (inject + self.k * saturated),
                        one - b * self.k * slope,
                    )
                },
                linear,
            )
        };
        let saturated = if self.linear_part >= one {
            y
        } else {
            saturate(self.linear_part, y).0
        };
        (y, inject + self.k * saturated)
    }

    /// Filters one sample. The drive is applied first.
    ///
    /// See [`SallenKeyCoefficients`] for an example.
    #[inline]
    pub fn tick(&self, state: &mut SallenKeyState<F>, x: F) -> F {
        if self.g == F::ZERO {
            return x;
        }
        let x = x * self.drive;
        let (_, w) = self.output::<NEWTON_STEPS>(&state.0, x);
        let big = self.g / (F::ONE + self.g);
        let pole = |s: &mut F, a: F| -> F {
            let v = big * (a - *s);
            let lp = *s + v;
            *s = lp + v;
            lp
        };
        let [s1, s2] = &mut state.0;
        let out = match self.mode {
            SallenKeyMode::LowPass => {
                let p = pole(s1, x - w);
                pole(s2, p + w)
            }
            SallenKeyMode::BandPass => {
                let p = pole(s1, F::ZERO - w);
                pole(s2, p + w)
            }
            SallenKeyMode::HighPass => {
                let p = pole(s1, w - x);
                let u = p + x;
                u - pole(s2, u)
            }
        };
        crate::rest::snap(&mut state.0);
        out
    }

    /// Returns the two poles of the quiet-signal filter. They reach the unit circle at `k = 2`.
    #[must_use]
    pub fn poles(&self) -> [Complex64; 2] {
        let g: f64 = self.g.into();
        let k: f64 = self.k.into();
        let half = (2.0 - k) / 2.0;
        let disc = half * half - 1.0;
        let roots = if disc >= 0.0 {
            let d = <f64 as Real>::sqrt(disc);
            [
                Complex64::new(-half + d, 0.0),
                Complex64::new(-half - d, 0.0),
            ]
        } else {
            let d = <f64 as Real>::sqrt(-disc);
            [Complex64::new(-half, d), Complex64::new(-half, -d)]
        };
        roots.map(|s| (Complex64::new(1.0, 0.0) + g * s) / (Complex64::new(1.0, 0.0) - g * s))
    }

    /// Returns a bound on how the response to a click dies away, for a quiet signal: see [`Decay`].
    #[must_use]
    pub fn decay(&self) -> Decay {
        let (g, k, drive): (f64, f64, f64) = (self.g.into(), self.k.into(), self.drive.into());
        if g == 0.0 {
            // The wire of `IDENTITY`.
            return Decay::first_order(1.0, 0.0, 0.0);
        }
        let numerator = match self.mode {
            SallenKeyMode::LowPass => [1.0, 0.0, 0.0],
            SallenKeyMode::BandPass => [0.0, 1.0, 0.0],
            SallenKeyMode::HighPass => [0.0, 0.0, 1.0],
        };
        crate::decay::two_pole(g, 2.0 - k, numerator, drive, self.poles())
    }

    /// Returns the largest pole magnitude. The filter is stable below 1.
    #[must_use]
    pub fn spectral_radius(&self) -> f64 {
        self.poles()
            .iter()
            .map(|p| <f64 as Real>::sqrt(p.re * p.re + p.im * p.im))
            .fold(0.0, <f64 as Real>::max)
    }
}

/// Blends the four numbers; the mode is the target's.
impl<F: Real> Lerp for SallenKeyCoefficients<F> {
    /// Blends the four numbers; the mode is the target's.
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            g: lerp_step(self.g, to.g, k, n),
            k: lerp_step(self.k, to.k, k, n),
            drive: lerp_step(self.drive, to.drive, k, n),
            mode: to.mode,
            linear_part: lerp_step(self.linear_part, to.linear_part, k, n),
        }
    }

    /// The sum of the changes of the four numbers.
    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.g, to.g)
            + step_distance(self.k, to.k)
            + step_distance(self.drive, to.drive)
            + step_distance(self.linear_part, to.linear_part)
    }
}

impl<F: Real> SallenKeyCoefficients<F> {
    /// The bound of what the filter's linear regime gives from `state` with no input.
    fn zero_input(&self, state: &SallenKeyState<F>) -> Decay {
        if self.radius() == 0.0 {
            return Decay::NONE;
        }
        let linear = Self {
            linear_part: F::ONE,
            ..*self
        };
        let mut state = *state;
        let y = [(); 2].map(|()| linear.tick(&mut state, F::ZERO).into());
        Decay::zero_input(&self.poles(), &y)
    }
}

impl<F: Real> Section for SallenKeyCoefficients<F> {
    type Sample = F;
    type State = SallenKeyState<F>;
    const IDENTITY: Self = Self::IDENTITY;

    #[inline]
    fn tick(&self, state: &mut Self::State, x: F) -> F {
        SallenKeyCoefficients::tick(self, state, x)
    }

    fn is_finite(state: &Self::State) -> bool {
        state.0.iter().all(|w| w.is_finite())
    }

    // The three modes and linear parts of 0 and 0.5. The measurement behind the saturating figure, in `f64` at 48 kHz: square waves at the cutoff and
    // an eighth of it, noise and a step, each 40 periods of the cutoff (2 000 to 100 000 frames). At 50,
    // 100, 500, 1 000, 5 000, 10 000, 15 000, 20 000 and 23 000 Hz: resonances 0, 0.25, 0.5, 0.75, 0.9
    // and 0.99, drives 1, 4, 10 and 1000, peaks 0.1, 0.5, 1, 1.5, 2, 3, 5, 10, 100 and 1000, floors -40,
    // -60 and -120 dB. At 20 and 30 Hz: resonances 0, 0.25 and 0.99, drives 1, 4 and 1000, peaks 0.1, 1,
    // 5 and 1000, floors -40 and -120 dB.
    /// How long the filter rings for a quiet signal; see
    /// [tail with saturation](SallenKeyCoefficients#tail-with-saturation).
    ///
    /// [`Tail::Unbounded`] from a resonance of 1.
    fn tail(&self, floor: Db) -> Tail {
        if self.k >= F::lit(SELF_OSCILLATION) {
            return Tail::Unbounded;
        }
        self.decay().tail(floor)
    }

    fn radius(&self) -> f64 {
        self.spectral_radius()
    }

    fn weight(&self, s: f64) -> f64 {
        self.decay().weight(s)
    }

    fn head(&self) -> f64 {
        self.decay().head()
    }

    fn state_weight(&self, state: &Self::State, s: f64) -> f64 {
        self.zero_input(state).weight(s)
    }

    fn state_tail(&self, state: &Self::State, level: f64) -> Tail {
        self.zero_input(state).peak_tail(level)
    }
}

#[cfg(test)]
mod tests;
