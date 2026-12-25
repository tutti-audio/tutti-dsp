use crate::range::clamp_drive;
use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_dsp_nonlinear::newton;
use tutti_dsp_section::{Decay, DesignError, Section, prewarp, prewarp_clamped};
use tutti_units::{Db, Drive, Hz, Normalized, Real, Resonance, SampleRate, Tail};

/// The feedback gain at a resonance of one: the analog filter's poles are on the imaginary axis from
/// `k = 2` (section 5.8: the transfer function's damping is `2 - k`, "k = 2 is the self-oscillation
/// point").
const SELF_OSCILLATION: f64 = 2.0;

/// The Newton steps of the saturated loop: four, from the closed-form solution of the linear loop.
const NEWTON_STEPS: usize = 4;

/// Where the input enters the Sallen-Key filter, which sets its response: the three 2-pole responses
/// `{1, s, s^2} / (s^2 + (2 - k) s + 1)`.
///
/// The lowpass SKF has two inputs (section 5.8, "MIMO Sallen-Key filters": `x_LP` gives a low-pass and `x_BP`
/// a band-pass at its one output); the high-pass is the filter under the low-pass to high-pass substitution `s <- 1 / s` (Zavalishin, section 5.8), whose one-pole low-pass becomes a high-pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SallenKeyMode {
    /// `1 / (s^2 + (2 - k) s + 1)`: a low-pass at 12 dB an octave.
    LowPass,
    /// `s / (s^2 + (2 - k) s + 1)`: a band-pass with its peak at the cutoff.
    BandPass,
    /// `s^2 / (s^2 + (2 - k) s + 1)`: a high-pass at 12 dB an octave.
    HighPass,
}

/// Where the Sallen-Key filter saturates.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SallenKeySaturation {
    /// No saturator: the loop is solved in closed form. At a resonance of 1 the poles are on the unit
    /// circle.
    Linear,
    /// The asymptotically linear saturator `a x + (1 - a) asinh x` of Zavalishin's section 6.3 in the feedback path,
    /// after the output and before the gain `k`: `a` is the `linear_part`, from 1 (no
    /// saturation) to 0 (pure `asinh`), and the loop is solved by four Newton steps. The saturator is
    /// unbounded, so it weakens the feedback at high levels and does not clip the output.
    Asinh {
        /// The share `a` of the saturator that is linear.
        linear_part: Normalized,
    },
}

/// What a Sallen-Key filter is asked to be.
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
    /// Where the input enters, which is the response.
    pub mode: SallenKeyMode,
    /// The cutoff, the natural frequency of the two poles. It must be above 0 Hz and below the Nyquist
    /// frequency.
    pub cutoff: Hz,
    /// The feedback gain as a fraction of `2`: `k = 2 resonance`. At 1 the analog filter oscillates by
    /// itself at the cutoff. This is not a [`Q`](tutti_units::Q): the damping is `2 - k`.
    pub resonance: Resonance,
    /// The gain into the filter, a multiplier of the input.
    pub drive: Drive,
    /// Where the filter saturates.
    pub saturation: SallenKeySaturation,
}

/// The two integrator states of a Sallen-Key filter for one channel. `Default` is the zero state.
///
/// Value `n` is the state `s` of trapezoidal one-pole `n + 1`: it outputs `y = s + G (a - s)` for the
/// input `a` and moves to `y + G (a - s)`.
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

/// The coefficients a Sallen-Key filter runs on, for one design: the Sallen-Key filter of
/// Zavalishin, *The Art of VA Filter Design*, section 5.8, with the saturator of section 6.3, as a
/// [`Section`], so a [`Filter`](tutti_dsp_section::Filter) runs it over a block.
///
/// The filter is two 1-pole low-passes and a feedback `k y` that comes back to the input of the first
/// as its high-pass part: with `w = x_BP + k y`, `y = LP1(LP1(x_LP - w) + w)` (Zavalishin, section 5.8;
/// `LP1 = 1 / (1 + s)`). Its transfer functions are `{1, s} / (s^2 + (2 - k) s + 1)` for the inputs `x_LP` and
/// `x_BP`, so the damping is `2 - k` and the poles are on the imaginary axis at `k = 2`. Each 1-pole is
/// the trapezoidal integrator of section 3.6 with the prewarped gain `G = g / (1 + g)`, `g = tan(pi fc /
/// fs)` (section 3.8), so `y = A + B w` with `B = G (1 - G)`; the zero-delay loop `w = x_BP + k y` is
/// linear and solved in closed form, or, with the saturator in the feedback, the scalar equation `y = A + B
/// (x_BP + k sat(y))` solved by four Newton steps from the closed form (section 6.4); its slope is `1 - B k
/// sat'(y) >= 1/2` for `k <= 2`, so it has one root.
///
/// The fields are public: a set with no relation between them still runs. A blend of two sets
/// ([`Lerp`]) blends the three numbers linearly and takes the mode and the saturation of the target.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analog_filter::{SallenKeyCoefficients, SallenKeyControls, SallenKeyMode, SallenKeySaturation};
/// use tutti_units::{Drive, Hz, Resonance, SampleRate};
///
/// let controls = SallenKeyControls {
///     mode: SallenKeyMode::HighPass,
///     cutoff: Hz::new(1_000.0),
///     resonance: Resonance::new(0.5).unwrap(),
///     drive: Drive::UNITY,
///     saturation: SallenKeySaturation::Linear,
/// };
/// let filter = SallenKeyCoefficients::<f64>::new(&controls, SampleRate::HZ_48000).unwrap();
/// let mut state = Default::default();
/// // A constant input is blocked by a high-pass.
/// let last = (0..4_000).map(|_| filter.tick(&mut state, 1.0)).last().unwrap();
/// assert!(last.abs() < 1e-9);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SallenKeyCoefficients<F> {
    /// The prewarped integrator gain `g = tan(pi fc / fs)`.
    pub g: F,
    /// The feedback gain `k = 2 resonance`.
    pub k: F,
    /// The gain into the filter.
    pub drive: F,
    /// Where the input enters.
    pub mode: SallenKeyMode,
    /// The share `a` of the feedback saturator that is linear; one is no saturator.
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
    /// The set that passes its input unchanged: an integrator gain of zero, which no design makes (a
    /// cutoff of 0 Hz is refused), read by [`tick`](Self::tick) as a wire. It fills the unused places of
    /// a [`Series`](tutti_dsp_section::Series).
    pub const IDENTITY: Self = Self {
        g: F::ZERO,
        k: F::ZERO,
        drive: F::ONE,
        mode: SallenKeyMode::LowPass,
        linear_part: F::ONE,
    };

    /// The set of `controls` at `rate`, solved in `f64` and narrowed to `F` once.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff that is not above 0 Hz and below the Nyquist
    /// frequency, where `tan(pi fc / fs)` of the prewarping is zero or diverges.
    pub fn new(controls: &SallenKeyControls, rate: SampleRate) -> Result<Self, DesignError> {
        Ok(Self::from_prewarped(
            prewarp(controls.cutoff, rate)?,
            controls,
        ))
    }

    /// As [`new`](Self::new) with the cutoff moved into
    /// [`cutoff_range`](tutti_dsp_section::cutoff_range) (a NaN gives the lower edge) and the drive
    /// into [`MIN_DRIVE`](crate::MIN_DRIVE) up to [`MAX_DRIVE`](crate::MAX_DRIVE) (a NaN is unity),
    /// so no controls are refused. Inside the ranges it is the set `new` designs, bit for bit.
    #[must_use]
    pub fn new_clamped(controls: &SallenKeyControls, rate: SampleRate) -> Self {
        Self::from_prewarped(
            prewarp_clamped(controls.cutoff, rate),
            &SallenKeyControls {
                drive: clamp_drive(controls.drive),
                ..*controls
            },
        )
    }

    /// The set of `controls` at the prewarped gain `g`.
    fn from_prewarped(g: f64, controls: &SallenKeyControls) -> Self {
        Self {
            g: F::from_design(g),
            k: F::from_design(SELF_OSCILLATION * controls.resonance.get()),
            drive: F::from_unit(controls.drive),
            mode: controls.mode,
            linear_part: match controls.saturation {
                SallenKeySaturation::Linear => F::ONE,
                SallenKeySaturation::Asinh { linear_part } => F::from_unit(linear_part),
            },
        }
    }

    /// The solved loop: `y = A + B (b + k sat(y))` for the injection `b` into the feedback node, with
    /// `A` and `B` from the states and the input; closed form when the saturator is linear, else `STEPS`
    /// Newton steps from it. Returns `y` and the feedback node `w`.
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

    /// Runs one frame in the saturation the set names. The input is multiplied by the drive first. The set
    /// of [`IDENTITY`](Self::IDENTITY) returns the input.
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

    /// The two poles of the linearised filter, the roots of `s^2 + (2 - k) s + 1` mapped by the bilinear
    /// transform `z = (1 + g s) / (1 - g s)`. They are on the unit circle exactly at `k = 2`.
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

    /// The bound of the linearised filter's impulse response, `drive` times `{1, s, s^2} / (s^2 + (2 -
    /// k) s + 1)` under the bilinear transform (see [`Decay`]): the response for a signal small against
    /// the saturator's knee, and the response of the filter with no saturator.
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

    /// The largest pole modulus of the linearised filter.
    #[must_use]
    pub fn spectral_radius(&self) -> f64 {
        self.poles()
            .iter()
            .map(|p| <f64 as Real>::sqrt(p.re * p.re + p.im * p.im))
            .fold(0.0, <f64 as Real>::max)
    }
}

impl<F: Real> Lerp for SallenKeyCoefficients<F> {
    /// The integrator gain, the loop gain, the drive and the saturator's linear part blended linearly;
    /// the mode is the target's.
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

    /// How long the linearised filter rings, to `floor` of the input's peak, summed over its whole
    /// response (see [`Decay`]): the figure of the filter for a signal small against the
    /// saturator's knee, and of the filter with no saturator. For a loud signal through the
    /// saturator it is **measured**, not proven: after loud bursts no output rang past it on the
    /// grid below, over the three modes and linear parts of 0 and 0.5.
    ///
    /// The grid, in `f64` at 48 kHz: square waves at the cutoff and an eighth of it, noise and a step, each
    /// 40 periods of the cutoff (2 000 to 100 000 frames). At 50, 100, 500, 1 000, 5 000, 10 000,
    /// 15 000, 20 000 and 23 000 Hz: resonances 0, 0.25, 0.5, 0.75, 0.9 and 0.99, drives 1, 4, 10
    /// and 1000, peaks 0.1, 0.5, 1, 1.5, 2, 3, 5, 10, 100 and 1000, floors -40, -60 and -120 dB.
    /// At 20 and 30 Hz: resonances 0, 0.25 and 0.99, drives 1, 4 and 1000, peaks 0.1, 1, 5 and
    /// 1000, floors -40 and -120 dB.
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
