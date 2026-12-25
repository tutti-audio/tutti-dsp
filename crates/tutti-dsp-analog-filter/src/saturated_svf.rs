use crate::range::clamp_drive;
use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_dsp_nonlinear::newton;
use tutti_dsp_section::{Decay, DesignError, Section, prewarp, prewarp_clamped};
use tutti_units::{Db, Drive, Hz, Mix, Real, Resonance, SampleRate, Tail};

/// The Newton steps of the antisaturated loop: six, from the closed-form solution of the linear loop (the
/// `sinh` is stiff: four leave a few parts in 1e9 at a hot input).
const NEWTON_STEPS: usize = 6;

/// Up to this size of the linear solution the Newton steps start from it: there they reach the
/// root to the rounding of the float.
const PAST_LINEAR: f64 = 2.0;

/// Which output of the state-variable filter is taken.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SaturatedSvfOutput {
    /// The morph from low-pass through notch to high-pass: `0` is the low-pass `1 / D`, `1/2` the notch
    /// `(s^2 + 1) / D` (the low-pass and the high-pass added: the input less the band-pass) and `1` the
    /// high-pass `s^2 / D`, with `D = s^2 + 2 R s + 1`; between them the low-pass fades out as the
    /// notch is reached (its weight `2 (1 - m)`, at most one) and the high-pass fades in (`2 m`).
    Morph(Mix),
    /// The normalized band-pass `2 R s / D`, of unit gain at the cutoff whatever the resonance (the
    /// Zavalishin's `y_BP1`).
    BandPass,
}

/// Where the state-variable filter saturates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SaturatedSvfDamping {
    /// No antisaturator: the loop is solved in closed form. At a resonance of 1 the poles are on the unit
    /// circle.
    Linear,
    /// An antisaturator `sinh` in the damping path (Zavalishin, section 6.11): the damping signal is `2 ((R - 1) y +
    /// sinh y)` for the band-pass state `y`, which is `2 R y` for a small signal and grows exponentially
    /// for a large one, so the state cannot grow without bound at any `R >= 0`, and the filter stays
    /// stable at a resonance of 1, where the linear one oscillates. The loop is the scalar equation of
    /// the first integrator, solved by six Newton steps from the closed form, or from a bound on
    /// the root where the closed form is past 2. For a damping in `0..=1` the steps end within
    /// `1e-6` of the root in `f32` and `1e-14` in `f64`, relative to the larger of the root and 1,
    /// at every cutoff, state and input.
    Sinh,
}

/// What a state-variable filter of this kind is asked to be.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analog_filter::{SaturatedSvfControls, SaturatedSvfOutput, SaturatedSvfDamping};
/// use tutti_units::{Drive, Hz, Mix, Resonance};
///
/// let controls = SaturatedSvfControls {
///     output: SaturatedSvfOutput::Morph(Mix::new(0.5).unwrap()),
///     cutoff: Hz::new(800.0),
///     resonance: Resonance::new(0.7).unwrap(),
///     drive: Drive::UNITY,
///     saturation: SaturatedSvfDamping::Sinh,
/// };
/// assert_eq!(controls.saturation, SaturatedSvfDamping::Sinh);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SaturatedSvfControls {
    /// Which output is taken.
    pub output: SaturatedSvfOutput,
    /// The cutoff of the two integrators. It must be above 0 Hz and below the Nyquist frequency.
    pub cutoff: Hz,
    /// How far the damping is taken from its neutral value: `R = 1 - resonance`, so `R = 1` (the damping of
    /// a Butterworth-less, critically damped pair) at 0 and `R = 0`, the self-oscillation point of the
    /// analog filter, at 1. This is not a [`Q`](tutti_units::Q).
    pub resonance: Resonance,
    /// The gain into the filter, a multiplier of the input.
    pub drive: Drive,
    /// Where the filter saturates.
    pub saturation: SaturatedSvfDamping,
}

/// The two integrator states of the filter for one channel. `Default` is the zero state.
///
/// Value `n` is the stored value `s` of the trapezoidal integrator `n + 1`: its output is `y = s + g f` for
/// its input `f`, and the value moves to `2 y - s`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaturatedSvfState<F>([F; 2]);

impl<F: Real> Default for SaturatedSvfState<F> {
    fn default() -> Self {
        Self([F::ZERO; 2])
    }
}

impl<F: Real> SaturatedSvfState<F> {
    /// Returns the two stored values: the band-pass integrator's, then the low-pass's.
    #[must_use]
    pub fn get(&self) -> [F; 2] {
        self.0
    }
}

/// The coefficients the filter runs on, for one design, as a [`Section`], so a
/// [`Filter`](tutti_dsp_section::Filter) runs it over a block.
///
/// The filter is a state-variable filter with an antisaturator in its damping and a multimode morph
/// (Zavalishin, *The Art of VA Filter Design*, chapter 4 and section 6.11, "Antisaturation in
/// SVF"): two integrators of gain `g` in a loop, `y_HP = x - 2 R y_BP - y_LP`, `y_BP = int y_HP`,
/// `y_LP = int y_BP`, with the transfer function `1 / (s^2 + 2 R s + 1)` to the low-pass. The
/// trapezoidal integrator of section 3.6 is `y = g f + s` with the prewarped `g = tan(pi fc / fs)`
/// (section 3.8), and the zero-delay loop of section 3.9 is solved for the first integrator's
/// output `y_BP`: `y (1 + g (2 (R - 1) + g)) + 2 g sinh y = g (x - s_2) + s_1` with the
/// antisaturator (or without the `sinh`, a closed form), whose slope is at least
/// `1 + g (2 R + g) > 0`. `y_HP + y_BP1 + y_LP = x` holds for the damping signal
/// `y_BP1 = 2 ((R - 1) y + sinh y)`, the normalized band-pass, in both models, so the notch
/// `y_LP + y_HP` is the input less the band-pass. The morph and the band-pass output are this
/// crate's. `tutti_dsp_section::Svf` is the linear state-variable filter; this one adds the
/// antisaturator.
///
/// The fields are public: a set with no relation between them still runs. A blend of two sets
/// ([`Lerp`]) blends the numbers linearly and takes the output and the saturation of the target.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analog_filter::{SaturatedSvfCoefficients, SaturatedSvfControls, SaturatedSvfOutput, SaturatedSvfDamping};
/// use tutti_units::{Drive, Hz, Mix, Resonance, SampleRate};
///
/// let controls = SaturatedSvfControls {
///     output: SaturatedSvfOutput::Morph(Mix::DRY),
///     cutoff: Hz::new(1_000.0),
///     resonance: Resonance::MIN,
///     drive: Drive::UNITY,
///     saturation: SaturatedSvfDamping::Linear,
/// };
/// let filter = SaturatedSvfCoefficients::<f64>::new(&controls, SampleRate::HZ_48000).unwrap();
/// let mut state = Default::default();
/// // The low-pass converges to the DC gain, 1.
/// let last = (0..4_000).map(|_| filter.tick(&mut state, 1.0)).last().unwrap();
/// assert!((last - 1.0).abs() < 1e-9);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaturatedSvfCoefficients<F> {
    /// The prewarped integrator gain `g = tan(pi fc / fs)`.
    pub g: F,
    /// The damping `R`: 1 is critical damping and 0 the analog filter's self-oscillation.
    pub damping: F,
    /// The gain into the filter.
    pub drive: F,
    /// The weight of the low-pass in the output.
    pub low: F,
    /// The weight of the high-pass in the output.
    pub high: F,
    /// The weight of the normalized band-pass in the output.
    pub band: F,
    /// Whether the damping path has the antisaturator.
    pub saturation: SaturatedSvfDamping,
}

impl<F: Real> SaturatedSvfCoefficients<F> {
    /// The set that passes its input unchanged: an integrator gain of zero, which no design makes (a
    /// cutoff of 0 Hz is refused), read by [`tick`](Self::tick) as a wire. It fills the unused places of
    /// a [`Series`](tutti_dsp_section::Series).
    pub const IDENTITY: Self = Self {
        g: F::ZERO,
        damping: F::ONE,
        drive: F::ONE,
        low: F::ONE,
        high: F::ZERO,
        band: F::ZERO,
        saturation: SaturatedSvfDamping::Linear,
    };

    /// The set of `controls` at `rate`, solved in `f64` and narrowed to `F` once. The drive is
    /// moved into [`MIN_DRIVE`](crate::MIN_DRIVE) up to [`MAX_DRIVE`](crate::MAX_DRIVE) (a NaN
    /// is unity), as [`clamp_drive`] does.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff that is not above 0 Hz and below the Nyquist
    /// frequency, where `tan(pi fc / fs)` of the prewarping is zero or diverges.
    pub fn new(controls: &SaturatedSvfControls, rate: SampleRate) -> Result<Self, DesignError> {
        Ok(Self::from_prewarped(
            prewarp(controls.cutoff, rate)?,
            controls,
        ))
    }

    /// As [`new`](Self::new) with the cutoff moved into
    /// [`cutoff_range`](tutti_dsp_section::cutoff_range) (a NaN gives the lower edge), so no
    /// controls are refused. Inside the range it is the set `new` designs, bit for bit.
    #[must_use]
    pub fn new_clamped(controls: &SaturatedSvfControls, rate: SampleRate) -> Self {
        Self::from_prewarped(prewarp_clamped(controls.cutoff, rate), controls)
    }

    /// The set of `controls` at the prewarped gain `g`.
    fn from_prewarped(g: f64, controls: &SaturatedSvfControls) -> Self {
        let (low, high, band) = match controls.output {
            SaturatedSvfOutput::Morph(m) => {
                let m = m.get();
                ((2.0 * (1.0 - m)).min(1.0), (2.0 * m).min(1.0), 0.0)
            }
            SaturatedSvfOutput::BandPass => (0.0, 0.0, 1.0),
        };
        Self {
            g: F::from_design(g),
            damping: F::from_design(1.0 - controls.resonance.get()),
            drive: F::from_unit(clamp_drive(controls.drive)),
            low: F::from_design(low),
            high: F::from_design(high),
            band: F::from_design(band),
            saturation: controls.saturation,
        }
    }

    /// The first integrator's output `y_BP` for the input `x` (driven) and the states: closed form
    /// for the linear model, else `STEPS` Newton steps from it.
    #[inline(always)]
    fn band_pass<const STEPS: usize>(&self, s: &[F; 2], x: F) -> F {
        let (g, r) = (self.g, self.damping);
        let one = F::ONE;
        let two = F::lit(2.0);
        let slope = one + g * (two * (r - one) + g);
        let rhs = g * (x - s[1]) + s[0];
        let linear = rhs / (slope + two * g);
        match self.saturation {
            SaturatedSvfDamping::Linear => linear,
            SaturatedSvfDamping::Sinh => newton::<F, STEPS>(
                |y| {
                    let (sinh, cosh) = sinh_cosh(y);
                    (y * slope + two * g * sinh - rhs, slope + two * g * cosh)
                },
                if linear.abs() > F::lit(PAST_LINEAR) {
                    self.above_root(linear, rhs)
                } else {
                    linear
                },
            ),
        }
    }

    /// A start for the loop's Newton steps when the linear solution `linear` is far past the root,
    /// where the `sinh` of it overflows and steps from it fall by about 1 each: the smaller of
    /// `linear` and `ln(2 z + 1)`, `z = |rhs| / (2 g) + |linear|`, of the sign of `linear`.
    ///
    /// Both are at or past the root. With `c = slope + 2 g` the equation is `c y + 2 g (sinh y - y)
    /// = rhs`, its two terms of one sign, so `|y| <= |rhs| / c = |linear|` and `sinh |y| <= |rhs|
    /// / (2 g) + |y| <= z`, and `asinh z <= ln(2 z + 1)`. The left side is convex past 0, so the
    /// steps from there come down to the root and do not cross it, and `2 g sinh` of the start is
    /// at most `rhs + 2 g |linear| + g`.
    #[inline]
    fn above_root(&self, linear: F, rhs: F) -> F {
        let z = rhs.abs() / (F::lit(2.0) * self.g) + linear.abs();
        let start = linear.abs().min((z + z).ln_1p());
        if linear < F::ZERO { -start } else { start }
    }

    /// Runs one frame in the saturation the set names. The input is multiplied by the drive first. The set
    /// of [`IDENTITY`](Self::IDENTITY) returns the input.
    #[inline]
    pub fn tick(&self, state: &mut SaturatedSvfState<F>, x: F) -> F {
        if self.g == F::ZERO {
            return x;
        }
        let x = x * self.drive;
        let y_bp = self.band_pass::<NEWTON_STEPS>(&state.0, x);
        let y_lp = self.g * y_bp + state.0[1];
        let damp = match self.saturation {
            SaturatedSvfDamping::Linear => F::lit(2.0) * self.damping * y_bp,
            SaturatedSvfDamping::Sinh => {
                F::lit(2.0) * ((self.damping - F::ONE) * y_bp + sinh_cosh(y_bp).0)
            }
        };
        let y_hp = x - damp - y_lp;
        state.0[0] = y_bp + y_bp - state.0[0];
        state.0[1] = y_lp + y_lp - state.0[1];
        crate::rest::snap(&mut state.0);
        self.low * y_lp + self.high * y_hp + self.band * damp
    }

    /// The two poles of the linearised filter, the roots of `s^2 + 2 R s + 1` mapped by the bilinear
    /// transform `z = (1 + g s) / (1 - g s)`. They are on the unit circle exactly at `R = 0`.
    #[must_use]
    pub fn poles(&self) -> [Complex64; 2] {
        let g: f64 = self.g.into();
        let r: f64 = self.damping.into();
        let disc = r * r - 1.0;
        let roots = if disc >= 0.0 {
            let d = <f64 as Real>::sqrt(disc);
            [Complex64::new(-r + d, 0.0), Complex64::new(-r - d, 0.0)]
        } else {
            let d = <f64 as Real>::sqrt(-disc);
            [Complex64::new(-r, d), Complex64::new(-r, -d)]
        };
        roots.map(|s| (Complex64::new(1.0, 0.0) + g * s) / (Complex64::new(1.0, 0.0) - g * s))
    }

    /// The bound of the linearised filter's impulse response, `drive` times `(low + 2 R band s + high
    /// s^2) / (s^2 + 2 R s + 1)` under the bilinear transform (see [`Decay`]): the response for a signal
    /// small against the antisaturator's knee, where `sinh y` is `y`.
    #[must_use]
    pub fn decay(&self) -> Decay {
        let (g, r, drive): (f64, f64, f64) =
            (self.g.into(), self.damping.into(), self.drive.into());
        if g == 0.0 {
            // The wire of `IDENTITY`.
            return Decay::first_order(1.0, 0.0, 0.0);
        }
        let (low, high, band): (f64, f64, f64) =
            (self.low.into(), self.high.into(), self.band.into());
        crate::decay::two_pole(g, 2.0 * r, [low, 2.0 * r * band, high], drive, self.poles())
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

/// The coefficients of `y^3`, `y^5` and on in the series of `sinh y`: `1 / 3!`, `1 / 5!` to
/// `1 / 17!`.
const SINH_SERIES: [f64; 8] = [
    1.0 / 6.0,
    1.0 / 120.0,
    1.0 / 5_040.0,
    1.0 / 362_880.0,
    1.0 / 39_916_800.0,
    1.0 / 6_227_020_800.0,
    1.0 / 1_307_674_368_000.0,
    1.0 / 355_687_428_096_000.0,
];

/// `sinh y` and `cosh y`, each within 4 ulp at any size of `y`.
///
/// Under `|y| = 1`, `sinh` is its series, to `y^9` in `f32` and `y^17` in `f64`, where the first
/// term left out is under 0.3 of an ulp, and `cosh` is `sqrt(1 + sinh^2 y)`. From 1 up both come
/// from `e^y`, whose difference cancels no more than 1 bit there. That difference near 0 gives 0
/// for a small `y`, and a `sinh` short there turns the damping `2 ((R - 1) y + sinh y)` negative
/// and sustains a ring.
#[inline(always)]
fn sinh_cosh<F: Real>(y: F) -> (F, F) {
    if y.abs() < F::ONE {
        let terms = if core::mem::size_of::<F>() <= 4 { 4 } else { 8 };
        let square = y * y;
        let sum = SINH_SERIES[..terms]
            .iter()
            .rev()
            .fold(F::ZERO, |sum, &c| (sum + F::from_design(c)) * square);
        let sinh = y + y * sum;
        (sinh, (F::ONE + sinh * sinh).sqrt())
    } else {
        let e = y.exp();
        let inverse = F::ONE / e;
        (F::lit(0.5) * (e - inverse), F::lit(0.5) * (e + inverse))
    }
}

impl<F: Real> Lerp for SaturatedSvfCoefficients<F> {
    /// The numbers blended linearly; the saturation is the target's.
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            g: lerp_step(self.g, to.g, k, n),
            damping: lerp_step(self.damping, to.damping, k, n),
            drive: lerp_step(self.drive, to.drive, k, n),
            low: lerp_step(self.low, to.low, k, n),
            high: lerp_step(self.high, to.high, k, n),
            band: lerp_step(self.band, to.band, k, n),
            saturation: to.saturation,
        }
    }

    /// The sum of the changes of the six numbers.
    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.g, to.g)
            + step_distance(self.damping, to.damping)
            + step_distance(self.drive, to.drive)
            + step_distance(self.low, to.low)
            + step_distance(self.high, to.high)
            + step_distance(self.band, to.band)
    }
}

impl<F: Real> SaturatedSvfCoefficients<F> {
    /// Whether the filter saturates, so that no ring-out of it is bounded here. The wire of
    /// [`IDENTITY`](Self::IDENTITY) does not.
    fn has_no_bound(&self) -> bool {
        self.saturation == SaturatedSvfDamping::Sinh && self.g != F::ZERO
    }

    /// The bound of what the filter's linear regime gives from `state` with no input.
    fn zero_input(&self, state: &SaturatedSvfState<F>) -> Decay {
        if self.radius() == 0.0 {
            return Decay::NONE;
        }
        let linear = Self {
            saturation: SaturatedSvfDamping::Linear,
            ..*self
        };
        let mut state = *state;
        let y = [(); 2].map(|()| linear.tick(&mut state, F::ZERO).into());
        Decay::zero_input(&self.poles(), &y)
    }
}

impl<F: Real> Section for SaturatedSvfCoefficients<F> {
    type Sample = F;
    type State = SaturatedSvfState<F>;
    const IDENTITY: Self = Self::IDENTITY;

    #[inline]
    fn tick(&self, state: &mut Self::State, x: F) -> F {
        SaturatedSvfCoefficients::tick(self, state, x)
    }

    fn is_finite(state: &Self::State) -> bool {
        state.0.iter().all(|w| w.is_finite())
    }

    /// With the antisaturator ([`SaturatedSvfDamping::Sinh`]) [`Tail::Unknown`]: the
    /// antisaturator adds damping with the level, which slows the ring of a little damped or heavily
    /// driven filter past the linear figure, so no figure of the controls alone bounds it. A runner
    /// asks [`Filter::is_at_rest`](tutti_dsp_section::Filter::is_at_rest) in its place, which a
    /// ring reaches once the state is under [`negligible()`](tutti_dsp_section::negligible).
    ///
    /// Without it, how long the filter rings, to `floor` of the input's peak, summed over its whole
    /// response (see [`Decay`]), and [`Tail::Unbounded`] at a damping of 0.
    fn tail(&self, floor: Db) -> Tail {
        if self.has_no_bound() {
            return Tail::Unknown;
        }
        if self.damping <= F::ZERO {
            return Tail::Unbounded;
        }
        self.decay().tail(floor)
    }

    fn radius(&self) -> f64 {
        self.spectral_radius()
    }

    fn weight(&self, s: f64) -> f64 {
        if self.has_no_bound() {
            return f64::NAN;
        }
        self.decay().weight(s)
    }

    fn head(&self) -> f64 {
        if self.has_no_bound() {
            return 0.0;
        }
        self.decay().head()
    }

    fn state_weight(&self, state: &Self::State, s: f64) -> f64 {
        if self.has_no_bound() {
            return f64::NAN;
        }
        self.zero_input(state).weight(s)
    }

    fn state_tail(&self, state: &Self::State, level: f64) -> Tail {
        if self.has_no_bound() {
            return Tail::Unknown;
        }
        self.zero_input(state).peak_tail(level)
    }
}

#[cfg(test)]
mod tests;
