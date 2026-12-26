use crate::range::clamp_drive;
use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_dsp_nonlinear::newton;
use tutti_dsp_section::{Decay, DesignError, Section, prewarp, prewarp_clamped};
use tutti_units::{Db, Drive, Hz, Mix, Real, Resonance, SampleRate, Tail};

/// The Newton steps of the antisaturated loop: six, from the closed-form solution of the linear
/// loop (the `sinh` is stiff: four leave a few parts in 1e9 at a hot input).
const NEWTON_STEPS: usize = 6;

/// Up to this size of the linear solution the Newton steps start from it: there they reach the
/// root to the rounding of the float.
const PAST_LINEAR: f64 = 2.0;

/// Which output of the state-variable filter you hear.
///
/// See [`SaturatedSvfControls`] for an example.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SaturatedSvfOutput {
    /// A blend from low-pass through notch to high-pass.
    ///
    /// 0 is the low-pass, 0.5 the notch (both added) and 1 the high-pass. The low-pass keeps full
    /// weight up to 0.5 and then fades out; the high-pass mirrors it.
    Morph(Mix),
    /// A band-pass with a gain of 1 at the cutoff, whatever the resonance.
    BandPass,
}

/// Whether the filter's damping grows for loud signals.
///
/// *Damping* is what makes a resonance die away. See [`SaturatedSvfControls`] for an example.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SaturatedSvfDamping {
    /// Fixed damping: a clean filter. At a resonance of 1 it rings forever.
    Linear,
    /// Damping that grows with the level, so the filter cannot blow up.
    ///
    /// It stays stable even at a resonance of 1. For quiet signals it sounds like
    /// [`Linear`](Self::Linear).
    ///
    /// # Algorithm
    ///
    /// The antisaturator of Zavalishin, section 6.11: the damping signal is
    /// `2 ((R - 1) y + sinh y)` for the band-pass state `y`. Six Newton steps solve each sample.
    ///
    /// For a damping in `0..=1` they end within `1e-6` of the root in `f32` and `1e-14` in `f64`,
    /// relative to the larger of the root and 1.
    Sinh,
}

/// The settings of a saturating state-variable filter.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analog_filter::{SaturatedSvfControls, SaturatedSvfDamping, SaturatedSvfOutput};
/// use tutti_units::{Drive, Hz, Mix, Resonance};
///
/// let controls = SaturatedSvfControls {
///     output: SaturatedSvfOutput::Morph(Mix::new(0.5).unwrap()), // the notch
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
    /// Which output you hear.
    pub output: SaturatedSvfOutput,
    /// The cutoff frequency. It must be above 0 Hz and below half the sample rate.
    pub cutoff: Hz,
    /// From 0, heavily damped, to 1, where the clean filter rings on its own.
    ///
    /// The damping is `R = 1 - resonance`. This is not a [`Q`](tutti_units::Q).
    pub resonance: Resonance,
    /// A multiplier of the input.
    pub drive: Drive,
    /// Whether the damping grows with the level.
    pub saturation: SaturatedSvfDamping,
}

/// What the filter remembers for one channel. The default is silence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaturatedSvfState<F>([F; 2]);

impl<F: Real> Default for SaturatedSvfState<F> {
    fn default() -> Self {
        Self([F::ZERO; 2])
    }
}

impl<F: Real> SaturatedSvfState<F> {
    /// Returns the two stored values: the band-pass one, then the low-pass one.
    #[must_use]
    pub fn get(&self) -> [F; 2] {
        self.0
    }
}

/// The numbers a saturating state-variable filter runs on.
///
/// It is a [`Section`], so a [`Filter`](tutti_dsp_section::Filter) runs it over blocks, or you call
/// [`tick`](Self::tick) yourself. For a clean state-variable filter, take `Svf` from
/// `tutti-dsp-section`.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analog_filter::{SaturatedSvfCoefficients, SaturatedSvfControls};
/// use tutti_dsp_analog_filter::{SaturatedSvfDamping, SaturatedSvfOutput};
/// use tutti_units::{Drive, Hz, Mix, Resonance, SampleRate};
///
/// let controls = SaturatedSvfControls {
///     output: SaturatedSvfOutput::Morph(Mix::DRY), // 0: the low-pass
///     cutoff: Hz::new(1_000.0),
///     resonance: Resonance::MIN,
///     drive: Drive::UNITY,
///     saturation: SaturatedSvfDamping::Linear,
/// };
/// let filter = SaturatedSvfCoefficients::<f64>::new(&controls, SampleRate::HZ_48000)?;
/// let mut state = Default::default();
/// let last = (0..4_000).map(|_| filter.tick(&mut state, 1.0)).last().unwrap();
/// assert!((last - 1.0).abs() < 1e-9);
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
///
/// # Blending
///
/// The fields are public, and a set built by hand still runs. A blend of two sets ([`Lerp`]) moves
/// the numbers in a straight line and takes the target's saturation.
///
/// # Algorithm
///
/// A state-variable filter (Zavalishin, chapter 4) of two trapezoidal integrators, with
/// `y_HP = x - 2 R y_BP - y_LP`, solved with no delay of a sample. `y_HP + y_BP1 + y_LP = x`, where
/// `y_BP1` is the damping signal, so the notch is the input less the band-pass. The morph and the
/// band-pass output are this crate's own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaturatedSvfCoefficients<F> {
    /// `tan(pi * cutoff / rate)`.
    pub g: F,
    /// The damping `R`: 1 is heavily damped and 0 rings on its own.
    pub damping: F,
    /// The multiplier of the input.
    pub drive: F,
    /// The weight of the low-pass in the output.
    pub low: F,
    /// The weight of the high-pass in the output.
    pub high: F,
    /// The weight of the band-pass in the output.
    pub band: F,
    /// Whether the damping grows with the level.
    pub saturation: SaturatedSvfDamping,
}

impl<F: Real> SaturatedSvfCoefficients<F> {
    /// The set that passes its input unchanged.
    ///
    /// It has a gain `g` of zero, which no design makes, and [`tick`](Self::tick) reads it as a
    /// wire.
    pub const IDENTITY: Self = Self {
        g: F::ZERO,
        damping: F::ONE,
        drive: F::ONE,
        low: F::ONE,
        high: F::ZERO,
        band: F::ZERO,
        saturation: SaturatedSvfDamping::Linear,
    };

    /// Designs the filter of `controls` at `rate`.
    ///
    /// The drive is moved into range, as by [`clamp_drive`].
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] unless the cutoff is above 0 Hz and below half the sample
    /// rate.
    ///
    /// See [`SaturatedSvfCoefficients`] for an example.
    pub fn new(controls: &SaturatedSvfControls, rate: SampleRate) -> Result<Self, DesignError> {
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
    /// use tutti_dsp_analog_filter::{SaturatedSvfCoefficients, SaturatedSvfControls};
    /// use tutti_dsp_analog_filter::{SaturatedSvfDamping, SaturatedSvfOutput};
    /// use tutti_units::{Drive, Hz, Resonance, SampleRate};
    ///
    /// let controls = SaturatedSvfControls {
    ///     output: SaturatedSvfOutput::BandPass,
    ///     cutoff: Hz::new(1e9),
    ///     resonance: Resonance::MIN,
    ///     drive: Drive::UNITY,
    ///     saturation: SaturatedSvfDamping::Linear,
    /// };
    /// let rate = SampleRate::HZ_48000;
    /// assert!(SaturatedSvfCoefficients::<f64>::new(&controls, rate).is_err());
    /// assert!(SaturatedSvfCoefficients::<f64>::new_clamped(&controls, rate).g > 300.0);
    /// ```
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

    /// Filters one sample. The drive is applied first.
    ///
    /// See [`SaturatedSvfCoefficients`] for an example.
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

    /// Returns the two poles of the quiet-signal filter. They reach the unit circle at a damping of
    /// 0.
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

    /// Returns a bound on how the response to a click dies away, for a quiet signal: see [`Decay`].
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

    /// Returns the largest pole magnitude. The filter is stable below 1.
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

/// Blends the numbers; the saturation is the target's.
impl<F: Real> Lerp for SaturatedSvfCoefficients<F> {
    /// Blends the numbers; the saturation is the target's.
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

    /// [`Tail::Unknown`] with [`SaturatedSvfDamping::Sinh`].
    ///
    /// Its damping grows with the level, which slows the ring of a lightly damped or hard-driven
    /// filter past that of the clean filter. So no bound follows from the controls alone. To know
    /// when the ring has ended, ask [`Filter::is_at_rest`](tutti_dsp_section::Filter::is_at_rest).
    ///
    /// Without it, it is how long the filter rings, to `floor` of the input's peak, and
    /// [`Tail::Unbounded`] at a damping of 0.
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
