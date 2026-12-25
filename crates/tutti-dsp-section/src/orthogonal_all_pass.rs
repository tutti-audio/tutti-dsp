use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_units::{Db, Hz, Real, SampleRate, Tail};

use crate::Decay;
use crate::design::{DesignError, prewarp};
use crate::{FirstOrder, Section};

/// A first-order all-pass filter that keeps its energy even while its coefficient changes every
/// sample: `H(z) = (c + z^-1) / (1 + c z^-1)` as a rotation of its input and its state,
/// `y = c x + r s` and `s' = r x - c s`, with `r = sqrt(1 - c^2)`.
///
/// It has the transfer function of [`FirstOrder::allpass`] (after Julius O. Smith, *Introduction to
/// Digital Filters*; the form is not his), and a state of its own: the matrix `[[c, r], [r, -c]]` is orthogonal, so each
/// frame keeps `y^2 + s'^2 = x^2 + s^2` **whatever `c` is at that frame**. The direct form
/// [`FirstOrder::tick`] is an all-pass only while its coefficient holds still. With the coefficient
/// designed again every frame, an all-pass swept at an audio rate in a feedback loop (a phaser)
/// leaves any bound and reaches an infinity within a block; this form is lossless at every frame,
/// so a loop of gain `g` around a chain of them has an output whose norm (the root of its energy)
/// is at most `1 / (1 - g)` of the input's.
///
/// The two coefficients are one design, a pair on the unit circle with `r >= 0`: the only way to
/// make one is [`new`](Self::new) (and [`IDENTITY`](Self::IDENTITY)), so the pair stays on the unit
/// circle and the filter stays lossless.
/// Blending two sections ([`Lerp`]) is a blend of the pairs taken back to the circle, so a
/// [`Ramp`](tutti_dsp_interpolation::Ramp) between two designs is lossless too.
///
/// `FirstOrder::from(section)` is the same all-pass in the direct form, for a frozen coefficient.
///
/// # Examples
///
/// A stage is an all-pass: its energy over a long impulse response is the input's.
///
/// ```
/// use tutti_dsp_section::{OrthogonalAllPass, OrthogonalAllPassState};
/// use tutti_units::{Hz, SampleRate};
///
/// let stage = OrthogonalAllPass::<f64>::new(Hz::new(1_000.0), SampleRate::HZ_48000).unwrap();
/// let mut state = OrthogonalAllPassState::default();
/// let mut energy = 0.0;
/// for n in 0..4_000 {
///     let y = stage.tick(&mut state, if n == 0 { 1.0 } else { 0.0 });
///     energy += y * y;
/// }
/// assert!((energy - 1.0).abs() < 1e-12);
/// ```
///
/// # Serde
///
/// With the `serde` feature a stage saves as its `c` and `r`, and is read back refusing a pair that
/// is not finite, has a negative `r` or is off the unit circle (`c^2 + r^2` more
/// than `1e-6` from 1, the width that holds an `f32` pair): a stage that no design returns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthogonalAllPass<F> {
    c: F,
    r: F,
}

/// The stored value `s` of an [`OrthogonalAllPass`] for one channel. `Default` is the zero state:
/// the filter has seen only zeros.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthogonalAllPassState<F>(F);

impl<F: Real> Default for OrthogonalAllPassState<F> {
    fn default() -> Self {
        Self(F::ZERO)
    }
}

impl<F: Real> OrthogonalAllPassState<F> {
    /// Returns the stored value `s`; the next output for input `x` is `c * x + r * s`.
    #[must_use]
    pub fn get(&self) -> F {
        self.0
    }
}

impl<F: Real> OrthogonalAllPass<F> {
    /// The section that passes its input unchanged: `c = 1` and `r = 0`, so `H(z) = 1` and the state
    /// is never read.
    pub const IDENTITY: Self = Self {
        c: F::ONE,
        r: F::ZERO,
    };

    /// The all-pass whose phase is a quarter turn behind at `break_frequency`: `c = (g - 1) / (g +
    /// 1)` with `g = tan(pi fb / fs)`, the design of [`FirstOrder::allpass`], and `r = 2 sqrt(g) /
    /// (1 + g)`. `r` is not the root of `1 - c^2`: that difference cancels at a low `g`. The pair is
    /// solved in `f64` and narrowed once.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a break frequency that is not above 0 Hz and below the Nyquist
    /// frequency.
    pub fn new(break_frequency: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(break_frequency, rate)?;
        Ok(Self {
            c: F::from_design((g - 1.0) / (g + 1.0)),
            r: F::from_design(2.0 * <f64 as Real>::sqrt(g) / (1.0 + g)),
        })
    }

    /// Runs one frame: `y = c x + r s`, then `s = r x - c s`.
    #[inline]
    pub fn tick(&self, state: &mut OrthogonalAllPassState<F>, x: F) -> F {
        let y = self.c * x + self.r * state.0;
        state.0 = self.r * x - self.c * state.0;
        y
    }

    /// The bound of the impulse response: the section is `(c + (c^2 + r^2) w) / (1 + c w)`, from
    /// `y = c x + r s` and `s = r x - c s`. With `r = 0` the state is never read, the pole cancels
    /// the zero exactly and the section is the gain `c`. See [`Decay`].
    #[must_use]
    pub fn decay(&self) -> Decay {
        let (c, r): (f64, f64) = (self.c.into(), self.r.into());
        Decay::first_order(c, c * c + r * r, c)
    }

    /// The modulus of the pole, `|c|`.
    #[must_use]
    pub fn spectral_radius(&self) -> f64 {
        let c: f64 = self.c.into();
        c.abs()
    }
}

/// The saved form of an [`OrthogonalAllPass`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "OrthogonalAllPass")]
struct OrthogonalAllPassForm<F> {
    c: F,
    r: F,
}

#[cfg(feature = "serde")]
impl<F: Real + serde::Serialize> serde::Serialize for OrthogonalAllPass<F> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        OrthogonalAllPassForm {
            c: self.c,
            r: self.r,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, F: Real + serde::Deserialize<'de>> serde::Deserialize<'de> for OrthogonalAllPass<F> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let OrthogonalAllPassForm { c, r } = OrthogonalAllPassForm::<F>::deserialize(deserializer)?;
        let (cf, rf): (f64, f64) = (c.into(), r.into());
        let on_circle = (cf * cf + rf * rf - 1.0).abs() <= 1e-6;
        if rf >= 0.0 && on_circle {
            Ok(Self { c, r })
        } else {
            Err(serde::de::Error::custom(
                "an orthogonal all-pass has finite c and r on the unit circle, with r from 0 up",
            ))
        }
    }
}

impl<F: Real> From<OrthogonalAllPass<F>> for FirstOrder<F> {
    /// The same all-pass in the direct form: `b0 = a1 = c` and `b1 = 1`.
    fn from(section: OrthogonalAllPass<F>) -> Self {
        Self {
            b0: section.c,
            b1: F::ONE,
            a1: section.c,
        }
    }
}

impl<F: Real> Lerp for OrthogonalAllPass<F> {
    /// Each coefficient blended linearly, then divided by the length of the pair, so the blend is
    /// on the unit circle again; the ends are the sections themselves.
    ///
    /// A blend of two sections that are opposite on the circle (`c = 1` and `c = -1`, with
    /// `r = 0`) passes through the origin, where no direction exists; the result is then `to`.
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        // The ends are the designs, to the bit; the division would round them.
        if k == 0 {
            return *self;
        }
        if k >= n {
            return *to;
        }
        let c: f64 = lerp_step(self.c, to.c, k, n).into();
        let r: f64 = lerp_step(self.r, to.r, k, n).into();
        let length = <f64 as Real>::sqrt(c * c + r * r);
        if length > 0.0 {
            Self {
                c: F::from_design(c / length),
                r: F::from_design(r / length),
            }
        } else {
            *to
        }
    }

    /// The sum of the changes of the two coefficients.
    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.c, to.c) + step_distance(self.r, to.r)
    }
}

impl<F: Real> OrthogonalAllPass<F> {
    /// The bound of what the section gives from `state` with no input.
    fn zero_input(&self, state: &OrthogonalAllPassState<F>) -> Decay {
        let mut state = *state;
        let y = self.tick(&mut state, F::ZERO).into();
        Decay::zero_input(&[Complex64::new(-self.c.into(), 0.0)], &[y])
    }
}

impl<F: Real> Section for OrthogonalAllPass<F> {
    type Sample = F;
    const IDENTITY: Self = Self::IDENTITY;
    type State = OrthogonalAllPassState<F>;

    #[inline]
    fn tick(&self, state: &mut Self::State, x: F) -> F {
        OrthogonalAllPass::tick(self, state, x)
    }

    fn is_finite(state: &Self::State) -> bool {
        state.0.is_finite()
    }

    fn tail(&self, floor: Db) -> Tail {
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
