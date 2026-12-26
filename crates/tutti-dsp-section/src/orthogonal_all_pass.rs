use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_units::{Db, Hz, Real, SampleRate, Tail};

use crate::Decay;
use crate::design::{DesignError, prewarp};
use crate::{FirstOrder, Section};

/// An all-pass stage that never gains energy, even while its frequency sweeps.
///
/// A phaser is a chain of swept all-passes with feedback. With [`FirstOrder`] stages designed anew
/// every sample, such a loop can grow to infinity within a block. This form cannot.
///
/// It has the same response as [`FirstOrder::allpass`]. `FirstOrder::from(stage)` gives that form,
/// for a frequency that holds still.
///
/// # Examples
///
/// All the energy that goes in comes out:
///
/// ```
/// use tutti_dsp_section::{OrthogonalAllPass, OrthogonalAllPassState};
/// use tutti_units::{Hz, SampleRate};
///
/// let stage = OrthogonalAllPass::<f64>::new(Hz::new(1_000.0), SampleRate::HZ_48000)?;
/// let mut state = OrthogonalAllPassState::default();
/// let mut energy = 0.0;
/// for n in 0..4_000 {
///     // One click in.
///     let y = stage.tick(&mut state, if n == 0 { 1.0 } else { 0.0 });
///     energy += y * y;
/// }
/// assert!((energy - 1.0).abs() < 1e-12);
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
///
/// # Feedback loops
///
/// Each sample keeps `y^2 + s'^2 = x^2 + s^2`, whatever the coefficient is at that sample.
///
/// So a loop of gain `g` below 1 around a chain of these stages has an output whose energy stays
/// bounded. Its root is at most `1 / (1 - g)` times that of the input's.
///
/// # Serde
///
/// With the `serde` feature a stage saves as its `c` and `r`. Loading refuses a pair that is not
/// finite, has a negative `r`, or has `c^2 + r^2` more than `1e-6` from 1.
///
/// # Algorithm
///
/// `H(z) = (c + z^-1) / (1 + c z^-1)`, computed as a rotation: `y = c x + r s` and
/// `s' = r x - c s`, with `r = sqrt(1 - c^2)`. The response is that of the all-pass in Smith,
/// *Introduction to Digital Filters*; this form is not from that book.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthogonalAllPass<F> {
    c: F,
    r: F,
}

/// What an [`OrthogonalAllPass`] remembers for one channel.
///
/// The default is silence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthogonalAllPassState<F>(F);

impl<F: Real> Default for OrthogonalAllPassState<F> {
    fn default() -> Self {
        Self(F::ZERO)
    }
}

impl<F: Real> OrthogonalAllPassState<F> {
    /// Returns the stored value `s`. The next output for input `x` is `c * x + r * s`.
    #[must_use]
    pub fn get(&self) -> F {
        self.0
    }
}

impl<F: Real> OrthogonalAllPass<F> {
    /// The section that passes its input unchanged.
    pub const IDENTITY: Self = Self {
        c: F::ONE,
        r: F::ZERO,
    };

    /// Creates the all-pass whose phase is a quarter cycle behind at `break_frequency`.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] unless `break_frequency` is above 0 Hz and below *Nyquist*,
    /// half the sample rate.
    ///
    /// See [`OrthogonalAllPass`] for an example.
    pub fn new(break_frequency: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(break_frequency, rate)?;
        Ok(Self {
            c: F::from_design((g - 1.0) / (g + 1.0)),
            r: F::from_design(2.0 * <f64 as Real>::sqrt(g) / (1.0 + g)),
        })
    }

    /// Filters one sample: `y = c x + r s`, then `s = r x - c s`.
    ///
    /// See [`OrthogonalAllPass`] for an example.
    #[inline]
    pub fn tick(&self, state: &mut OrthogonalAllPassState<F>, x: F) -> F {
        let y = self.c * x + self.r * state.0;
        state.0 = self.r * x - self.c * state.0;
        y
    }

    /// Returns a bound on how the response to a click dies away: see [`Decay`].
    #[must_use]
    pub fn decay(&self) -> Decay {
        let (c, r): (f64, f64) = (self.c.into(), self.r.into());
        Decay::first_order(c, c * c + r * r, c)
    }

    /// Returns the magnitude of the pole, `|c|`.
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

/// The same all-pass in the direct form.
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

/// Blends two stages and keeps the result lossless.
impl<F: Real> Lerp for OrthogonalAllPass<F> {
    /// Blends the coefficients and scales the pair back onto the unit circle.
    ///
    /// The two ends are exact. Halfway between `c = 1` and `c = -1` there is no direction to scale,
    /// and the result is `to`.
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
