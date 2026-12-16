//! [`OrthogonalAllPass`], the first-order all-pass as a rotation, and [`OrthogonalAllPassState`], its
//! word.

use tutti_dsp_interpolation::Lerp;
use tutti_units::{Db, Hz, Real, SampleRate, Tail};

use crate::design::{DesignError, prewarp};
use crate::tail::ring_out;
use crate::{FirstOrder, Section};

/// The first-order all-pass `H(z) = (c + z^-1) / (1 + c z^-1)` as a rotation of its input and its
/// state: `y = c x + r s` and `s' = r x - c s`, with `r = sqrt(1 - c^2)`.
///
/// It has the transfer function of [`FirstOrder::allpass`] (Julius O. Smith, *Introduction to
/// Digital Filters*, "Allpass Filter Sections"; the book gives that transfer function and does not
/// name this form), and a state of its own: the matrix `[[c, r], [r, -c]]` is orthogonal, so each
/// frame keeps `y^2 + s'^2 = x^2 + s^2` **whatever `c` is at that frame**. The direct form
/// [`FirstOrder::tick`] is an all-pass only while its coefficient holds still. With the coefficient
/// designed again every frame, an all-pass swept at an audio rate in a feedback loop (a phaser)
/// leaves any bound and reaches an infinity within a block; this form is lossless at every frame,
/// so a loop of gain `g` around a chain of them has an output whose energy is at most `1 / (1 - g)`
/// of the input's.
///
/// The two coefficients are one design, a pair on the unit circle with `r >= 0`: the only way to
/// make one is [`new`](Self::new) (and [`IDENTITY`](Self::IDENTITY)), so the pair cannot drift off it.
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
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthogonalAllPass<F> {
    c: F,
    r: F,
}

/// The word `s` of an [`OrthogonalAllPass`] on one channel, silent when built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrthogonalAllPassState<F>(F);

impl<F: Real> Default for OrthogonalAllPassState<F> {
    fn default() -> Self {
        Self(F::ZERO)
    }
}

impl<F: Real> OrthogonalAllPassState<F> {
    /// The word `s`: the next output is `c x + r s`.
    #[must_use]
    pub fn get(&self) -> F {
        self.0
    }
}

impl<F: Real> OrthogonalAllPass<F> {
    /// The section that passes its input unchanged: `c = 1` and `r = 0`, so `H(z) = 1` and the word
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

    /// The modulus of the pole, `|c|`.
    #[must_use]
    pub fn spectral_radius(&self) -> f64 {
        let c: f64 = self.c.into();
        c.abs()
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

impl<F: Real + Lerp> Lerp for OrthogonalAllPass<F> {
    /// Each coefficient blended linearly, then divided by the length of the pair, so the blend is
    /// on the unit circle again; the ends are the sections themselves. Two sections a half turn apart on the circle (`c = 1` and `c = -1`
    /// with `r = 0`) blend through nothing, and the blend is then the target.
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        // The ends are the designs, to the bit; the division would round them.
        if k == 0 {
            return *self;
        }
        if k >= n {
            return *to;
        }
        let c: f64 = self.c.lerp(&to.c, k, n).into();
        let r: f64 = self.r.lerp(&to.r, k, n).into();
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
        self.c.distance(&to.c) + self.r.distance(&to.r)
    }
}

impl<F: Real + Lerp> Section for OrthogonalAllPass<F> {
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
        // With `r = 0` the word is never read: the section is `+-1`.
        if self.r == F::ZERO {
            Tail::None
        } else {
            ring_out(self.spectral_radius(), 1, 1, floor)
        }
    }
}

#[cfg(test)]
mod tests;
