use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_units::{Db, Hz, Real, SampleRate, Tail};

use crate::design::{DesignError, half_gain, prewarp};
use crate::{Decay, FirstOrder, Section, negligible};

/// The first-order section in topology-preserving form: one trapezoidal integrator and a mix of
/// the input with its lowpass output (after Vadim Zavalishin, *The Art of VA Filter Design*,
/// sections 3.6 to 3.10). It is the first-order section for coefficients that move every frame.
///
/// With `g = tan(pi fc / fs)`, `G = g / (1 + g)` and the state `s`, one frame is
///
/// ```text
/// v  = G (x - s)
/// lp = v + s
/// s' = lp + v = (1 - 2 G) s + 2 G x
/// y  = m0 x + m1 lp
/// ```
///
/// The responses are constructors, each with the transfer function of the [`FirstOrder`] of the
/// same name ([`From`] converts to it): lowpass, highpass, allpass and the two shelves.
///
/// # Stability while the coefficients move
///
/// Every design has `0 < G < 1`, so `|1 - 2 G| < 1`: with no input the state shrinks at every
/// frame, whatever `G` was the frame before, and a blend of two designs ([`Lerp`]) keeps `G` in
/// that range. With an input of peak `X`, the state and the lowpass output of a section at rest
/// stay within `max(1, g) X`, where `g` is the largest integrator gain the sweep takes. For
/// `G <= 1/2`, `s'` is a weighted mean of `s` and `x`. For `G > 1/2`, `|s| <= g X` gives
/// `|s'| <= (2 G - 1) g X + 2 G X = g X`. So a sweep that stays at or below a quarter of the
/// sample rate (`g <= 1`) never gives a lowpass output above the input's peak, and the other
/// responses are within `(|m0| + |m1|) X`. The direct form [`FirstOrder`] has no such bound: its
/// state is scaled by the coefficient that wrote it, so a jump of the coefficient rescales it.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{FirstOrderState, TptFirstOrder, TptFirstOrderState};
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let mut state = TptFirstOrderState::default();
/// // A new cutoff at every frame.
/// let out: Vec<f64> = (1..200)
///     .map(|n| {
///         let cutoff = Hz::new(if n % 2 == 0 { 20.0 } else { 12_000.0 });
///         let lowpass = TptFirstOrder::<f64>::lowpass(cutoff, rate).unwrap();
///         lowpass.tick(&mut state, 1.0)
///     })
///     .collect();
/// assert!(out.iter().all(|y| (0.0..=1.0).contains(y)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TptFirstOrder<F> {
    /// The integrator's `G = g / (1 + g)`.
    gain: F,
    m0: F,
    m1: F,
}

/// The integrator state of a [`TptFirstOrder`] for one channel. `Default` is the zero state: the
/// filter has seen only zeros.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TptFirstOrderState<F>(F);

impl<F: Real> Default for TptFirstOrderState<F> {
    fn default() -> Self {
        Self(F::ZERO)
    }
}

impl<F: Real> TptFirstOrderState<F> {
    /// Returns the integrator's state.
    #[must_use]
    pub fn get(&self) -> F {
        self.0
    }
}

impl<F: Real> TptFirstOrder<F> {
    /// The section that passes its input unchanged.
    pub const IDENTITY: Self = Self {
        gain: F::ZERO,
        m0: F::ONE,
        m1: F::ZERO,
    };

    /// The section of the integrator gain `g` and the mix.
    fn solved(g: f64, m0: f64, m1: f64) -> Self {
        Self {
            gain: F::from_design(g / (1.0 + g)),
            m0: F::from_design(m0),
            m1: F::from_design(m1),
        }
    }

    /// The lowpass of corner `cutoff`, as [`FirstOrder::lowpass`].
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff that is not above 0 Hz and below the Nyquist
    /// frequency.
    pub fn lowpass(cutoff: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        Ok(Self::solved(prewarp(cutoff, rate)?, 0.0, 1.0))
    }

    /// The highpass of corner `cutoff`, the input less the lowpass, as [`FirstOrder::highpass`].
    ///
    /// # Errors
    ///
    /// The errors of [`lowpass`](Self::lowpass).
    pub fn highpass(cutoff: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        Ok(Self::solved(prewarp(cutoff, rate)?, 1.0, -1.0))
    }

    /// The allpass of break frequency `break_frequency`, twice the lowpass less the input, as
    /// [`FirstOrder::allpass`].
    ///
    /// # Errors
    ///
    /// The errors of [`lowpass`](Self::lowpass).
    pub fn allpass(break_frequency: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        Ok(Self::solved(prewarp(break_frequency, rate)?, -1.0, 2.0))
    }

    /// The low shelf of `gain` below `cutoff`, as [`FirstOrder::low_shelf`].
    ///
    /// # Errors
    ///
    /// The errors of [`FirstOrder::low_shelf`].
    pub fn low_shelf(cutoff: Hz, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(cutoff, rate)?;
        let a = half_gain(gain)?;
        Ok(Self::solved(g / a, 1.0, a * a - 1.0))
    }

    /// The high shelf of `gain` above `cutoff`, as [`FirstOrder::high_shelf`].
    ///
    /// # Errors
    ///
    /// The errors of [`FirstOrder::low_shelf`].
    pub fn high_shelf(cutoff: Hz, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(cutoff, rate)?;
        let a = half_gain(gain)?;
        Ok(Self::solved(g * a, a * a, 1.0 - a * a))
    }

    /// Runs one frame and returns the output.
    ///
    /// A state under [`negligible()`] is set to 0, so a ring ends at exactly 0 under
    /// flush-to-zero.
    #[inline]
    pub fn tick(&self, state: &mut TptFirstOrderState<F>, x: F) -> F {
        let v = self.gain * (x - state.0);
        let lowpass = v + state.0;
        let next = lowpass + v;
        state.0 = if next.abs() < negligible::<F>() {
            F::ZERO
        } else {
            next
        };
        self.m0 * x + self.m1 * lowpass
    }

    /// The bound of the impulse response: see [`Decay`].
    #[must_use]
    pub fn decay(&self) -> Decay {
        let direct = FirstOrder::from(*self);
        Decay::first_order(direct.b0.into(), direct.b1.into(), direct.a1.into())
    }

    /// `H(e^jw)` at `frequency`.
    #[must_use]
    pub fn response(&self, frequency: Hz, rate: SampleRate) -> Complex64 {
        FirstOrder::from(*self).response(frequency, rate)
    }
}

impl<F: Real> From<TptFirstOrder<F>> for FirstOrder<F> {
    /// The direct form of the same transfer function, for a coefficient that holds still.
    fn from(section: TptFirstOrder<F>) -> Self {
        // `H(z) = m0 + m1 G (1 + z^-1) / (1 - (1 - 2 G) z^-1)`.
        let pole = F::ONE - section.gain - section.gain;
        let low = section.m1 * section.gain;
        Self {
            b0: section.m0 + low,
            b1: low - section.m0 * pole,
            a1: -pole,
        }
    }
}

impl<F: Real> Lerp for TptFirstOrder<F> {
    /// `G` and the mix blended linearly.
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            gain: lerp_step(self.gain, to.gain, k, n),
            m0: lerp_step(self.m0, to.m0, k, n),
            m1: lerp_step(self.m1, to.m1, k, n),
        }
    }

    /// The sum of the changes of the coefficients.
    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.gain, to.gain)
            + step_distance(self.m0, to.m0)
            + step_distance(self.m1, to.m1)
    }
}

impl<F: Real> TptFirstOrder<F> {
    /// The bound of what the section gives from `state` with no input.
    fn zero_input(&self, state: &TptFirstOrderState<F>) -> Decay {
        let mut state = *state;
        let y = self.tick(&mut state, F::ZERO).into();
        Decay::zero_input(
            &[Complex64::new(-FirstOrder::from(*self).a1.into(), 0.0)],
            &[y],
        )
    }
}

impl<F: Real> Section for TptFirstOrder<F> {
    type Sample = F;
    type State = TptFirstOrderState<F>;
    const IDENTITY: Self = Self::IDENTITY;

    #[inline]
    fn tick(&self, state: &mut Self::State, x: F) -> F {
        TptFirstOrder::tick(self, state, x)
    }

    fn is_finite(state: &Self::State) -> bool {
        state.0.is_finite()
    }

    fn tail(&self, floor: Db) -> Tail {
        self.decay().tail(floor)
    }

    fn radius(&self) -> f64 {
        FirstOrder::from(*self).spectral_radius()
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
