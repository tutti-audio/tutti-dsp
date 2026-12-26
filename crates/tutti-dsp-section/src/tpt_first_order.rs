use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_units::{Db, Hz, Real, SampleRate, Tail};

use crate::design::{DesignError, half_gain, prewarp};
use crate::{Decay, FirstOrder, Section, negligible};

/// A gentle filter whose cutoff may change at every sample without blowing up.
///
/// It has the same low-pass, high-pass, all-pass and shelf responses as [`FirstOrder`], built
/// differently inside. Take [`FirstOrder`] when the cutoff holds still.
///
/// # Examples
///
/// A new cutoff at every sample stays well behaved:
///
/// ```
/// use tutti_dsp_section::{TptFirstOrder, TptFirstOrderState};
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let mut state = TptFirstOrderState::default();
/// for n in 0..200 {
///     let cutoff = if n % 2 == 0 { 20.0 } else { 12_000.0 };
///     let lowpass = TptFirstOrder::<f64>::lowpass(Hz::new(cutoff), rate)?;
///     let y = lowpass.tick(&mut state, 1.0);
///     // Never above the input.
///     assert!((0.0..=1.0).contains(&y));
/// }
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
///
/// # How loud it can get
///
/// Take an input of peak `X`, and let `g = tan(pi cutoff / rate)` be the largest value the sweep
/// reaches. The low-pass output of a filter that started silent stays within `max(1, g) X`.
///
/// So a sweep that stays at or below a quarter of the sample rate never exceeds the input's peak.
/// The other responses stay within `(|m0| + |m1|) X`, the sum of their mix weights.
///
/// With no input, the state shrinks at every sample, whatever the cutoff was the sample before.
///
/// A [`FirstOrder`] has no such bound: its state is scaled by the coefficient that wrote it, so a
/// jump of the coefficient rescales it.
///
/// # Algorithm
///
/// One trapezoidal integrator and a mix of the input with its low-pass output (Zavalishin, *The Art
/// of VA Filter Design*, sections 3.6 to 3.10). With `g = tan(pi fc / fs)`, `G = g / (1 + g)` and
/// the state `s`:
///
/// ```text
/// v  = G (x - s)
/// lp = v + s
/// s' = lp + v
/// y  = m0 x + m1 lp
/// ```
// Why the bound holds: for `G <= 1/2`, `s'` is a weighted mean of `s` and `x`. For `G > 1/2`,
// `|s| <= g X` gives `|s'| <= (2 G - 1) g X + 2 G X = g X`. Every design has `0 < G < 1`, so
// `|1 - 2 G| < 1`, and a blend of two designs keeps `G` in that range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TptFirstOrder<F> {
    /// The integrator's `G = g / (1 + g)`.
    gain: F,
    m0: F,
    m1: F,
}

/// What a [`TptFirstOrder`] remembers for one channel.
///
/// The default is silence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TptFirstOrderState<F>(F);

impl<F: Real> Default for TptFirstOrderState<F> {
    fn default() -> Self {
        Self(F::ZERO)
    }
}

impl<F: Real> TptFirstOrderState<F> {
    /// Returns the stored value.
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

    /// Creates a low-pass, as [`FirstOrder::lowpass`].
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] unless `cutoff` is above 0 Hz and below *Nyquist*, half the
    /// sample rate.
    ///
    /// See [`TptFirstOrder`] for an example.
    pub fn lowpass(cutoff: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        Ok(Self::solved(prewarp(cutoff, rate)?, 0.0, 1.0))
    }

    /// Creates a high-pass, as [`FirstOrder::highpass`].
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass).
    ///
    /// See [`FirstOrder::highpass`] for an example of the response.
    pub fn highpass(cutoff: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        Ok(Self::solved(prewarp(cutoff, rate)?, 1.0, -1.0))
    }

    /// Creates an all-pass, as [`FirstOrder::allpass`].
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass).
    ///
    /// See [`FirstOrder::allpass`] for an example of the response.
    pub fn allpass(break_frequency: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        Ok(Self::solved(prewarp(break_frequency, rate)?, -1.0, 2.0))
    }

    /// Creates a low shelf, as [`FirstOrder::low_shelf`].
    ///
    /// # Errors
    ///
    /// As for [`FirstOrder::low_shelf`].
    ///
    /// See [`FirstOrder::low_shelf`] for an example of the response.
    pub fn low_shelf(cutoff: Hz, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(cutoff, rate)?;
        let a = half_gain(gain)?;
        Ok(Self::solved(g / a, 1.0, a * a - 1.0))
    }

    /// Creates a high shelf, as [`FirstOrder::high_shelf`].
    ///
    /// # Errors
    ///
    /// As for [`FirstOrder::low_shelf`].
    ///
    /// See [`FirstOrder::low_shelf`] for an example of both shelves.
    pub fn high_shelf(cutoff: Hz, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(cutoff, rate)?;
        let a = half_gain(gain)?;
        Ok(Self::solved(g * a, a * a, 1.0 - a * a))
    }

    /// Filters one sample and returns the output.
    ///
    /// A stored value under [`negligible()`] is set to zero, so a fading filter ends at exactly
    /// zero.
    ///
    /// See [`TptFirstOrder`] for an example.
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

    /// Returns a bound on how the response to a click dies away: see [`Decay`].
    #[must_use]
    pub fn decay(&self) -> Decay {
        let direct = FirstOrder::from(*self);
        Decay::first_order(direct.b0.into(), direct.b1.into(), direct.a1.into())
    }

    /// Returns the gain and phase at `frequency`, as the complex number `H(e^jw)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::TptFirstOrder;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let lowpass = TptFirstOrder::<f64>::lowpass(Hz::new(1_000.0), rate)?;
    /// let h = lowpass.response(Hz::new(1_000.0), rate);
    /// assert!((h.re.hypot(h.im) - 0.5f64.sqrt()).abs() < 1e-12);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    #[must_use]
    pub fn response(&self, frequency: Hz, rate: SampleRate) -> Complex64 {
        FirstOrder::from(*self).response(frequency, rate)
    }
}

/// The same filter in the direct form, for a cutoff that holds still.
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

/// Blends `G` and the mix.
impl<F: Real> Lerp for TptFirstOrder<F> {
    /// Blends `G` and the mix.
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
