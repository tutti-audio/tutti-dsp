use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_units::{Db, Hz, Real, SampleRate, Tail};

use crate::Decay;
use crate::Section;
use crate::design::{DesignError, clamp_cutoff, half_gain, prewarp, unit_delay};

/// The first-order section `H(z) = (b0 + b1 z^-1) / (1 + a1 z^-1)`, in transposed direct form II
/// (after Julius O. Smith, *Introduction to Digital Filters*), with a constructor for each
/// first-order response: the lowpass, highpass, allpass, DC blocker and shelves.
///
/// The coefficients are plain data: a response is a constructor, and every constructor returns
/// this type. A design is solved in `f64` and narrowed to `F` once. The lowpass, the highpass,
/// the allpass and the shelves are the bilinear transform of the analog prototype with its
/// corner prewarped to the cutoff (after Zavalishin, *The Art of VA Filter Design*, sections 3.6 to
/// 3.8), so the response passes through the analog prototype's gain at the cutoff exactly. The pole of a
/// design is `-a1` and is inside the unit circle for every design here, so every blend of two
/// designs ([`Lerp`]) is stable as a frozen filter. A section whose coefficients move every few
/// frames is not guaranteed stable in the direct form: a modulated filter uses
/// [`TptFirstOrder`](crate::TptFirstOrder), or [`SvfCoefficients`](crate::SvfCoefficients).
///
/// # Accuracy in `f32`
///
/// The error of an `f32` section grows as `rate / frequency`, as its one pole nears `z = 1` (the
/// two poles of a second-order direct form make it grow as the square, so [`SecondOrder`](crate::SecondOrder)
/// computes in `f64`). From 5 Hz up, the
/// gain of a design at DC is within 5e-4 of its own (0.005 dB) at 48 kHz and within 2.5e-3 (0.022
/// dB) at 192 kHz, and what a highpass or a DC blocker lets through at DC is under 5e-5 and 2e-4.
/// A `FirstOrder<f64>` over `f64` audio is for an application that needs less.
///
/// # Examples
///
/// A lowpass at 1 kHz passes a constant and is 3 dB down at its cutoff:
///
/// ```
/// use tutti_dsp_section::FirstOrder;
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let lowpass = FirstOrder::<f64>::lowpass(Hz::new(1_000.0), rate).unwrap();
/// let gain = |f: f64| {
///     let h = lowpass.response(Hz::new(f), rate);
///     h.re.hypot(h.im)
/// };
/// let (at_dc, at_cutoff) = (gain(0.0), gain(1_000.0));
/// assert!((at_dc - 1.0).abs() < 1e-12);
/// assert!((at_cutoff - 0.5f64.sqrt()).abs() < 1e-12);
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirstOrder<F> {
    /// The numerator at `z^0`.
    pub b0: F,
    /// The numerator at `z^-1`.
    pub b1: F,
    /// The denominator at `z^-1`.
    pub a1: F,
}

/// The one stored value (state variable) of a [`FirstOrder`] section for one channel. `Default`
/// is the zero state: the filter has seen only zeros.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirstOrderState<F>(F);

impl<F: Real> Default for FirstOrderState<F> {
    fn default() -> Self {
        Self(F::ZERO)
    }
}

impl<F: Real> FirstOrderState<F> {
    /// Returns the stored value `s`; the next output for input `x` is `b0 * x + s`.
    #[must_use]
    pub fn get(&self) -> F {
        self.0
    }
}

impl<F: Real> FirstOrder<F> {
    /// The section that passes its input unchanged: `H(z) = 1`.
    pub const IDENTITY: Self = Self {
        b0: F::ONE,
        b1: F::ZERO,
        a1: F::ZERO,
    };

    /// The section of design values already solved in `f64`.
    fn solved(b0: f64, b1: f64, a1: f64) -> Self {
        Self {
            b0: F::from_design(b0),
            b1: F::from_design(b1),
            a1: F::from_design(a1),
        }
    }

    /// Runs one frame: `y = b0 x + s`, then `s = b1 x - a1 y`.
    #[inline]
    pub fn tick(&self, state: &mut FirstOrderState<F>, x: F) -> F {
        let y = self.b0 * x + state.0;
        state.0 = self.b1 * x - self.a1 * y;
        y
    }

    /// The lowpass of corner `cutoff`: `H(z) = g (1 + z^-1) / ((1 + g) + (g - 1) z^-1)` with `g =
    /// tan(pi fc / fs)`. Its gain is 1 at DC, 0 at Nyquist and `1 / sqrt 2` at the cutoff.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff that is not above 0 Hz and below the Nyquist
    /// frequency.
    pub fn lowpass(cutoff: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(cutoff, rate)?;
        let b0 = g / (1.0 + g);
        Ok(Self::solved(b0, b0, (g - 1.0) / (1.0 + g)))
    }

    /// The highpass of corner `cutoff`: `H(z) = (1 - z^-1) / ((1 + g) + (g - 1) z^-1)`. Its gain
    /// is 0 at DC, 1 at Nyquist and `1 / sqrt 2` at the cutoff.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] as for [`lowpass`](Self::lowpass).
    pub fn highpass(cutoff: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(cutoff, rate)?;
        let b0 = 1.0 / (1.0 + g);
        Ok(Self::solved(b0, -b0, (g - 1.0) / (1.0 + g)))
    }

    /// The allpass section `H(z) = (c + z^-1) / (1 + c z^-1)` whose phase is a quarter turn
    /// behind at `break_frequency`, with `c = (g - 1) / (g + 1)` and `g = tan(pi fb / fs)`. Its
    /// gain is 1 at every frequency; its phase is 0 at DC and a half turn behind at Nyquist.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a break frequency that is not above 0 Hz and below the
    /// Nyquist frequency.
    pub fn allpass(break_frequency: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(break_frequency, rate)?;
        let c = (g - 1.0) / (g + 1.0);
        Ok(Self::solved(c, 1.0, c))
    }

    /// The DC blocker `H(z) = (1 - z^-1) / (1 - R z^-1)`: a zero at DC and a pole at `R =
    /// exp(-2 pi fc / fs)` just inside the unit circle, so that a constant input decays as `R^n`
    /// with the time constant `1 / (2 pi fc)`. Its gain is 0 at DC and `2 / (1 + R)` at Nyquist,
    /// and close to `1 / sqrt 2` at `corner` for a corner far under the rate.
    ///
    /// The pole is stored in `F`: for a corner of a few hertz at a high rate in `f32`, `R` is
    /// within the rounding of 1 and the realized corner moves by that rounding.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a corner that is not above 0 Hz and below the Nyquist
    /// frequency.
    pub fn dc_blocker(corner: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        prewarp(corner, rate)?;
        let pole = <f64 as Real>::exp(-corner.to_radians_per_frame(rate).get());
        Ok(Self::solved(1.0, -1.0, -pole))
    }

    /// As [`dc_blocker`](Self::dc_blocker) with `corner` moved into [`cutoff_range`](crate::cutoff_range) (NaN gives the
    /// lower edge), so no corner is refused. Inside the range it is the filter `dc_blocker`
    /// designs, bit for bit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{FirstOrder, cutoff_range};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let top = *cutoff_range(rate).end();
    /// assert_eq!(
    ///     FirstOrder::<f64>::dc_blocker_clamped(Hz::new(1e9), rate),
    ///     FirstOrder::<f64>::dc_blocker(top, rate).unwrap(),
    /// );
    /// ```
    #[must_use]
    pub fn dc_blocker_clamped(corner: Hz, rate: SampleRate) -> Self {
        let corner = clamp_cutoff(corner, rate);
        let pole = <f64 as Real>::exp(-corner.to_radians_per_frame(rate).get());
        Self::solved(1.0, -1.0, -pole)
    }

    /// Creates a first-order low shelf: it boosts or cuts the frequencies below `cutoff` by `gain`
    /// and leaves those above it alone. The gain at the cutoff is half of `gain`, in decibels.
    ///
    /// The analog prototype is `(s + A w) / (s + w / A)` with `A = 10^(gain / 40)`, whose gain at
    /// the cutoff is `A`. Its gain is `A^2` at DC and 1 at Nyquist. This puts the cutoff in the
    /// middle of the slope, the shelf of Zavalishin, *The Art of VA Filter Design*, section 10.2
    /// (after); the first-order shelf of Smith, *Introduction to Digital Filters*, "Low and High
    /// Shelf Filters", puts its transition frequency at the pole instead.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] as for [`lowpass`](Self::lowpass), and [`DesignError::Gain`] for a
    /// gain that is not finite or is beyond [`MAX_GAIN`](crate::MAX_GAIN) either way.
    pub fn low_shelf(cutoff: Hz, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let k = prewarp(cutoff, rate)?;
        let a = half_gain(gain)?;
        let d = 1.0 + k / a;
        Ok(Self::solved(
            (1.0 + a * k) / d,
            (a * k - 1.0) / d,
            (k / a - 1.0) / d,
        ))
    }

    /// Creates a first-order high shelf: it leaves the frequencies below `cutoff` alone and
    /// boosts or cuts those above it by `gain`. The gain at the cutoff is half of `gain`, in
    /// decibels.
    ///
    /// The analog prototype is `(A s + w) / (s + A w)`, the low shelf mirrored. Its gain is 1 at
    /// DC, `A^2` at Nyquist and `A` at the cutoff.
    ///
    /// # Errors
    ///
    /// The errors of [`low_shelf`](Self::low_shelf).
    pub fn high_shelf(cutoff: Hz, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let k = prewarp(cutoff, rate)?;
        let a = half_gain(gain)?;
        let d = k + 1.0 / a;
        Ok(Self::solved((k + a) / d, (k - a) / d, (k - 1.0 / a) / d))
    }

    /// The bound of the impulse response, from the coefficients as the section runs them: see
    /// [`Decay`].
    #[must_use]
    pub fn decay(&self) -> Decay {
        Decay::first_order(self.b0.into(), self.b1.into(), self.a1.into())
    }

    /// The pole `-a1`, real.
    #[must_use]
    pub fn pole(&self) -> F {
        -self.a1
    }

    /// The modulus of the pole: the slowest decay per frame. The section is stable below 1.
    #[must_use]
    pub fn spectral_radius(&self) -> f64 {
        let a1: f64 = self.a1.into();
        a1.abs()
    }

    /// `H(e^jw)` at `frequency`, evaluated from the coefficients in `f64`.
    #[must_use]
    pub fn response(&self, frequency: Hz, rate: SampleRate) -> Complex64 {
        let z1 = unit_delay(frequency, rate);
        let [b0, b1, a1]: [f64; 3] = [self.b0.into(), self.b1.into(), self.a1.into()];
        (b0 + b1 * z1) / (1.0 + a1 * z1)
    }
}

impl<F: Real> Lerp for FirstOrder<F> {
    /// Each coefficient blended linearly. The poles of two stable sections are in `-1..1` and
    /// so is every point between them: every blend is stable as a frozen filter. A section whose
    /// coefficients move every few frames is not guaranteed stable in the direct form.
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            b0: lerp_step(self.b0, to.b0, k, n),
            b1: lerp_step(self.b1, to.b1, k, n),
            a1: lerp_step(self.a1, to.a1, k, n),
        }
    }

    /// The sum of the changes of the coefficients.
    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.b0, to.b0)
            + step_distance(self.b1, to.b1)
            + step_distance(self.a1, to.a1)
    }
}

impl<F: Real> FirstOrder<F> {
    /// The bound of what the section gives from `state` with no input.
    fn zero_input(&self, state: &FirstOrderState<F>) -> Decay {
        let mut state = *state;
        let y = self.tick(&mut state, F::ZERO).into();
        Decay::zero_input(&[Complex64::new(-self.a1.into(), 0.0)], &[y])
    }
}

impl<F: Real> Section for FirstOrder<F> {
    type Sample = F;
    const IDENTITY: Self = Self::IDENTITY;
    type State = FirstOrderState<F>;

    #[inline]
    fn tick(&self, state: &mut Self::State, x: F) -> F {
        FirstOrder::tick(self, state, x)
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
