use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_units::{Db, Hz, Real, SampleRate, Tail};

use crate::Decay;
use crate::Section;
use crate::design::{DesignError, clamp_cutoff, half_gain, prewarp, unit_delay};

/// A gentle filter: low-pass, high-pass, all-pass, DC blocker and shelves.
///
/// A first-order section falls or rises 6 dB per octave, half as steeply as a
/// [`SecondOrder`](crate::SecondOrder). It has no `Q`.
///
/// # Examples
///
/// A low-pass passes a constant, and is 3 dB down at its cutoff:
///
/// ```
/// use tutti_dsp_section::FirstOrder;
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let lowpass = FirstOrder::<f64>::lowpass(Hz::new(1_000.0), rate)?;
/// let gain = |f: f64| {
///     let h = lowpass.response(Hz::new(f), rate);
///     h.re.hypot(h.im)
/// };
/// assert!((gain(0.0) - 1.0).abs() < 1e-12);
/// assert!((gain(1_000.0) - 0.5f64.sqrt()).abs() < 1e-12);
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
///
/// # Moving the cutoff
///
/// Do not redesign this type every few samples. Use [`TptFirstOrder`](crate::TptFirstOrder) there.
///
/// # Accuracy in `f32`
///
/// An `f32` filter loses accuracy as the cutoff gets low compared with the sample rate.
///
/// From 5 Hz up, the gain at 0 Hz is within 5e-4 of the design (0.005 dB) at 48 kHz, and within
/// 2.5e-3 (0.022 dB) at 192 kHz.
///
/// What a high-pass or DC blocker lets through at 0 Hz is under 5e-5 and 2e-4. Use
/// `FirstOrder<f64>` over `f64` audio if you need less.
///
/// # Algorithm
///
/// `H(z) = (b0 + b1 z^-1) / (1 + a1 z^-1)`, in transposed direct form II (Julius O. Smith,
/// *Introduction to Digital Filters*).
///
/// The designs are solved in `f64` and narrowed to `F` once. All but the DC blocker are the
/// bilinear transform of an analog filter, adjusted so the cutoff lands exactly (Zavalishin,
/// sections 3.6 to 3.8).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirstOrder<F> {
    /// The coefficient of the current input.
    pub b0: F,
    /// The coefficient of the input one sample back.
    pub b1: F,
    /// The feedback coefficient of the output one sample back.
    pub a1: F,
}

/// What a [`FirstOrder`] remembers for one channel.
///
/// The default is silence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirstOrderState<F>(F);

impl<F: Real> Default for FirstOrderState<F> {
    fn default() -> Self {
        Self(F::ZERO)
    }
}

impl<F: Real> FirstOrderState<F> {
    /// Returns the stored value `s`. The next output for input `x` is `b0 * x + s`.
    #[must_use]
    pub fn get(&self) -> F {
        self.0
    }
}

impl<F: Real> FirstOrder<F> {
    /// The section that passes its input unchanged.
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

    /// Filters one sample: `y = b0 x + s`, then `s = b1 x - a1 y`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{FirstOrder, FirstOrderState};
    ///
    /// let half = FirstOrder { b0: 0.5, b1: 0.5, a1: 0.0 };
    /// let mut state = FirstOrderState::default();
    /// // The average of each sample and the one before.
    /// assert_eq!(half.tick(&mut state, 1.0), 0.5);
    /// assert_eq!(half.tick(&mut state, 1.0), 1.0);
    /// ```
    #[inline]
    pub fn tick(&self, state: &mut FirstOrderState<F>, x: F) -> F {
        let y = self.b0 * x + state.0;
        state.0 = self.b1 * x - self.a1 * y;
        y
    }

    /// Creates a low-pass: it makes a sound darker.
    ///
    /// The gain is 1 at 0 Hz, 0.707 (-3 dB) at the cutoff and 0 at *Nyquist*, half the sample rate.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] unless `cutoff` is above 0 Hz and below Nyquist.
    ///
    /// See [`FirstOrder`] for an example.
    pub fn lowpass(cutoff: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(cutoff, rate)?;
        let b0 = g / (1.0 + g);
        Ok(Self::solved(b0, b0, (g - 1.0) / (1.0 + g)))
    }

    /// Creates a high-pass: it makes a sound thinner by removing the lows.
    ///
    /// The gain is 0 at 0 Hz, 0.707 (-3 dB) at the cutoff and 1 at Nyquist.
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::FirstOrder;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let filter = FirstOrder::<f64>::highpass(Hz::new(1_000.0), rate)?;
    /// let h = filter.response(Hz::new(0.0), rate);
    /// assert!(h.re.hypot(h.im) < 1e-12);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    pub fn highpass(cutoff: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(cutoff, rate)?;
        let b0 = 1.0 / (1.0 + g);
        Ok(Self::solved(b0, -b0, (g - 1.0) / (1.0 + g)))
    }

    /// Creates an all-pass: every frequency keeps its level, and only the phase changes.
    ///
    /// The output is a quarter cycle behind at `break_frequency` and half a cycle behind at
    /// Nyquist.
    ///
    /// For an all-pass whose frequency sweeps, take
    /// [`OrthogonalAllPass`](crate::OrthogonalAllPass).
    ///
    /// # Errors
    ///
    /// As for [`lowpass`](Self::lowpass), for `break_frequency`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::FirstOrder;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let filter = FirstOrder::<f64>::allpass(Hz::new(1_000.0), rate)?;
    /// // A quarter cycle behind, at full level.
    /// let h = filter.response(Hz::new(1_000.0), rate);
    /// assert!(h.re.abs() < 1e-12 && (h.im + 1.0).abs() < 1e-12);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    pub fn allpass(break_frequency: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        let g = prewarp(break_frequency, rate)?;
        let c = (g - 1.0) / (g + 1.0);
        Ok(Self::solved(c, 1.0, c))
    }

    /// Creates a DC blocker: a high-pass that removes a constant offset from a signal.
    ///
    /// A constant input fades with the time constant `1 / (2 pi corner)`. At `corner` the gain is
    /// close to 0.707 when the corner is far below the sample rate.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] unless `corner` is above 0 Hz and below Nyquist.
    ///
    /// # Algorithm
    ///
    /// `H(z) = (1 - z^-1) / (1 - R z^-1)` with `R = exp(-2 pi corner / rate)`. The gain at Nyquist
    /// is `2 / (1 + R)`.
    ///
    /// `R` is stored in `F`. For a corner of a few hertz at a high rate in `f32`, the rounding of
    /// `R` moves the corner.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{FirstOrder, FirstOrderState};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let blocker = FirstOrder::<f64>::dc_blocker(Hz::new(20.0), SampleRate::HZ_48000)?;
    /// let mut state = FirstOrderState::default();
    /// // A constant offset jumps through at first and then fades away.
    /// let out: Vec<f64> = (0..48_000).map(|_| blocker.tick(&mut state, 1.0)).collect();
    /// assert_eq!(out[0], 1.0);
    /// assert!(out[47_999].abs() < 1e-9);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    pub fn dc_blocker(corner: Hz, rate: SampleRate) -> Result<Self, DesignError> {
        prewarp(corner, rate)?;
        let pole = <f64 as Real>::exp(-corner.to_radians_per_frame(rate).get());
        Ok(Self::solved(1.0, -1.0, -pole))
    }

    /// As [`dc_blocker`](Self::dc_blocker), but never fails: `corner` is moved into range.
    ///
    /// The range is [`cutoff_range`](crate::cutoff_range), and NaN gives its lower edge.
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
    ///     FirstOrder::<f64>::dc_blocker(top, rate)?,
    /// );
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    #[must_use]
    pub fn dc_blocker_clamped(corner: Hz, rate: SampleRate) -> Self {
        let corner = clamp_cutoff(corner, rate);
        let pole = <f64 as Real>::exp(-corner.to_radians_per_frame(rate).get());
        Self::solved(1.0, -1.0, -pole)
    }

    /// Creates a gentle bass control: it boosts or cuts everything below `cutoff` by `gain`.
    ///
    /// The gain is `gain` at 0 Hz, 1 at Nyquist, and half of `gain` in decibels at the cutoff.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] as for [`lowpass`](Self::lowpass), and [`DesignError::Gain`]
    /// if `gain` is not finite or is beyond [`MAX_GAIN`](crate::MAX_GAIN) either way.
    ///
    /// # Algorithm
    ///
    /// The analog prototype is `(s + A w) / (s + w / A)` with `A = 10^(gain / 40)`, the shelf of
    /// Zavalishin, section 10.2. The first-order shelf of Smith, "Low and High Shelf Filters", puts
    /// its transition at the pole instead.
    ///
    /// # Examples
    ///
    /// A fuller bass, and a brighter treble with [`high_shelf`](Self::high_shelf):
    ///
    /// ```
    /// use tutti_dsp_section::FirstOrder;
    /// use tutti_units::{Db, Hz, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let bass = FirstOrder::<f64>::low_shelf(Hz::new(200.0), Db::new(6.0), rate)?;
    /// let treble = FirstOrder::<f64>::high_shelf(Hz::new(4_000.0), Db::new(6.0), rate)?;
    /// let six_db = 10f64.powf(6.0 / 20.0);
    /// // The bass shelf lifts 0 Hz; the treble shelf lifts Nyquist.
    /// assert!((bass.response(Hz::new(0.0), rate).re - six_db).abs() < 1e-9);
    /// assert!((treble.response(Hz::new(24_000.0), rate).re - six_db).abs() < 1e-9);
    /// assert!((treble.response(Hz::new(0.0), rate).re - 1.0).abs() < 1e-9);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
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

    /// Creates a gentle treble control: it boosts or cuts everything above `cutoff` by `gain`.
    ///
    /// The gain is 1 at 0 Hz, `gain` at Nyquist, and half of `gain` in decibels at the cutoff.
    ///
    /// # Errors
    ///
    /// As for [`low_shelf`](Self::low_shelf).
    ///
    /// See [`low_shelf`](Self::low_shelf) for an example of both.
    pub fn high_shelf(cutoff: Hz, gain: Db, rate: SampleRate) -> Result<Self, DesignError> {
        let k = prewarp(cutoff, rate)?;
        let a = half_gain(gain)?;
        let d = k + 1.0 / a;
        Ok(Self::solved((k + a) / d, (k - a) / d, (k - 1.0 / a) / d))
    }

    /// Returns a bound on how the response to a click dies away: see [`Decay`].
    ///
    /// See [`Decay`] for an example.
    #[must_use]
    pub fn decay(&self) -> Decay {
        Decay::first_order(self.b0.into(), self.b1.into(), self.a1.into())
    }

    /// Returns the pole, `-a1`.
    #[must_use]
    pub fn pole(&self) -> F {
        -self.a1
    }

    /// Returns the magnitude of the pole. The filter is stable below 1.
    #[must_use]
    pub fn spectral_radius(&self) -> f64 {
        let a1: f64 = self.a1.into();
        a1.abs()
    }

    /// Returns the gain and phase of the filter at `frequency`, as the complex number `H(e^jw)`.
    ///
    /// See [`FirstOrder`] for an example.
    #[must_use]
    pub fn response(&self, frequency: Hz, rate: SampleRate) -> Complex64 {
        let z1 = unit_delay(frequency, rate);
        let [b0, b1, a1]: [f64; 3] = [self.b0.into(), self.b1.into(), self.a1.into()];
        (b0 + b1 * z1) / (1.0 + a1 * z1)
    }
}

/// Blends each coefficient. A blend of two stable designs is stable while it holds still.
impl<F: Real> Lerp for FirstOrder<F> {
    /// Blends each coefficient.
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
