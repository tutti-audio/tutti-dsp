use crate::negligible;
use tutti_units::{Hz, Real, SampleRate, Seconds};

/// The value a [`OnePole`] is smoothing.
///
/// It also keeps the small remainder that each step rounds away. Without it, a very slow smoother
/// in `f32` would stop moving.
///
/// This is Kahan summation. It matters when a step covers less than `2^-24` of the distance, and
/// keeps the value on the ideal curve at any time constant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OnePoleState<F> {
    value: F,
    compensation: F,
}

impl<F: Real> OnePoleState<F> {
    /// A value at 0.
    pub const ZERO: Self = Self::new(F::ZERO);

    /// Creates a state at `value`.
    ///
    /// See [`OnePole::step`] for an example.
    #[must_use]
    pub const fn new(value: F) -> Self {
        Self {
            value,
            compensation: F::ZERO,
        }
    }

    /// Returns the value.
    #[inline]
    #[must_use]
    pub fn get(&self) -> F {
        self.value
    }
}

impl<F: Real> Default for OnePoleState<F> {
    /// A value at 0 with no remainder: [`ZERO`](Self::ZERO).
    fn default() -> Self {
        Self::ZERO
    }
}

/// A smoother that moves a value a fixed fraction of the way to a target at each step.
///
/// Use it so that a volume knob or other control does not jump: `y += c (x - y)`. It never
/// overshoots. It is also the simplest low-pass.
///
/// It is not a [`FirstOrder`](crate::FirstOrder): that type, built from the same pole, loses
/// accuracy at long time constants. In `f32` at 60 s and 48 kHz its gain for a constant is 0.973.
///
/// # Examples
///
/// A *time constant* is the time to cover about 63 % of the way:
///
/// ```
/// use tutti_dsp_section::{OnePole, OnePoleState};
/// use tutti_units::{SampleRate, Seconds};
///
/// // 0.1 s at 100 steps a second is ten steps.
/// let rate = SampleRate::new(100.0).unwrap();
/// let pole = OnePole::<f64>::from_time_constant(Some(Seconds::new(0.1)), rate);
/// let mut state = OnePoleState::ZERO;
/// let mut y = 0.0;
/// for _ in 0..10 {
///     y = pole.step(&mut state, 1.0);
/// }
/// assert!((y - (1.0 - (-1.0f64).exp())).abs() < 1e-12);
/// ```
///
/// # Serde
///
/// With the `serde` feature a pole saves as its variant and value. Loading refuses a value that is
/// not finite or is outside `0..=1/2`, which no constructor returns.
///
/// # Which variant holds what
///
/// [`Coefficient`](Self::Coefficient) holds `c` when `c` is at most one half.
/// [`Decay`](Self::Decay) holds `r = 1 - c` when `c` is larger.
///
/// Each keeps the number that is precise in that case. For a time constant `tau`,
/// `r = exp(-1 / (tau * rate))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OnePole<F> {
    /// `c`, the fraction of the remaining distance one step covers, at most one half.
    Coefficient(F),
    /// `r`, the fraction of the remaining distance one step leaves, under one half.
    Decay(F),
}

impl<F: Real> OnePole<F> {
    /// A pole that never moves the value. A time constant with no limit gives this.
    pub const HOLD: Self = Self::Coefficient(F::ZERO);

    /// A pole that reaches the target in one step. A time constant of zero gives this.
    pub const INSTANT: Self = Self::Decay(F::ZERO);

    /// Returns the smoother with time constant `tau`, stepped once per sample at `rate`.
    ///
    /// After `tau` the value has covered about 63 % (`1 - 1/e`) of the way to a constant target.
    ///
    /// A `tau` of `None`, meaning no limit, gives [`HOLD`](Self::HOLD). A `tau` that is zero,
    /// negative or NaN gives [`INSTANT`](Self::INSTANT). Time constants of minutes keep their
    /// precision.
    ///
    /// See [`OnePole`] for an example.
    #[must_use]
    pub fn from_time_constant(tau: Option<Seconds>, rate: SampleRate) -> Self {
        tau.map_or(Self::HOLD, |tau| Self::from_frames(tau.get() * rate.get()))
    }

    /// As [`from_time_constant`](Self::from_time_constant), for a smoother stepped every `step`
    /// seconds.
    ///
    /// Use it when you step less often than once per sample, such as a meter redrawn once per video
    /// frame.
    ///
    /// A `step` that is zero, negative or NaN, with a positive `tau`, gives [`HOLD`](Self::HOLD).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::OnePole;
    /// use tutti_units::Seconds;
    ///
    /// // A step as long as the time constant leaves 1/e of the way.
    /// let pole = OnePole::<f64>::from_time_constant_over(Some(Seconds::new(0.5)), Seconds::new(0.5));
    /// assert!((pole.decay() - (-1.0f64).exp()).abs() < 1e-12);
    /// ```
    #[must_use]
    pub fn from_time_constant_over(tau: Option<Seconds>, step: Seconds) -> Self {
        let Some(tau) = tau else {
            return Self::HOLD;
        };
        if tau.get() > 0.0 {
            if step.get() > 0.0 {
                Self::from_frames(tau.get() / step.get())
            } else {
                Self::HOLD
            }
        } else {
            Self::INSTANT
        }
    }

    /// Returns the one-pole low-pass with its corner at `cutoff`, stepped once per sample.
    ///
    /// The decay is `exp(-2 pi cutoff / rate)`. A `cutoff` that is zero, negative or NaN gives
    /// [`HOLD`](Self::HOLD). It is meant for a cutoff up to half the sample rate.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::OnePole;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let pole = OnePole::<f64>::from_cutoff(Hz::new(1_000.0), SampleRate::HZ_48000);
    /// let expected = (-2.0 * std::f64::consts::PI * 1_000.0 / 48_000.0).exp();
    /// assert!((pole.decay() - expected).abs() < 1e-12);
    /// ```
    #[must_use]
    pub fn from_cutoff(cutoff: Hz, rate: SampleRate) -> Self {
        let x = cutoff.to_radians_per_frame(rate).get();
        if x > 0.0 {
            Self::from_exponent(x)
        } else {
            Self::HOLD
        }
    }

    /// Returns the smoother that covers the fraction `c` of the way at each step.
    ///
    /// `c` should be in `0..=1`: 0 never moves and 1 jumps. It is not checked, and outside that
    /// range the value no longer stays between where it was and the target.
    ///
    /// For `c` near 1, `1 - c` has already lost precision. Prefer a time constant or a cutoff.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{OnePole, OnePoleState};
    ///
    /// let halfway = OnePole::from_coefficient(0.5);
    /// let mut state = OnePoleState::ZERO;
    /// assert_eq!(halfway.step(&mut state, 8.0_f64), 4.0);
    /// assert_eq!(halfway.step(&mut state, 8.0), 6.0);
    /// ```
    #[must_use]
    pub fn from_coefficient(c: f64) -> Self {
        if c > 0.5 {
            Self::Decay(F::from_design(1.0 - c))
        } else {
            Self::Coefficient(F::from_design(c))
        }
    }

    /// The pole of a decay over `n` frames, `exp(-1 / n)` a frame: zero for an `n` that is not
    /// above zero (or NaN). An `n` that is infinite is a hold, the limit of the exponent.
    fn from_frames(n: f64) -> Self {
        if n > 0.0 {
            Self::from_exponent(1.0 / n)
        } else {
            Self::INSTANT
        }
    }

    /// The pole `exp(-x)` a frame, for `x` from 0 up.
    fn from_exponent(x: f64) -> Self {
        let c = -<f64 as Real>::exp_m1(-x);
        if c > 0.5 {
            Self::Decay(F::from_design(<f64 as Real>::exp(-x)))
        } else {
            Self::Coefficient(F::from_design(c))
        }
    }

    /// Returns `c`.
    ///
    /// For a [`Decay`](Self::Decay) pole this is `1 - r`, which is less precise than `r`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::OnePole;
    ///
    /// let pole = OnePole::<f64>::from_coefficient(0.75);
    /// assert_eq!((pole.coefficient(), pole.decay()), (0.75, 0.25));
    /// ```
    #[must_use]
    pub fn coefficient(self) -> F {
        match self {
            Self::Coefficient(c) => c,
            Self::Decay(r) => F::ONE - r,
        }
    }

    /// Returns `r = 1 - c`, the fraction of the distance a step leaves.
    ///
    /// See [`coefficient`](Self::coefficient) for an example.
    #[must_use]
    pub fn decay(self) -> F {
        match self {
            Self::Coefficient(c) => F::ONE - c,
            Self::Decay(r) => r,
        }
    }

    /// Moves `state` one step toward `target` and returns the new value.
    ///
    /// A `target` that is NaN or infinite is ignored, and the value stays where it was.
    ///
    /// When value and target are both under [`negligible()`], the value becomes the target. So a
    /// smoother headed for 0 ends at exactly 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::{OnePole, OnePoleState};
    ///
    /// let mut state = OnePoleState::new(1.0_f64);
    /// assert_eq!(OnePole::INSTANT.step(&mut state, 3.0), 3.0);
    /// assert_eq!(OnePole::INSTANT.step(&mut state, f64::NAN), 3.0);
    /// ```
    #[inline]
    pub fn step(self, state: &mut OnePoleState<F>, target: F) -> F {
        if !target.is_finite() {
            return state.value;
        }
        match self {
            Self::Coefficient(c) => {
                let moved = c * (target - state.value) + state.compensation;
                let value = state.value + moved;
                state.compensation = moved - (value - state.value);
                state.value = value;
                // Under flush-to-zero a step under the smallest normal float is 0, so a value
                // nearing a target of 0 stops at `MIN_POSITIVE / c`: both under the level end it.
                let level = negligible::<F>();
                if value.abs() < level && target.abs() < level {
                    *state = OnePoleState::new(target);
                }
            }
            Self::Decay(r) => *state = OnePoleState::new(target + r * (state.value - target)),
        }
        state.value
    }
}

/// The saved form of a [`OnePole`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "OnePole")]
enum OnePoleForm<F> {
    Coefficient(F),
    Decay(F),
}

#[cfg(feature = "serde")]
impl<F: Real + serde::Serialize> serde::Serialize for OnePole<F> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Coefficient(c) => OnePoleForm::Coefficient(c),
            Self::Decay(r) => OnePoleForm::Decay(r),
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, F: Real + serde::Deserialize<'de>> serde::Deserialize<'de> for OnePole<F> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // Both stored values are in `0..=1/2`: a step that stays between the value and the target.
        let (pole, value) = match OnePoleForm::<F>::deserialize(deserializer)? {
            OnePoleForm::Coefficient(c) => (Self::Coefficient(c), c),
            OnePoleForm::Decay(r) => (Self::Decay(r), r),
        };
        let value: f64 = value.into();
        if (0.0..=0.5).contains(&value) {
            Ok(pole)
        } else {
            Err(serde::de::Error::custom(
                "a one-pole coefficient or decay is finite and from 0 to 1/2",
            ))
        }
    }
}

#[cfg(test)]
mod tests;
