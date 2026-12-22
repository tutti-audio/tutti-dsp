use crate::negligible;
use tutti_units::{Hz, Real, SampleRate, Seconds};

/// A value being smoothed by a [`OnePole`], together with the rounding error left over from earlier
/// steps.
///
/// When a step is smaller than half a unit in the last place of the value (a coefficient below
/// `2^-24` of the remaining distance in `f32`), `s + c (t - s)` leaves `s` unchanged and the value
/// would stop moving. A `OnePoleState` keeps the lost remainder and adds it to the next step, as Kahan
/// summation does, so the value follows the ideal one-pole to within the rounding of the value
/// itself at any time constant.
///
/// A target that is not finite (NaN or an infinity) is ignored by [`OnePole::step`], so the value
/// keeps the last finite one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OnePoleState<F> {
    value: F,
    compensation: F,
}

impl<F: Real> OnePoleState<F> {
    /// A value at 0 with no remainder.
    pub const ZERO: Self = Self::new(F::ZERO);

    /// A value at `value` with no remainder.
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

/// A one-pole smoother: each step moves a value a fixed fraction `c` of the way to a target,
/// `y += c (x - y)`. The step acts on a [`OnePoleState`].
///
/// A pole is stored as `c` when `c` is at most one half ([`Coefficient`](Self::Coefficient)), and
/// as `r = 1 - c`, the fraction of the distance that is left ([`Decay`](Self::Decay)), when `c` is
/// larger. For a short time constant `1 - c` computed afterwards would lose precision, and for a
/// long one `c` itself is the precise number.
///
/// A small `c` is applied as `s + (c (t - s) + remainder)`: the correction and the remainder of
/// earlier steps are summed first and added to the value once, and what that addition rounds away
/// is kept for the next step. A `Decay` is applied as `t + r (s - t)`, which has no small term to
/// lose.
///
/// The variants are two ways to store the same pole: [`Coefficient`](Self::Coefficient) holds
/// `c`, and [`Decay`](Self::Decay) holds `r = 1 - c`, which for a time constant `tau` is
/// `exp(-1 / (tau * rate))`.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{OnePole, OnePoleState};
/// use tutti_units::{SampleRate, Seconds};
///
/// // A time constant of 0.1 s at 100 Hz is ten frames.
/// let rate = SampleRate::new(100.0).unwrap();
/// let pole = OnePole::<f64>::from_time_constant(Some(Seconds::new(0.1)), rate);
/// let mut state = OnePoleState::ZERO;
/// let mut y = 0.0;
/// for _ in 0..10 {
///     y = pole.step(&mut state, 1.0);
/// }
/// // After one time constant the value has covered `1 - 1/e` of the way.
/// assert!((y - (1.0 - (-1.0f64).exp())).abs() < 1e-12);
/// ```
///
/// # Serde
///
/// With the `serde` feature a pole saves as its variant and value, and is read back refusing a value
/// that is not finite or is outside the variant's range (`0..=1/2` for a coefficient, and for a
/// decay): a smoother that no constructor returns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OnePole<F> {
    /// `c`, the fraction of the remaining distance one step covers, at most one half.
    Coefficient(F),
    /// `r`, the fraction of the remaining distance one step leaves, under one half.
    Decay(F),
}

impl<F: Real> OnePole<F> {
    /// A pole that never moves the value: every step leaves it where it is (`c = 0`). A time
    /// constant of `None`, no limit, gives this pole.
    pub const HOLD: Self = Self::Coefficient(F::ZERO);

    /// A pole that moves the value to the target in one step (`c = 1`). A time constant of zero
    /// gives this pole.
    pub const INSTANT: Self = Self::Decay(F::ZERO);

    /// Returns the pole of a smoother with time constant `tau`, stepped once per frame at `rate`.
    /// After `tau` seconds the value has covered `1 - 1/e` (about 63%) of the distance to a
    /// constant target.
    ///
    /// A `tau` that is zero, negative or NaN gives [`INSTANT`](Self::INSTANT); a `tau` of `None`, a
    /// time constant with no limit, gives [`HOLD`](Self::HOLD).
    ///
    /// The coefficient is computed as `-expm1(-1 / (tau * rate))`, so a time constant of minutes
    /// keeps its relative precision where `1 - exp(..)` would lose it.
    #[must_use]
    pub fn from_time_constant(tau: Option<Seconds>, rate: SampleRate) -> Self {
        tau.map_or(Self::HOLD, |tau| Self::from_frames(tau.get() * rate.get()))
    }

    /// Returns the pole of a smoother with time constant `tau` that is stepped every `step`
    /// seconds, rather than once per frame: a meter that updates once per video frame, say.
    ///
    /// A `tau` that is zero, negative or NaN gives [`INSTANT`](Self::INSTANT); a `tau` of `None`, no
    /// limit, gives [`HOLD`](Self::HOLD). A `step` that is zero, negative or NaN, with a positive
    /// `tau`, gives [`HOLD`](Self::HOLD).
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

    /// Returns the pole of the one-pole low-pass filter whose corner is `cutoff`, stepped once per
    /// frame at `rate`. Its time constant is `1 / (2 pi fc)`: the decay is `exp(-2 pi fc / fs)`.
    ///
    /// A cutoff that is zero, negative or NaN gives [`HOLD`](Self::HOLD). The pole is meant for a
    /// cutoff up to Nyquist.
    #[must_use]
    pub fn from_cutoff(cutoff: Hz, rate: SampleRate) -> Self {
        let x = cutoff.to_radians_per_frame(rate).get();
        if x > 0.0 {
            Self::from_exponent(x)
        } else {
            Self::HOLD
        }
    }

    /// Returns the pole that covers the fraction `c` of the remaining distance each step, for a
    /// coefficient you have already computed. `c` should be in `0..=1`: 0 never moves and 1 jumps
    /// to the target. Values outside that range are not checked, and a `c` outside it is not a
    /// smoother: the step no longer stays between the value and the target.
    ///
    /// Prefer the constructors from a time constant or a cutoff: for `c` near 1, `1 - c` has
    /// already lost precision here.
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

    /// Returns the coefficient `c`. For a pole stored as its decay this is `1 - r`, which has lost
    /// the precision that `r` kept.
    #[must_use]
    pub fn coefficient(self) -> F {
        match self {
            Self::Coefficient(c) => c,
            Self::Decay(r) => F::ONE - r,
        }
    }

    /// Returns the decay `r = 1 - c`: the fraction of the remaining distance a step leaves. For a
    /// pole stored as its coefficient this is `1 - c`, which has lost the precision that `c`
    /// kept.
    #[must_use]
    pub fn decay(self) -> F {
        match self {
            Self::Coefficient(c) => F::ONE - c,
            Self::Decay(r) => r,
        }
    }

    /// Moves `state` one step toward `target` and returns the new value.
    ///
    /// A `target` that is NaN or infinite is ignored: the value stays where it was, so it keeps
    /// the last finite value. A target that is not finite would otherwise make the value, and every
    /// step after it, NaN or infinite.
    ///
    /// A value and a target both under [`negligible()`] end the move: the value is the target, so a
    /// smoother whose target is 0 ends at exactly 0 under flush-to-zero, where its steps would stop
    /// at `MIN_POSITIVE / c`.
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
