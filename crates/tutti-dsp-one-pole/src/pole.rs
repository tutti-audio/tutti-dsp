//! [`Pole`], the coefficient of a one-pole step, and [`Smoothed`], the value it moves.

use tutti_units::Real;
use tutti_units::{SampleRate, Seconds};

/// A quantity a [`Pole`] smooths: its value, and the part of the last steps that the value's
/// rounding dropped.
///
/// A step lands on the value rounded to the float's ulp. When a step is smaller than half an ulp
/// of the value (a coefficient under `2^-24` of the gap, a time constant past a few million
/// frames) the plain recurrence `s + c (t - s)` adds nothing, and a smoother that should release
/// freezes. The dropped part is kept here and added to the next step, so the value follows the
/// one-pole to the rounding of the value itself however long the time constant: error feedback,
/// as in Kahan's compensated sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Smoothed<F> {
    value: F,
    dropped: F,
}

impl<F: Real> Smoothed<F> {
    /// At 0 with nothing dropped.
    pub const ZERO: Self = Self::at(F::ZERO);

    /// At `value` with nothing dropped.
    #[must_use]
    pub const fn at(value: F) -> Self {
        Self {
            value,
            dropped: F::ZERO,
        }
    }

    /// The value.
    #[inline]
    #[must_use]
    pub fn get(&self) -> F {
        self.value
    }
}

/// The coefficient of a one-pole step at the float `F`, stored in the form that keeps its
/// relative precision, and the step it makes on a [`Smoothed`]: `y += c (x - y)`.
///
/// A step closes the fraction `c` of the gap to the target. A small `c` (a long time constant) is
/// stored as it is and applied as `s + (c (t - s) + dropped)`: the correction and what earlier
/// steps dropped are summed first and added to the value once, and what that addition drops is
/// kept for the next step. A `c` over one half (a short time constant) is stored as its
/// complement `r`, the fraction of the gap the step leaves, designed directly from the time
/// constant, and applied as `t + r (s - t)`: `1 - c` would have rounded `r` away, where `r` itself
/// keeps full relative precision, and the step has no small term to drop. Both cross into `F`
/// once.
///
/// # Examples
///
/// ```
/// use tutti_dsp_one_pole::{Pole, Smoothed};
/// use tutti_units::{SampleRate, Seconds};
///
/// // A time constant of 0.1 s at 100 Hz: ten frames.
/// let rate = SampleRate::new(100.0).unwrap();
/// let pole = Pole::<f64>::of(Seconds::new(0.1), rate);
/// let mut state = Smoothed::ZERO;
/// let mut y = 0.0;
/// for _ in 0..10 {
///     y = pole.step(&mut state, 1.0);
/// }
/// // After one time constant, `1 - 1/e` of the way.
/// assert!((y - (1.0 - (-1.0f64).exp())).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pole<F> {
    /// `c`, the fraction of the gap one step closes, at most one half.
    Closes(F),
    /// `r`, the fraction of the gap one step leaves, under one half.
    Leaves(F),
}

impl<F: Real> Pole<F> {
    /// Holds: a step closes none of the gap, so a state stays where it is. What a bank that is
    /// not yet set starts with.
    pub const HOLD: Self = Self::Closes(F::ZERO);

    /// Instant: a step lands on the target.
    pub const INSTANT: Self = Self::Leaves(F::ZERO);

    /// The pole of a one-pole smoother with time constant `tau` stepped once per frame at `rate`:
    /// the coefficient [`Seconds::to_one_pole_coefficient`] up to one half, and over it the
    /// decay [`Seconds::to_one_pole_decay`], so the form kept is the one designed without
    /// cancelling.
    ///
    /// A time constant that is zero, negative or NaN is [`INSTANT`](Self::INSTANT) and an
    /// infinite one is [`HOLD`](Self::HOLD).
    #[must_use]
    pub fn of(tau: Seconds, rate: SampleRate) -> Self {
        let c = tau.to_one_pole_coefficient(rate);
        if c > 0.5 {
            Self::Leaves(F::from_design(tau.to_one_pole_decay(rate)))
        } else {
            Self::Closes(F::from_design(c))
        }
    }

    /// The pole that closes the fraction `c` of the gap each step, for a coefficient that is
    /// already designed (by [`Ballistics::to_coefficient_over`](tutti_units::Ballistics::to_coefficient_over)
    /// for a smoother stepped at an interval of time rather than once a frame). `c` is from 0
    /// (holds) to 1 (instant).
    ///
    /// A `c` over one half is stored as `1 - c`, which has already lost what a coefficient that
    /// close to 1 could not keep; [`of`](Self::of) designs that case without the loss.
    #[must_use]
    pub fn from_coefficient(c: f64) -> Self {
        if c > 0.5 {
            Self::Leaves(F::from_design(1.0 - c))
        } else {
            Self::Closes(F::from_design(c))
        }
    }

    /// One step of `state` toward `target`, per-sample values in `F`; returns the new value.
    #[inline]
    pub fn step(self, state: &mut Smoothed<F>, target: F) -> F {
        match self {
            Self::Closes(c) => {
                let moved = c * (target - state.value) + state.dropped;
                let value = state.value + moved;
                state.dropped = moved - (value - state.value);
                state.value = value;
            }
            Self::Leaves(r) => *state = Smoothed::at(target + r * (state.value - target)),
        }
        state.value
    }
}

#[cfg(test)]
mod tests;
