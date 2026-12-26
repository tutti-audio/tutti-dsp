use tutti_units::{Normalized, ReadPosition, Real, Samples};

/// Returns the value a fraction `t` of the way from `a` to `b` (linear interpolation).
///
/// This is the cheapest way to read between two samples. At `t = 0` it gives `a` and at `t = 1` it
/// gives `b`, exactly, for finite `a` and `b`. `t` is not clamped.
///
/// See [`cubic_hermite`](crate::cubic_hermite) for a smoother curve.
///
/// # Examples
///
/// Halfway between two samples:
///
/// ```
/// use tutti_dsp_interpolation::lerp;
///
/// assert_eq!(lerp(2.0_f64, 4.0, 0.5), 3.0);
/// // The ends are exact.
/// assert_eq!(lerp(0.1_f32, 0.7, 0.0), 0.1);
/// assert_eq!(lerp(0.1_f32, 0.7, 1.0), 0.7);
/// // Past the ends the line goes on.
/// assert_eq!(lerp(2.0_f64, 4.0, 1.5), 5.0);
/// ```
///
/// It is computed as `a (1 - t) + b t`. The form `a + (b - a) t` can round off `b`.
#[inline]
#[must_use]
pub fn lerp<F: Real>(a: F, b: F, t: F) -> F {
    a * (F::ONE - t) + b * t
}

/// A value that a [`Ramp`](crate::Ramp) can move in a straight line to another.
///
/// Floats are `Lerp`, and so is a [`Position`]. Implement it for a set of values that change
/// together, such as the coefficients of a filter. Do so only if every point on the line between
/// two valid values is also valid.
///
/// # Examples
///
/// A pair of gains, moved together:
///
/// ```
/// use tutti_dsp_interpolation::{Lerp, Ramp};
/// use tutti_units::Samples;
///
/// #[derive(Clone, Copy, Debug, PartialEq)]
/// struct Pair(f64, f64);
///
/// impl Lerp for Pair {
///     fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
///         Pair(self.0.lerp(&to.0, k, n), self.1.lerp(&to.1, k, n))
///     }
///     fn distance(&self, to: &Self) -> f64 {
///         self.0.distance(&to.0) + self.1.distance(&to.1)
///     }
/// }
///
/// let mut ramp = Ramp::new(Pair(0.0, 1.0)).with_steps(Samples::new(2));
/// ramp.retarget(Pair(1.0, 0.0));
/// assert_eq!(ramp.block(Samples::new(2)).collect::<Vec<_>>(), [Pair(0.5, 0.5), Pair(1.0, 0.0)]);
/// ```
pub trait Lerp: Copy + PartialEq + core::fmt::Debug {
    /// Returns the point `k/n` of the way from `self` to `to`.
    ///
    /// The point is computed from the two ends, not by adding up steps, so `k == n` returns `to`
    /// exactly. `k` and `n` are counts so that an implementation may use exact integer arithmetic.
    ///
    /// With `n == 0`, `k == 0` gives `self` and any larger `k` gives `to`.
    ///
    /// See [`Lerp`] for an example.
    #[must_use]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self;

    /// Returns how far `to` is from `self`, never negative, in the value's own unit.
    ///
    /// For two floats it is the absolute difference, and for two read positions the frames between
    /// them. A value made of several numbers gives the sum over its parts.
    ///
    /// A [`Steps::Rate`](crate::Steps::Rate) divides it by the rate to count the steps. It is NaN
    /// or infinite when either value is not finite, and a [`Ramp`](crate::Ramp) then ignores the
    /// target.
    ///
    /// See [`Lerp`] for an example.
    #[must_use]
    fn distance(&self, to: &Self) -> f64;
}

/// `k / n` of the way along a ramp of `n` steps, as data of the width `F`.
#[inline]
fn along<F: Real>(k: u32, n: u32) -> F {
    F::from_unit(Normalized::from_ratio(
        Samples::new(k as usize),
        Samples::new(n as usize),
    ))
}

/// Returns the point `k/n` of the way from `from` to `to`, for any float width.
///
/// It is [`Lerp::lerp`] of `f32` or `f64` as a function. Use it to implement [`Lerp`] for a type
/// that is generic over `F: Real`, without requiring `F: Lerp`. So `k == n` returns `to` exactly,
/// and with `n == 0`, `k == 0` gives `from` and any larger `k` gives `to`.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::lerp_step;
///
/// assert_eq!(lerp_step(2.0_f64, 4.0, 1, 2), 3.0);
/// assert_eq!(lerp_step(0.1_f32, 0.7, 4, 4), 0.7);
/// ```
#[inline]
#[must_use]
pub fn lerp_step<F: Real>(from: F, to: F, k: u32, n: u32) -> F {
    lerp(from, to, along(k, n))
}

/// Returns the absolute difference of two floats, as `f64`.
///
/// It is [`Lerp::distance`] of `f32` or `f64` as a function, for the same use as [`lerp_step`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::step_distance;
///
/// assert_eq!(step_distance(1.0_f32, 3.5), 2.5);
/// ```
#[inline]
#[must_use]
pub fn step_distance<F: Real>(from: F, to: F) -> f64 {
    let (from, to): (f64, f64) = (from.into(), to.into());
    <f64 as Real>::abs(to - from)
}

impl<F: Real> Lerp for F {
    #[inline]
    fn lerp(&self, to: &F, k: u32, n: u32) -> F {
        lerp_step(*self, *to, k, n)
    }

    #[inline]
    fn distance(&self, to: &F) -> f64 {
        step_distance(*self, *to)
    }
}

/// A [`ReadPosition`] that a [`Ramp`](crate::Ramp) can move.
///
/// A *read position* is a place in a recording, to a fraction of a frame. Ramping it is how a delay
/// time or a playback position glides. Its integer counts are interpolated exactly, with no
/// floating-point rounding.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::{Position, Ramp};
/// use tutti_units::{ReadPosition, Samples};
///
/// let mut ramp = Ramp::new(Position::new(ReadPosition::new(0))).with_steps(Samples::new(2));
/// ramp.retarget(Position::new(ReadPosition::new(100)));
/// let at: Vec<u64> = ramp.block(Samples::new(2)).map(|p| p.get().get()).collect();
/// assert_eq!(at, [50, 100]);
/// ```
// A float ramps through `Lerp` for every `F: Real`. A position needs its own type because that
// blanket impl leaves no room for an impl on `ReadPosition`, a foreign type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Position(ReadPosition);

impl Position {
    /// Wraps a read position.
    ///
    /// See [`Position`] for an example.
    #[inline]
    #[must_use]
    pub const fn new(position: ReadPosition) -> Self {
        Self(position)
    }

    /// Returns the read position.
    ///
    /// See [`Position`] for an example.
    #[inline]
    #[must_use]
    pub const fn get(self) -> ReadPosition {
        self.0
    }
}

impl From<ReadPosition> for Position {
    fn from(position: ReadPosition) -> Self {
        Self(position)
    }
}

impl From<Position> for ReadPosition {
    fn from(position: Position) -> Self {
        position.0
    }
}

impl Lerp for Position {
    /// Interpolates the integer counts exactly, rounding toward `from`. A `k` past `n` gives `to`.
    #[inline]
    fn lerp(&self, to: &Position, k: u32, n: u32) -> Position {
        let from = i128::from(self.0.get());
        let end = i128::from(to.0.get());
        let at = from + (end - from) * i128::from(k) / i128::from(n.max(1));
        // In `u64`: it is between two values that are.
        Position(ReadPosition::new(
            at.clamp(from.min(end), from.max(end)) as u64
        ))
    }

    /// The frames between the two positions.
    #[inline]
    fn distance(&self, to: &Position) -> f64 {
        to.0.get().abs_diff(self.0.get()) as f64 / ReadPosition::COUNTS_PER_FRAME
    }
}

#[cfg(test)]
mod tests;
