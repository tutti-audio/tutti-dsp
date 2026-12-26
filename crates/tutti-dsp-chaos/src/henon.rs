use tutti_units::Real;

use crate::{ChaosMap, HenonA, HenonB};

/// The state is outside the map's bound past this magnitude: an orbit that has left the
/// attractor's basin grows without limit.
const ESCAPE: f64 = 100.0;

/// The full scale of the output: `x` is divided by this and clamped to `[-1, 1]`. The classical
/// attractor (`a = 1.4`, `b = 0.3`) keeps `|x|` below it.
const FULL_SCALE: f64 = 1.5;

/// The Henon map, `x' = 1 - a x^2 + y`, `y' = b x`: chaos with two numbers.
///
/// Run it with [`Iterated`](crate::Iterated). The usual values are `a = 1.4` and `b = 0.3`. The
/// output is `x / 1.5`, clamped to -1 to 1.
///
/// # Examples
///
/// ```
/// use tutti_dsp_chaos::{ChaosMap, Henon, HenonA, HenonB};
///
/// let map = Henon::new(HenonA::new(1.4).unwrap(), HenonB::new(0.3).unwrap());
/// // The origin maps to (1, 0).
/// assert_eq!(map.apply([0.0f64, 0.0]), [1.0, 0.0]);
/// ```
///
/// # Bounds
///
/// The run stays in bounds while both numbers are finite and at most 100 in size. The usual values
/// keep `x` within `+-1.5` over a million steps; other parameters may clip the output.
///
/// # Facts
///
/// It rests at `x = (-(1 - b) +- sqrt((1 - b)^2 + 4 a)) / (2 a)`, `y = b x`. Each step shrinks any
/// area by exactly `b` (its Jacobian determinant is `-b`).
///
/// M. Henon, "A two-dimensional mapping with a strange attractor", Commun. Math. Phys. 50, 1976:
/// Eq. 4 (the map), Eq. 5 (the Jacobian) and Eq. 11 (the usual values).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Henon {
    a: HenonA,
    b: HenonB,
}

impl Henon {
    /// Creates the map with the parameters `a` and `b`.
    ///
    /// See [`Henon`] for an example.
    #[must_use]
    pub const fn new(a: HenonA, b: HenonB) -> Self {
        Self { a, b }
    }

    /// Returns the parameter `a`.
    #[must_use]
    pub const fn a(&self) -> HenonA {
        self.a
    }

    /// Returns the parameter `b`.
    #[must_use]
    pub const fn b(&self) -> HenonB {
        self.b
    }
}

impl<F: Real> ChaosMap<F, 2> for Henon {
    fn apply(&self, x: [F; 2]) -> [F; 2] {
        [
            F::ONE - F::from_unit(self.a) * x[0] * x[0] + x[1],
            F::from_unit(self.b) * x[0],
        ]
    }

    fn contains(&self, x: [F; 2]) -> bool {
        let limit = F::lit(ESCAPE);
        x[0].abs() <= limit && x[1].abs() <= limit
    }

    fn output(&self, x: [F; 2]) -> F {
        crate::runner::scaled(x[0], F::lit(FULL_SCALE))
    }
}
