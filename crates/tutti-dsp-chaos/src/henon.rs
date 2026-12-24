use tutti_units::Real;

use crate::{ChaosMap, HenonA, HenonB};

/// The state is outside the map's bound past this magnitude: an orbit that has left the
/// attractor's basin grows without limit.
const ESCAPE: f64 = 100.0;

/// The full scale of the output: `x` is divided by this and clamped to `[-1, 1]`. The classical
/// attractor (`a = 1.4`, `b = 0.3`) keeps `|x|` below it.
const FULL_SCALE: f64 = 1.5;

/// The Henon map `x' = 1 - a x^2 + y`, `y' = b x` (M. Henon, "A two-dimensional mapping with a
/// strange attractor", Commun. Math. Phys. 50, 1976, Eq. 4, Sec. 2; its Jacobian is the
/// constant `-b`, Eq. 5).
///
/// Its fixed points are `x = (-(1 - b) +- sqrt((1 - b)^2 + 4 a)) / (2 a)`, `y = b x`, and its
/// Jacobian determinant is `-b` everywhere, so every step shrinks an area by exactly the
/// factor `b`. The classical values are `a = 1.4`, `b = 0.3`, the ones the paper adopts for its
/// numerical study (Sec. 3, Eq. 11).
///
/// The orbit is contained while both coordinates are finite and below 100 in magnitude. The
/// output is `x / 1.5` clamped to `[-1, 1]`: the classical attractor's `x` stays inside `+-1.5`
/// (the tests run it for a million steps), and another parameter pair may clamp.
///
/// ```
/// use tutti_dsp_chaos::{ChaosMap, Henon, HenonA, HenonB};
///
/// let map = Henon::new(HenonA::new(1.4).unwrap(), HenonB::new(0.3).unwrap());
/// // The origin maps to (1, 0).
/// assert_eq!(map.apply([0.0f64, 0.0]), [1.0, 0.0]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Henon {
    a: HenonA,
    b: HenonB,
}

impl Henon {
    /// The map with the parameters `a` and `b`.
    #[must_use]
    pub const fn new(a: HenonA, b: HenonB) -> Self {
        Self { a, b }
    }

    /// The parameter `a`.
    #[must_use]
    pub const fn a(&self) -> HenonA {
        self.a
    }

    /// The parameter `b`.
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
