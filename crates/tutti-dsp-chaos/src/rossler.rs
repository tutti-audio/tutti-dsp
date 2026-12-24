use tutti_units::Real;

use crate::{Coefficient, Flow};

/// The state is outside the system's bound past this magnitude in any coordinate.
const ESCAPE: f64 = 1000.0;

/// The full scale of the output: `x` is divided by this and clamped to `[-1, 1]`. The classical
/// attractor keeps `|x|` below it.
const FULL_SCALE: f64 = 15.0;

/// The Rossler system `dx/dt = -y - z`, `dy/dt = x + a y`, `dz/dt = b + z (x - c)` of O. E.
/// Rossler, "An equation for continuous chaos", Phys. Lett. A 57, 1976. The equations and the
/// classical values `a = 0.2`, `b = 0.2`, `c = 5.7` are those the Wikipedia article "Rossler
/// attractor" gives as Rossler's original values.
///
/// The fixed points are `x = (c +- sqrt(c^2 - 4 a b)) / 2`, `y = -x / a`, `z = x / a`, and the
/// divergence at `(x, y, z)` is `a + x - c`.
///
/// The system is [contained](Flow::contains) while every coordinate is finite and below 1000 in
/// magnitude; the output is `x / 15` clamped to `[-1, 1]`, from the classical attractor's measured
/// largest value.
///
/// ```
/// use tutti_dsp_chaos::{Flow, Rossler};
///
/// let rossler = Rossler::classical();
/// assert_eq!(rossler.derivative([0.0f64, 0.0, 0.0]), [0.0, 0.0, 0.2]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Rossler {
    a: Coefficient,
    b: Coefficient,
    c: Coefficient,
}

impl Rossler {
    /// The system with the coefficients `a`, `b` and `c`.
    #[must_use]
    pub const fn new(a: Coefficient, b: Coefficient, c: Coefficient) -> Self {
        Self { a, b, c }
    }

    /// The coefficient `a`.
    #[must_use]
    pub const fn a(&self) -> Coefficient {
        self.a
    }

    /// The coefficient `b`.
    #[must_use]
    pub const fn b(&self) -> Coefficient {
        self.b
    }

    /// The coefficient `c`.
    #[must_use]
    pub const fn c(&self) -> Coefficient {
        self.c
    }

    /// The classical system, `a = 0.2`, `b = 0.2`, `c = 5.7`.
    #[must_use]
    pub const fn classical() -> Self {
        Self::new(
            const { Coefficient::new(0.2).unwrap() },
            const { Coefficient::new(0.2).unwrap() },
            const { Coefficient::new(5.7).unwrap() },
        )
    }
}

impl<F: Real> Flow<F, 3> for Rossler {
    fn derivative(&self, x: [F; 3]) -> [F; 3] {
        let (a, b, c) = (
            F::from_unit(self.a),
            F::from_unit(self.b),
            F::from_unit(self.c),
        );
        [-x[1] - x[2], x[0] + a * x[1], b + x[2] * (x[0] - c)]
    }

    fn contains(&self, x: [F; 3]) -> bool {
        let limit = F::lit(ESCAPE);
        x.iter().all(|v| v.abs() <= limit)
    }

    fn output(&self, x: [F; 3]) -> F {
        crate::runner::scaled(x[0], F::lit(FULL_SCALE))
    }
}
