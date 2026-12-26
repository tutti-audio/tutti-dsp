use tutti_units::Real;

use crate::{Coefficient, Flow};

/// The state is outside the system's bound past this magnitude in any coordinate.
const ESCAPE: f64 = 1000.0;

/// The full scale of the output: `x` is divided by this and clamped to `[-1, 1]`. The classical
/// attractor keeps `|x|` below it.
const FULL_SCALE: f64 = 15.0;

/// The Rossler system, a flow of three numbers that circles one point and leaps out now and then.
///
/// Run it with [`Integrated`](crate::Integrated). Its equations are `dx/dt = -y - z`,
/// `dy/dt = x + a y` and `dz/dt = b + z (x - c)`. The output is `x / 15`, clamped to -1 to 1.
///
/// # Examples
///
/// ```
/// use tutti_dsp_chaos::{Flow, Rossler};
///
/// let rossler = Rossler::classical();
/// assert_eq!(rossler.derivative([0.0f64, 0.0, 0.0]), [0.0, 0.0, 0.2]);
/// ```
///
/// # Bounds
///
/// The run stays in bounds while every number is finite and at most 1000 in size. The division by
/// 15 comes from the largest value measured on the usual attractor.
///
/// # Facts
///
/// It rests at `x = (c +- sqrt(c^2 - 4 a b)) / 2`, `y = -x / a`, `z = x / a`. The divergence (how
/// fast volumes of states grow) at `(x, y, z)` is `a + x - c`.
///
/// O. E. Rossler, "An equation for continuous chaos", Phys. Lett. A 57, 1976. The equations and the
/// usual values `a = 0.2`, `b = 0.2`, `c = 5.7` are those that the Wikipedia article "Rossler
/// attractor" gives as his originals.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Rossler {
    a: Coefficient,
    b: Coefficient,
    c: Coefficient,
}

impl Rossler {
    /// Creates the system with the coefficients `a`, `b` and `c`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_chaos::{Coefficient, Rossler};
    ///
    /// let c = |v| Coefficient::new(v).unwrap();
    /// assert_eq!(Rossler::new(c(0.2), c(0.2), c(5.7)), Rossler::classical());
    /// ```
    #[must_use]
    pub const fn new(a: Coefficient, b: Coefficient, c: Coefficient) -> Self {
        Self { a, b, c }
    }

    /// Returns the coefficient `a`.
    #[must_use]
    pub const fn a(&self) -> Coefficient {
        self.a
    }

    /// Returns the coefficient `b`.
    #[must_use]
    pub const fn b(&self) -> Coefficient {
        self.b
    }

    /// Returns the coefficient `c`.
    #[must_use]
    pub const fn c(&self) -> Coefficient {
        self.c
    }

    /// Returns the usual system, `a = 0.2`, `b = 0.2`, `c = 5.7`.
    ///
    /// See [`Rossler`] for an example.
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
