use tutti_units::Real;

use crate::{Coefficient, Flow};

/// The full scale of the output: `x` is divided by this and clamped to `[-1, 1]`. The classical
/// attractor keeps `|x|` below it.
const FULL_SCALE: f64 = 25.0;

/// The Lorenz system, a flow of three numbers that circles two points and jumps between them.
///
/// Run it with [`Integrated`](crate::Integrated). Its equations are `dx/dt = sigma (y - x)`,
/// `dy/dt = x (rho - z) - y` and `dz/dt = x y - beta z`. The output is `x / 25`, clamped to -1 to
/// 1.
///
/// # Examples
///
/// ```
/// use tutti_dsp_chaos::{Flow, Lorenz};
///
/// let lorenz = Lorenz::classical();
/// // The origin is a fixed point.
/// assert_eq!(lorenz.derivative([0.0f64; 3]), [0.0; 3]);
/// ```
///
/// # Bounds
///
/// An orbit that leaves a ball around `(0, 0, sigma + rho)` is reset: a step too large, or a value
/// that is not finite. The ball has the radius `R = beta (sigma + rho) / min(sigma, 1, beta)`,
/// about 101 at the usual values, and no true orbit that starts inside it leaves it.
///
/// With `V = x^2 + y^2 + (z - sigma - rho)^2`, the rate of change is
///
/// ```text
/// dV/dt / 2 = -sigma x^2 - y^2 - beta (z - sigma - rho)^2
///             - beta (sigma + rho) (z - sigma - rho)
/// ```
///
/// which is negative once `sqrt(V)` is over `R`.
///
/// The division by 25 comes from the largest value measured on the usual attractor.
///
/// # Facts
///
/// For `rho > 1` it rests at the origin and at
/// `(+-sqrt(beta (rho - 1)), +-sqrt(beta (rho - 1)), rho - 1)`. Every volume of states shrinks by
/// `exp(-(sigma + 1 + beta))` per unit of time.
///
/// E. N. Lorenz, "Deterministic nonperiodic flow", J. Atmos. Sci. 20, 1963: Eqs. 25 to 27 (`r` is
/// `rho`, `b` is `beta`), p. 135 (rest points), Eq. 31 (the shrinking) and Sec. 7, p. 136 (the
/// usual values).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Lorenz {
    sigma: Coefficient,
    rho: Coefficient,
    beta: Coefficient,
}

impl Lorenz {
    /// Creates the system with the coefficients `sigma`, `rho` and `beta`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_chaos::{Coefficient, Lorenz};
    ///
    /// let c = |v| Coefficient::new(v).unwrap();
    /// let lorenz = Lorenz::new(c(10.0), c(28.0), c(8.0 / 3.0));
    /// assert_eq!(lorenz, Lorenz::classical());
    /// ```
    #[must_use]
    pub const fn new(sigma: Coefficient, rho: Coefficient, beta: Coefficient) -> Self {
        Self { sigma, rho, beta }
    }

    /// Returns the coefficient `sigma`.
    #[must_use]
    pub const fn sigma(&self) -> Coefficient {
        self.sigma
    }

    /// Returns the coefficient `rho`.
    #[must_use]
    pub const fn rho(&self) -> Coefficient {
        self.rho
    }

    /// Returns the coefficient `beta`.
    #[must_use]
    pub const fn beta(&self) -> Coefficient {
        self.beta
    }

    /// Returns the usual system, `sigma = 10`, `rho = 28`, `beta = 8/3`.
    ///
    /// See [`Lorenz`] for an example.
    #[must_use]
    pub const fn classical() -> Self {
        Self::new(
            const { Coefficient::new(10.0).unwrap() },
            const { Coefficient::new(28.0).unwrap() },
            const { Coefficient::new(8.0 / 3.0).unwrap() },
        )
    }

    /// The radius of the trapping ball about `(0, 0, sigma + rho)`.
    fn radius<F: Real>(&self) -> F {
        let (s, r, b) = (self.sigma.get(), self.rho.get(), self.beta.get());
        let least = s.min(1.0).min(b);
        F::from_design(b * (s + r) / least)
    }
}

impl<F: Real> Flow<F, 3> for Lorenz {
    fn derivative(&self, x: [F; 3]) -> [F; 3] {
        let (sigma, rho, beta) = (
            F::from_unit(self.sigma),
            F::from_unit(self.rho),
            F::from_unit(self.beta),
        );
        [
            sigma * (x[1] - x[0]),
            x[0] * (rho - x[2]) - x[1],
            x[0] * x[1] - beta * x[2],
        ]
    }

    fn contains(&self, x: [F; 3]) -> bool {
        let u = x[2] - F::from_unit(self.sigma) - F::from_unit(self.rho);
        let r = self.radius::<F>();
        x[0] * x[0] + x[1] * x[1] + u * u <= r * r
    }

    fn output(&self, x: [F; 3]) -> F {
        crate::runner::scaled(x[0], F::lit(FULL_SCALE))
    }
}
