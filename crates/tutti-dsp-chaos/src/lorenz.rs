use tutti_units::Real;

use crate::{Coefficient, Flow};

/// The full scale of the output: `x` is divided by this and clamped to `[-1, 1]`. The classical
/// attractor keeps `|x|` below it.
const FULL_SCALE: f64 = 25.0;

/// The Lorenz system `dx/dt = sigma (y - x)`, `dy/dt = x (rho - z) - y`, `dz/dt = x y - beta z`
/// (E. N. Lorenz, "Deterministic nonperiodic flow", J. Atmos. Sci. 20, 1963, Eqs. 25 to 27, with
/// `r = rho`, `b = beta`, `sigma` the Prandtl number). The classical values are `sigma = 10`,
/// `rho = 28`, `beta = 8/3`, the values Lorenz chooses for his numerical integration (Sec. 7,
/// p. 136).
///
/// For `rho > 1` the fixed points are the origin and
/// `(+-sqrt(beta (rho - 1)), +-sqrt(beta (rho - 1)), rho - 1)` (Lorenz, p. 135). The divergence is
/// `-(sigma + 1 + beta)` at every point (his Eq. 31), so a volume of states shrinks at `exp(-(sigma + 1 + beta))`
/// a unit of time.
///
/// With `V = x^2 + y^2 + (z - sigma - rho)^2` the rate is
/// `dV/dt / 2 = -sigma x^2 - y^2 - beta (z - sigma - rho)^2 - beta (sigma + rho)(z - sigma - rho)`,
/// which is negative once `sqrt(V)` exceeds `beta (sigma + rho) / min(sigma, 1, beta)`. So the
/// ball `V <= R^2` with `R` that value traps every orbit that starts in it. The system is
/// [contained](Flow::contains) inside this ball: an orbit that leaves it (a step too large for
/// the integrator, a non-finite state) is reset. The ball is loose (`R` is about 101 at the
/// classical values); the output is `x / 25` clamped to `[-1, 1]`, from the classical attractor's
/// measured largest value.
///
/// ```
/// use tutti_dsp_chaos::{Flow, Lorenz};
///
/// let lorenz = Lorenz::classical();
/// // The origin is a fixed point.
/// assert_eq!(lorenz.derivative([0.0f64; 3]), [0.0; 3]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Lorenz {
    sigma: Coefficient,
    rho: Coefficient,
    beta: Coefficient,
}

impl Lorenz {
    /// The system with the coefficients `sigma`, `rho` and `beta`.
    #[must_use]
    pub const fn new(sigma: Coefficient, rho: Coefficient, beta: Coefficient) -> Self {
        Self { sigma, rho, beta }
    }

    /// The coefficient `sigma`.
    #[must_use]
    pub const fn sigma(&self) -> Coefficient {
        self.sigma
    }

    /// The coefficient `rho`.
    #[must_use]
    pub const fn rho(&self) -> Coefficient {
        self.rho
    }

    /// The coefficient `beta`.
    #[must_use]
    pub const fn beta(&self) -> Coefficient {
        self.beta
    }

    /// The classical system, `sigma = 10`, `rho = 28`, `beta = 8/3`.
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
