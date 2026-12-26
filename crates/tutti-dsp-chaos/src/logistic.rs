use tutti_units::Real;

use crate::{ChaosMap, LogisticRate};

/// The logistic map, `x' = r x (1 - x)`: the simplest road from calm to chaos.
///
/// It keeps one number `x` between 0 and 1, and the rate `r` decides how it behaves. Run it with
/// [`Iterated`](crate::Iterated). The output is `2 x - 1`, from -1 to 1.
///
/// # Examples
///
/// ```
/// use tutti_dsp_chaos::{ChaosMap, Logistic, LogisticRate};
///
/// let map = Logistic::new(LogisticRate::new(2.0).unwrap());
/// assert_eq!(map.apply([0.5f64]), [0.5]);
/// ```
///
/// # What the rate does
///
/// Below `r = 3` the values come to rest at `1 - 1/r` (at 0 for `r <= 1`). From 3 they alternate
/// between two values, `(r + 1 +- sqrt((r + 1)(r - 3))) / (2 r)`. The doublings pile up at
/// `r = 3.5700...`, past which the run is chaotic. At `r = 4` the values have the density
/// `1 / (pi sqrt(x (1 - x)))` and the Lyapunov exponent (the rate at which close starts part) is
/// `ln 2`.
///
/// # Escapes
///
/// The run stays inside its bounds while `x` is strictly between 0 and 1. So the start 0.5 at
/// `r = 4` (which goes to 1, then 0) is reset every second step. So is any run that lands on 0 or 1
/// in finite precision, and one at `r <= 1` that decays to 0.
///
/// # Background
///
/// R. M. May, "Simple mathematical models with very complicated dynamics", Nature 261, 1976: Eq. 3,
/// p. 460 (the map), p. 460 (the fixed point, stable for `1 < r < 3`) and p. 461 (the doublings).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Logistic {
    rate: LogisticRate,
}

impl Logistic {
    /// Creates the map at the rate `r`.
    ///
    /// See [`Logistic`] for an example.
    #[must_use]
    pub const fn new(rate: LogisticRate) -> Self {
        Self { rate }
    }

    /// Returns the rate `r`.
    #[must_use]
    pub const fn rate(&self) -> LogisticRate {
        self.rate
    }
}

impl<F: Real> ChaosMap<F, 1> for Logistic {
    fn apply(&self, x: [F; 1]) -> [F; 1] {
        [F::from_unit(self.rate) * x[0] * (F::ONE - x[0])]
    }

    fn contains(&self, x: [F; 1]) -> bool {
        x[0] > F::ZERO && x[0] < F::ONE
    }

    fn output(&self, x: [F; 1]) -> F {
        F::lit(2.0) * x[0] - F::ONE
    }
}
