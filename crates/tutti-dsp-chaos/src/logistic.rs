use tutti_units::Real;

use crate::{ChaosMap, LogisticRate};

/// The logistic map `x' = r x (1 - x)` (R. M. May, "Simple mathematical models with very
/// complicated dynamics", Nature 261, 1976, Eq. 3, p. 460), on the open interval `(0, 1)`.
///
/// Below `r = 3` an orbit converges to the fixed point `1 - 1/r` (to 0 for `r <= 1`), which is
/// stable for `1 < r < 3` (p. 460); from 3 it falls into a two-cycle, and the cascade of period
/// doublings accumulates at `r = 3.5700...`, beyond which the map is chaotic (p. 461). The
/// two-cycle `(r + 1 +- sqrt((r + 1)(r - 3))) / (2 r)`, and at `r = 4` the invariant density
/// `1 / (pi sqrt(x (1 - x)))` and the Lyapunov exponent `ln 2`, follow from the equation.
///
/// The orbit is [contained](ChaosMap::contains) while it is strictly between 0 and 1, so the
/// start `0.5` at `r = 4` (which maps to 1, then to 0) resets every second step, as does any orbit
/// that lands on 0 or 1 in finite precision, and a rate of 1 or less that decays to 0. The
/// output is `2 x - 1`, which spans `(-1, 1)`.
///
/// ```
/// use tutti_dsp_chaos::{ChaosMap, Logistic, LogisticRate};
///
/// let map = Logistic::new(LogisticRate::new(2.0).unwrap());
/// assert_eq!(map.apply([0.5f64]), [0.5]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Logistic {
    rate: LogisticRate,
}

impl Logistic {
    /// The map at the rate `r`.
    #[must_use]
    pub const fn new(rate: LogisticRate) -> Self {
        Self { rate }
    }

    /// The rate `r`.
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
