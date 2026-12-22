//! The absolute mass of an impulse response past each of its frames, which its tail is read from.

use alloc::boxed::Box;
use alloc::vec;
use core::fmt;

use tutti_units::{Db, Latency, Samples, Tail};

/// `S(k) = Σ_{m ≥ k} |h[m]|` at every frame `k` of a response of `L` frames, and `S(L) = 0`; for an
/// output that several responses are summed into, the sum of their `S`. It never rises with `k`.
#[derive(Clone)]
pub(crate) struct Mass(Box<[f64]>);

impl fmt::Debug for Mass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mass")
            .field("total", &self.0[0])
            .finish_non_exhaustive()
    }
}

impl Mass {
    pub(crate) fn from_taps(
        taps: impl DoubleEndedIterator<Item = f64> + ExactSizeIterator,
    ) -> Self {
        let mut mass = vec![0.0; taps.len() + 1];
        let mut sum = 0.0;
        for (k, tap) in taps.enumerate().rev() {
            sum += <f64 as tutti_units::Real>::abs(tap);
            mass[k] = sum;
        }
        Self(mass.into_boxed_slice())
    }

    /// The mass of the responses whose outputs are summed.
    pub(crate) fn sum<'a>(parts: impl Iterator<Item = &'a Self> + Clone) -> Self {
        let len = parts.clone().map(|m| m.0.len()).max().unwrap_or(1);
        let mut mass = vec![0.0; len];
        for part in parts {
            for (s, &p) in mass.iter_mut().zip(&*part.0) {
                *s += p;
            }
        }
        Self(mass.into_boxed_slice())
    }

    /// The tail of a runner of latency `latency` over the response, to `floor`: the latency and the
    /// last frame `k` whose `S(k)` is above `floor × min(1, S(0))`. A binary search.
    pub(crate) fn tail(&self, latency: Latency, floor: Db) -> Tail {
        let total = self.0[0];
        let threshold = floor.to_amplitude().get() * total.min(1.0);
        // The sums are rounded: each is raised by the most that rounding can have taken off it, so
        // that the tail errs long.
        let up = 1.0 + self.0.len() as f64 * f64::EPSILON;
        let above = self.0.partition_point(|&s| s * up > threshold);
        match latency.get().get() + above.saturating_sub(1) {
            0 => Tail::None,
            n => Tail::Finite(Samples::new(n)),
        }
    }
}
