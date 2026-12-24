//! The bound on a string's ring-out that every `tail` of this crate states.
//!
//! A string is a loop `L(u) = rho u^N R(u)` of a gain `rho` below 1, a whole delay of `N` frames and
//! the loop filter `R`, with `u` standing for one frame of delay. `R` is the product of first-order
//! sections, each with its pole outside the circle `|u| = s` for the `s` used below:
//!
//! - the loss filter `(1 - S) + S u` (once, or once per end of a waveguide string), or a one-pole
//!   `(1 - b) / (1 - b u)`, whose largest value on the circle is `(1 - b) / (1 - b s)`,
//! - the tuning all-pass `(c + u) / (1 + c u)`, or in a bowed string the interpolator
//!   `u^k ((1 - a) + a u)`, with no pole, whose largest value on the circle is `s^k ((1 - a) + a s)`,
//! - the dispersion all-pass `(-g + u) / (1 - g u)`, eight of them.
//!
//! An input is a filter `D(u) = (1 - r) / (1 - r u)` (the dynamics low-pass; `r` is 0 for none) into
//! the loop, and a waveguide string takes the loop's response through at most four half-gain paths
//! from the injection to the pickup, each at most one trip long.
//!
//! # The bound
//!
//! The response `g` of the input to the output has the transform `G(u) = P(u) / (1 - L(u))`. For an
//! input of peak 1 the output past `T` frames after the input's last frame is at most the sum of
//! `|g[m]|` for `m > T`, and that sum is reached by the input signed as the response reversed. So the
//! tail is the `T` where the sum is at the floor.
//!
//! **Lemma.** Let `s > 1`, `M` the supremum of `|G|` on `|u| = s`, and `G` analytic in `|u| <= s`.
//! Then the sum of `|g[m]|` for `m > T` is at most `M s^-(T + 1) / sqrt(1 - s^-2)`.
//! *Proof.* By Cauchy-Schwarz the sum is at most `sqrt(sum g[m]^2 s^(2m))` times
//! `sqrt(sum_(m > T) s^-2m)`; Parseval makes the first factor the mean square of `|G|` on the circle,
//! at most `M`, and the second is `s^-(T + 1) / sqrt(1 - s^-2)`.
//!
//! The supremum is bounded section by section. On `|u| = s` the largest `|(1 - S) + S u|` is
//! `(1 - S) + S s`, the largest `|(c + u) / (1 + c u)|` is `(s - |c|) / (1 - |c| s)`: the ratio's
//! square is `(A + B x) / (C + B x)` for `x = cos(angle)`, monotone in `x`, so it is largest at
//! `x = 1` or `x = -1`, and for `s > 1` the larger is `(s - |c|) / (1 - |c| s)`. The largest
//! `|D|` is `(1 - r) / (1 - r s)`. A product is at most the product of its factors' suprema, so
//! the loop's `|L| <= q(s) = rho s^N R(s)`, with `R(s)` the product of the sections' suprema. Where
//! `q(s) < 1` the maximum principle gives `|L| < 1` inside the circle, so `1 - L` has no zero there
//! and `G` is analytic, and `|G| <= |P| / (1 - q(s))`.
//!
//! The loop filter's smear is in the suprema: an all-pass of coefficient `c` has the group delay
//! `(1 + |c|) / (1 - |c|)` at its worst frequency, and its supremum on the circle grows as
//! `exp((s - 1) (1 + |c|) / (1 - |c|))`, so a string with a long all-pass in the loop (a stiff string)
//! needs a smaller `s`, and a longer tail, than one without. Every `s` with `q(s) < 1` and the
//! poles outside gives a valid figure; the shortest is searched on a grid of fractions of the largest
//! such `s`, and the figure is rounded up by a frame.

use tutti_units::{Db, Real, Samples, Tail};

use crate::stiffness::SECTIONS;

/// How the input reaches the loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Entry {
    /// The input is summed into the loop where the output is read (a Karplus-Strong string): the
    /// response is the front filter over `1 - L`.
    Loop,
    /// The input is injected at a point of the loop and the output is read at another (a waveguide
    /// string): the response is the front filter over `1 - L` times at most four half-gain paths of
    /// no more than a trip each.
    Rails,
}

/// The stage that supplies the fraction of a frame of a loop's tuning, as the bound reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Fraction {
    /// The first-order all-pass `(c + u) / (1 + c u)`, by the magnitude `|c|`.
    AllPass(f64),
    /// The interpolator `u^k ((1 - a) + a u)`.
    Linear { weight: f64, frames: usize },
    /// Two first-order all-passes in the one loop, by their coefficients' magnitudes: a struck
    /// string tunes each side of the strike with one.
    TwoAllPasses(f64, f64),
}

impl Fraction {
    /// The natural log of the supremum on `|u| = s`: of the all-pass as [`ln_allpass`], of the
    /// interpolator `s^k ((1 - a) + a s)`, its value at `u = s`, since its weights are not negative.
    pub(crate) fn ln_sup(self, s: f64) -> f64 {
        match self {
            Self::AllPass(c) => ln_allpass(c, s),
            Self::TwoAllPasses(a, b) => ln_allpass(a, s) + ln_allpass(b, s),
            Self::Linear { weight, frames } => {
                frames as f64 * <f64 as Real>::ln(s)
                    + <f64 as Real>::ln((1.0 - weight) + weight * s)
            }
        }
    }

    /// The magnitude of the pole outside the circle, as its reciprocal's denominator: `|c|` for the
    /// all-pass and 0, no pole, for the interpolator.
    pub(crate) fn pole(self) -> f64 {
        match self {
            Self::AllPass(c) => c,
            Self::TwoAllPasses(a, b) => a.max(b),
            Self::Linear { .. } => 0.0,
        }
    }
}

/// A string's loop and the filter in front of it, as the bound reads them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LoopBound {
    pub(crate) entry: Entry,
    /// The loop's whole delay `N`, in frames.
    pub(crate) whole: usize,
    /// The gain a trip keeps before the filters, `rho`.
    pub(crate) gain: f64,
    /// The weight `S` of the loss filter `(1 - S) + S u`.
    pub(crate) loss: f64,
    /// How many loss filters a trip passes: one in a Karplus-Strong string, one at each end of a
    /// waveguide string.
    pub(crate) ends: usize,
    /// The pole `b` of a one-pole loss filter `(1 - b) / (1 - b u)` in the loop; 0 for none.
    pub(crate) pole: f64,
    /// The stage of the tuning's fraction of a frame.
    pub(crate) tuning: Fraction,
    /// The coefficient of each of the dispersion all-passes, if the string has them.
    pub(crate) dispersion: Option<f64>,
    /// The pole `r` of the low-pass the input passes first; 0 for none.
    pub(crate) front: f64,
}

/// The weight the injection and the pickup give a waveguide string's paths: each rail takes half
/// of the input and the pickup sums two rails.
const RAIL_PATHS: f64 = 2.0;

/// The fractions of the largest circle the search tries before it refines the best.
const GRID: usize = 14;

/// The steps of the golden-section refinement.
const REFINE: usize = 24;

/// The steps of the bisection for the largest circle.
const BISECT: usize = 48;

/// The largest circle tried, however far the poles are.
const WIDEST: f64 = 2.0;

impl LoopBound {
    /// A loop that keeps nothing: the placeholder before a string takes its first controls.
    pub(crate) const SILENT: Self = Self {
        entry: Entry::Loop,
        whole: 1,
        gain: 0.0,
        loss: 0.5,
        ends: 1,
        pole: 0.0,
        tuning: Fraction::AllPass(0.0),
        dispersion: None,
        front: 0.0,
    };

    /// The natural log of the loop filter's supremum on `|u| = s`: the loss filters, the tuning
    /// stage and the dispersion all-passes.
    fn ln_filters(&self, s: f64) -> f64 {
        let loss = self.ends as f64 * <f64 as Real>::ln((1.0 - self.loss) + self.loss * s);
        let tuning = self.tuning.ln_sup(s);
        let dispersion = self
            .dispersion
            .map_or(0.0, |g| SECTIONS as f64 * ln_allpass(g, s));
        let pole = if self.pole > 0.0 {
            <f64 as Real>::ln((1.0 - self.pole) / (1.0 - self.pole * s))
        } else {
            0.0
        };
        loss + pole + tuning + dispersion
    }

    /// The natural log of `q(s) = rho s^N R(s)`, the bound on `|L|` on the circle.
    fn ln_loop(&self, s: f64) -> f64 {
        <f64 as Real>::ln(self.gain) + self.whole as f64 * <f64 as Real>::ln(s) + self.ln_filters(s)
    }

    /// The natural log of the bound on `|P|`.
    fn ln_numerator(&self, s: f64) -> f64 {
        let front = if self.front > 0.0 {
            <f64 as Real>::ln((1.0 - self.front) / (1.0 - self.front * s))
        } else {
            0.0
        };
        match self.entry {
            Entry::Loop => front,
            Entry::Rails => {
                front
                    + <f64 as Real>::ln(RAIL_PATHS)
                    + self.whole as f64 * <f64 as Real>::ln(s)
                    + self.ln_filters(s)
            }
        }
    }

    /// The smallest `s` at which a pole of the filters is on the circle; `f64::INFINITY` for none.
    fn nearest_pole(&self) -> f64 {
        let mut s = f64::INFINITY;
        for pole in [
            self.tuning.pole(),
            self.dispersion.unwrap_or(0.0),
            self.front,
            self.pole,
        ] {
            if pole > 0.0 {
                s = s.min(1.0 / pole);
            }
        }
        s
    }

    /// The tail to `floor`: the frames after the input's last frame past which an input of peak 1
    /// cannot put the output above `floor` (read as a ratio of the peak). The figure is at least
    /// the true ring-out of the worst input.
    ///
    /// A gain of 1 or more, or a pole on the unit circle, never falls: the tail is `Unbounded`.
    pub(crate) fn tail(&self, floor: Db) -> Tail {
        joined_tail(core::slice::from_ref(self), floor)
    }

    /// The largest circle the bound may use: the poles outside it and `q` below 1 on it.
    #[cfg(test)]
    fn reach(&self) -> f64 {
        largest_circle(self.nearest_pole(), |s| self.ln_loop(s) < 0.0)
    }
}

/// As [`LoopBound::tail`], for loops joined where they reflect by a constant matrix of norm at most
/// 1: the strings of one note on their bridge. The vector loop's gain is then at most the largest
/// of the loops' own, and the lemma holds with the matrix's norm in the modulus's place: the figure
/// takes the largest `q` and the largest `|P|` of them on each circle. The output is the sum over
/// the loops, scaled by no more than one over their number, and each takes its share of the input.
pub(crate) fn joined_tail(loops: &[LoopBound], floor: Db) -> Tail {
    let level = floor.to_amplitude().get();
    let pole = loops
        .iter()
        .fold(f64::INFINITY, |p, l| p.min(l.nearest_pole()));
    if loops.iter().any(|l| l.gain.is_nan() || l.gain >= 1.0) || level <= 0.0 || pole <= 1.0 {
        return Tail::Unbounded;
    }
    let ln_floor = <f64 as Real>::ln(level);
    let ln_loops = |s: f64| {
        loops
            .iter()
            .fold(f64::NEG_INFINITY, |q, l| q.max(l.ln_loop(s)))
    };
    let reach = largest_circle(pole, |s| ln_loops(s) < 0.0);
    shortest_tail(reach, |s| {
        let ln_q = ln_loops(s);
        if ln_q.is_nan() || ln_q >= 0.0 {
            return f64::INFINITY;
        }
        let ln_numerator = loops
            .iter()
            .fold(f64::NEG_INFINITY, |p, l| p.max(l.ln_numerator(s)));
        let ln_m = ln_numerator - <f64 as Real>::ln(-<f64 as Real>::exp_m1(ln_q));
        let ln_s = <f64 as Real>::ln(s);
        let ln_gap = <f64 as Real>::ln(-<f64 as Real>::exp_m1(-2.0 * ln_s));
        (ln_m - ln_floor - 0.5 * ln_gap) / ln_s - 1.0
    })
}

/// The largest circle `|u| = s`, `s` from 1 up, on which `holds`, which is true from 1 up to some
/// `s` and false past it. `pole` is the smallest `s` with a pole of a filter on the circle, which the
/// circle stays short of. 1 where `holds` is false on every circle past the unit one.
pub(crate) fn largest_circle(pole: f64, holds: impl Fn(f64) -> bool) -> f64 {
    let mut hi = pole.min(WIDEST);
    // Short of a pole, where the factors are finite.
    hi = 1.0 + (hi - 1.0) * (1.0 - 1e-9);
    let mut lo = 1.0;
    for _ in 0..BISECT {
        let mid = 0.5 * (lo + hi);
        if holds(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The shortest of the figures `frames(s)` over the circles from 1 to `reach`, each of them a bound,
/// rounded up by a frame; `Unbounded` where none is finite.
pub(crate) fn shortest_tail(reach: f64, frames: impl Fn(f64) -> f64) -> Tail {
    let frames_at = |fraction: f64| frames(1.0 + fraction * (reach - 1.0));
    // The grid: halving toward the small circles and toward the largest one.
    let mut best = (f64::INFINITY, 0.5);
    let mut fraction = 1.0;
    for _ in 0..GRID {
        fraction *= 0.5;
        for f in [fraction, 1.0 - fraction] {
            let t = frames_at(f);
            if t < best.0 {
                best = (t, f);
            }
        }
    }
    // Golden-section refinement between the neighbours of the best fraction.
    let width = 2.0 * (best.1.min(1.0 - best.1)).max(1e-9);
    let (mut lo, mut hi) = (
        (best.1 - width).max(1e-12),
        (best.1 + width).min(1.0 - 1e-12),
    );
    let phi = 0.618_033_988_749_894_9;
    for _ in 0..REFINE {
        let (x, y) = (hi - phi * (hi - lo), lo + phi * (hi - lo));
        let (tx, ty) = (frames_at(x), frames_at(y));
        for (t, f) in [(tx, x), (ty, y)] {
            if t < best.0 {
                best = (t, f);
            }
        }
        if tx < ty {
            hi = y;
        } else {
            lo = x;
        }
    }
    if !best.0.is_finite() {
        return Tail::Unbounded;
    }
    // `as` saturates, so a gain too close to 1 gives the longest count and not a wrapped one.
    Tail::Finite(Samples::new(
        <f64 as Real>::ceil(best.0.max(0.0)) as usize + 1,
    ))
}

/// The natural log of the supremum of a first-order all-pass of coefficient magnitude `a` on the
/// circle `|u| = s`, `(s - a) / (1 - a s)`; `s` is below `1 / a`.
pub(crate) fn ln_allpass(a: f64, s: f64) -> f64 {
    <f64 as Real>::ln((s - a) / (1.0 - a * s))
}

#[cfg(test)]
mod tests;
