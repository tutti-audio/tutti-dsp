//! The bound on a ring-out from the energy a loop stores now, which every `tail_now` of this crate
//! states. A clarinet and a conical bore, whose reeds are not linear, add proofs of their own.
//!
//! Once nothing drives an instrument, what it can still give is what its state holds. A loop here is
//! a chain of stages, each taking what the one before gives: stored frames of a delay line, first
//! order sections and gains. With `s > 1` and `gamma(s)` the supremum of a stage's transfer on the
//! circle `|u| = s` (`u` one frame of delay), each stage has a storage `U` of its state with
//!
//! ```text
//! s^2 U(next) - U <= gamma^2 x^2 - y^2
//! ```
//!
//! for every input `x` and the output `y` it gives:
//!
//! - **A frame of delay**, holding `h`: `U = h^2`, `gamma = s`, with equality.
//! - **A first-order section** `y = d x + v`, `v' = b x + a v`: `U = p v^2` with `p` the vertex of
//!   the determinant of the form `gamma^2 x^2 - (d x + v)^2 - p s^2 (a v + b x)^2 + p v^2`,
//!
//!   ```text
//!   p = ((1 - s^2 a^2) (gamma^2 - d^2) + s^2 b^2 - 2 d a b s^2) / (2 s^2 b^2)
//!   ```
//!
//!   which is not negative at any `v` and `x` for `gamma` at or above the supremum (the
//!   bounded-real lemma). For `b = 0`, `p = gamma^2 / ((1 - s^2 a^2) (gamma^2 - d^2))`.
//! - **A gain** `g`, also one that changes each frame and never passes `gamma = |g|`: no storage.
//!
//! In series the storages add, each weighted by the product of the `gamma^2` of the stages after
//! it, and the chain obeys the same inequality with the product `q` of the gammas. So a loop closed
//! on itself with `q <= 1` has `s^2 U(next) <= U` at every frame: `U` falls by `s^-2` a frame,
//! however its gains move. A delay line that writes a negligible word as 0 only lowers `U`.
//!
//! Where loops meet at a junction that never adds energy (the bridge of a struck string's unison, a
//! still bow), each chain ends at the junction with weight 1 and has `q <= 1` alone; the junction
//! gives no more into the chains' starts than it took from their ends, so the sum of their
//! storages falls by `s^-2` too.
//!
//! An output that is a sum `y = sum c_j v_j` of stored values with the weights `W_j` in `U` is at
//! most `sqrt(U sum c_j^2 / W_j)` (Cauchy-Schwarz). So `n` frames on it is at most
//! `s^-n sqrt(U(0) sum c_j^2 / W_j)`, and the tail is the `n` where that is at the floor. Any `s`
//! with `q <= 1` gives a bound; the one taken is near the largest, since there is no sum over
//! frames or resonance whose factor grows toward it.
//!
//! One pass over the stored frames reads `U`; the circle is searched once after a retarget.

use tutti_dsp_delay_line::DelayLine;
use tutti_dsp_section::FirstOrder;
use tutti_units::{Amplitude, Real, Samples, Tail};

use crate::stiffness::SECTIONS;

/// The room each `gamma` is given over the supremum, so that rounding does not put a storage's
/// form under 0.
const ROOM: f64 = 1.0 + 1e-9;

/// The share of the way from the unit circle to the largest circle the figure is taken at.
const NEAR: f64 = 0.999;

/// The steps of the bisection for the largest circle.
const BISECT: usize = 40;

/// The largest circle tried.
const WIDEST: f64 = 2.0;

/// The largest natural log a weight takes, so that none overflows.
const MOST_WEIGHT: f64 = 100.0;

/// A first-order section `y = d x + v`, `v' = b x + a v`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Section {
    pub(crate) a: f64,
    pub(crate) b: f64,
    pub(crate) d: f64,
}

impl Section {
    /// The section of a [`FirstOrder`], whose state is `v`.
    pub(crate) fn of<F: Real>(filter: &FirstOrder<F>) -> Self {
        let (b0, b1, a1): (f64, f64, f64) = (filter.b0.into(), filter.b1.into(), filter.a1.into());
        Self {
            a: -a1,
            b: b1 - a1 * b0,
            d: b0,
        }
    }

    /// The lattice all-pass of coefficient `g`, whose state is `v / (1 - g^2)` for the word `v` its
    /// line holds.
    pub(crate) fn lattice(g: f64) -> Self {
        Self {
            a: g,
            b: 1.0 - g * g,
            d: -g,
        }
    }

    /// The supremum on `|u| = s`, with its room: at one end of the circle or the other, since the
    /// coefficients are real. `s |a|` is under 1.
    fn gamma(self, s: f64) -> f64 {
        let at = |u: f64| (self.d + self.b * u / (1.0 - self.a * u)).abs();
        at(s).max(at(-s)) * ROOM
    }

    /// The weight `p` of the state in the section's storage.
    fn weight(self, s: f64) -> f64 {
        let gamma = self.gamma(s);
        let (a, b, d) = (self.a, self.b, self.d);
        let leak = (1.0 - s * a) * (1.0 + s * a);
        let gap = (gamma - d.abs()) * (gamma + d.abs());
        if b == 0.0 {
            return gamma * gamma / (leak * gap).max(f64::MIN_POSITIVE);
        }
        ((leak * gap + s * s * b * b - 2.0 * d * a * b * s * s) / (2.0 * s * s * b * b)).max(0.0)
    }
}

/// A stage of a chain, with the state it holds.
#[derive(Debug)]
pub(crate) enum Stage<'a, F> {
    /// `len` frames of a delay line from `from` frames back, the newer first.
    Line {
        line: &'a DelayLine<F>,
        from: usize,
        len: usize,
    },
    /// One frame of delay holding this word.
    Frame(f64),
    /// A section and its state `v`.
    One(Section, f64),
    /// The first `count` of a cascade of one section, and their states.
    Cascade {
        section: Section,
        states: [f64; SECTIONS],
        count: usize,
    },
    /// A gain that is at most this in magnitude at every frame.
    Gain(f64),
}

/// A value of a chain that an output reads.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Read {
    /// Nothing.
    None,
    /// The word `age` frames back of the line at stage `stage`, counted from the stage's first.
    Word { stage: usize, age: usize },
    /// The state of the section or the frame at stage `stage`.
    State { stage: usize },
}

/// The most stages of a chain.
const MOST: usize = 12;

/// The most values of a chain an output reads.
pub(crate) const READS: usize = 3;

/// A chain of stages, in the order a signal passes them.
#[derive(Debug)]
pub(crate) struct Chain<'a, F> {
    stages: [Stage<'a, F>; MOST],
    len: usize,
    reads: [(Read, f64); READS],
}

impl<'a, F: Real> Chain<'a, F> {
    pub(crate) fn new() -> Self {
        Self {
            stages: core::array::from_fn(|_| Stage::Gain(1.0)),
            len: 0,
            reads: [(Read::None, 0.0); READS],
        }
    }

    /// Adds a stage after the last and returns its place.
    pub(crate) fn push(&mut self, stage: Stage<'a, F>) -> usize {
        let at = self.len;
        self.stages[at] = stage;
        self.len += 1;
        at
    }

    /// Has the output read `read` with the coefficient `c`, as term `term`.
    pub(crate) fn read(&mut self, term: usize, read: Read, c: f64) {
        self.reads[term] = (read, c);
    }

    fn stages(&self) -> &[Stage<'a, F>] {
        &self.stages[..self.len]
    }

    /// The frames of delay in the chain.
    fn delay(&self) -> usize {
        self.stages()
            .iter()
            .map(|stage| match stage {
                Stage::Line { len, .. } => *len,
                Stage::Frame(_) => 1,
                _ => 0,
            })
            .sum()
    }

    /// The smallest `s` with a pole of a section on the circle.
    fn pole(&self) -> f64 {
        self.stages()
            .iter()
            .filter_map(|stage| match stage {
                Stage::One(section, _) | Stage::Cascade { section, .. } => Some(section.a.abs()),
                _ => None,
            })
            .filter(|&a| a > 0.0)
            .fold(f64::INFINITY, |s, a| s.min(1.0 / a))
    }

    /// The natural log of `q`, the product of the chain's gammas.
    fn ln_gain(&self, s: f64) -> f64 {
        let ln = <f64 as Real>::ln;
        self.stages()
            .iter()
            .map(|stage| match stage {
                Stage::Line { len, .. } => *len as f64 * ln(s),
                Stage::Frame(_) => ln(s),
                Stage::One(section, _) => ln(section.gamma(s)),
                Stage::Cascade { section, count, .. } => *count as f64 * ln(section.gamma(s)),
                Stage::Gain(g) => ln(g.abs()),
            })
            .sum()
    }

    /// The storage at `s` of the chain's state, and `sum c_j^2 / W_j` over what the output reads.
    fn measure(&self, s: f64) -> (f64, f64) {
        let square = s * s;
        // The weight of the stage in hand: the product of the gammas squared of those after it.
        let mut after = 1.0;
        let (mut stored, mut reach) = (0.0, 0.0);
        for (at, stage) in self.stages().iter().enumerate().rev() {
            let mut hit = |read: Read, weight: f64| {
                for &(wanted, c) in &self.reads {
                    let same = match (wanted, read) {
                        (Read::Word { stage: a, age: i }, Read::Word { stage: b, age: j }) => {
                            a == b && i == j
                        }
                        (Read::State { stage: a }, Read::State { stage: b }) => a == b,
                        _ => false,
                    };
                    if same {
                        reach += c * c / weight.max(f64::MIN_POSITIVE);
                    }
                }
            };
            match stage {
                Stage::Line { line, from, len } => {
                    // The oldest word weighs least.
                    let mut weight = after;
                    for age in (0..*len).rev() {
                        let h: f64 = line.read_whole(Samples::new(from + age)).into();
                        stored += weight * h * h;
                        hit(Read::Word { stage: at, age }, weight);
                        weight *= square;
                    }
                    after = weight;
                }
                Stage::Frame(h) => {
                    stored += after * h * h;
                    hit(Read::State { stage: at }, after);
                    after *= square;
                }
                Stage::One(section, v) => {
                    let weight = after * section.weight(s);
                    stored += weight * v * v;
                    hit(Read::State { stage: at }, weight);
                    let gamma = section.gamma(s);
                    after *= gamma * gamma;
                }
                Stage::Cascade {
                    section,
                    states,
                    count,
                } => {
                    let p = section.weight(s);
                    let gamma = section.gamma(s);
                    for v in states[..*count].iter().rev() {
                        stored += after * p * v * v;
                        after *= gamma * gamma;
                    }
                }
                Stage::Gain(g) => after *= g * g,
            }
        }
        (stored, reach)
    }
}

/// The circle the figure of loops that each have the gamma product under 1 is taken at: near the
/// largest such, and 1 where there is none past the unit circle.
pub(crate) fn circle<F: Real>(chains: &[Chain<'_, F>], pole: f64) -> f64 {
    // `pole` is that of a filter in front of a loop, 0 for none.
    let mut hi = WIDEST.min(1.0 / pole.max(f64::MIN_POSITIVE));
    for chain in chains {
        hi = hi.min(chain.pole()).min(<f64 as Real>::exp(
            MOST_WEIGHT / chain.delay().max(1) as f64,
        ));
    }
    hi = 1.0 + (hi - 1.0) * (1.0 - 1e-9);
    let mut lo = 1.0;
    for _ in 0..BISECT {
        let mid = 0.5 * (lo + hi);
        if chains.iter().all(|chain| chain.ln_gain(mid) <= 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    1.0 + NEAR * (lo - 1.0)
}

/// The natural log of `q` of one chain at `s`.
pub(crate) fn ln_gain<F: Real>(chain: &Chain<'_, F>, s: f64) -> f64 {
    chain.ln_gain(s)
}

/// What an instrument's state still has to give: with no further input, the output `n` frames on is
/// at most `most / s^n`, `s` the circle, and at most `ever` at every `n`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stored {
    pub(crate) most: f64,
    pub(crate) circle: f64,
    pub(crate) ever: f64,
}

impl Stored {
    /// The frames from now past which the output stays under `level`, an absolute amplitude.
    /// `None` for a state that is under it already, `Unbounded` where the circle is the unit
    /// circle and it is not.
    pub(crate) fn tail(self, level: Amplitude) -> Tail {
        let level = level.get();
        // Silence is under any level, 0 too, which no ringing state is ever known to reach.
        if self.most <= level || self.ever <= level {
            return Tail::None;
        }
        if level <= 0.0 {
            return Tail::Unbounded;
        }
        if !self.most.is_finite() || self.circle <= 1.0 {
            return Tail::Unbounded;
        }
        let frames = <f64 as Real>::ln(self.most / level) / <f64 as Real>::ln(self.circle);
        // `as` saturates, so a circle too close to 1 gives the longest count and not a wrapped one.
        Tail::Finite(Samples::new(<f64 as Real>::ceil(frames) as usize + 1))
    }
}

/// The storage of the chains at `s`, and `sum c_j^2 / W_j` over what the outputs read.
pub(crate) fn measure<F: Real>(chains: &[Chain<'_, F>], s: f64) -> (f64, f64) {
    chains.iter().fold((0.0, 0.0), |(stored, reach), chain| {
        let (u, r) = chain.measure(s.max(1.0));
        (stored + u, reach + r)
    })
}

/// The bound on the output, `scale` times the sum of what the chains read, at the circle `s` that
/// [`circle`] gave. `more` is storage beside the chains'.
pub(crate) fn bound<F: Real>(chains: &[Chain<'_, F>], s: f64, more: f64, scale: f64) -> Stored {
    // At the unit circle the storages still hold, so what is stored still says whether it is silent.
    let (stored, reach) = measure(chains, s);
    let most = scale.abs() * <f64 as Real>::sqrt(stored + more) * <f64 as Real>::sqrt(reach);
    Stored {
        most,
        circle: s,
        ever: most,
    }
}

#[cfg(test)]
mod tests;
