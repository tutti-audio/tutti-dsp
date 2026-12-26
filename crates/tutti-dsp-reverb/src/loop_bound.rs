//! The tail of a feedback loop, bounded by its energy under an exponential weight.
//!
//! **Lemma.** Take `rho` in `(0, 1)` and `s = 1 / rho`, and weigh a causal signal `u` by
//! `|u|_rho^2 = sum_n s^(2n) |u[n]|^2`. Then:
//!
//! 1. A linear operator `T` of weighted norm `B` has rows `T[n, m]` (the output at `n` for an
//!    input at `m`) with `sum_m s^(2 (n - m)) |T[n, m]|^2 <= B^2`: the matrix of `T` in the
//!    weighted basis has a row norm at most its operator norm. Cauchy-Schwarz then gives, for the
//!    input of any peak 1, `|y[n]| <= sum_m |T[n, m]| <= B rho^tau / sqrt(1 - rho^2)` of the
//!    frames at least `tau` after the input, and `sum_m |T[n, m]| <= B / sqrt(1 - rho^2)` of
//!    all of them. A response past `tau` frames is therefore under `floor` of the input's peak
//!    wherever `B rho^tau / sqrt(1 - rho^2) <= floor`: the figure holds for the worst input of that
//!    peak, whose signs add every echo, and for an operator that changes in time.
//! 2. A delay of `D` frames has weighted norm `s^D`; a causal filter `F` has `sup |F(z)|` on the
//!    circle `|z| = rho` (finite when its poles are inside it); an orthogonal matrix has 1 and a
//!    matrix of `A^T A - I` under `e` in 2-norm has `sqrt(1 + e)`; a cascade has the product. A
//!    read of a line whose delay moves from `M - e` to `M + e` at most `sigma` frames per frame,
//!    `sigma <= 1/3`, by linear interpolation is a matrix with non-negative rows summing to one and
//!    columns (the weights one input sample is read by) summing to at most `1 + 2 sigma`: the
//!    points `n - d[n]` of the sample positions a frame is read at are `1 - sigma` apart at least,
//!    `J` of them lie where the hat of a read is above zero, and their weights are at most
//!    `J - (1 - sigma) floor(J^2 / 4)`, which is at most `1 + 2 sigma` (at `J = 3` it is that, and
//!    for `J` of 4 or more it is `4 sigma` or less). Its weighted norm is then at most
//!    `s^(M + e + 1) sqrt(1 + 2 sigma)` (the larger delay of the pair of samples it reads, and the
//!    square root of the product of the largest row and column sums).
//! 3. A loop of lines `i`, each a read `D_i` and a filter `F_i` (one `L_i = F_i D_i`, a cascade of
//!    weighted norm `q_i`), the matrix `A` of norm `nu` and the input and output of gains `b` and
//!    `c` is `s = b x + A L s`, `y = c^T D s`. If `q = nu max q_i < 1` the Neumann series converges
//!    in the weighted space and `|s| <= |b|_2 / (1 - q) |x|`, so
//!    `B = sqrt(sum (c_i d_i)^2) |b|_2 / (1 - q)`, `d_i` the weighted norm of the output's read.
//! 4. A loop whose lines do not mix (`A` the identity), and so are combs, has a sharper bound in
//!    the weighted absolute sum `|h|_s = sum_k s^k |h[k]|` (a Banach algebra:
//!    `|h_1 * h_2|_s <= |h_1|_s |h_2|_s`), which needs no Cauchy-Schwarz:
//!    `sum_(k >= tau) |h[k]| <= s^-tau |h|_s`. A delay has `s^D`, a first-order section
//!    `|b0| + |b1 - a1 b0| s / (1 - |a1| s)`, a moving linearly interpolated read at most
//!    `(1 + 2 sigma) s^(M + e + 1)` (the largest column sum), and a loop with `q = max |L_i|_s < 1`
//!    has `|h|_s <= |c| |b| / (1 - q)`. A figure takes the lesser of the two bounds at each `rho`.
//! 5. Every `rho` is a bound; the figure is the least over a fixed grid of `rho` and a local search
//!    about its best point. It is longer than the response's ring-out: the bound does not know
//!    which frames the echoes fall in, only that `|h[k]| s^k` is square summable.
//!
//! The first-order terms: the filters add their group delay to the line and `sqrt(1 + 2 sigma)`
//! is the most a frame of modulation can add to a trip; the figure counts both through `q`.

use tutti_units::{Db, Real, Tail};

use crate::Absorption;

/// The fastest a modulated read moves against the frame for which a bound is made: a column
/// of the read's matrix then sums to at most `1 + 2 sigma`.
const MAX_SLOPE: f64 = 1.0 / 3.0;

/// What a linearly interpolated read adds to the weighted norms by moving its delay at most `sigma`
/// frames a frame: `[sqrt(1 + 2 sigma), 1 + 2 sigma]` for the energy and for the absolute sum, or
/// `None` for a slope past one third (no bound).
pub(crate) fn moving_read(slope: f64) -> Option<[f64; 2]> {
    (slope.abs() <= MAX_SLOPE).then(|| {
        let column = 1.0 + 2.0 * slope.abs();
        [<f64 as Real>::sqrt(column), column]
    })
}

/// The `ln s` of the first point of the grid of `rho`: `rho = 0.61`.
const GRID_TOP: f64 = 0.5;
/// The ratio of `ln s` between two points of the grid.
const GRID_RATIO: f64 = 1.6;
/// The points of the grid: `ln s` from 0.5 down to about `3e-12`, loops that keep all but a part in
/// `1e12` of a trip.
const GRID_POINTS: usize = 56;
/// The steps of the local search about the best point.
const REFINE_STEPS: usize = 24;

/// The two figures of a loop at one `rho` that a bound is made of.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Loop {
    /// `ln q`, `q < 1` the weighted norm of one trip.
    pub ln_gain: f64,
    /// The weighted norm from the input to the output's read, before the loop's sum.
    pub reach: f64,
    /// Whether the norm is the weighted energy (item 1: the bound has `1 / sqrt(1 - rho^2)` more)
    /// and not the weighted absolute sum (item 4).
    pub energy: bool,
}

/// What a loop is at one `rho`, by the energy and by the absolute sum; `None` for a norm that is
/// not finite (a pole outside the circle) or a loop that does not contract.
pub(crate) type Norms = [Option<Loop>; 2];

/// `ln` of the bound of the sum of the response's magnitudes, per `|x|`: `B` or
/// `B / sqrt(1 - rho^2)`.
fn ln_total(w: f64, l: Loop) -> Option<f64> {
    let gain = -<f64 as Real>::exp_m1(l.ln_gain);
    let spread = if l.energy {
        -<f64 as Real>::exp_m1(-2.0 * w)
    } else {
        1.0
    };
    (gain > 0.0 && spread > 0.0 && l.reach.is_finite()).then(|| {
        <f64 as Real>::ln(l.reach) - <f64 as Real>::ln(gain) - 0.5 * <f64 as Real>::ln(spread)
    })
}

/// The lesser of the bounds of `norms` at `w`, `ln`; `None` where neither bounds, and `-inf` for a
/// loop that is not heard.
fn ln_least(w: f64, norms: Norms) -> Option<f64> {
    norms
        .into_iter()
        .flatten()
        .map(|l| {
            if l.reach <= 0.0 {
                Some(f64::NEG_INFINITY)
            } else {
                ln_total(w, l)
            }
        })
        .fold(None, |least: Option<f64>, x| match (least, x) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        })
}

/// The least of `f` over the grid and a search about its best point; `f` is `None` where there is
/// no bound.
fn least(f: impl Fn(f64) -> Option<f64>) -> Option<f64> {
    let mut best: Option<(f64, f64)> = None;
    let mut w = GRID_TOP;
    for _ in 0..GRID_POINTS {
        if let Some(v) = f(w) {
            best = match best {
                Some((_, b)) if b <= v => best,
                _ => Some((w, v)),
            };
        }
        w /= GRID_RATIO;
    }
    let (at, mut value) = best?;
    // The best is at most a point of the grid from the least: search between its neighbours.
    let (mut low, mut high) = (at / GRID_RATIO, at * GRID_RATIO);
    let phi = 0.618_033_988_749_894_9;
    let probe = |x: f64, value: &mut f64| -> f64 {
        let v = f(x).unwrap_or(f64::INFINITY);
        *value = value.min(v);
        v
    };
    let (mut a, mut b) = (high - phi * (high - low), low + phi * (high - low));
    let (mut fa, mut fb) = (probe(a, &mut value), probe(b, &mut value));
    for _ in 0..REFINE_STEPS {
        if fa <= fb {
            high = b;
            (b, fb) = (a, fa);
            a = high - phi * (high - low);
            fa = probe(a, &mut value);
        } else {
            low = a;
            (a, fa) = (b, fb);
            b = low + phi * (high - low);
            fb = probe(b, &mut value);
        }
    }
    Some(value)
}

/// The frames after which a response of `at` is under `floor` of the input's peak, by the least
/// over `rho` of the lemma's bound, or `None` where no `rho` makes the loop contract (a loop that
/// loses less than the grid resolves).
pub(crate) fn frames_to(floor: Db, at: impl Fn(f64) -> Norms) -> Option<usize> {
    let ln_floor = <f64 as Real>::ln(floor.to_amplitude().get());
    let frames = least(|w| Some(((ln_least(w, at(w))? - ln_floor) / w).max(0.0)))?;
    // `as` saturates.
    Some(<f64 as Real>::ceil(frames) as usize)
}

/// The most a response adds up to in absolute value, per `|x|`, by the least over `rho` of the
/// lemma's bound without a distance: `B / sqrt(1 - rho^2)`.
pub(crate) fn absolute_sum(at: impl Fn(f64) -> Norms) -> Option<f64> {
    least(|w| ln_least(w, at(w))).map(<f64 as Real>::exp)
}

/// One line of a loop as the bound sees it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Trip {
    /// The frames the line's read reaches back round the loop, with its modulation and what a
    /// processor in the feedback adds.
    pub reach: f64,
    /// The frames the output's read of the line reaches back.
    pub tap: f64,
    /// What a moving read adds to the weighted energy and to the weighted absolute sum:
    /// [`moving_read`], or `[1, 1]`.
    pub read: [f64; 2],
    /// The gain from the input to the line.
    pub input: f64,
    /// The gain from the line's read to its output channel.
    pub output: f64,
    /// The output channel.
    pub channel: usize,
    /// The filter after the read.
    pub absorption: Absorption,
}

impl Trip {
    /// `ln q` of this line at `ln s = w` in the weighted energy and in the weighted absolute sum.
    fn ln_trip(&self, w: f64, s: f64) -> [Option<f64>; 2] {
        let log_trip = |gain: Option<f64>, read: f64| {
            gain.map(|g| <f64 as Real>::ln(g * read) + self.reach * w)
        };
        [
            log_trip(self.absorption.circle_gain(s), self.read[0]),
            log_trip(self.absorption.weighted_sum(s), self.read[1]),
        ]
    }

    /// The weighted norm of the output's read of this line.
    fn tapped(&self, w: f64, norm: usize) -> f64 {
        self.output.abs() * self.read[norm] * <f64 as Real>::exp(self.tap * w)
    }

    /// The gain of a line that is a comb of exact echoes: a read that does not move through a
    /// gain and nothing else. Its response is `b c` at the output's read and `g^(k - 1)` of it at
    /// `k` trips after that, `k >= 0`.
    fn plain_comb(&self) -> Option<f64> {
        (self.read == [1.0; 2])
            .then(|| self.absorption.plain_gain())
            .flatten()
            .filter(|g| g.abs() < 1.0)
    }

    /// The frames a [plain comb](Self::plain_comb) of gain `gain` rings until its echoes' remainder
    /// is `floor` of the input's peak: those past the `n`th (the first is at the output's read, the
    /// `k`th a trip after the `k - 1`th) sum to `|b c| |g|^n / (1 - |g|)`.
    fn comb_frames(&self, gain: f64, floor: Db) -> usize {
        let heard = self.input.abs() * self.output.abs();
        if heard <= 0.0 {
            return 0;
        }
        let level = Db::new(floor.get() - 20.0 * <f64 as Real>::log10(heard));
        let trips = crate::network::all_pass_trips(gain, level);
        // `as` saturates: a gain that never falls saturates the count.
        let trip = <f64 as Real>::ceil(self.reach) as usize;
        trips
            .saturating_mul(trip)
            .saturating_add(<f64 as Real>::ceil(self.tap) as usize)
            .saturating_sub(1)
    }

    /// The line as a loop of its own: a comb, whose input and output are this line's.
    fn alone(&self, w: f64) -> Norms {
        let s = <f64 as Real>::exp(w);
        let [energy, sum] = self.ln_trip(w, s);
        [
            energy.map(|ln_gain| Loop {
                ln_gain,
                reach: self.input.abs() * self.tapped(w, 0),
                energy: true,
            }),
            sum.map(|ln_gain| Loop {
                ln_gain,
                reach: self.input.abs() * self.tapped(w, 1),
                energy: false,
            }),
        ]
    }
}

/// The frames a loop of `trips` rings until it is `floor` of the input's peak, in the lemma's
/// bound. `mixing` is whether the lines feed each other, through a matrix of norm `norm`: the loop
/// is one system whose output is any channel's. Through no matrix the lines are loops of their own
/// and each takes its share of the floor, as the sum of their outputs may add every echo of an
/// input of one sign.
pub(crate) fn loop_tail(mixing: bool, norm: f64, trips: &[Trip], floor: Db) -> Option<usize> {
    if trips.is_empty() {
        return Some(0);
    }
    if !mixing {
        let share = crate::network::share_of(floor, trips.len() as f64);
        let mut longest = 0;
        for t in trips {
            longest = longest.max(match t.plain_comb() {
                Some(gain) => t.comb_frames(gain, share),
                None => frames_to(share, |w| t.alone(w))?,
            });
        }
        return Some(longest);
    }
    frames_to(floor, |w| [mixed(norm, trips, w), None])
}

/// The most a loop's response adds up to, as [`loop_tail`] bounds its frames.
pub(crate) fn loop_sum(mixing: bool, norm: f64, trips: &[Trip]) -> Option<f64> {
    if !mixing {
        let mut sum = 0.0;
        for t in trips {
            sum += match t.plain_comb() {
                Some(gain) => t.input.abs() * t.output.abs() / (1.0 - gain.abs()),
                None => absolute_sum(|w| t.alone(w))?,
            };
        }
        return Some(sum);
    }
    absolute_sum(|w| [mixed(norm, trips, w), None])
}

/// The loop of lines that mix, at `ln s = w`, in the weighted energy.
fn mixed(norm: f64, trips: &[Trip], w: f64) -> Option<Loop> {
    let s = <f64 as Real>::exp(w);
    let mut ln_gain = f64::NEG_INFINITY;
    let mut input = 0.0;
    // The output channels' squared tap norms: a channel's lines are those of its index.
    let mut taps = [0.0f64; crate::MAX_LINES];
    for t in trips {
        ln_gain = ln_gain.max(t.ln_trip(w, s)[0]?);
        input += t.input * t.input;
        let tap = t.tapped(w, 0);
        *taps.get_mut(t.channel)? += tap * tap;
    }
    let most = taps.iter().copied().fold(0.0, f64::max);
    Some(Loop {
        ln_gain: ln_gain + <f64 as Real>::ln(norm),
        reach: <f64 as Real>::sqrt(most * input),
        energy: true,
    })
}

/// The tail of a loop the lemma could not bound: [`Tail::Unbounded`] where the loop never falls (an
/// unmixed loop with a line that loses nothing, or a mixed loop of lines that all lose nothing),
/// and [`Tail::Unknown`] where it falls and the lemma cannot say when (a line that loses a hair, a
/// modulation that costs more a trip than the decay takes away).
pub(crate) fn unproven(mixing: bool, trips: &[Trip]) -> Tail {
    let keeps = |t: &Trip| {
        t.absorption
            .circle_gain(1.0)
            .is_none_or(|g| g >= 1.0 - 1e-12)
    };
    let never_falls = if mixing {
        trips.iter().all(keeps)
    } else {
        trips.iter().any(keeps)
    };
    if never_falls && !trips.is_empty() {
        Tail::Unbounded
    } else {
        Tail::Unknown
    }
}
