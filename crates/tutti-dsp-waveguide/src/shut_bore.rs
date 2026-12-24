//! The bound on a clarinet bore's ring-out after the blow stops.
//!
//! With no mouth pressure the reed table is a reflection `rho` in `[0, 1]`, different every frame as
//! the wave that reaches it is, so the loop is not linear and the lemma of `loop_bound` does not
//! reach it. Nor is a small gain to be had: the reflection filter passes DC whole. The bound is the
//! circle criterion for a nonlinearity in a sector, on a circle `|u| = s` just outside the unit
//! circle (`u` one frame of delay).
//!
//! Write `w` for the wave the reed sends into the bore and `G(u) = u^N A(u) H(u)` for the trip: the
//! whole delay `N`, the tuning all-pass `A = (c + u) / (1 + c u)` and the reflection filter
//! `H = (1 - b) / (1 - b u)`, `b = -a`. The wave that comes back to the reed is `-G w`, and with a
//! mouth pressure `p` the reed gives `w - p / 2 = -rho (p / 2 + G w)`. Since `rho` is in `[0, 1]`,
//! `v = w - p / 2` and `y = p / 2 + G w` satisfy `v (v + y) <= 0` at every frame.
//!
//! **Lemma.** Let `Re G(s e^(j t)) >= d - 1` for every `t`, `d > 0`. Then for signals weighted by
//! `s^n`, with norm `||x||^2 = sum x(n)^2 s^(2n)`, the loop `v (v + G v + z) <= 0` gives
//! `||v|| <= ||z|| / d`. *Proof.* Summed over the frames, `<v, (1 + G) v> <= -<v, z>`. Parseval on
//! the circle makes the left side the mean of `Re (1 + G) |V|^2`, at least `d ||v||^2`, and the right
//! is at most `||v|| ||z||`.
//!
//! **The margin `d`.** Take an angle `f` below `pi`, and `t2` such that the phase of
//! `G(s e^(j t))` is at most `f` for `t` in `[-t2, t2]`. The phase of `u^N A` is at most
//! `t (N + s / (s - |c|) + |c| s / (1 - |c| s))`, by the largest rates of its factors' phases, and
//! that of `H` at most both `t b s / (1 - b s)` and `asin(b s)`, so the larger of the two angles
//! these give is a `t2`. Within it `Re G >= g cos f` where `cos f < 0`, and `Re G >= 0` where not,
//! `g` the supremum of `|G|`. Past `t2`, `|H|`, which falls as `t` leaves 0, is at most its value at
//! `t2`, so `|G| <= q` with `q` the product of `s^N`, the supremum of `|A|` and `|H(s e^(j t2))|`.
//! So `d = min(1 - q, 1 + g min(cos f, 0))`. Every `f` gives a margin; the largest of a few is
//! taken.
//!
//! **The tail.** Let the mouth pressure be at most `P` in size and stop at frame 0. Before it, with
//! `z = (1 + G) p / 2` and the norm over the frames before 0, `||z|| <= (1 + g) P / (2 r)`,
//! `r = sqrt(s^2 - 1)`, so `||w|| <= P (1 + (1 + g) / d) / (2 r) = P B`. From frame 0, `z` is the
//! trip's answer to the waves of before, `||z|| <= g P B`, so `||w|| <= g P B / d`. The output is
//! `(1 - H) A u^N w`, so its norm from frame 0 is at most `o P B (1 + g / d)`, `o` the supremum of
//! `|(1 - H) A u^N|`, and one frame `n` of it is at most `s^-n` times that. The tail is the `n` where
//! that is at the floor of `P`. The shortest over the circles is searched as `loop_bound`'s is.
//!
//! A line that writes a negligible word as 0 only shrinks `rho`, which stays in its sector.
//!
//! **The tail from the state.** For [`Clarinet::tail_now`](crate::Clarinet::tail_now) the past is
//! not the worst one but the one the bore holds. From now, with no mouth pressure, `y = G w + z`
//! with `z` the trip's answer to what the line, the all-pass and the filter hold, so `||w|| <= ||z||
//! / d` by the lemma, and the output is `z_o + O w`, `z_o` the output's answer to the same state
//! and `O = (1 - H) A u^N`. A chain with no input obeys `y(n)^2 <= U(n) - s^2 U(n+1)` by the
//! inequality of the `stored` module, so `||z||^2 <= U_z` and `||z_o||^2 <= U_o`, the storages of
//! the chain line, all-pass, `H`, and of the chain line, all-pass, `1 - H`. Then one frame `n` of
//! the output is at most `s^-n (sqrt(U_o) + o sqrt(U_z) / d)`.
//!
//! That falls as slowly as the ceiling does, and `1 / d` is large. A second figure holds at the
//! unit circle: there the frames of delay, the all-pass and `H` each have `gamma = 1` and `rho` is
//! at most 1, so the storage `U` of the trip's chain never grows (the `stored` module's junction
//! rule, with the reed as the junction), and the output, which reads that chain, is at most
//! `sqrt(U sum c_j^2 / W_j)` at every frame from now. It gives no time, only the frame from which
//! the bore is under the floor for good.

use core::f64::consts::PI;

use tutti_units::{Db, Real, Tail};

use crate::loop_bound::{largest_circle, ln_allpass, shortest_tail};

/// The angles `f` tried, each with `-min(cos f, 0)`: `pi / 2`, `7 pi / 10` and `9 pi / 10`. A small
/// angle suits a dark reflection filter, whose `g` grows fast, a large one a long bore.
const PHASES: [(f64, f64); 3] = [
    (0.5 * PI, 0.0),
    (0.7 * PI, 0.587_785_252_292_473_1),
    (0.9 * PI, 0.951_056_516_295_153_5),
];

/// A clarinet's trip as the tail bound reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ShutBore {
    /// The bore's whole delay `N`, in frames.
    pub(crate) whole: usize,
    /// The magnitude `|c|` of the tuning all-pass's coefficient.
    pub(crate) tuning: f64,
    /// The magnitude `b` of the reflection filter's pole.
    pub(crate) pole: f64,
}

/// What the figure of a bore's state takes from its circle `s`: the supremum `o` of the output's
/// transfer from `w` and the margin `d`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StateCircle {
    pub(crate) s: f64,
    pub(crate) out: f64,
    pub(crate) margin: f64,
}

/// The figures of one circle: the natural logs of `g` and `o`, and the margin `d`, at most 0 where
/// there is none.
struct Circle {
    ln_gain: f64,
    ln_out: f64,
    margin: f64,
}

impl ShutBore {
    fn circle(&self, s: f64) -> Circle {
        let (b, c) = (self.pole, self.tuning);
        let ln_delay = self.whole as f64 * <f64 as Real>::ln(s) + ln_allpass(c, s);
        let ln_pass = <f64 as Real>::ln(1.0 - b);
        let ln_gain = ln_delay + ln_pass - <f64 as Real>::ln(1.0 - b * s);
        let gain = <f64 as Real>::exp(ln_gain);
        let delay_rate = self.whole as f64 + s / (s - c) + c * s / (1.0 - c * s);
        let rate = delay_rate + b * s / (1.0 - b * s);
        // The most the reflection filter's phase reaches, `asin(b s)`.
        let lead = <f64 as Real>::atan2(b * s, <f64 as Real>::sqrt((1.0 - b * s) * (1.0 + b * s)));
        let margin = PHASES.iter().fold(f64::NEG_INFINITY, |best, &(f, dip)| {
            let t2 = (f / rate).max((f - lead) / delay_rate);
            // `|1 - b s e^(j t2)|^2` without the cancellation of `1 - cos t2`.
            let half = <f64 as Real>::sin(0.5 * t2);
            let near = (1.0 - b * s) * (1.0 - b * s) + 4.0 * b * s * half * half;
            let ln_past = ln_delay + ln_pass - 0.5 * <f64 as Real>::ln(near);
            best.max((-<f64 as Real>::exp_m1(ln_past)).min(1.0 - dip * gain))
        });
        Circle {
            ln_gain,
            ln_out: ln_delay + <f64 as Real>::ln(b * (1.0 + s) / (1.0 - b * s)),
            margin,
        }
    }

    /// The circle the figure of a bore's state is taken at, nine tenths of the way to the largest
    /// with a margin, with the circle's `o` and `d`. `None` where no circle has a margin: a bore
    /// that loses nothing.
    pub(crate) fn state_circle(&self) -> Option<StateCircle> {
        if self.pole.is_nan() || self.pole <= 0.0 || self.pole >= 1.0 {
            return None;
        }
        let pole = (1.0 / self.pole).min(1.0 / self.tuning.max(f64::MIN_POSITIVE));
        let reach = largest_circle(pole, |s| self.circle(s).margin > 0.0);
        let s = 1.0 + 0.9 * (reach - 1.0);
        let circle = self.circle(s);
        (s > 1.0 && circle.margin > 0.0).then(|| StateCircle {
            s,
            out: <f64 as Real>::exp(circle.ln_out),
            margin: circle.margin,
        })
    }

    /// The tail to `floor`: the frames after the mouth pressure stops past which the output is under
    /// `floor` of the largest pressure. A bore that loses nothing (`pole` 0) is `Unbounded`.
    pub(crate) fn tail(&self, floor: Db) -> Tail {
        let level = floor.to_amplitude().get();
        if self.pole.is_nan() || self.pole <= 0.0 || self.pole >= 1.0 || level <= 0.0 {
            return Tail::Unbounded;
        }
        let ln_floor = <f64 as Real>::ln(level);
        let pole = (1.0 / self.pole).min(1.0 / self.tuning.max(f64::MIN_POSITIVE));
        let reach = largest_circle(pole, |s| self.circle(s).margin > 0.0);
        shortest_tail(reach, |s| {
            let circle = self.circle(s);
            let d = circle.margin;
            if d.is_nan() || d <= 0.0 {
                return f64::INFINITY;
            }
            let g = <f64 as Real>::exp(circle.ln_gain);
            let past = (1.0 + (1.0 + g) / d) / (2.0 * <f64 as Real>::sqrt((s - 1.0) * (s + 1.0)));
            let ln_norm = circle.ln_out + <f64 as Real>::ln(past * (1.0 + g / d));
            (ln_norm - ln_floor) / <f64 as Real>::ln(s)
        })
    }
}
