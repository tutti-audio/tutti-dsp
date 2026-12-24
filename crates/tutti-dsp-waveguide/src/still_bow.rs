//! The bound on a bowed string's ring-out under a bow that presses and does not move.
//!
//! With a velocity of 0 the differential velocity at the bow is `-(r + l)`, `r` and `l` the two waves
//! that reach it, so the bow sends on `r' = r - rho (r + l)` and `l' = l - rho (r + l)` with `rho`
//! in `[0, 1]`, different every frame where the force or the slip is. That matrix has the
//! eigenvalues 1 and `1 - 2 rho`, so `r'^2 + l'^2 <= r^2 + l^2` at every frame: the bow takes energy
//! or passes it, and never adds any, stuck (`rho` 1) or slipping. But it changes in time, and a
//! stuck bow cuts the string in two, each side with one end's loss a trip, so the string's own tail
//! does not bound it.
//!
//! **The two sides.** With `M` frames a rail and the bow `e` of them from the nut, what the bow
//! sends to the nut returns as `r = G_n l'`, and what it sends to the bridge as `l = G_b r'`, with
//! `G_n = g u^(2e) T(u) A(u)` and `G_b = g u^(2 (M - e)) T(u)`: `u` one frame of delay, `g` an end's
//! gain `sqrt(rho_loop)`, `T = (1 + u) / 2` its average and `A` the tuning stage: the all-pass
//! `(c + u) / (1 + c u)`, or the bowed string's interpolator `u^k ((1 - a) + a u)`.
//!
//! **The bound.** Weight a signal by `s^n`, `||x||^2 = sum x(n)^2 s^(2n)`, `s > 1`; a linear filter
//! gains at most its supremum on `|u| = s`. Let `q` be the larger of the suprema of `G_n` and `G_b`
//! there, below 1. Let the excitation be at most `X` in size and the bow stop at frame 0.
//!
//! - Before it the string is linear, and `r' = (1 + G_n) f / (2 (1 - G_n G_b))`, `f` the excitation
//!   (and `l'` with `G_b`), so by the lemma of `loop_bound` both are at most
//!   `W = X (1 + q) / (2 (1 - g_n g_b) sqrt(1 - s^-2))`, `g_n` and `g_b` the two suprema.
//! - The waves those leave in the string come back to the bow from frame 0 as `z`, with the norm
//!   from frame 0 at most `q` times that of the past: `||z|| <= q W sqrt(2 / (s^2 - 1))`.
//! - From frame 0, `(r, l)` is `z` plus the two sides' answer to `(r', l')`, which the junction keeps
//!   no larger than `(r, l)`: `||(r, l)|| <= q ||(r, l)|| + ||z||`, so it is at most
//!   `V = ||z|| / (1 - q)`, whatever `rho` does, and `(r', l')` too.
//! - The output is the two waves at the pickup, at most `M` frames from the bow, so frame `n` of it
//!   is at most `2 V s^(M - n)`.
//!
//! The tail is the `n` where that is at the floor of `X`. The shortest over the circles is searched
//! as `loop_bound`'s is. A line that writes a negligible word as 0 only takes energy too.

use tutti_units::{Db, Real, Samples, Tail};

use crate::loop_bound::{Fraction, largest_circle, shortest_tail};

/// A bowed string as the tail bound of a still bow reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StillBow {
    /// The rail's length `M`, in frames.
    pub(crate) rail: usize,
    /// The bow's frames `e` from the nut, from 1 to `M - 1`.
    pub(crate) bow: usize,
    /// The gain a round trip keeps before the ends' averages, `rho_loop`.
    pub(crate) gain: f64,
    /// The stage of the tuning's fraction of a frame, `A`.
    pub(crate) tuning: Fraction,
}

impl StillBow {
    /// The natural logs of the suprema of `G_n` and `G_b` on `|u| = s`.
    fn ln_sides(&self, s: f64) -> (f64, f64) {
        let ln_s = <f64 as Real>::ln(s);
        let end = 0.5 * <f64 as Real>::ln(self.gain) + <f64 as Real>::ln(0.5 * (1.0 + s));
        let nut = end + 2.0 * self.bow as f64 * ln_s + self.tuning.ln_sup(s);
        let bridge = end + 2.0 * (self.rail - self.bow) as f64 * ln_s;
        (nut, bridge)
    }

    /// The tail to `floor`: the frames after the bow stops past which the output is under `floor` of
    /// the largest excitation before. A round trip that keeps everything is `Unbounded`.
    pub(crate) fn tail(&self, floor: Db) -> Tail {
        let level = floor.to_amplitude().get();
        if self.gain.is_nan() || self.gain >= 1.0 || level <= 0.0 {
            return Tail::Unbounded;
        }
        if self.gain <= 0.0 {
            // Nothing comes back from either end: the waves leave the rails in one pass.
            return Tail::Finite(Samples::new(2 * self.rail));
        }
        let ln_floor = <f64 as Real>::ln(level);
        let pole = 1.0 / self.tuning.pole().max(f64::MIN_POSITIVE);
        let reach = largest_circle(pole, |s| {
            let (nut, bridge) = self.ln_sides(s);
            nut.max(bridge) < 0.0
        });
        shortest_tail(reach, |s| {
            let (ln_nut, ln_bridge) = self.ln_sides(s);
            let ln_q = ln_nut.max(ln_bridge);
            if ln_q.is_nan() || ln_q >= 0.0 {
                return f64::INFINITY;
            }
            let q = <f64 as Real>::exp(ln_q);
            let ring = -<f64 as Real>::exp_m1(ln_nut + ln_bridge);
            // `1 - s^-2` and `s^2 - 1`.
            let gap = (s - 1.0) * (s + 1.0);
            let past = (1.0 + q) / (2.0 * ring * <f64 as Real>::sqrt(gap / (s * s)));
            let back = q * past * <f64 as Real>::sqrt(2.0 / gap);
            let norm = back / -<f64 as Real>::exp_m1(ln_q);
            let above = <f64 as Real>::ln(2.0 * norm) - ln_floor;
            self.rail as f64 + above.max(0.0) / <f64 as Real>::ln(s)
        })
    }
}
