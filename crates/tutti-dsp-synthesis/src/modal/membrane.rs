//! The modes of a drum head: designs of [`Modes`] from the physics of a membrane.

use alloc::vec::Vec;

use tutti_units::{FrequencyRatio, Gain, Hz, Normalized, Real, Seconds};

use super::{Mode, ModeCount, Modes};

/// `J_m(x)` by Bessel's integral, `(1/pi) int_0^pi cos(m t - x sin t) dt`, which for a periodic
/// integrand the trapezoid rule over `n` equal steps of the full period evaluates to the
/// round-off once `n` exceeds `x + m` by a few tens (the error is of the order of `J_(n-m)(x)`).
fn bessel_j(m: u32, x: f64) -> f64 {
    let n = x.abs().ceil() as usize + m as usize + 48;
    let step = core::f64::consts::TAU / n as f64;
    let sum: f64 = (0..n)
        .map(|k| {
            let t = step * k as f64;
            <f64 as Real>::cos(f64::from(m) * t - x * <f64 as Real>::sin(t))
        })
        .sum();
    sum / n as f64
}

/// The zero of `J_m` in `[lo, hi]`, which brackets exactly one, by bisection to the spacing of
/// adjacent floats.
fn refine(m: u32, mut lo: f64, mut hi: f64) -> f64 {
    let positive_at_lo = bessel_j(m, lo) > 0.0;
    // 100 halvings take the bracket below any spacing of the doubles in range.
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if (bessel_j(m, mid) > 0.0) == positive_at_lo {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The positive zeros of `J_0 ..= J_m` no larger than `limit`, `(m, zero)` in no order.
///
/// `J_m` has no zero below `m`, and the zeros are `pi` apart or more at the scale of the scan, so a
/// step of 0.05 finds each as a change of sign.
fn zeros_up_to(limit: f64) -> Vec<(u32, f64)> {
    const STEP: f64 = 0.05;
    let mut zeros = Vec::new();
    for m in 0..=limit as u32 {
        let mut x = f64::from(m).max(STEP);
        let mut here = bessel_j(m, x);
        while x < limit {
            let next = (x + STEP).min(limit);
            let there = bessel_j(m, next);
            if (here > 0.0) != (there > 0.0) {
                zeros.push((m, refine(m, x, next)));
            }
            (x, here) = (next, there);
        }
    }
    zeros
}

/// The frequencies of the first `count` modes as ratios of the lowest, with the number `(m, n)` of
/// each, in ascending order of frequency.
fn lowest(mut modes: Vec<(f64, u32, u32)>, count: ModeCount) -> Vec<(f64, u32, u32)> {
    modes.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    modes.truncate(usize::from(count.get()));
    modes
}

/// A membrane's modes at the frequency ratios `modes` give (the first the fundamental `1`): each
/// at `fundamental` times its ratio, with the decay of the fundamental scaled by `ratio^-damping`
/// and unit gain.
fn modes_of(
    ratios: &[(f64, u32, u32)],
    fundamental: Hz,
    decay: Seconds,
    damping: Normalized,
) -> Modes {
    let first = ratios[0].0;
    let table: Vec<Mode> = ratios
        .iter()
        .map(|&(ratio, _, _)| {
            let ratio = ratio / first;
            Mode::new(
                Hz::new(fundamental.get() * ratio),
                Seconds::new(decay.get() * <f64 as Real>::powf(ratio, -damping.get())),
                Gain::UNITY,
            )
        })
        .collect();
    // The table has `count` modes, which is in range.
    Modes(table.into())
}

impl Modes {
    /// The modes of a circular membrane clamped at its rim: `count` of them from the lowest, at the
    /// frequencies `fundamental * j(m, n) / j(0, 1)`, where `j(m, n)` is the `n`-th positive zero of
    /// the Bessel function `J_m` (Fletcher and Rossing, *The Physics of Musical Instruments*, the
    /// drum chapter: the frequency of the mode with `m` nodal diameters and `n` nodal circles is
    /// proportional to the zero). The ratios are 1, 1.5934, 2.1355, 2.2954, 2.6531, 2.9173, ...
    ///
    /// Each zero is found at design time by bisection on `J_m` evaluated by Bessel's integral to the
    /// round-off, so the ratios are exact to a few ulps; the design allocates. A mode with
    /// `m > 0` is a pair of degenerate shapes (`cos` and `sin` of `m` times the angle) and is one
    /// mode here. `decay` is the T60 of the fundamental; the T60 of a mode at ratio `r` is
    /// `decay * r^-damping`, so `damping` 0 gives every mode the same decay and 1 a decay inversely
    /// proportional to the frequency (a loss per cycle that does not change). Every gain is unity,
    /// which a drum struck so that all modes are excited equally would give. A mode at or above
    /// the Nyquist frequency of the bank's rate is silent, as for any mode.
    ///
    /// The zeros were checked against the four-decimal table of the first five zeros of `J_0` to
    /// `J_3` that MathWorld prints; the table of Abramowitz and Stegun 9.5 was not read.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{ModeCount, Modes};
    /// use tutti_units::{Hz, Normalized, Seconds};
    ///
    /// let drum = Modes::circular_membrane(
    ///     Hz::new(100.0),
    ///     Seconds::new(1.0),
    ///     ModeCount::new(4).unwrap(),
    ///     Normalized::new(0.5).unwrap(),
    /// );
    /// let ratios: Vec<f64> = drum.as_slice().iter().map(|m| m.frequency.get() / 100.0).collect();
    /// // J_1's first zero over J_0's first: 3.8317 / 2.4048.
    /// assert!((ratios[1] - 1.5934).abs() < 1e-4);
    /// ```
    #[must_use]
    pub fn circular_membrane(
        fundamental: Hz,
        decay: Seconds,
        count: ModeCount,
        damping: Normalized,
    ) -> Self {
        // The `count`-th smallest zero is at most this: every zero of `J_m` is above `m`, and the
        // `n`-th zero of `J_0` is below `n pi`; the scan doubles until it holds `count` zeros.
        let mut limit = 16.0;
        let mut zeros = zeros_up_to(limit);
        while zeros.len() < usize::from(count.get()) {
            limit *= 2.0;
            zeros = zeros_up_to(limit);
        }
        // Zeros above the `count`-th smallest do not matter, and the scan holds every zero up to
        // `limit`, so the smallest `count` of them are the first `count` modes.
        let table = zeros.into_iter().map(|(m, zero)| (zero, m, 0)).collect();
        modes_of(&lowest(table, count), fundamental, decay, damping)
    }

    /// The modes of a rectangular membrane clamped at its edges, `count` of them from the lowest, at
    /// the frequencies proportional to `sqrt((m / Lx)^2 + (n / Ly)^2)` for `m, n >= 1`, with `aspect`
    /// the ratio `Ly / Lx` of its sides (the inverse gives the same modes, the sides swapped), the lowest (1, 1) at `fundamental`. A square has the
    /// degenerate pairs `(m, n)` and `(n, m)` at the same frequency, both in the table. `decay` and
    /// `damping` are as for [`circular_membrane`](Self::circular_membrane). Allocates.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{ModeCount, Modes};
    /// use tutti_units::{FrequencyRatio, Hz, Normalized, Seconds};
    ///
    /// let square = Modes::rectangular_membrane(
    ///     Hz::new(100.0),
    ///     FrequencyRatio::new(1.0).unwrap(),
    ///     Seconds::new(1.0),
    ///     ModeCount::new(3).unwrap(),
    ///     Normalized::new(0.0).unwrap(),
    /// );
    /// // (1, 2) and (2, 1) ring at the same frequency, sqrt(5 / 2) times the fundamental.
    /// assert_eq!(square.as_slice()[1].frequency, square.as_slice()[2].frequency);
    /// ```
    #[must_use]
    pub fn rectangular_membrane(
        fundamental: Hz,
        aspect: FrequencyRatio,
        decay: Seconds,
        count: ModeCount,
        damping: Normalized,
    ) -> Self {
        // A mode with `m` or `n` above `count` has `count` modes below it (the same `n` or `m` with
        // the other index from 1 to `count`), so the lowest `count` have both within it.
        let top = u32::from(count.get());
        let aspect = aspect.get();
        let table = (1..=top)
            .flat_map(|m| (1..=top).map(move |n| (m, n)))
            .map(|(m, n)| {
                let along = f64::from(m);
                let across = f64::from(n) / aspect;
                (<f64 as Real>::sqrt(along * along + across * across), m, n)
            })
            .collect();
        modes_of(&lowest(table, count), fundamental, decay, damping)
    }
}

#[cfg(test)]
mod tests;
