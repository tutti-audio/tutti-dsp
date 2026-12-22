use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::{ring, ring_summed};
use tutti_units::{Db, Real, Samples, Tail};

use crate::LagrangeOrder;

/// Returns how many frames a feedback loop rings before it falls to the tail floor (-60 dB), when
/// each trip round a loop of `delay` frames keeps `gain` of what it carried.
///
/// The figure is the first echo and then `ceil(ln floor / ln gain)` trips, each as long as the
/// delay and the two extra frames that an interpolated read spreads an echo over; the count may be
/// longer than the real ring-out, never shorter. A gain of 0 is the first echo alone, and a gain
/// of 1 or more never falls: the count saturates to a very large number.
///
/// It is the figure for the first echo of an impulse, which an input of one sign does not stay under:
/// [`echo_train_to_input`] is the figure for every input.
///
/// # Examples
///
/// A loop of 100 frames at a gain of one half falls to the floor (-60 dB) in `ceil(ln 0.001 /
/// ln 0.5) = 10` trips after the first echo, each 102 frames:
///
/// ```
/// use tutti_dsp_delay_line::echo_train;
/// use tutti_units::Samples;
///
/// assert_eq!(echo_train(100, 0.5), Samples::new(11 * 102));
/// // A gain of 0 is the first echo alone.
/// assert_eq!(echo_train(100, 0.0), Samples::new(102));
/// ```
#[must_use]
pub fn echo_train(delay: usize, gain: f64) -> Samples {
    echo_train_spread(delay as f64, 2, gain)
}

/// Like [`echo_train`], for a loop of any length (`trip`, in frames) and any read spread (`spread`,
/// in frames): `ceil((1 + trips)(trip + spread))`, `trips` being `ceil(ln floor / ln gain)`.
///
/// `trip` is the frames round the loop and `spread` the frames a read spreads an echo over beyond it.
/// [`echo_train`] is `spread` 2, a read of four taps; a delay that moves takes a frame more, and a loop
/// that is a trip long with no read of its own takes none. A gain of 0 is the first echo alone, and
/// one of 1 or more never falls (the count saturates).
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::{echo_train, echo_train_spread};
///
/// assert_eq!(echo_train_spread(100.0, 2, 0.5), echo_train(100, 0.5));
/// // A trip of 1.5 frames and a spread of 3: 11 * 4.5 = 49.5, up to 50.
/// assert_eq!(echo_train_spread(1.5, 3, 0.5).get(), 50);
/// ```
#[must_use]
pub fn echo_train_spread(trip: f64, spread: usize, gain: f64) -> Samples {
    echo_train_to(trip, spread, gain, TAIL_FLOOR)
}

/// Like [`echo_train_spread`], to any `floor`: `ceil((1 + trips)(trip + spread))`, `trips` being
/// `ceil(ln(floor) / ln(gain))` with the floor as an amplitude ratio.
///
/// The floor is a level below the first echo, a negative [`Db`] such as -60 or -120: each trip
/// falls by the gain in decibels, so a floor twice as deep takes twice the trips. A floor of 0 dB or
/// above, or a gain of 0, is the first echo alone, and a gain of 1 or more never falls (the count
/// saturates).
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::{echo_train_spread, echo_train_to};
/// use tutti_units::Db;
///
/// // At -60 dB it is `echo_train_spread`; at -120 dB a gain of one half takes 20 trips.
/// assert_eq!(echo_train_to(100.0, 2, 0.5, Db::new(-60.0)), echo_train_spread(100.0, 2, 0.5));
/// assert_eq!(echo_train_to(100.0, 2, 0.5, Db::new(-120.0)).get(), 21 * 102);
/// ```
#[must_use]
pub fn echo_train_to(trip: f64, spread: usize, gain: f64, floor: Db) -> Samples {
    let trips = ring(gain.abs(), floor).to_samples_ceil().get() as f64;
    // `as` saturates, so a gain too close to 1 gives the longest count and not a wrapped one.
    Samples::new(<f64 as Real>::ceil((1.0 + trips) * (trip + spread as f64)) as usize)
}

/// The most frames a count of trips is searched over before the figure saturates.
const MAX_TRIPS: usize = 1 << 20;

/// The frames a loop of `trip` frames rings after its input stops, until nothing it can still output
/// is above `floor` of the input's peak, whatever the input: `ceil((1 + trips)(trip + spread))`.
///
/// [`echo_train_to`] reads `floor` against the first echo of an impulse. An input of one sign adds
/// every echo of the loop at once: the echoes past the `n`th are `gain^n` as high each, and they
/// sum to `gain^n / (1 - gain)` (a full-scale step through a loop of gain 0.9 reads 10). `trips` is
/// the `n` where that sum is at `floor`, as [`ring_summed`](tutti_dsp_section::ring_summed()) gives it.
///
/// A read of fewer than 3 taps (no read, or linear) has weights that do not change sign, so a pass
/// keeps `gain` of the peak and the sum above holds. A read of more taps has negative weights and a
/// pass may keep more than `gain` of the peak; the sum is then bounded through the read's response,
/// which has a magnitude of at most 1 at every frequency (a cubic Hermite read, or a Lagrange read of
/// any order the line offers): the `n + 1` passes of echo `n` are a response of `(n + 1)(taps - 1) + 1`
/// frames and a total energy of at most 1, so its absolute sum is at most the square root of its
/// length. The figure holds for a loop that does not change in time (its feedback may); for one whose
/// delay moves see [`echo_train_to_input_moving`]. A gain of 0 or a floor at 0 dB or above is the first
/// echo alone, and a gain of 1 or more saturates.
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::{echo_train_to, echo_train_to_input};
/// use tutti_units::Db;
///
/// // A gain of one half: the sum past an echo is twice it, one trip more than the echo alone.
/// let floor = Db::new(-60.0);
/// assert_eq!(
///     echo_train_to_input(100.0, 2, 2, 0.5, floor).get(),
///     echo_train_to(100.0, 2, 0.5, floor).get() + 102
/// );
/// // No feedback is the first echo alone.
/// assert_eq!(echo_train_to_input(100.0, 2, 2, 0.0, floor).get(), 102);
/// ```
#[must_use]
pub fn echo_train_to_input(trip: f64, spread: usize, taps: usize, gain: f64, floor: Db) -> Samples {
    let trips = echoes_to_input(gain.abs(), taps, floor);
    // `as` saturates, so a gain too close to 1 gives the longest count and not a wrapped one.
    Samples::new(<f64 as Real>::ceil((1.0 + trips) * (trip + spread as f64)) as usize)
}

/// Like [`echo_train_to_input`], for a loop whose delay moves, or [`Tail::Unknown`] where no figure
/// is proven and [`Tail::Unbounded`] for a gain of 1 or more.
///
/// A moving read has no response to take the energy of: a delay that moves squeezes and stretches the
/// signal, so a pass may keep more energy than it took in. What bounds it is the most one pass keeps
/// of the peak, the sum of its weights' absolute values at the worst fraction,
/// [`LagrangeOrder::weight_sum`](crate::LagrangeOrder::weight_sum) for the read of `taps` frames (1
/// for fewer than 3 taps, where no weight is negative; `sqrt(taps)` past 8, which a response of
/// magnitude at most 1 allows). Call it `k`. The loop's output is read through one more pass than
/// the loop makes, so echo `n` (the paths of `n` trips) is at most `gain^n k^(n + 1)` of the peak at
/// every frame, whatever the delay does (a bound on every input, since each read weighs the frames it
/// reads by at most `k` in all), and the echoes from the `n`th on sum to at most
/// `k (k gain)^n / (1 - k gain)`. The figure is the trips `n` where that is at `floor`, each as long
/// as `trip + spread`: a pass takes at most that many frames, so the frames past `(1 + n)` of them
/// hold only paths of more than `n` trips, which is one trip fewer than the sum covers.
///
/// Where `k gain` is 1 or more the bound does not fall. No other is known for a read that moves at an
/// unlimited rate (the passes of a worst path may all land at the fraction where the read weighs
/// most, and a path of cancelling weights is not excluded), so the answer is [`Tail::Unknown`]: the
/// ring does fade at a gain under 1, but no length is claimed that is not proven. For a cubic read
/// that is a gain of 0.8 and over, and for the highest Lagrange orders 0.672 and over. A gain of 0 or
/// a floor at 0 dB or above is the first echo alone, and a gain of 1 or more never fades.
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::{echo_train_to_input, echo_train_to_input_moving};
/// use tutti_units::{Db, Samples, Tail};
///
/// let floor = Db::new(-60.0);
/// // A read of non-negative weights is the same moving or not.
/// assert_eq!(
///     echo_train_to_input_moving(100.0, 2, 2, 0.5, floor),
///     Tail::Finite(echo_train_to_input(100.0, 2, 2, 0.5, floor))
/// );
/// // A cubic read at 0.7 keeps 1.25 * 0.7 = 0.875 of the peak a pass.
/// let Tail::Finite(moving) = echo_train_to_input_moving(100.0, 3, 4, 0.7, floor) else {
///     unreachable!()
/// };
/// assert!(moving > Samples::new(40 * 103));
/// // At 0.8 and over a pass may keep all of it: no figure is proven.
/// assert_eq!(echo_train_to_input_moving(100.0, 3, 4, 0.8, floor), Tail::Unknown);
/// ```
#[must_use]
pub fn echo_train_to_input_moving(
    trip: f64,
    spread: usize,
    taps: usize,
    gain: f64,
    floor: Db,
) -> Tail {
    if gain.abs() >= 1.0 {
        return Tail::Unbounded;
    }
    if taps < 3 {
        // No negative weight: a pass keeps `gain` whatever the delay does.
        return Tail::Finite(echo_train_to_input(trip, spread, taps, gain, floor));
    }
    let level = floor.to_amplitude().get();
    let gain = gain.abs();
    let trips = if gain <= 0.0 || level >= 1.0 {
        0.0
    } else {
        let peak = read_weight_sum(taps);
        let kept = peak * gain;
        if kept >= 1.0 {
            return Tail::Unknown;
        }
        // `k (k gain)^(n + 1) / (1 - k gain)` at `floor`.
        let n = <f64 as Real>::ln(level * (1.0 - kept) / peak) / <f64 as Real>::ln(kept);
        <f64 as Real>::ceil(n).max(0.0)
    };
    Tail::Finite(Samples::new(
        // `as` saturates.
        <f64 as Real>::ceil((1.0 + trips) * (trip + spread as f64)) as usize,
    ))
}

/// The most a pass of a read of `taps` frames keeps of the peak: the sum of its weights' absolute
/// values at the worst fraction. A read of fewer than 3 taps has no negative weight and keeps 1; the
/// reads of 3 to 8 taps are the Lagrange orders of [`LagrangeOrder::weight_sum`] (the cubic Hermite
/// read of 4 taps weighs `1 + t (1 - t)`, the same 5/4 as the order 3 read); a response of magnitude
/// at most 1 has weights of energy at most 1, so more taps keep at most `sqrt(taps)`.
fn read_weight_sum(taps: usize) -> f64 {
    match u8::try_from(taps.saturating_sub(1))
        .ok()
        .and_then(LagrangeOrder::new)
    {
        Some(order) => order.weight_sum(),
        None if taps < 3 => 1.0,
        None => <f64 as Real>::sqrt(taps as f64),
    }
}

/// The echoes after the first that carry any of the most the loop can output past the figure: the
/// least `n` where the sum of the echoes past the `n`th is at `floor`, for a read that stays as it is.
fn echoes_to_input(gain: f64, taps: usize, floor: Db) -> f64 {
    let level = floor.to_amplitude().get();
    if gain <= 0.0 || level >= 1.0 {
        return 0.0;
    }
    if gain >= 1.0 {
        return usize::MAX as f64;
    }
    let first = ring_summed(gain, floor).to_samples_ceil().get();
    if taps < 3 {
        return first as f64;
    }
    let sum = |n: usize| echo_sum(gain, taps, n);
    // The sum is at least the plain one: the count starts there and only goes up, doubling its step
    // until the sum is at the floor and then halving it. Any count where the sum is at the floor is
    // a bound, so the search needs no monotone sum to be right, only to be short.
    let (mut low, mut step) = (first, 1usize);
    if sum(low) <= level {
        return low as f64;
    }
    let mut high = low + step;
    while sum(high) > level {
        (low, step) = (high, step * 2);
        high = low + step;
        if high - first > MAX_TRIPS {
            return usize::MAX as f64;
        }
    }
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if sum(mid) > level {
            low = mid;
        } else {
            high = mid;
        }
    }
    high as f64
}

/// The most the echoes past the `n`th add up to for a read of `taps` frames at rest, as a fraction of
/// the peak: the sum of `gain^k sqrt(S_k)` for `k >= n + 1`, `S_k = (k + 1)(taps - 1) + 1` the frames of the
/// response of `k` trips, with `sqrt(S_k)` taken as `sqrt(S_j)(1 + (k - j)(taps - 1) / (2 S_j))` (the
/// tangent above a square root): `gain^j sqrt(S_j) (1 / (1 - gain) + c gain / (1 - gain)^2)`, `c = (taps -
/// 1) / (2 S_j)`, at `j = n + 1`.
fn echo_sum(gain: f64, taps: usize, n: usize) -> f64 {
    let j = (n + 1) as f64;
    let length = (j + 1.0) * (taps - 1) as f64 + 1.0;
    let c = (taps - 1) as f64 / (2.0 * length);
    let left = 1.0 - gain;
    <f64 as Real>::exp(j * <f64 as Real>::ln(gain))
        * <f64 as Real>::sqrt(length)
        * (1.0 / left + c * gain / (left * left))
}

/// The frames a loop of `trip` frames rings until the output past them is at `floor` of the input's
/// peak for every input, when the echoes past the `n`th add up to `scale gain^n` at most: `ceil((1 +
/// n)(trip + spread))`, `n` the least count with `scale gain^n` at `floor`.
///
/// `scale` is what the echoes past the `n`th sum to in units of `gain^n`: `1 / (1 - gain)` for the
/// echoes `gain^k` of a feedback comb ([`echo_train_to_input`]), `1 + gain` for those of a Schroeder
/// all-pass, `(1 - gain^2) gain^(k - 1)`. A gain of 0 or a floor at 0 dB or above with `scale` at most
/// 1 is the first echo alone, and a gain of 1 or more saturates.
pub(crate) fn echo_train_scaled(
    trip: f64,
    spread: usize,
    gain: f64,
    scale: f64,
    floor: Db,
) -> Samples {
    let gain = gain.abs();
    let level = floor.to_amplitude().get();
    let trips = if scale <= level || gain <= 0.0 {
        0.0
    } else if gain >= 1.0 {
        usize::MAX as f64
    } else {
        <f64 as Real>::ceil(<f64 as Real>::ln(level / scale) / <f64 as Real>::ln(gain))
    };
    // `as` saturates.
    Samples::new(<f64 as Real>::ceil((1.0 + trips) * (trip + spread as f64)) as usize)
}

/// The fractions of the widest `ln z` that [`echo_train_damped`] tries.
const LADDER: [f64; 8] = [0.9, 0.7, 0.5, 0.35, 0.25, 0.12, 0.06, 0.03];

/// The frames a feedback comb of `delay` frames and gain `gain` rings, with a one-pole of pole `pole`
/// (`s = (1 - pole) y + pole s`) in its loop, until the output past them is at `floor` of the input's
/// peak for every input; `None` where no candidate below proves one.
///
/// The impulse response is `gain^m` times the `m`th power of the one-pole at frame `(m + 1) delay`, and
/// the power is the law of the sum `S_m` of `m` geometric variables (`P(j) = (1 - pole) pole^j`, mass 1,
/// no negative weight). The most an input of peak 1 holds past frame `T` is the response's absolute sum
/// past it, `sum_m gain^m P(S_m > T - (m + 1) delay)`. Chernoff's bound for any `z` in `1 .. 1 / pole` is
/// `P(S_m >= s) <= z^-s ((1 - pole) / (1 - pole z))^m`, so the sum is at most `z^(delay - T) / (1 - q)`
/// with `q = gain z^delay (1 - pole) / (1 - pole z)`, which is under 1 for `z` near 1. The figure is the
/// least `T` over eight `z` that the ladder `LADDER` places between 1 and `a0 = -ln(gain) / (delay + pole
/// / (1 - pole))` (the `ln z` past which `q` is over 1, since `(1 - pole) / (1 - pole z)` is at least
/// `z^(pole / (1 - pole))`) and under `1 / pole`, where that is at the floor. A pole of 0 is the plain comb of [`echo_train_to_input`].
pub(crate) fn echo_train_damped(delay: f64, gain: f64, pole: f64, floor: Db) -> Option<Samples> {
    let (gain, level) = (gain.abs(), floor.to_amplitude().get());
    if pole <= 0.0 {
        return Some(echo_train_to_input(delay, 2, 1, gain, floor));
    }
    if gain <= 0.0 || level >= 1.0 {
        return Some(Samples::new(<f64 as Real>::ceil(delay) as usize + 2));
    }
    if gain >= 1.0 || pole >= 1.0 {
        return None;
    }
    let (ln, exp) = (<f64 as Real>::ln, <f64 as Real>::exp);
    let widest = f64::min(-ln(gain) / (delay + pole / (1.0 - pole)), -ln(pole));
    let mut best = f64::INFINITY;
    for fraction in LADDER {
        let a = widest * fraction;
        let q = gain * exp(a * delay) * (1.0 - pole) / (1.0 - pole * exp(a));
        if q < 1.0 {
            best = best.min(delay - ln(level * (1.0 - q)) / a);
        }
    }
    // `as` saturates.
    best.is_finite()
        .then(|| Samples::new(<f64 as Real>::ceil(best) as usize + 1))
}

/// Like [`echo_train`], but without rounding the number of trips up to a whole number:
/// `ceil((1 + x)(trip + 2))` for `x = ln floor / ln gain`.
///
/// It is the figure for a loop whose gain follows its trip, so that every trip falls 60 dB in the
/// same time (see [`loop_gain`](crate::loop_gain)). The trips to the floor of [`echo_train`] are a whole count,
/// which steps by one where `x` crosses a whole number, so
/// its figure falls by a trip as the trip lengthens there; this one is continuous and convex in the
/// trip for such a gain (a trip `t` gives `(1 + c / t)(t + 2)` for a constant `c`), so a figure
/// that rises with the trip never steps down, and it is never longer than [`echo_train`]'s.
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::echo_train_smooth;
///
/// // ln 0.001 / ln 0.5 = 9.97 trips: (1 + 9.97) * 102 = 1118.9, up to 1119 (the rounded count
/// // of `echo_train` is 11 * 102 = 1122).
/// assert_eq!(echo_train_smooth(100.0, 0.5).get(), 1119);
/// ```
#[must_use]
pub fn echo_train_smooth(trip: f64, gain: f64) -> Samples {
    let x = ring(gain.abs(), TAIL_FLOOR).get();
    // `as` saturates.
    Samples::new(<f64 as Real>::ceil((1.0 + x) * (trip + 2.0)) as usize)
}

#[cfg(test)]
mod tests;
