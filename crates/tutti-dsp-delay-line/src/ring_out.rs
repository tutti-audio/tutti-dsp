use tutti_dsp_section::ring_summed;
use tutti_units::{Db, Real, Samples, Tail};

use crate::LagrangeOrder;
use crate::feedback_line::{PEAK_REACH, limit_above, pass_gain};

/// The most frames a count of trips is searched over before the figure saturates.
const MAX_TRIPS: usize = 1 << 20;

/// Returns how long a feedback loop keeps sounding after its input stops.
///
/// This is its *tail*, in frames, until nothing it can still output is above `floor` of the
/// input's peak, whatever the input. The answer may be longer than the real tail but never
/// shorter. The crate's filters already have a `tail` method; use this for a loop you built
/// yourself whose delay does not move (its feedback may). For a moving delay use
/// [`echo_train_to_input_moving`], and for a [`FeedbackLine`](crate::FeedbackLine),
/// [`echo_train_to_input_limited`].
///
/// - `trip` is the loop length in frames.
/// - `spread` is how many extra frames one pass may smear a sound over. The crate's own loops pass
///   2.
/// - `taps` is how many stored values one read combines ([`InterpolationMode::taps`]).
/// - `gain` is the feedback. Its sign is ignored.
/// - `floor` is a level in decibels, for example -60.
///
/// A gain of 0 gives one pass. A gain of 1 or more never dies, and the result saturates at the
/// largest count.
///
/// [`InterpolationMode::taps`]: crate::InterpolationMode::taps
///
/// # Examples
///
/// At a gain of one half, the echoes after the 11th add up to less than -60 dB:
///
/// ```
/// use tutti_dsp_delay_line::echo_train_to_input;
/// use tutti_units::Db;
///
/// let floor = Db::new(-60.0);
/// // The first echo and 11 more, each of 100 + 2 frames.
/// assert_eq!(echo_train_to_input(100.0, 2, 2, 0.5, floor).get(), 12 * 102);
/// // No feedback: the first echo only.
/// assert_eq!(echo_train_to_input(100.0, 2, 2, 0.0, floor).get(), 102);
/// ```
///
/// # Algorithm
///
/// The result is `ceil((1 + trips)(trip + spread))`. `floor` is read against the peak of the input
/// and not against the first echo, because an input that stays on one side of zero adds up all the
/// echoes: a full-scale step through a loop of gain 0.9 reads 10. So `trips` is the `n` at which
/// the echoes after the `n`th, `gain^n / (1 - gain)` in sum, are at `floor`
/// ([`ring_summed`](tutti_dsp_section::ring_summed())). A floor of 0 dB or above still counts the
/// echoes past it, the same way.
///
/// A read of fewer than 3 taps has no negative weights, so a pass keeps exactly `gain` of the peak.
/// A read of more taps can keep more. The sum is then bounded through the read's frequency
/// response, which is at most 1 everywhere: echo `n` is a response of `(n + 1)(taps - 1) + 1`
/// frames with a total energy of at most 1, so its absolute sum is at most the square root of that
/// length. A count that would take more than 2^20 further passes saturates.
#[must_use]
pub fn echo_train_to_input(trip: f64, spread: usize, taps: usize, gain: f64, floor: Db) -> Samples {
    let trips = echoes_to_input(gain.abs(), taps, floor);
    // `as` saturates, so a gain too close to 1 gives the longest count and not a wrapped one.
    Samples::new(<f64 as Real>::ceil((1.0 + trips) * (trip + spread as f64)) as usize)
}

/// Returns how long a feedback loop with a moving delay keeps sounding after its input stops.
///
/// It is [`echo_train_to_input`] for a plain loop ([`DelayLine::tick`](crate::DelayLine::tick))
/// whose delay changes, with the same arguments. It returns:
///
/// - [`Tail::Finite`] when a length is proven: always for a gain under 1 with fewer than 3 taps.
/// - [`Tail::Unknown`] when a cubic or higher read could let a moving delay keep the sound going.
///   For a cubic read that is a gain of 0.8 or more, and for the highest Lagrange orders 0.672 or
///   more.
/// - [`Tail::Unbounded`] for a gain of 1 or more.
///
/// A [`FeedbackLine`](crate::FeedbackLine) limits its feedback and so has a length at every gain
/// under 1: see [`echo_train_to_input_limited`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::{echo_train_to_input, echo_train_to_input_moving};
/// use tutti_units::{Db, Samples, Tail};
///
/// let floor = Db::new(-60.0);
/// // With a linear read, moving the delay changes nothing.
/// assert_eq!(
///     echo_train_to_input_moving(100.0, 2, 2, 0.5, floor),
///     Tail::Finite(echo_train_to_input(100.0, 2, 2, 0.5, floor))
/// );
/// // A cubic read at 0.7 can keep 1.25 * 0.7 = 0.875 of the peak on each pass.
/// let Tail::Finite(moving) = echo_train_to_input_moving(100.0, 3, 4, 0.7, floor) else {
///     unreachable!()
/// };
/// assert!(moving > Samples::new(40 * 103));
/// // At 0.8 it may keep all of it, so no length is claimed.
/// assert_eq!(echo_train_to_input_moving(100.0, 3, 4, 0.8, floor), Tail::Unknown);
/// ```
///
/// # Algorithm
///
/// A moving delay squeezes and stretches the signal, so the only bound is on the peak. Let `k` be
/// the most one read can multiply it by ([`LagrangeOrder::weight_sum`](crate::LagrangeOrder::weight_sum)
/// for the read of `taps` values, 1 for fewer than 3 taps, `sqrt(taps)` past 8 taps). The output is
/// read one time more than the loop goes round, so echo `n` is at most `gain^n k^(n + 1)` of the
/// input's peak, and the echoes from the `n`th on sum to at most `k (k gain)^n / (1 - k gain)`. The
/// figure is the `n` at which that is at `floor`, times `trip + spread`, plus one pass.
///
/// Where `k gain` is 1 or more, no bound holds for every movement of the delay. Moved at audio
/// rate, each new value can be read through the weights that add up what the line holds, and the
/// loop grows in silence without limit (for example a cubic read swept at half the sample rate at a
/// gain of 0.85, or at 2.4 kHz at a gain of 0.99, both at 48 kHz). A delay that moves slowly may
/// well fade, but that is not proven, so the answer is [`Tail::Unknown`].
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
    let (peak, gain) = (read_weight_sum(taps), gain.abs());
    if peak * gain >= 1.0 {
        return Tail::Unknown;
    }
    Tail::Finite(echo_train_passes(
        trip + spread as f64,
        peak,
        peak * gain,
        floor,
    ))
}

/// Returns how long a [`FeedbackLine`](crate::FeedbackLine) loop keeps sounding after its input
/// stops, however its delay moves.
///
/// `trip` is the longest delay in frames. `moving` says whether the delay changes. The other
/// arguments are those of [`echo_train_to_input`]. The result is [`Tail::Finite`] for every gain
/// under 1, and [`Tail::Unbounded`] for a gain of 1 or more.
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::{echo_train_to_input, echo_train_to_input_limited};
/// use tutti_units::{Db, Samples, Tail};
///
/// let floor = Db::new(-60.0);
/// // A cubic loop at 0.5 with a still delay is never limited.
/// assert_eq!(
///     echo_train_to_input_limited(100.0, 3, 4, 0.5, false, floor),
///     Tail::Finite(echo_train_to_input(100.0, 3, 4, 0.5, floor))
/// );
/// // At 0.9 the limit keeps each pass to 0.975, and a pass is at most 100 + 3 + 1288 frames.
/// assert_eq!(
///     echo_train_to_input_limited(100.0, 3, 4, 0.9, true, floor),
///     Tail::Finite(Samples::new(429 * 1391))
/// );
/// ```
///
/// # Algorithm
///
/// Let `w` be the weight sum of a read of `taps` values (1 for fewer than 3 taps). A pass keeps at
/// most `p = min(w gain, (3 + gain) / 4)` of the peak it reads. Up to a gain of `3 / (4w - 1)`
/// nothing is limited, and the figure is that of [`echo_train_to_input`], or of
/// [`echo_train_to_input_moving`] when `moving`. Above it the limit may act, moving or not. A pass
/// then reads at most `T = trip + spread + 1288` frames back, the reach of the limit's window. So
/// an input of peak 1 leaves at most `p^(n + 1) / (1 - p)` in the line from `n T` frames after it
/// stops, and the figure is `(1 + n) T` for the least `n` where `w p^n / (1 - p)` is at `floor`.
#[must_use]
pub fn echo_train_to_input_limited(
    trip: f64,
    spread: usize,
    taps: usize,
    gain: f64,
    moving: bool,
    floor: Db,
) -> Tail {
    let gain = gain.abs();
    if gain >= 1.0 {
        return Tail::Unbounded;
    }
    let weights = read_weight_sum(taps);
    if gain <= limit_above(weights) {
        return if moving {
            echo_train_to_input_moving(trip, spread, taps, gain, floor)
        } else {
            Tail::Finite(echo_train_to_input(trip, spread, taps, gain, floor))
        };
    }
    Tail::Finite(echo_train_passes(
        trip + (spread + PEAK_REACH) as f64,
        weights,
        pass_gain(weights, gain),
        floor,
    ))
}

/// The frames of `1 + n` passes of `trip` frames, `n` the least count where `peak kept^n / (1 -
/// kept)` is at `floor`: `kept` is what a pass keeps of the peak, under 1, and `peak` what the
/// output's read may add to it.
fn echo_train_passes(trip: f64, peak: f64, kept: f64, floor: Db) -> Samples {
    let level = floor.to_amplitude().get();
    let passes = if kept <= 0.0 {
        0.0
    } else {
        let n = <f64 as Real>::ln(level * (1.0 - kept) / peak) / <f64 as Real>::ln(kept);
        <f64 as Real>::ceil(n).max(0.0)
    };
    // `as` saturates.
    Samples::new(<f64 as Real>::ceil((1.0 + passes) * trip) as usize)
}

/// The most a pass of a read of `taps` frames keeps of the peak: the sum of its weights' absolute
/// values at the worst fraction. A read of fewer than 3 taps has no negative weight and keeps 1; the
/// reads of 3 to 8 taps are the Lagrange orders of [`LagrangeOrder::weight_sum`] (the cubic Hermite
/// read of 4 taps weighs `1 + t (1 - t)`, the same 5/4 as the order 3 read); a response of magnitude
/// at most 1 has weights of energy at most 1, so more taps keep at most `sqrt(taps)`.
pub(crate) fn read_weight_sum(taps: usize) -> f64 {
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
    if gain <= 0.0 {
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
/// all-pass, `(1 - gain^2) gain^(k - 1)`. A gain of 0, or a `scale` already at
/// `floor`, is the first echo alone, and a gain of 1 or more saturates.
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
    if gain <= 0.0 {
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
    // A high floor puts the figure before the first echo, which is counted all the same. `as`
    // saturates.
    best.is_finite()
        .then(|| Samples::new(<f64 as Real>::ceil(best.max(delay)) as usize + 1))
}

#[cfg(test)]
mod tests;
