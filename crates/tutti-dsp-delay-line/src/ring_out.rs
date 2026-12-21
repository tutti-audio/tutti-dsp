use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::{ring, ring_summed};
use tutti_units::{Db, Real, Samples};

/// Returns how many frames a feedback loop rings before it falls to the tail floor (-60 dB), when
/// each trip round a loop of `delay` frames keeps `gain` of what it carried.
///
/// The figure is the first echo and then `ceil(ln floor / ln gain)` trips, each as long as the
/// delay and the two extra frames that an interpolated read spreads an echo over; the count may be
/// longer than the real ring-out, never shorter. A gain of 0 is the first echo alone, and a gain
/// of 1 or more never falls: the count saturates to a very large number.
///
/// It is the figure [`CombFilter::tail`](crate::CombFilter::tail) and
/// [`AllPassFilter::tail`](crate::AllPassFilter::tail) give for a loop of one line, and what a network of loops sums for its own tail.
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
/// A read of `taps` frames or fewer than 3 (no read, or linear) has weights that do not change
/// sign, so a pass keeps `gain` of the peak and the sum above holds. A read of more taps has negative
/// weights and a pass may keep more than `gain` of the peak; the sum is then bounded through the
/// read's response, which has a magnitude of at most 1 (a cubic Hermite or a delay-centred Lagrange
/// read): the `n + 1` passes of echo `n` are a response of `(n + 1)(taps - 1) + 1` frames and a total
/// energy of at most 1, so its absolute sum is at most the square root of its length. The figure holds
/// for a loop that does not change in time; a loop whose delay moves has no such bound for a signed
/// read. A gain of 0 or a floor at 0 dB or above is the first echo alone, and a gain of 1 or more
/// saturates.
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
    echo_train_input(trip, spread, taps, false, gain, floor)
}

/// Like [`echo_train_to_input`], for a loop whose delay moves. A swept read has no response to take
/// the energy of, so a read of four taps (cubic Hermite, or Lagrange of order 3) is bounded by the
/// most one pass keeps of the peak, the sum of its weights' absolute values: `1 + t (1 - t)` at a
/// fraction `t`, at most 1.25. Echo `n` is then at most `gain^n 1.25^(n + 1)`, which sums past echo `n` to
/// `1.25 (1.25 gain)^(n + 1) / (1 - 1.25 gain)`.
///
/// Where `1.25 gain` is 1 or more, or the read has other negative weights, there is no such bound
/// and the figure is [`echo_train_to_input`]'s: the figure of a loop that does not move, which is no
/// proof for a moving delay.
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::{echo_train_to_input, echo_train_to_input_moving};
/// use tutti_units::Db;
///
/// let floor = Db::new(-60.0);
/// // A read of non-negative weights is the same moving or not.
/// assert_eq!(
///     echo_train_to_input_moving(100.0, 2, 2, 0.5, floor),
///     echo_train_to_input(100.0, 2, 2, 0.5, floor)
/// );
/// // A cubic read at 0.7 keeps 1.25 * 0.7 = 0.875 of the peak a pass.
/// assert!(echo_train_to_input_moving(100.0, 3, 4, 0.7, floor).get() > 40 * 103);
/// ```
#[must_use]
pub fn echo_train_to_input_moving(
    trip: f64,
    spread: usize,
    taps: usize,
    gain: f64,
    floor: Db,
) -> Samples {
    echo_train_input(trip, spread, taps, true, gain, floor)
}

fn echo_train_input(
    trip: f64,
    spread: usize,
    taps: usize,
    moving: bool,
    gain: f64,
    floor: Db,
) -> Samples {
    let trips = echoes_to_input(gain.abs(), taps, moving, floor);
    // `as` saturates, so a gain too close to 1 gives the longest count and not a wrapped one.
    Samples::new(<f64 as Real>::ceil((1.0 + trips) * (trip + spread as f64)) as usize)
}

/// The most a pass of a four-tap read keeps of the peak: `1 + t (1 - t)` at `t = 1/2`.
const CUBIC_PEAK: f64 = 1.25;

/// The echoes after the first that carry any of the most the loop can output past the figure: the
/// least `n` where the sum of the echoes past the `n`th is at `floor`.
fn echoes_to_input(gain: f64, taps: usize, moving: bool, floor: Db) -> f64 {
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
    let kept = CUBIC_PEAK * gain;
    if moving && taps == 4 && kept < 1.0 {
        // `kappa (kappa gain)^(n + 1) / (1 - kappa gain)` at `floor`.
        let n = <f64 as Real>::ln(level * (1.0 - kept) / CUBIC_PEAK) / <f64 as Real>::ln(kept);
        return <f64 as Real>::ceil(n);
    }
    // The sum of `gain^k sqrt(S_k)` for `k >= n + 1`, `S_k = (k + 1)(taps - 1) + 1`, with `sqrt(S_k)`
    // taken as `sqrt(S_j)(1 + (k - j)(taps - 1) / (2 S_j))` (the tangent above a square root):
    // `gain^j sqrt(S_j) (1 / (1 - gain) + c gain / (1 - gain)^2)`, `c = (taps - 1) / (2 S_j)`, at `j = n + 1`.
    let sum = |n: usize| -> f64 {
        let j = (n + 1) as f64;
        let length = (j + 1.0) * (taps - 1) as f64 + 1.0;
        let c = (taps - 1) as f64 / (2.0 * length);
        let left = 1.0 - gain;
        <f64 as Real>::exp(j * <f64 as Real>::ln(gain))
            * <f64 as Real>::sqrt(length)
            * (1.0 / left + c * gain / (left * left))
    };
    // The sum is at least the plain one: the count starts there and only goes up.
    let mut n = first;
    while sum(n) > level {
        n += 1;
        if n > first.saturating_add(MAX_TRIPS) {
            return usize::MAX as f64;
        }
    }
    n as f64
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
