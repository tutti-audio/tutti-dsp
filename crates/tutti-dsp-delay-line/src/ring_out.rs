use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::ring;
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
