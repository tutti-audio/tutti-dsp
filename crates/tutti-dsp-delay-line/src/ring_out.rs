//! How long an echo train takes to fall to the tail floor.

use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::ring;
use tutti_units::{Real, Samples};

/// The frames an echo train rings, from the first echo to the floor, when each trip round a loop
/// of `delay` frames keeps `gain` of what it carried: the first echo and then `ceil(ln floor /
/// ln gain)` trips, each as long as the delay and the two frames that a read spreads an echo
/// over (the echo of trip `k` is spread over `k + 1` frames at most for a linear read, and two a
/// trip errs long). A gain of 0 is the first echo alone, and one of 1 or more never falls
/// (the count saturates).
///
/// It is the figure [`DelayFilter::tail`](crate::DelayFilter::tail) gives for a loop of one
/// line, and what a network of loops sums for its own tail.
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
    let trips = ring(gain.abs(), TAIL_FLOOR).to_samples_ceil().get() as f64;
    // `as` saturates, so a gain too close to 1 gives the longest count and not a wrapped one.
    Samples::new(<f64 as Real>::ceil((1.0 + trips) * (delay as f64 + 2.0)) as usize)
}
