//! [`loop_gain`]: the gain per trip of a loop that falls 60 dB in a given time.

use core::f64::consts::LN_10;

use tutti_units::{PerTripDecay, Real, Seconds};

/// Returns the gain per trip of a loop of `trip` seconds whose signal falls 60 dB in `t60`
/// seconds (the T60 decay time): `exp(-3 ln(10) trip / t60)`, so that after `t60 / trip` trips the
/// amplitude is `1/1000` of what it was.
///
/// The gain is below 1 for every finite `t60` above zero and a trip above zero. The edge cases
/// are:
///
/// - A `t60` that is infinite, or a `trip` of zero, gives [`PerTripDecay::LONGEST`]: the loop does
///   not decay.
/// - A `t60` that is not above zero, a `trip` that is negative or infinite, and a NaN in either give
///   [`PerTripDecay::SILENT`]: the loop does not ring.
///
/// # Examples
///
/// A loop of 10 ms that falls 60 dB in 1 s makes 100 trips in that time, so each keeps
/// `10^(-3/100)` of the level:
///
/// ```
/// use tutti_dsp_delay_line::loop_gain;
/// use tutti_units::Seconds;
///
/// let gain = loop_gain(Seconds::new(0.01), Seconds::new(1.0)).get();
/// assert!((gain.powf(100.0) - 1e-3).abs() < 1e-12);
/// ```
#[must_use]
pub fn loop_gain(trip: Seconds, t60: Seconds) -> PerTripDecay {
    if t60.get() > 0.0 && trip.get() >= 0.0 {
        // ln(1000) = 3 ln(10): the natural-log span of 60 dB of amplitude.
        PerTripDecay::clamped(<f64 as Real>::exp(-3.0 * LN_10 * (trip.get() / t60.get())))
    } else {
        PerTripDecay::SILENT
    }
}

#[cfg(test)]
mod tests;
