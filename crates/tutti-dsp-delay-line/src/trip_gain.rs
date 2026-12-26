use tutti_units::{Db, PerTripDecay, Real, Seconds};

/// Returns the feedback gain that makes a loop die away in a given time.
///
/// `trip` is how long one time round the loop takes. `t60` is how long the sound should take to
/// fall by 60 dB, to a thousandth of its level. This is the usual measure of reverb time.
///
/// Multiply the loop's signal by the result once per trip: `exp(-3 ln(10) * trip / t60)`. A `t60`
/// of `None` means the loop should not die away.
///
/// The result is always below 1:
///
/// - A `t60` of `None` gives [`PerTripDecay::LONGEST`], the largest gain below 1, if `trip` is 0
///   or more and finite. So does a `trip` of 0 with a valid `t60`.
/// - A `t60` that is 0, negative, infinite or NaN gives [`PerTripDecay::SILENT`] (a gain of 0).
/// - A `trip` that is negative, infinite or NaN gives [`PerTripDecay::SILENT`].
///
/// # Examples
///
/// A 10 ms loop that falls 60 dB in 1 s goes round 100 times in that second:
///
/// ```
/// use tutti_dsp_delay_line::loop_gain;
/// use tutti_units::Seconds;
///
/// let gain = loop_gain(Seconds::new(0.01), Some(Seconds::new(1.0))).get();
/// assert!((gain.powf(100.0) - 1e-3).abs() < 1e-12);
/// ```
#[must_use]
pub fn loop_gain(trip: Seconds, t60: Option<Seconds>) -> PerTripDecay {
    let Some(t60) = t60 else {
        // No decay time limit is the limit of the gain as `t60` grows: the longest gain, and a
        // trip that is not a time (negative, infinite or NaN) still gives none.
        return if trip.get() >= 0.0 && trip.get().is_finite() {
            PerTripDecay::LONGEST
        } else {
            PerTripDecay::SILENT
        };
    };
    if t60.get() > 0.0 && t60.get().is_finite() && trip.get() >= 0.0 {
        // The decay is 60 dB of amplitude over `t60`, as nepers.
        PerTripDecay::clamped(<f64 as Real>::exp(
            -Db::new(60.0).nepers() * (trip.get() / t60.get()),
        ))
    } else {
        PerTripDecay::SILENT
    }
}

#[cfg(test)]
mod tests;
