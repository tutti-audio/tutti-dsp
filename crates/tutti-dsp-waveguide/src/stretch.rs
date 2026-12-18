//! [`DecayStretch`]: the weight of the loss filter that stretches the decay of the upper
//! partials.

use tutti_dsp_section::FirstOrder;
use tutti_units::{Real, Unit};

use crate::tuning::AVERAGE_DELAY;

/// The weight `S` of the delayed frame in a string's loss filter `L(z) = (1 - S) + S z^-1`, in
/// `[0, 1]`. Jaffe and Smith ("Extensions of the Karplus-Strong Plucked-String Algorithm", 1983)
/// extend the string with a decay-stretching control; the closed forms below are derived from the
/// filter. `S = 1/2` is the two-point average of Karplus and Strong, which damps the
/// upper partials most; a weight toward 0 or 1 damps them less, so they ring longer.
///
/// The gain of the filter at the angular frequency `w` is
/// `|L| = sqrt(1 - 2 S (1 - S) (1 - cos w))`, so the partial at `w` loses `|L|` of its level a
/// trip round the loop beside the loop's gain `rho`, and falls 60 dB in
/// `T60(w) = trip ln(1000) / -ln(rho |L(w)|)` seconds, `trip` the loop's period in seconds. Near
/// zero frequency `1 - |L|` is `S (1 - S) w^2 / 2`, so the damping of the upper partials, and
/// with it the decay beyond `rho`'s, is multiplied by `4 S (1 - S)` against the average: a stretch
/// of `1 / (4 S (1 - S))` in time. Its phase delay is `atan2(S sin w, 1 - S + S cos w) / w` frames,
/// `S` frames at low frequency and exactly half a frame for the average.
///
/// [`new`](Self::new) refuses a weight outside `[0, 1]` and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_waveguide::DecayStretch;
///
/// assert_eq!(DecayStretch::AVERAGE.get(), 0.5);
/// assert!(DecayStretch::new(0.1).is_some());
/// assert_eq!(DecayStretch::new(1.5), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 1.0, neutral = 0.5))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct DecayStretch(f64);

impl DecayStretch {
    /// The two-point average of Karplus and Strong, `S = 1/2`: the default.
    pub const AVERAGE: Self = Self(0.5);

    /// The loss filter `(1 - S) + S z^-1`.
    pub(crate) fn filter<F: Real>(self) -> FirstOrder<F> {
        FirstOrder {
            b0: F::from_design(1.0 - self.0),
            b1: F::from_design(self.0),
            a1: F::ZERO,
        }
    }

    /// The filter's phase delay at `w` radians a frame, in frames; exactly half a frame for the
    /// average.
    pub(crate) fn phase_delay(self, w: f64) -> f64 {
        if self == Self::AVERAGE {
            return AVERAGE_DELAY;
        }
        let s = self.0;
        <f64 as Real>::atan2(
            s * <f64 as Real>::sin(w),
            1.0 - s + s * <f64 as Real>::cos(w),
        ) / w
    }
}

#[cfg(test)]
mod tests;
