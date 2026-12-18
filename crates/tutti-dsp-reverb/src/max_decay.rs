//! [`MaxDecay`]: the longest decay a reverb is told to hold.

use tutti_units::{Seconds, Unit};

/// The longest reverberation time (the time to fall 60 dB) that a reverb's control may ask for: finite,
/// at least 50 ms and at most [`CAP`](Self::CAP).
///
/// [`new`](Self::new) refuses anything else and never clamps. A reverb clamps a decay it is asked for
/// to this value, so that the longest possible tail is known when the reverb is built.
///
/// # Examples
///
/// ```
/// use tutti_dsp_reverb::MaxDecay;
/// use tutti_units::Seconds;
///
/// assert!(MaxDecay::new(Seconds::new(8.0)).is_some());
/// assert_eq!(MaxDecay::new(Seconds::new(61.0)), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "finite, at least 50 milliseconds and at most 60 seconds",
    valid = |raw| raw.get().is_finite() && raw.get() >= MaxDecay::MIN.get() && raw.get() <= MaxDecay::CAP.get()
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct MaxDecay(Seconds);

impl MaxDecay {
    /// The shortest time [`new`](Self::new) accepts: 50 ms.
    pub const MIN: Seconds = Seconds::new(0.05);

    /// The longest time [`new`](Self::new) accepts: 60 s.
    pub const CAP: Seconds = Seconds::new(60.0);

    /// The longest decay of a reverb built without one: 8 s.
    pub const DEFAULT: Self = Self(Seconds::new(8.0));
}

impl Default for MaxDecay {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[cfg(test)]
mod tests;
