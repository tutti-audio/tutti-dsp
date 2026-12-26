use tutti_units::{Seconds, Unit};

/// The longest reverberation time a reverb's settings may ask for, from 50 ms to 60 s.
///
/// A reverb clamps a longer request to it. So the longest possible ring-out is known when the
/// reverb is built. [`new`](Self::new) refuses anything else and never clamps.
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
