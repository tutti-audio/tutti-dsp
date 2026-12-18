//! [`DelaySync`]: which source a delay's time is read from.

/// Whether a [`Delay`](crate::Delay) is timed in seconds or in notes at the tempo.
///
/// A running delay switches between the two: each channel's time moves from where it is to the
/// other source's at no more than [`DELAY_SLEW`](crate::DELAY_SLEW), and the lines keep what they
/// hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum DelaySync {
    /// The time is the seconds of [`DelayControls::time`](crate::DelayControls::time) (and, for
    /// the channels past the first, of the layout's [`ChannelTimes`](crate::ChannelTimes)).
    #[default]
    Free,
    /// The time is each channel's note of the layout's [`NoteTimes`](crate::NoteTimes) at the
    /// tempo.
    Synced,
}
