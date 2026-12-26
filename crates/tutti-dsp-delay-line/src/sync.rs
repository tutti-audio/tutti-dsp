/// Whether a [`Delay`](crate::Delay) takes its delay time in seconds or in musical notes.
///
/// You can switch while it plays. Each channel's time then glides from where it is to the new
/// value, no faster than [`DELAY_SLEW`](crate::DELAY_SLEW), and the echoes already in the delay
/// are kept.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum DelaySync {
    /// The time is in seconds: [`DelayControls::time`](crate::DelayControls::time), and for
    /// channels after the first, the layout's [`ChannelTimes`](crate::ChannelTimes).
    #[default]
    Free,
    /// The time follows the tempo: each channel lasts its note from the layout's
    /// [`NoteTimes`](crate::NoteTimes).
    Synced,
}
