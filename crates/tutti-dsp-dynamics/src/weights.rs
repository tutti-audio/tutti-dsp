//! The channel weights of ITU-R BS.1770-5 loudness: [`ChannelWeight`], what a speaker counts for in
//! the summed mean square, and [`channel_weights`], the weight of every channel of a
//! [`ChannelMap`].

use alloc::boxed::Box;

use tutti_buffers::{ChannelCount, ChannelMap, SoundSystem};
use tutti_units::Direction;

/// What one channel counts for in the loudness sum (ITU-R BS.1770-5, Annex 3, Table 4): the weight
/// `G` its mean square is multiplied by.
///
/// A speaker beside the listener (elevation under 30 degrees, azimuth 60 to 120 degrees either
/// side) weighs 1.41, about +1.5 dB, every other speaker 1.0, and the low-frequency effects (LFE)
/// channel adds no loudness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ChannelWeight {
    /// Counts for nothing: the LFE.
    Silent,
    /// Weighs 1.0: the front, the back and every upper speaker.
    Unity,
    /// Weighs 1.41: a speaker beside the listener (BS.1770 calls these the surround channels).
    Surround,
}

/// The weight `G` of a speaker standing at `direction`: [`Surround`](ChannelWeight::Surround) when
/// its elevation is within 30 degrees (exclusive) of the horizontal and its azimuth is 60 to 120
/// degrees (inclusive) to either side, else [`Unity`](ChannelWeight::Unity). A direction never
/// weighs [`Silent`](ChannelWeight::Silent): that is the LFE channel, which has no direction.
///
/// ```
/// use tutti_dsp_dynamics::ChannelWeight;
/// use tutti_units::{Azimuth, Direction, Elevation};
///
/// let side = Direction::new(Azimuth::new(110.0), Elevation::NEUTRAL);
/// assert_eq!(ChannelWeight::from(side), ChannelWeight::Surround);
/// let front = Direction::new(Azimuth::FRONT, Elevation::NEUTRAL);
/// assert_eq!(ChannelWeight::from(front), ChannelWeight::Unity);
/// ```
impl From<Direction> for ChannelWeight {
    fn from(direction: Direction) -> Self {
        let beside = direction.elevation.get().abs() < 30.0
            && (60.0..=120.0).contains(&direction.azimuth.get().abs());
        if beside { Self::Surround } else { Self::Unity }
    }
}

impl ChannelWeight {
    /// The weight `G` a mean square is multiplied by: 0, 1.0 or 1.41, a power ratio.
    #[must_use]
    pub const fn power(self) -> f64 {
        match self {
            Self::Silent => 0.0,
            Self::Unity => 1.0,
            Self::Surround => 1.41,
        }
    }
}

/// The weights of a set of channels, at least one: what a loudness measurement over them is built
/// from.
///
/// With the `serde` feature the weights save as the list of weights and are read back through
/// [`new`](Self::new), which refuses an empty list.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "ChannelWeightsForm", try_from = "ChannelWeightsForm")
)]
pub struct ChannelWeights(Box<[ChannelWeight]>);

impl ChannelWeights {
    /// The weights `weights` in channel order, or `None` for no channel.
    #[must_use]
    pub fn new(weights: impl IntoIterator<Item = ChannelWeight>) -> Option<Self> {
        let weights: Box<[ChannelWeight]> = weights.into_iter().collect();
        (!weights.is_empty()).then_some(Self(weights))
    }

    /// The weights in channel order, never empty.
    #[must_use]
    pub fn as_slice(&self) -> &[ChannelWeight] {
        &self.0
    }
}

impl AsRef<[ChannelWeight]> for ChannelWeights {
    fn as_ref(&self) -> &[ChannelWeight] {
        &self.0
    }
}

impl<'a> IntoIterator for &'a ChannelWeights {
    type Item = &'a ChannelWeight;
    type IntoIter = core::slice::Iter<'a, ChannelWeight>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

/// A channel map [`channel_weights`] cannot weigh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ChannelWeightError {
    /// An ambisonic signal has no speaker angles to weigh by.
    #[error("an ambisonic signal has no speaker placement to weigh loudness by")]
    Ambisonic,
    /// Channels that are not a known sound system's speakers have no angles to weigh by.
    #[error("{channels:?} are not a known sound system, so their placement is unknown")]
    Unplaced {
        /// The channel count of the refused map.
        channels: ChannelCount,
    },
}

/// The [`ChannelWeight`] of every channel of `map`, in channel order: the LFE
/// [`Silent`](ChannelWeight::Silent), every other speaker by [`ChannelWeight::from`] the direction
/// its [`SoundSystem`] gives it. A side or back speaker the system spells the other way stands for
/// the system's own (a VST3 quad's `FL FR SL SR` is the system's `M+-135` backs, weight 1.0).
///
/// # Errors
///
/// [`ChannelWeightError::Ambisonic`] for an ambisonic map and
/// [`ChannelWeightError::Unplaced`] for channels that are not the speakers of a [`SoundSystem`]
/// (a discrete map, an unnamed speaker, no channel at all).
///
/// # Examples
///
/// ```
/// use tutti_buffers::{ChannelMap, SoundSystem};
/// use tutti_dsp_dynamics::{ChannelWeight::{Silent, Surround, Unity}, channel_weights};
///
/// // FL FR FC LFE SL SR
/// let weights = channel_weights(&ChannelMap::from(SoundSystem::Surround51))?;
/// assert_eq!(weights.as_slice(), &[Unity, Unity, Unity, Silent, Surround, Surround]);
/// # Ok::<(), tutti_dsp_dynamics::ChannelWeightError>(())
/// ```
pub fn channel_weights(map: &ChannelMap) -> Result<ChannelWeights, ChannelWeightError> {
    let arrangement = match map {
        ChannelMap::Speakers(arrangement) => arrangement,
        ChannelMap::Ambisonic(_) => return Err(ChannelWeightError::Ambisonic),
        ChannelMap::Discrete(channels) => {
            return Err(ChannelWeightError::Unplaced {
                channels: *channels,
            });
        }
    };
    let unplaced = ChannelWeightError::Unplaced {
        channels: arrangement.channels(),
    };
    let system = SoundSystem::from_arrangement(arrangement).ok_or(unplaced)?;
    let weights = arrangement
        .as_slice()
        .iter()
        .map(|&speaker| {
            if speaker.is_lfe() {
                return Ok(ChannelWeight::Silent);
            }
            system
                .direction(speaker)
                .or_else(|| speaker.counterpart().and_then(|c| system.direction(c)))
                .map(ChannelWeight::from)
                .ok_or(unplaced)
        })
        .collect::<Result<Box<[_]>, _>>()?;
    // A sound system has speakers, so the set is not empty.
    Ok(ChannelWeights(weights))
}

/// The saved form of [`ChannelWeights`]: the list of weights.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "ChannelWeights")]
struct ChannelWeightsForm(alloc::vec::Vec<ChannelWeight>);

#[cfg(feature = "serde")]
impl From<ChannelWeights> for ChannelWeightsForm {
    fn from(weights: ChannelWeights) -> Self {
        Self(weights.0.into_vec())
    }
}

/// A list of no weights was saved: a set of weights has at least one.
#[cfg(feature = "serde")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a set of channel weights has at least one weight")]
struct EmptyWeights;

#[cfg(feature = "serde")]
impl TryFrom<ChannelWeightsForm> for ChannelWeights {
    type Error = EmptyWeights;

    fn try_from(form: ChannelWeightsForm) -> Result<Self, EmptyWeights> {
        Self::new(form.0).ok_or(EmptyWeights)
    }
}

#[cfg(test)]
mod tests;
