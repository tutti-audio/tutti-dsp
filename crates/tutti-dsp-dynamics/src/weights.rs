use alloc::boxed::Box;

use tutti_buffers::{ChannelCount, ChannelMap, SoundSystem};
use tutti_units::Direction;

/// How much a channel counts in a loudness measurement (ITU-R BS.1770-5, Annex 3, Table 4).
///
/// The weight multiplies the channel's mean square. Speakers beside the listener count a little
/// more, and the bass effects channel (LFE) not at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ChannelWeight {
    /// Counts for nothing: the LFE (low-frequency effects) channel.
    Silent,
    /// Weighs 1.0: the front, back and upper speakers.
    Unity,
    /// Weighs 1.41 (about +1.5 dB): a speaker beside the listener.
    Surround,
}

/// The weight of a speaker standing at `direction`.
///
/// It is [`Surround`](ChannelWeight::Surround) for a speaker within 30 degrees of level and 60 to
/// 120 degrees to either side, and [`Unity`](ChannelWeight::Unity) otherwise. A direction never
/// gives [`Silent`](ChannelWeight::Silent), since the LFE has no direction.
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
    /// Returns the factor on the channel's mean square: 0, 1.0 or 1.41.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::ChannelWeight;
    ///
    /// assert_eq!(ChannelWeight::Surround.power(), 1.41);
    /// ```
    #[must_use]
    pub const fn power(self) -> f64 {
        match self {
            Self::Silent => 0.0,
            Self::Unity => 1.0,
            Self::Surround => 1.41,
        }
    }
}

/// The weights of a set of channels, at least one, in channel order.
///
/// [`channel_weights`] makes one for a speaker layout.
///
/// With the `serde` feature they save as a list, and an empty list is refused when read back.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "ChannelWeightsForm", try_from = "ChannelWeightsForm")
)]
pub struct ChannelWeights(Box<[ChannelWeight]>);

impl ChannelWeights {
    /// Creates the weights in channel order, or returns `None` if there are none.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_dynamics::{ChannelWeight, ChannelWeights};
    ///
    /// let stereo = ChannelWeights::new([ChannelWeight::Unity; 2]).unwrap();
    /// assert_eq!(stereo.as_slice().len(), 2);
    /// assert!(ChannelWeights::new([]).is_none());
    /// ```
    #[must_use]
    pub fn new(weights: impl IntoIterator<Item = ChannelWeight>) -> Option<Self> {
        let weights: Box<[ChannelWeight]> = weights.into_iter().collect();
        (!weights.is_empty()).then_some(Self(weights))
    }

    /// Returns the weights in channel order. The slice is never empty.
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

/// The error returned when [`channel_weights`] cannot weigh a channel layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum ChannelWeightError {
    /// The layout is ambisonic, whose channels are not speakers and have no angles.
    #[error("an ambisonic signal has no speaker placement to weigh loudness by")]
    Ambisonic,
    /// The channels are not the speakers of a known sound system.
    #[error("{channels:?} are not a known sound system, so their placement is unknown")]
    Unplaced {
        /// The number of channels of the refused layout.
        channels: ChannelCount,
    },
}

/// Returns the weight of every channel of the speaker layout `map`.
///
/// The LFE is [`Silent`](ChannelWeight::Silent), and every other speaker weighs by its
/// [`SoundSystem`] direction.
///
/// # Errors
///
/// Returns [`ChannelWeightError::Ambisonic`] for an ambisonic layout, and
/// [`ChannelWeightError::Unplaced`] if the channels are not the speakers of a [`SoundSystem`] (a
/// discrete layout, an unnamed speaker or no channel).
///
/// # Examples
///
/// 5.1 surround, in the order FL FR FC LFE SL SR:
///
/// ```
/// use tutti_buffers::{ChannelMap, SoundSystem};
/// use tutti_dsp_dynamics::{ChannelWeight::{Silent, Surround, Unity}, channel_weights};
///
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
