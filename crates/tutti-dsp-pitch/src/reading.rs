use tutti_units::{Hz, Normalized};

/// The pitch of one frame of audio, or the fact that it has none.
///
/// A pitch track is a [`Series`](tutti_spectrum::Series) of these, one for each frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum PitchReading {
    /// No pitch: the frame is silent, noisy or otherwise does not repeat.
    #[default]
    Unvoiced,
    /// The frame has a pitch.
    Voiced {
        /// The fundamental frequency.
        frequency: Hz,
        /// How sure the reading is, from 0 to 1.
        ///
        /// From [`Yin`](crate::Yin) it is `1 - d'` at the chosen period (see
        /// [`Yin`](crate::Yin#algorithm)). From [`Pyin`](crate::Pyin) it is the probability that
        /// the frame is voiced.
        certainty: Normalized,
    },
}

impl PitchReading {
    /// Returns `true` if the frame has a pitch.
    #[must_use]
    pub fn is_voiced(self) -> bool {
        matches!(self, Self::Voiced { .. })
    }

    /// Returns the fundamental frequency, or `None` for an unvoiced frame.
    #[must_use]
    pub fn frequency(self) -> Option<Hz> {
        match self {
            Self::Voiced { frequency, .. } => Some(frequency),
            Self::Unvoiced => None,
        }
    }

    /// Returns how sure the reading is, which is 0 for an unvoiced frame.
    #[must_use]
    pub fn certainty(self) -> Normalized {
        match self {
            Self::Voiced { certainty, .. } => certainty,
            Self::Unvoiced => Normalized::clamped(0.0),
        }
    }
}
