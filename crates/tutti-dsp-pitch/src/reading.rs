//! What a detector reports for one frame.

use tutti_units::{Hz, Normalized};

/// The pitch of one frame: a frequency and how sure the detector is of it, or no pitch.
///
/// A track is a [`Series`](tutti_spectrum::Series) of readings, one per frame, so the frequency and
/// the certainty of a frame cannot fall out of step as two parallel series would.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum PitchReading {
    /// No pitch: the frame is silent, noisy or otherwise not periodic.
    #[default]
    Unvoiced,
    /// A periodic frame.
    Voiced {
        /// The fundamental frequency.
        frequency: Hz,
        /// How sure the reading is: `1 - d'` at the chosen lag for [`Yin`](crate::Yin).
        certainty: Normalized,
    },
}

impl PitchReading {
    /// Whether the frame has a pitch.
    #[must_use]
    pub fn is_voiced(self) -> bool {
        matches!(self, Self::Voiced { .. })
    }

    /// The fundamental frequency, or `None` for an unvoiced frame.
    #[must_use]
    pub fn frequency(self) -> Option<Hz> {
        match self {
            Self::Voiced { frequency, .. } => Some(frequency),
            Self::Unvoiced => None,
        }
    }

    /// The certainty of the reading; an unvoiced frame has none, which reads 0.
    #[must_use]
    pub fn certainty(self) -> Normalized {
        match self {
            Self::Voiced { certainty, .. } => certainty,
            Self::Unvoiced => Normalized::clamped(0.0),
        }
    }
}
