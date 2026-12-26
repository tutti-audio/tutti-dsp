use tutti_units::{Hz, Normalized};

/// The pitch of one frame of audio, or the fact that it has none.
///
/// A pitch track is a [`Series`](tutti_spectrum::Series) of these, one for each frame.
///
/// # Examples
///
/// A frame with a 440 Hz note, and a frame of silence:
///
/// ```
/// use tutti_dsp_pitch::PitchReading;
/// use tutti_units::{Hz, Normalized};
///
/// let note = PitchReading::Voiced {
///     frequency: Hz::new(440.0),
///     certainty: Normalized::clamped(0.75),
/// };
/// assert!(note.is_voiced());
/// assert_eq!(note.frequency(), Some(Hz::new(440.0)));
/// assert_eq!(note.certainty(), Normalized::clamped(0.75));
///
/// let silence = PitchReading::default();
/// assert!(!silence.is_voiced());
/// assert_eq!(silence.frequency(), None);
/// assert_eq!(silence.certainty(), Normalized::clamped(0.0));
/// ```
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
    ///
    /// See [`PitchReading`] for an example.
    #[must_use]
    pub fn is_voiced(self) -> bool {
        matches!(self, Self::Voiced { .. })
    }

    /// Returns the fundamental frequency, or `None` for an unvoiced frame.
    ///
    /// See [`PitchReading`] for an example.
    #[must_use]
    pub fn frequency(self) -> Option<Hz> {
        match self {
            Self::Voiced { frequency, .. } => Some(frequency),
            Self::Unvoiced => None,
        }
    }

    /// Returns how sure the reading is, which is 0 for an unvoiced frame.
    ///
    /// See [`PitchReading`] for an example.
    #[must_use]
    pub fn certainty(self) -> Normalized {
        match self {
            Self::Voiced { certainty, .. } => certainty,
            Self::Unvoiced => Normalized::clamped(0.0),
        }
    }
}
