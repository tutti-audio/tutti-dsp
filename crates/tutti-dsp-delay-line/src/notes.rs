use tutti_buffers::MAX_CHANNELS;
use tutti_music::NoteDuration;

/// The note of each channel of a tempo-synced delay: a quarter note, a dotted eighth, a half-note
/// triplet. At a tempo a note is its [`NoteDuration::to_beat_duration`] of beats, and a delay of
/// that many beats.
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::NoteTimes;
/// use tutti_music::{NoteDuration, NoteValue};
///
/// let notes = NoteTimes::try_from(
///     &[NoteDuration::QUARTER, NoteDuration::new(NoteValue::EIGHTH).dotted()][..],
/// )
/// .unwrap();
/// assert_eq!(notes.notes().len(), 2);
/// assert!(NoteTimes::linked(NoteDuration::QUARTER).is_linked());
/// ```
///
/// With the `serde` feature the notes save as `Linked` with the note or as `Each` with the note of
/// each channel, and are read back through [`TryFrom`], which refuses an empty list and more notes
/// than there are channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "NoteTimesForm", try_from = "NoteTimesForm")
)]
pub struct NoteTimes(Notes);

/// What [`NoteTimes`] holds: the first `count` of `notes`, which are one note for every channel when
/// `linked` and a note for each channel otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Notes {
    linked: bool,
    count: usize,
    notes: [NoteDuration; MAX_CHANNELS],
}

/// Why a [`NoteTimes`] could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum NoteTimesError {
    /// No note was given.
    #[error("a synced delay has a note for each channel: none given")]
    Empty,
    /// More notes than [`MAX_CHANNELS`].
    #[error("{count} note times: at most {max} channels are supported")]
    TooMany {
        /// The notes given.
        count: usize,
        /// The most channels there are.
        max: usize,
    },
}

impl NoteTimes {
    /// Returns the notes of a delay whose every channel plays `note`.
    #[must_use]
    pub const fn linked(note: NoteDuration) -> Self {
        Self(Notes {
            linked: true,
            count: 1,
            notes: [note; MAX_CHANNELS],
        })
    }

    /// Returns the notes given: one when every channel plays the same.
    #[must_use]
    pub fn notes(&self) -> &[NoteDuration] {
        &self.0.notes[..self.0.count]
    }

    /// Returns whether every channel plays one note.
    #[must_use]
    pub const fn is_linked(&self) -> bool {
        self.0.linked
    }

    /// Channel `c`'s note.
    pub(crate) fn channel_note(&self, c: usize) -> NoteDuration {
        if self.0.linked {
            self.0.notes[0]
        } else {
            self.0.notes[c]
        }
    }
}

impl TryFrom<&[NoteDuration]> for NoteTimes {
    type Error = NoteTimesError;

    /// Builds one note per channel, starting at channel 0.
    ///
    /// # Errors
    ///
    /// [`NoteTimesError::Empty`] for an empty slice, and [`NoteTimesError::TooMany`] for more than
    /// [`MAX_CHANNELS`] notes.
    fn try_from(notes: &[NoteDuration]) -> Result<Self, NoteTimesError> {
        let Some(&first) = notes.first() else {
            return Err(NoteTimesError::Empty);
        };
        if notes.len() > MAX_CHANNELS {
            return Err(NoteTimesError::TooMany {
                count: notes.len(),
                max: MAX_CHANNELS,
            });
        }
        let mut all = [first; MAX_CHANNELS];
        all[..notes.len()].copy_from_slice(notes);
        Ok(Self(Notes {
            linked: false,
            count: notes.len(),
            notes: all,
        }))
    }
}

/// The saved form of [`NoteTimes`]: the notes as a list, not the fixed array.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "NoteTimes")]
enum NoteTimesForm {
    Linked(NoteDuration),
    Each(alloc::vec::Vec<NoteDuration>),
}

#[cfg(feature = "serde")]
impl From<NoteTimes> for NoteTimesForm {
    fn from(notes: NoteTimes) -> Self {
        if notes.is_linked() {
            Self::Linked(notes.0.notes[0])
        } else {
            Self::Each(notes.notes().to_vec())
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<NoteTimesForm> for NoteTimes {
    type Error = NoteTimesError;

    fn try_from(form: NoteTimesForm) -> Result<Self, NoteTimesError> {
        match form {
            NoteTimesForm::Linked(note) => Ok(Self::linked(note)),
            NoteTimesForm::Each(notes) => Self::try_from(notes.as_slice()),
        }
    }
}
