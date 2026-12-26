use tutti_buffers::MAX_CHANNELS;
use tutti_music::NoteDuration;

/// The note length of each channel of a tempo-synced delay.
///
/// For example, a quarter note on the left and a dotted eighth on the right. At a given tempo each
/// channel's delay lasts as long as its note. It is used while the delay is
/// [`Synced`](crate::DelaySync::Synced).
///
/// Give it to [`DelayLayout::with_notes`](crate::DelayLayout::with_notes). Use
/// [`linked`](Self::linked) for one note everywhere, or [`TryFrom`] for one note per channel.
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
/// # Saving
///
/// With the `serde` feature the notes are saved as `Linked` with the note, or as `Each` with the
/// list. Loading goes through [`TryFrom`], so it refuses what `TryFrom` refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "NoteTimesForm", try_from = "NoteTimesForm")
)]
pub struct NoteTimes(Notes);

/// What [`NoteTimes`] holds: the first `count` of `notes`, which are one note for every channel
/// when `linked` and a note for each channel otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Notes {
    linked: bool,
    count: usize,
    notes: [NoteDuration; MAX_CHANNELS],
}

/// The error returned when a [`NoteTimes`] cannot be built from a list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum NoteTimesError {
    /// The list is empty.
    #[error("a synced delay has a note for each channel: none given")]
    Empty,
    /// The list is longer than [`MAX_CHANNELS`].
    #[error("{count} note times: at most {max} channels are supported")]
    TooMany {
        /// The number of notes given.
        count: usize,
        /// The longest list accepted.
        max: usize,
    },
}

impl NoteTimes {
    /// Returns the setting where every channel plays `note`.
    ///
    /// See [`NoteTimes`](Self#examples) for an example.
    #[must_use]
    pub const fn linked(note: NoteDuration) -> Self {
        Self(Notes {
            linked: true,
            count: 1,
            notes: [note; MAX_CHANNELS],
        })
    }

    /// Returns the notes: a single one when [linked](Self::is_linked), otherwise one per channel.
    #[must_use]
    pub fn notes(&self) -> &[NoteDuration] {
        &self.0.notes[..self.0.count]
    }

    /// Returns `true` if every channel plays one shared note.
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

    /// Builds one note per channel, starting with the first.
    ///
    /// A list of one note is not [linked](NoteTimes::linked): it suits a one-channel delay only.
    ///
    /// # Errors
    ///
    /// - Returns [`NoteTimesError::Empty`] if the list is empty.
    /// - Returns [`NoteTimesError::TooMany`] if there are more than [`MAX_CHANNELS`] notes.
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
