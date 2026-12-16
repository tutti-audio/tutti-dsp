//! [`NoteTimes`]: the delay times of a tempo-synced delay, as note values.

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
/// assert!(NoteTimes::all(NoteDuration::QUARTER).is_linked());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoteTimes {
    count: usize,
    notes: [NoteDuration; MAX_CHANNELS],
    linked: bool,
}

/// A refused [`NoteTimes`], or [`NoteTimes`] a [`DelayLayout`](crate::DelayLayout) refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum NoteTimesError {
    /// No note was given.
    #[error("a synced delay has a note for each channel: none given")]
    Empty,
    /// More notes than a bus has channels.
    #[error("{count} note times: a bus has at most {max} channels")]
    TooMany {
        /// The notes given.
        count: usize,
        /// The channels a bus has.
        max: usize,
    },
    /// Not one note for each channel.
    #[error("{got} note times on a {width}-channel delay")]
    Length {
        /// The channels of the delay.
        width: usize,
        /// The notes given.
        got: usize,
    },
}

impl NoteTimes {
    /// Every channel plays `note`.
    #[must_use]
    pub const fn all(note: NoteDuration) -> Self {
        Self {
            count: 1,
            notes: [note; MAX_CHANNELS],
            linked: true,
        }
    }

    /// The notes given: one when every channel plays the same.
    #[must_use]
    pub fn notes(&self) -> &[NoteDuration] {
        &self.notes[..self.count]
    }

    /// Whether every channel plays one note.
    #[must_use]
    pub const fn is_linked(&self) -> bool {
        self.linked
    }

    /// Channel `c`'s note.
    pub(crate) fn of_channel(&self, c: usize) -> NoteDuration {
        if self.linked {
            self.notes[0]
        } else {
            self.notes[c]
        }
    }
}

impl TryFrom<&[NoteDuration]> for NoteTimes {
    type Error = NoteTimesError;

    /// One note for each channel, from channel 0.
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
        Ok(Self {
            count: notes.len(),
            notes: all,
            linked: false,
        })
    }
}
