//! [`StreamSettings`]: how an instrument that keeps only the starts of its samples in memory is
//! played.

use core::num::NonZeroUsize;

use tutti_units::Seconds;

/// How long the first page of a note may take to arrive, at least 10 ms.
///
/// It decides how much of the start of each sample stays in memory: enough to play while the first
/// page is loading. The default is 100 ms.
///
/// With the `serde` feature it is read and written as its seconds, and a number it refuses is
/// refused.
///
/// # Examples
///
/// ```
/// use tutti_dsp_paging::Lead;
/// use tutti_units::Seconds;
///
/// assert_eq!(Lead::default().get(), Seconds::new(0.100));
/// assert!(Lead::new(Seconds::new(0.005)).is_none());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "Seconds", into = "Seconds"))]
pub struct Lead(Seconds);

impl Lead {
    /// The shortest lead, 10 ms: about the time of a block of 512 frames at 48 kHz.
    pub const MIN: Self = Self(Seconds::new(0.010));

    /// Creates a lead of `seconds`, or returns `None` if it is under [`MIN`](Self::MIN) or not
    /// finite.
    ///
    /// See [`Lead`] for an example.
    #[must_use]
    pub const fn new(seconds: Seconds) -> Option<Self> {
        let value = seconds.get();
        if value >= Self::MIN.0.get() && value < f64::INFINITY {
            Some(Self(seconds))
        } else {
            None
        }
    }

    /// Returns the lead in seconds.
    ///
    /// See [`Lead`] for an example.
    #[must_use]
    pub const fn get(self) -> Seconds {
        self.0
    }
}

impl Default for Lead {
    fn default() -> Self {
        Self(Seconds::new(0.100))
    }
}

impl From<Lead> for Seconds {
    fn from(lead: Lead) -> Self {
        lead.0
    }
}

/// The number of seconds that was refused as a [`Lead`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_paging::{Lead, LeadError};
/// use tutti_units::Seconds;
///
/// assert_eq!(Lead::try_from(Seconds::new(0.0)), Err(LeadError(Seconds::new(0.0))));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[error("a lead of {} seconds is not at least 10 ms", .0.get())]
pub struct LeadError(pub Seconds);

impl TryFrom<Seconds> for Lead {
    type Error = LeadError;

    fn try_from(seconds: Seconds) -> Result<Self, LeadError> {
        Self::new(seconds).ok_or(LeadError(seconds))
    }
}

/// The readers a feeder keeps open unless said.
const OPEN_FILES: NonZeroUsize = NonZeroUsize::new(128).unwrap();

/// How an instrument that streams its samples from disk is played: what an app saves.
///
/// *Streaming* is playing a sample while its pages load. With the `serde` feature a field that is
/// absent reads as its default.
///
/// # Examples
///
/// ```
/// use tutti_dsp_paging::{Lead, StreamSettings};
///
/// let settings = StreamSettings::default();
/// assert_eq!(settings.lead, Lead::default());
/// assert_eq!(settings.open_files.get(), 128);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct StreamSettings {
    /// How long a note's first page may take.
    pub lead: Lead,
    /// How many files the loading side keeps open.
    pub open_files: NonZeroUsize,
}

impl Default for StreamSettings {
    fn default() -> Self {
        Self {
            lead: Lead::default(),
            open_files: OPEN_FILES,
        }
    }
}
