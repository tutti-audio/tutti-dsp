use tutti_buffers::{ChannelCount, MAX_CHANNELS};
use tutti_units::{Amplitude, Gain};

/// Which channel's echoes feed which channel in a multi-channel delay.
///
/// It is a square table of weights. The weight at `(to, from)` says how much of channel `from`'s
/// echo goes into channel `to`. Channels are numbered from 0. The delay's cross-feedback
/// setting scales all of it again.
///
/// Use [`swap`](Self::swap) (ping-pong), [`ring`](Self::ring) or [`none`](Self::none), or give
/// [`new`](Self::new) a table of your own. Then pass it to
/// [`DelayLayout::with_routing`](crate::DelayLayout::with_routing).
///
/// In each row the weights' magnitudes sum to at most 1, so no routing can make a delay run away. A
/// routing holds at most 64 channels ([`MAX_CHANNELS`]).
///
/// # Examples
///
/// ```
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_delay_line::FeedbackRouting;
/// use tutti_units::Gain;
///
/// // A ping-pong: each channel feeds the other.
/// let swap = FeedbackRouting::swap();
/// assert_eq!(swap.weight(0, 1), Gain::UNITY);
/// assert_eq!(swap.weight(0, 0), Gain::SILENT);
/// assert!(FeedbackRouting::none(ChannelCount::STEREO).is_none());
/// ```
///
/// # Saving
///
/// With the `serde` feature a routing is saved as its width and weights. Loading applies the checks
/// of [`new`](Self::new), allowing a row to pass 1 by rounding error.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "FeedbackRoutingForm", try_from = "FeedbackRoutingForm")
)]
pub struct FeedbackRouting {
    width: ChannelCount,
    weights: [[Gain; MAX_CHANNELS]; MAX_CHANNELS],
}

/// The error returned when a [`FeedbackRouting`] cannot be built or used.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum FeedbackRoutingError {
    /// The table does not have `width * width` weights.
    #[error("a {width}-channel routing has {expected} weights, not {got}")]
    Length {
        /// The number of channels of the routing.
        width: usize,
        /// The number of weights a table of that width has.
        expected: usize,
        /// The number of weights given.
        got: usize,
    },
    /// A weight is NaN or infinite.
    #[error("the weight at row {row}, column {column} is {weight}, not finite")]
    NotFinite {
        /// The channel that would be fed.
        row: usize,
        /// The channel that would be read.
        column: usize,
        /// The value that was refused.
        weight: Gain,
    },
    /// The weights of a row sum past 1 in magnitude.
    #[error("row {row} sums to {sum}, past 1")]
    Row {
        /// The channel that would be fed.
        row: usize,
        /// The sum of the magnitudes of that row.
        sum: Amplitude,
    },
    /// The routing is for a different number of channels than the delay.
    #[error("a routing for {routing} channels on a {delay}-channel delay")]
    Width {
        /// The number of channels of the routing.
        routing: usize,
        /// The number of channels of the delay.
        delay: usize,
    },
}

impl FeedbackRouting {
    /// Creates a routing in which no channel feeds another, so cross-feedback has no effect.
    ///
    /// See [`FeedbackRouting`](Self#examples) for an example.
    #[must_use]
    pub const fn none(width: ChannelCount) -> Self {
        Self {
            width,
            weights: [[Gain::SILENT; MAX_CHANNELS]; MAX_CHANNELS],
        }
    }

    /// Creates the stereo ping-pong: each of two channels feeds the other and not itself.
    #[must_use]
    pub const fn swap() -> Self {
        let mut routing = Self::none(ChannelCount::STEREO);
        routing.weights[0][1] = Gain::UNITY;
        routing.weights[1][0] = Gain::UNITY;
        routing
    }

    /// Creates a ring: each channel feeds the next, and the last feeds the first.
    ///
    /// With one channel or none there is nothing to feed, so the result is like
    /// [`none`](Self::none).
    ///
    /// # Panics
    ///
    /// Panics if `width` is more than 64.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::FeedbackRouting;
    /// use tutti_units::Gain;
    ///
    /// let ring = FeedbackRouting::ring(ChannelCount::clamped(3));
    /// assert_eq!(ring.weight(1, 0), Gain::UNITY);
    /// assert_eq!(ring.weight(0, 2), Gain::UNITY);
    /// ```
    #[must_use]
    pub fn ring(width: ChannelCount) -> Self {
        let mut routing = Self::none(width);
        let n = width.count();
        if n > 1 {
            for c in 0..n {
                routing.weights[c][(c + n - 1) % n] = Gain::UNITY;
            }
        }
        routing
    }

    /// Creates a routing from a table of weights, row by row.
    ///
    /// The first row is what feeds channel 0, the next what feeds channel 1, and so on.
    ///
    /// # Errors
    ///
    /// - Returns [`FeedbackRoutingError::Length`] if `matrix` does not have `width * width`
    ///   weights.
    /// - Returns [`FeedbackRoutingError::NotFinite`] if a weight is NaN or infinite.
    /// - Returns [`FeedbackRoutingError::Row`] if the magnitudes in a row sum past 1.
    ///
    /// # Panics
    ///
    /// Can panic if `width` is more than 64 and `matrix` has `width * width` finite weights.
    ///
    /// # Examples
    ///
    /// Each channel takes half of the other. A row that sums to 1.6 is refused:
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::FeedbackRouting;
    /// use tutti_units::Gain;
    ///
    /// let [no, half, much] = [0.0, 0.5, 0.8].map(Gain::new);
    /// let routing = FeedbackRouting::new(ChannelCount::STEREO, &[no, half, half, no]).unwrap();
    /// assert_eq!(routing.weight(0, 1), half);
    /// assert!(FeedbackRouting::new(ChannelCount::STEREO, &[much, much, no, no]).is_err());
    /// ```
    pub fn new(width: ChannelCount, matrix: &[Gain]) -> Result<Self, FeedbackRoutingError> {
        Self::from_matrix(width, matrix, false, 1.0)
    }

    /// Creates a routing like [`new`](Self::new), but scales down a row that sums past 1.
    ///
    /// # Errors
    ///
    /// - Returns [`FeedbackRoutingError::Length`] if `matrix` does not have `width * width`
    ///   weights.
    /// - Returns [`FeedbackRoutingError::NotFinite`] if a weight is NaN or infinite.
    ///
    /// # Panics
    ///
    /// Can panic if `width` is more than 64 and `matrix` has `width * width` finite weights.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_delay_line::FeedbackRouting;
    /// use tutti_units::Gain;
    ///
    /// let [no, one] = [0.0, 1.0].map(Gain::new);
    /// let routing = FeedbackRouting::normalized(ChannelCount::STEREO, &[one, one, no, no]).unwrap();
    /// assert_eq!(routing.weight(0, 0), Gain::new(0.5));
    /// assert_eq!(routing.weight(0, 1), Gain::new(0.5));
    /// ```
    pub fn normalized(width: ChannelCount, matrix: &[Gain]) -> Result<Self, FeedbackRoutingError> {
        Self::from_matrix(width, matrix, true, 1.0)
    }

    fn from_matrix(
        width: ChannelCount,
        matrix: &[Gain],
        normalize: bool,
        limit: f64,
    ) -> Result<Self, FeedbackRoutingError> {
        let n = width.count();
        if matrix.len() != n * n {
            return Err(FeedbackRoutingError::Length {
                width: n,
                expected: n * n,
                got: matrix.len(),
            });
        }
        if let Some(i) = matrix.iter().position(|w| !w.get().is_finite()) {
            return Err(FeedbackRoutingError::NotFinite {
                row: i / n,
                column: i % n,
                weight: matrix[i],
            });
        }
        let mut routing = Self::none(width);
        for (to, row) in matrix.chunks(n.max(1)).enumerate() {
            let sum: f64 = row.iter().map(|w| w.magnitude().get()).sum();
            if sum > limit && !normalize {
                return Err(FeedbackRoutingError::Row {
                    row: to,
                    sum: Amplitude::new(sum).unwrap_or(Amplitude::MAX),
                });
            }
            let scale = if normalize && sum > 1.0 {
                1.0 / sum
            } else {
                1.0
            };
            for (from, &w) in row.iter().enumerate() {
                routing.weights[to][from] = Gain::new(w.get() * scale);
            }
        }
        Ok(routing)
    }

    /// Returns the number of channels.
    #[must_use]
    pub const fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns how much of channel `from`'s echo goes into channel `to`.
    ///
    /// For a channel the routing does not have, this is 0.
    ///
    /// See [`FeedbackRouting`](Self#examples) for an example.
    #[must_use]
    pub fn weight(&self, to: usize, from: usize) -> Gain {
        if to < MAX_CHANNELS && from < MAX_CHANNELS {
            self.weights[to][from]
        } else {
            Gain::SILENT
        }
    }

    /// Returns `true` if no channel feeds another.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.weights.iter().flatten().all(|&w| w == Gain::SILENT)
    }
}

/// How far past 1 a saved row may sum: the rounding of [`FeedbackRouting::normalized`], which
/// scales a row to a sum that can land a few units in the last place above 1, and which a read must
/// accept for a routing it wrote.
#[cfg(feature = "serde")]
const ROW_SLACK: f64 = 1e-12;

/// The saved form of [`FeedbackRouting`]: the weights of the first `width` rows and columns.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "FeedbackRouting")]
struct FeedbackRoutingForm {
    width: ChannelCount,
    weights: alloc::vec::Vec<Gain>,
}

#[cfg(feature = "serde")]
impl From<FeedbackRouting> for FeedbackRoutingForm {
    fn from(routing: FeedbackRouting) -> Self {
        let n = routing.width.count();
        let weights = (0..n)
            .flat_map(|to| (0..n).map(move |from| (to, from)))
            .map(|(to, from)| routing.weights[to][from])
            .collect();
        Self {
            width: routing.width,
            weights,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<FeedbackRoutingForm> for FeedbackRouting {
    type Error = FeedbackRoutingError;

    fn try_from(form: FeedbackRoutingForm) -> Result<Self, FeedbackRoutingError> {
        Self::from_matrix(form.width, &form.weights, false, 1.0 + ROW_SLACK)
    }
}
