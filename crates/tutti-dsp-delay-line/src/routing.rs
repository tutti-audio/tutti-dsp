//! [`FeedbackRouting`]: which channel's delayed tap recirculates into which channel's line.

use tutti_buffers::{ChannelCount, MAX_CHANNELS};
use tutti_units::{Amplitude, Gain};

/// Which channel's delayed tap recirculates into which channel's line: the cross-feedback of a
/// stereo ping-pong, or a ring of channels. The weight at `(to, from)` scales the tap of channel
/// `from` into the line of channel `to`, before the cross-feedback of the controls scales it again.
///
/// The weights of one row sum to at most 1 in magnitude, so the cross-feedback and the feedback of
/// the controls (bounded as a pair) keep the loop under its stable gain whatever the routing.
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
/// With the `serde` feature a routing saves as its width and its weights row by row, and is read
/// back through the check of [`new`](Self::new): a matrix of the wrong size, a weight that is not
/// finite and a row that sums past 1 (by more than the rounding of a normalized row) are refused.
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

/// A refused [`FeedbackRouting`].
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum FeedbackRoutingError {
    /// The matrix has the wrong number of weights.
    #[error("a {width}-channel routing has {expected} weights, not {got}")]
    Length {
        /// The channels of the routing.
        width: usize,
        /// The weights a matrix of that width has.
        expected: usize,
        /// The weights given.
        got: usize,
    },
    /// A weight is not a finite number.
    #[error("the weight at row {row}, column {column} is {weight}, not finite")]
    NotFinite {
        /// The channel fed.
        row: usize,
        /// The channel read.
        column: usize,
        /// The weight.
        weight: Gain,
    },
    /// A row's weights sum past 1 in magnitude.
    #[error("row {row} sums to {sum}, past 1")]
    Row {
        /// The channel fed.
        row: usize,
        /// The sum of the magnitudes of the row.
        sum: Amplitude,
    },
    /// The routing is for another width than the delay.
    #[error("a routing for {routing} channels on a {delay}-channel delay")]
    Width {
        /// The channels of the routing.
        routing: usize,
        /// The channels of the delay.
        delay: usize,
    },
}

impl FeedbackRouting {
    /// A routing of `width` channels that feeds none into another: the cross-feedback is inert.
    #[must_use]
    pub const fn none(width: ChannelCount) -> Self {
        Self {
            width,
            weights: [[Gain::SILENT; MAX_CHANNELS]; MAX_CHANNELS],
        }
    }

    /// The stereo ping-pong: each channel feeds the other and not itself.
    #[must_use]
    pub const fn swap() -> Self {
        let mut routing = Self::none(ChannelCount::STEREO);
        routing.weights[0][1] = Gain::UNITY;
        routing.weights[1][0] = Gain::UNITY;
        routing
    }

    /// A ring: each channel feeds the channel after it, and the last feeds the first. A width of
    /// one or none has no other channel to feed.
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

    /// A routing from a row-major `matrix` of `width` by `width` weights, row `to` and column
    /// `from`.
    ///
    /// # Errors
    ///
    /// [`FeedbackRoutingError::Length`] for a matrix of another size,
    /// [`FeedbackRoutingError::NotFinite`] for a weight that is NaN or infinite, and
    /// [`FeedbackRoutingError::Row`] for a row whose weights sum past 1 in magnitude.
    pub fn new(width: ChannelCount, matrix: &[Gain]) -> Result<Self, FeedbackRoutingError> {
        Self::build(width, matrix, false, 1.0)
    }

    /// Like [`new`](Self::new), but a row that sums past 1 in magnitude is scaled down to 1 in place
    /// of refused.
    ///
    /// # Errors
    ///
    /// [`FeedbackRoutingError::Length`] and [`FeedbackRoutingError::NotFinite`], as for
    /// [`new`](Self::new).
    pub fn normalized(width: ChannelCount, matrix: &[Gain]) -> Result<Self, FeedbackRoutingError> {
        Self::build(width, matrix, true, 1.0)
    }

    fn build(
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

    /// The channels the routing is for.
    #[must_use]
    pub const fn width(&self) -> ChannelCount {
        self.width
    }

    /// The weight of channel `from`'s tap into channel `to`'s line; silence for a channel the
    /// routing does not have.
    #[must_use]
    pub fn weight(&self, to: usize, from: usize) -> Gain {
        if to < MAX_CHANNELS && from < MAX_CHANNELS {
            self.weights[to][from]
        } else {
            Gain::SILENT
        }
    }

    /// Whether no channel feeds another.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.weights.iter().flatten().all(|&w| w == Gain::SILENT)
    }
}

/// How far past 1 a saved row may sum: the rounding of [`FeedbackRouting::normalized`], which scales
/// a row to a sum that can land a few units in the last place above 1, and which a read must accept
/// for a routing it wrote.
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
        Self::build(form.width, &form.weights, false, 1.0 + ROW_SLACK)
    }
}
