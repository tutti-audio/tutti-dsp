use alloc::boxed::Box;

use tutti_buffers::MAX_CHANNELS;
use tutti_units::{Amplitude, Metres, Real, Unit};

use crate::VbapGains;

/// A point in a room, in metres: where a speaker or a source is.
///
/// The origin is wherever you like, since only distances count.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::Position;
///
/// let corner = Position::new(1.0, -2.0, 0.5).unwrap();
/// assert_eq!(corner.get(), [1.0, -2.0, 0.5]);
/// // A coordinate that is not finite is refused.
/// assert_eq!(Position::new(f64::NAN, 0.0, 0.0), None);
/// ```
///
/// # Saving
///
/// With the `serde` feature a position saves as its three coordinates and is read back through
/// [`new`](Self::new).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "PositionForm", try_from = "PositionForm")
)]
pub struct Position {
    x: f64,
    y: f64,
    z: f64,
}

impl Position {
    /// Creates the point `(x, y, z)`, or returns `None` if a coordinate is NaN or infinite.
    ///
    /// See [`Position`] for an example.
    #[must_use]
    pub fn new(x: f64, y: f64, z: f64) -> Option<Self> {
        (x.is_finite() && y.is_finite() && z.is_finite()).then_some(Self { x, y, z })
    }

    /// Returns the coordinates in metres.
    #[must_use]
    pub fn get(&self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    /// The squared distance to `other`, in square metres.
    fn squared_distance(&self, other: &Self) -> f64 {
        let (dx, dy, dz) = (self.x - other.x, self.y - other.y, self.z - other.z);
        dx * dx + dy * dy + dz * dz
    }
}

/// How fast a speaker gets quieter as the source moves away from it, in dB per doubling of
/// distance.
///
/// The range is 0 to 24. 6 dB is how sound behaves in open air; the DBAP paper suggests 3 to 5 for
/// closed rooms. See [`DbapLayout`] for an example.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::Rolloff;
///
/// assert_eq!(Rolloff::FREE_FIELD.get(), 6.0);
/// assert_eq!(Rolloff::new(-1.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 24.0, neutral = 6.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Rolloff(f64);

impl Rolloff {
    /// 6 dB per doubling of distance, as in open air.
    pub const FREE_FIELD: Self = Self::NEUTRAL;

    /// The exponent `a = R / (20 log10 2)` of the distance.
    fn exponent(self) -> f64 {
        self.0 / (20.0 * <f64 as Real>::log10(2.0))
    }
}

/// The error for building a [`DbapLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum DbapError {
    /// No speaker, or more than [`MAX_CHANNELS`] (64). Holds the number given.
    #[error("a layout has 1 to {MAX_CHANNELS} speakers, not {0}")]
    Speakers(usize),
    /// There is not exactly one weight per speaker.
    #[error("{weights} weights for {speakers} speakers")]
    Weights {
        /// The number of speakers in the layout.
        speakers: usize,
        /// The number of weights given.
        weights: usize,
    },
    /// Every weight is zero, so no speaker can sound.
    #[error("every weight is zero")]
    Silent,
}

/// Speakers at any positions, for placing a source at a point among them.
///
/// Use it when the speakers are not all around one listener, as in an installation. Every speaker
/// plays, louder the closer it is to the source. This is *distance-based amplitude panning* (DBAP).
/// For speakers around a listener, use [`SpeakerLayout`](crate::SpeakerLayout).
///
/// # Examples
///
/// Four speakers at the corners of a square, and a source near one of them:
///
/// ```
/// use tutti_dsp_spatial::{DbapLayout, Position, Rolloff};
/// use tutti_units::{Amplitude, Metres};
///
/// let at = |x, y| Position::new(x, y, 0.0).unwrap();
/// let layout = DbapLayout::new(&[at(-1.0, 1.0), at(1.0, 1.0), at(1.0, -1.0), at(-1.0, -1.0)]).unwrap();
///
/// let blur = Metres::new(0.0).unwrap();
/// let gains = layout.gains(at(0.5, 0.9), Rolloff::FREE_FIELD, blur);
/// // The speaker nearest the source is the loudest, and the total power is 1.
/// assert!(gains.as_slice()[1] > gains.as_slice()[0]);
/// let power: f64 = gains.as_slice().iter().map(|g| g * g).sum();
/// assert!((power - 1.0).abs() < 1e-12);
///
/// // A weight of 0 takes a speaker out.
/// let [on, off] = [1.0, 0.0].map(|w| Amplitude::new(w).unwrap());
/// let layout = layout.with_weights(&[on, off, on, on]).unwrap();
/// assert_eq!(layout.gains(at(0.5, 0.9), Rolloff::FREE_FIELD, blur).get(1), Some(0.0));
/// ```
///
/// # Saving
///
/// With the `serde` feature a layout saves as its positions and weights. Reading goes through
/// [`new`](Self::new) and [`with_weights`](Self::with_weights), so their errors apply.
///
/// # Algorithm
///
/// The gain of speaker `i` is `v_i = k w_i / d_i^a`. Here `d_i` is its distance to the source,
/// `w_i` its weight, and `a = R / (20 log10 2)` for a [`Rolloff`] of `R` dB per doubling. The
/// factor `k = 1 / sqrt(Σ w_i² / d_i^(2a))` keeps the power constant (`Σ v_i² = 1`).
///
/// A *spatial blur* `r_s` is added to each distance, `d_i = sqrt(|x_i - x_s|² + r_s²)`, which keeps
/// a source on a speaker from using that speaker alone. There is no hull and no triangulation.
///
/// This follows Lossius, Baltazar and de la Hogue, "DBAP - Distance-Based Amplitude Panning", ICMC
/// 2009 (the revision of 2011-04-14), equations 1 to 10; the weights are equations 9 and 10. The
/// paper's handling of a source outside the hull of the speakers (projecting it onto the hull) is
/// not done.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "DbapLayoutForm", try_from = "DbapLayoutForm")
)]
pub struct DbapLayout {
    positions: Box<[Position]>,
    weights: Box<[f64]>,
}

impl DbapLayout {
    /// Creates a layout of speakers at `positions`, all of weight 1.
    ///
    /// See [`DbapLayout`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`DbapError::Speakers`] for no speaker or more than [`MAX_CHANNELS`] (64).
    pub fn new(positions: &[Position]) -> Result<Self, DbapError> {
        if positions.is_empty() || positions.len() > MAX_CHANNELS {
            return Err(DbapError::Speakers(positions.len()));
        }
        Ok(Self {
            positions: positions.into(),
            weights: positions.iter().map(|_| 1.0).collect(),
        })
    }

    /// Returns the layout with one weight per speaker: how much each takes part.
    ///
    /// See [`DbapLayout`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`DbapError::Weights`] if the number of weights is not the number of speakers, and
    /// [`DbapError::Silent`] if all are zero.
    pub fn with_weights(mut self, weights: &[Amplitude]) -> Result<Self, DbapError> {
        if weights.len() != self.positions.len() {
            return Err(DbapError::Weights {
                speakers: self.positions.len(),
                weights: weights.len(),
            });
        }
        if weights.iter().all(|w| w.get() == 0.0) {
            return Err(DbapError::Silent);
        }
        self.weights = weights.iter().map(|w| w.get()).collect();
        Ok(self)
    }

    /// Returns the number of speakers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Returns `false`: a layout has at least one speaker.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Returns the speakers' positions.
    #[must_use]
    pub fn positions(&self) -> &[Position] {
        &self.positions
    }

    /// Returns the gain of each speaker for a source at `source`.
    ///
    /// `rolloff` sets how fast speakers fade with distance, and `blur` is a distance in metres
    /// added to every speaker's. The squares of the gains sum to 1. This does not allocate. See
    /// [`DbapLayout`] for an example.
    ///
    /// # Source on a speaker
    ///
    /// With no blur, a source exactly on a speaker gives it the whole gain (the paper's limit,
    /// equation 7). Speakers at one position share it by their weights. If every speaker there has
    /// a weight of 0, all the gains are 0.
    ///
    /// Far sources do not underflow, and a squared distance past `f64::MAX` counts as `f64::MAX`.
    ///
    /// # Examples
    ///
    /// A source on a speaker gives it everything:
    ///
    /// ```
    /// use tutti_dsp_spatial::{DbapLayout, Position, Rolloff};
    /// use tutti_units::Metres;
    ///
    /// let at = |x| Position::new(x, 0.0, 0.0).unwrap();
    /// let layout = DbapLayout::new(&[at(-1.0), at(1.0)]).unwrap();
    /// let gains = layout.gains(at(1.0), Rolloff::FREE_FIELD, Metres::new(0.0).unwrap());
    /// assert_eq!(gains.as_slice(), &[0.0, 1.0]);
    /// ```
    #[must_use]
    pub fn gains(&self, source: Position, rolloff: Rolloff, blur: Metres) -> VbapGains {
        let a = rolloff.exponent();
        let blur2 = blur.get() * blur.get();
        let mut squared = [0.0; MAX_CHANNELS];
        for (d, p) in squared.iter_mut().zip(&self.positions) {
            // Past the range of `f64` the distances count as equal, the far field's limit.
            *d = (source.squared_distance(p) + blur2).min(f64::MAX);
        }
        let squared = &squared[..self.positions.len()];
        let nearest = squared.iter().copied().fold(f64::INFINITY, f64::min);
        let mut gains = [0.0; MAX_CHANNELS];
        if nearest == 0.0 {
            // On a speaker with no blur: only the speakers there sound.
            let on: f64 = squared
                .iter()
                .zip(&*self.weights)
                .filter(|(d, _)| **d == 0.0)
                .map(|(_, w)| w * w)
                .sum();
            for ((g, d), w) in gains.iter_mut().zip(squared).zip(&*self.weights) {
                if *d == 0.0 && on > 0.0 {
                    *g = w / <f64 as Real>::sqrt(on);
                }
            }
            return VbapGains::from_slice(&gains[..squared.len()]);
        }
        // `(nearest / d_i^2)^(a / 2)` is `(d_min / d_i)^a`: at most one.
        let mut sum = 0.0;
        for ((g, d), w) in gains.iter_mut().zip(squared).zip(&*self.weights) {
            *g = w * <f64 as Real>::powf(nearest / d, 0.5 * a);
            sum += *g * *g;
        }
        let k = if sum > 0.0 {
            1.0 / <f64 as Real>::sqrt(sum)
        } else {
            0.0
        };
        for g in &mut gains[..squared.len()] {
            *g *= k;
        }
        VbapGains::from_slice(&gains[..squared.len()])
    }
}

/// A coordinate that is not finite was saved.
#[cfg(feature = "serde")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("a position has finite coordinates")]
struct NotFinite;

/// The saved form of [`Position`]: the arguments of [`Position::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "Position")]
struct PositionForm {
    x: f64,
    y: f64,
    z: f64,
}

#[cfg(feature = "serde")]
impl From<Position> for PositionForm {
    fn from(position: Position) -> Self {
        let [x, y, z] = position.get();
        Self { x, y, z }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<PositionForm> for Position {
    type Error = NotFinite;

    fn try_from(form: PositionForm) -> Result<Self, NotFinite> {
        Self::new(form.x, form.y, form.z).ok_or(NotFinite)
    }
}

/// The saved form of [`DbapLayout`]: the arguments of [`DbapLayout::new`] and
/// [`DbapLayout::with_weights`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "DbapLayout")]
struct DbapLayoutForm {
    positions: alloc::vec::Vec<Position>,
    weights: alloc::vec::Vec<Amplitude>,
}

#[cfg(feature = "serde")]
impl From<DbapLayout> for DbapLayoutForm {
    fn from(layout: DbapLayout) -> Self {
        Self {
            positions: layout.positions.into_vec(),
            // Each weight was an amplitude when it was set.
            weights: layout
                .weights
                .iter()
                .map(|&w| Amplitude::clamped(w))
                .collect(),
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<DbapLayoutForm> for DbapLayout {
    type Error = DbapError;

    fn try_from(form: DbapLayoutForm) -> Result<Self, DbapError> {
        Self::new(&form.positions)?.with_weights(&form.weights)
    }
}
#[cfg(test)]
mod tests;
