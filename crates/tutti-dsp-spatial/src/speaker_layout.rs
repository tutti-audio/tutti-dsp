//! [`SpeakerLayout`] and [`VbapGains`]: vector base amplitude panning (Pulkki, "Virtual Sound Source
//! Positioning Using Vector Base Amplitude Panning", JAES 45(6), 1997).
//!
//! A source in direction `p` is the sum of the unit vectors of the speakers of a *base* (a pair on a
//! plane, a triplet on a sphere) weighted by gains, `p = g_1 l_1 + g_2 l_2 + g_3 l_3`, which is
//! `g = L⁻¹ p` with the speakers' vectors as the columns of `L`. The base the source lies inside is the
//! one whose gains are all non-negative, and the gains are scaled to unit power (`Σ g² = 1`) so a
//! source keeps its loudness wherever it sits. Which bases a layout is cut into is this crate's choice:
//! a layout with height is cut into non-overlapping triplets, the facets of the convex hull of the speakers' vectors, seen from the listener at the
//! origin.

use alloc::vec::Vec;

use tutti_buffers::{MAX_CHANNELS, SoundSystem};
use tutti_dsp_interpolation::{Lerp, lerp};
use tutti_units::{Direction, Real};

use crate::direction_set::{DirectionSet, DirectionSetError, UncoveredDirection};

/// A layout that cannot be panned to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LayoutError {
    /// No speaker.
    #[error("a layout has at least one speaker")]
    Empty,
    /// More speakers than [`MAX_CHANNELS`] (16).
    #[error("{count} speakers is more than the {MAX_CHANNELS} a layout holds")]
    TooMany {
        /// The speakers given.
        count: usize,
    },
    /// Two speakers in one direction, which no pair or triplet can separate.
    #[error("speakers {first} and {second} are in the same direction")]
    Coincident {
        /// The index of the first.
        first: usize,
        /// The index of the second.
        second: usize,
    },
    /// Speakers all on one line through the listener (two opposite each other, say): no base has
    /// a direction to pan between.
    #[error("the speakers lie on one line through the listener")]
    Degenerate,
}

impl From<DirectionSetError> for LayoutError {
    fn from(error: DirectionSetError) -> Self {
        match error {
            DirectionSetError::Empty => Self::Empty,
            DirectionSetError::TooMany { count, .. } => Self::TooMany { count },
            DirectionSetError::Coincident { first, second } => Self::Coincident { first, second },
            DirectionSetError::Degenerate => Self::Degenerate,
        }
    }
}

/// The speakers of a layout, at most [`MAX_CHANNELS`] (16), and the pairs or triplets (*bases*) a
/// source is panned between. Built before audio processing starts; [`gains`](Self::gains) allocates
/// nothing.
///
/// A layout whose speakers all lie in one plane through the listener (a horizontal ring) is cut into
/// *pairs* of neighbours and a source is panned by its direction in that plane (a source above a
/// horizontal ring is heard at its bearing). Any other layout is cut into *triplets*.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::SpeakerLayout;
/// use tutti_units::{Azimuth, Direction, Elevation};
///
/// let at = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
/// let stereo = SpeakerLayout::new(&[at(30.0), at(-30.0)]).unwrap();
///
/// // Straight ahead is between the two, equally.
/// let gains = stereo.gains(at(0.0)).unwrap();
/// assert!((gains.as_slice()[0] - gains.as_slice()[1]).abs() < 1e-12);
/// // Behind the pair is no base.
/// assert!(stereo.gains(at(180.0)).is_err());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct SpeakerLayout {
    set: DirectionSet,
}

impl TryFrom<SoundSystem> for SpeakerLayout {
    type Error = LayoutError;

    /// The layout of a standard speaker system's loudspeakers at the angles BS.2051 gives, in the
    /// system's channel order **without the LFE**, which has no direction: speaker `i` of the layout is
    /// the `i`-th channel that is not the LFE.
    ///
    /// # Errors
    ///
    /// [`LayoutError`] as [`new`](Self::new).
    fn try_from(system: SoundSystem) -> Result<Self, LayoutError> {
        let directions: Vec<Direction> = system
            .arrangement()
            .as_slice()
            .iter()
            .filter_map(|&speaker| system.direction(speaker))
            .collect();
        Self::new(&directions)
    }
}

impl SpeakerLayout {
    /// A layout of speakers at `directions`.
    ///
    /// # Errors
    ///
    /// [`LayoutError`] for no speaker, more than 16, two in one direction, or all on one line.
    pub fn new(directions: &[Direction]) -> Result<Self, LayoutError> {
        Ok(Self {
            set: DirectionSet::with_limit(directions, MAX_CHANNELS)?,
        })
    }

    /// The two axes of the plane of a layout on one plane through the listener, `None` for a layout on
    /// the sphere.
    pub(crate) fn plane(&self) -> Option<[[f64; 3]; 2]> {
        self.set.plane()
    }

    /// The number of speakers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.set.len()
    }

    /// Whether there is no speaker: never, a layout has at least one.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    /// The speakers' directions, in the order the layout was built with.
    #[must_use]
    pub fn directions(&self) -> &[Direction] {
        self.set.directions()
    }

    /// Whether the speakers lie in one plane through the listener, so a source is panned between
    /// pairs.
    #[must_use]
    pub fn is_planar(&self) -> bool {
        self.set.is_planar()
    }

    /// The gains that pan a source to `direction`, scaled to unit power.
    ///
    /// # Errors
    ///
    /// [`UncoveredDirection`] when no pair or triplet contains the direction.
    pub fn gains(&self, direction: Direction) -> Result<VbapGains, UncoveredDirection> {
        let solution = self.set.solve(direction)?;
        let power = <f64 as Real>::sqrt(
            solution.weights[..solution.arity]
                .iter()
                .map(|g| g * g)
                .sum::<f64>(),
        );
        let mut gains = [0.0; MAX_CHANNELS];
        for (&speaker, &g) in solution
            .vertices
            .iter()
            .zip(&solution.weights)
            .take(solution.arity)
        {
            gains[speaker] = g / power;
        }
        Ok(VbapGains {
            gains,
            len: self.set.len(),
        })
    }
}

/// The gain of each speaker of a layout for one source direction, at unit power: `Σ g² = 1`, with at
/// most three non-zero (the speakers of the base the source lies in).
///
/// It interpolates ([`Lerp`]), so a [`Ramp`](tutti_dsp_interpolation::Ramp) of it glides from one
/// direction's gains to another's. The blend of two power-normalised gains is not itself of unit power
/// in between.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VbapGains {
    gains: [f64; MAX_CHANNELS],
    len: usize,
}

impl VbapGains {
    /// The gain of each speaker, in the layout's order.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.gains[..self.len]
    }

    /// The gain of `speaker`, or `None` past the layout's speakers.
    #[must_use]
    pub fn get(&self, speaker: usize) -> Option<f64> {
        self.as_slice().get(speaker).copied()
    }
}

impl Lerp for VbapGains {
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        let t = if k >= n {
            1.0
        } else {
            f64::from(k) / f64::from(n)
        };
        let mut gains = [0.0; MAX_CHANNELS];
        for (g, (&a, &b)) in gains.iter_mut().zip(self.gains.iter().zip(&to.gains)) {
            *g = lerp(a, b, t);
        }
        Self {
            gains,
            len: self.len,
        }
    }

    /// The sum of the changes of the gains.
    fn distance(&self, to: &Self) -> f64 {
        self.gains
            .iter()
            .zip(&to.gains)
            .map(|(a, b)| a.distance(b))
            .sum()
    }
}

#[cfg(test)]
mod tests;
