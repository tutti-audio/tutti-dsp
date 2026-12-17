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
//!
//! [`mdap_gains`](SpeakerLayout::mdap_gains) spreads a source over several directions around its own
//! (Pulkki, "Uniform spreading of amplitude panned virtual sources", 1999).

use alloc::vec::Vec;

use tutti_buffers::{MAX_CHANNELS, SoundSystem};
use tutti_dsp_interpolation::{Lerp, lerp};
use tutti_units::{Azimuth, Direction, Elevation, Real, Unit};

use crate::direction_set::{DirectionSet, DirectionSetError, UncoveredDirection, dot, unit_vector};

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
        Ok(VbapGains {
            gains: self.unit_gains(direction)?,
            len: self.set.len(),
        })
    }

    /// The gains of the base `direction` lies in, scaled to unit power, in the layout's order.
    fn unit_gains(&self, direction: Direction) -> Result<[f64; MAX_CHANNELS], UncoveredDirection> {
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
        Ok(gains)
    }

    /// The gains that pan a source to `direction` spread over the virtual sources that lie
    /// `spread` from it (multiple-direction amplitude panning, Pulkki 1999), scaled to unit power.
    ///
    /// Each virtual source is panned by [`gains`](Self::gains), and the results are summed in power
    /// and divided by their number: the gain of a speaker is `sqrt(mean of g²)` over the virtual
    /// sources, so the squares of the gains sum to 1 and the loudness does not change with the
    /// spread. Because every source is panned over the same number of virtual directions, the width
    /// is the same wherever the source sits, which a spread by diffusion over the speakers of one
    /// base is not. A `spread` of 0 puts all of them at `direction`, and the gains are those of
    /// [`gains`](Self::gains).
    ///
    /// The virtual sources are on the circle of angular radius `spread` around `direction`: two, at
    /// the bearings to either side at the same height, when the layout is planar (a horizontal ring
    /// pans by bearing), and [`RING`] equally spaced round it, starting at the bearing to the left,
    /// otherwise. A layout and a direction that mirror each other about the vertical plane through
    /// the front give gains that mirror each other.
    ///
    /// # Errors
    ///
    /// [`UncoveredDirection`] naming the virtual direction (not `direction`, unless the spread is 0)
    /// that no pair or triplet contains: the spread of a source at the edge of the layout is
    /// refused, not clipped.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_spatial::{SpeakerLayout, SpreadAngle};
    /// use tutti_units::{Azimuth, Direction, Elevation};
    ///
    /// let at = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
    /// let quad = SpeakerLayout::new(&[at(45.0), at(135.0), at(-135.0), at(-45.0)]).unwrap();
    ///
    /// // A point source ahead is shared by the two front speakers; spread, it reaches the back too.
    /// let point = quad.mdap_gains(at(0.0), SpreadAngle::POINT).unwrap();
    /// let wide = quad.mdap_gains(at(0.0), SpreadAngle::new(60.0).unwrap()).unwrap();
    /// assert_eq!(point.as_slice()[1], 0.0);
    /// assert!(wide.as_slice()[1] > 0.0);
    /// // Both are at unit power.
    /// let power = |g: &tutti_dsp_spatial::VbapGains| g.as_slice().iter().map(|g| g * g).sum::<f64>();
    /// assert!((power(&point) - 1.0).abs() < 1e-12 && (power(&wide) - 1.0).abs() < 1e-12);
    /// ```
    pub fn mdap_gains(
        &self,
        direction: Direction,
        spread: SpreadAngle,
    ) -> Result<VbapGains, UncoveredDirection> {
        let sources = if self.set.is_planar() { 2 } else { RING };
        let mut power = [0.0; MAX_CHANNELS];
        for k in 0..sources {
            let gains = self.unit_gains(virtual_source(direction, spread, k, sources))?;
            for (sum, g) in power.iter_mut().zip(gains) {
                *sum += g * g;
            }
        }
        let mut gains = [0.0; MAX_CHANNELS];
        for (g, sum) in gains.iter_mut().zip(power) {
            *g = <f64 as Real>::sqrt(sum / sources as f64);
        }
        Ok(VbapGains {
            gains,
            len: self.set.len(),
        })
    }
}

/// The virtual sources of a spread source on a layout with height: the circle round the source is
/// cut into this many.
pub const RING: usize = 8;

/// The angle of the virtual sources of a spread source from its direction, in degrees, `0..=180`.
///
/// 0 is a point source; a larger angle pans the source over directions further from it. See
/// [`SpeakerLayout::mdap_gains`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::SpreadAngle;
///
/// assert_eq!(SpreadAngle::POINT.get(), 0.0);
/// assert_eq!(SpreadAngle::new(-1.0), None);
/// assert_eq!(SpreadAngle::new(181.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 180.0, neutral = 0.0))]
pub struct SpreadAngle(f64);

impl SpreadAngle {
    /// A point source, 0 degrees.
    pub const POINT: SpreadAngle = SpreadAngle::MIN;
}

/// Virtual source `k` of `sources` round `direction`: the source's unit vector turned `spread` away,
/// in the direction that leaves it at angle `phi = 2 pi k / sources` from the bearing to the left (the
/// tangent along the horizon), toward up. A planar layout has two, `phi` 0 and `pi`: the bearings to
/// the left and to the right.
fn virtual_source(
    direction: Direction,
    spread: SpreadAngle,
    k: usize,
    sources: usize,
) -> Direction {
    let angle = spread.get().to_radians();
    if angle == 0.0 || !direction.azimuth.get().is_finite() {
        // No offset, or no direction to offset from: the solve names the direction asked for.
        return direction;
    }
    let p = unit_vector(direction);
    let (azimuth, elevation) = (
        direction.azimuth.to_radians().get(),
        direction.elevation.to_radians().get(),
    );
    let (sin, cos) = (<f64 as Real>::sin, <f64 as Real>::cos);
    // The tangents at `p`: to the left along the horizon, and up.
    let left = [-sin(azimuth), cos(azimuth), 0.0];
    let up = [
        -sin(elevation) * cos(azimuth),
        -sin(elevation) * sin(azimuth),
        cos(elevation),
    ];
    let phi = if sources == 2 {
        // The bearings to the left and the right.
        core::f64::consts::PI * k as f64
    } else {
        core::f64::consts::TAU * k as f64 / sources as f64
    };
    let mut v = [0.0; 3];
    for i in 0..3 {
        v[i] = cos(angle) * p[i] + sin(angle) * (cos(phi) * left[i] + sin(phi) * up[i]);
    }
    debug_assert!((dot(v, v) - 1.0).abs() < 1e-9);
    Direction::new(
        Azimuth::new(<f64 as Real>::atan2(v[1], v[0]).to_degrees()),
        Elevation::clamped(libm::asin(v[2].clamp(-1.0, 1.0)).to_degrees()),
    )
}

/// The gain of each speaker of a layout for one source, at unit power: `Σ g² = 1`. VBAP has at most
/// three non-zero (the speakers of the base the source lies in); [`DbapLayout::gains`](crate::DbapLayout::gains)
/// returns the same type with every speaker sounding.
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
    /// The gains `gains`, one per speaker of a layout of at most [`MAX_CHANNELS`].
    pub(crate) fn from_slice(gains: &[f64]) -> Self {
        let mut all = [0.0; MAX_CHANNELS];
        all[..gains.len()].copy_from_slice(gains);
        Self {
            gains: all,
            len: gains.len(),
        }
    }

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
