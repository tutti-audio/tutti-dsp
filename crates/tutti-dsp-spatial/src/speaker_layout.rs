use alloc::boxed::Box;
use alloc::vec::Vec;

use tutti_buffers::{MAX_CHANNELS, SoundSystem};
use tutti_dsp_interpolation::{Lerp, lerp};
use tutti_units::{Azimuth, Direction, Elevation, Real, Unit};

use crate::direction_set::{
    DirectionSet, DirectionSetError, Solution, direction_of, dot, finite_direction, unit_vector,
};

/// The error for a set of speakers that cannot be panned over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum LayoutError {
    /// No speaker.
    #[error("a layout has at least one speaker")]
    Empty,
    /// More speakers than [`MAX_CHANNELS`] (64).
    #[error("{count} speakers is more than the {MAX_CHANNELS} a layout holds")]
    TooMany {
        /// The number of speakers given.
        count: usize,
    },
    /// Two speakers are in one direction, so no pair or triplet can tell them apart.
    #[error("speakers {first} and {second} are in the same direction")]
    Coincident {
        /// The position of the first in the list.
        first: usize,
        /// The position of the second.
        second: usize,
    },
    /// The speakers all lie on one line through the listener, such as two opposite each other.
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

/// The directions of your speakers, for placing a source anywhere around the listener.
///
/// Give it where each speaker is, then ask for the gain of each speaker to make a source sound from
/// a direction. A source between speakers plays on the two or three around it.
///
/// # Examples
///
/// A stereo pair at 30 degrees left and right. An *azimuth* is the angle from straight ahead,
/// positive to the left:
///
/// ```
/// use tutti_dsp_spatial::SpeakerLayout;
/// use tutti_units::{Azimuth, Direction, Elevation};
///
/// let at = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
/// let stereo = SpeakerLayout::new(&[at(30.0), at(-30.0)]).unwrap();
///
/// // Straight ahead: both speakers equally.
/// let gains = stereo.gains(at(0.0));
/// assert!((gains.as_slice()[0] - gains.as_slice()[1]).abs() < 1e-12);
///
/// // Towards the left: the left speaker (the first) is louder.
/// assert!(stereo.gains(at(10.0)).get(0) > stereo.gains(at(10.0)).get(1));
///
/// // Behind the pair, no two speakers surround it: the nearest one takes it all.
/// assert_eq!(stereo.gains(at(180.0)).as_slice(), &[1.0, 0.0]);
/// ```
///
/// A standard surround system works too. The LFE has no direction, so 5.1 gives five speakers:
///
/// ```
/// use tutti_buffers::SoundSystem;
/// use tutti_dsp_spatial::SpeakerLayout;
///
/// let five = SpeakerLayout::try_from(SoundSystem::Surround51).unwrap();
/// assert_eq!(five.len(), 5);
/// assert!(five.is_planar()); // all at ear height
/// ```
///
/// # Flat and full layouts
///
/// Speakers all in one plane through the listener, such as a ring at ear height, are cut into
/// *pairs* of neighbours. A source above such a ring is heard at its bearing. Any other layout is
/// cut into *triplets*. A pair or triplet is called a *base*.
///
/// # Saving
///
/// With the `serde` feature a layout saves as its list of directions, and is read back through
/// [`new`](Self::new), which can refuse it with a [`LayoutError`].
///
/// # Algorithm
///
/// This is *vector base amplitude panning* (VBAP), from Pulkki, "Virtual Sound Source Positioning
/// Using Vector Base Amplitude Panning", JAES 45(6), 1997. A source in direction `p` is written as
/// a weighted sum of the unit vectors of a base, `p = g_1 l_1 + g_2 l_2 + g_3 l_3`, so `g = L⁻¹ p`
/// with the speakers' vectors as the columns of `L`.
///
/// The base the source lies in is the one whose gains are all non-negative. The gains are then
/// scaled to unit power (`Σ g² = 1`), so a source keeps its loudness wherever it sits. Which
/// triplets a layout is cut into is this crate's choice: the faces of the convex hull of the
/// speakers, seen from the listener.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "SpeakerLayoutForm", try_from = "SpeakerLayoutForm")
)]
pub struct SpeakerLayout {
    set: DirectionSet,
    /// The layout closed by imaginary speakers over the whole sphere, when the speakers do not
    /// surround the listener: what [`mdap_gains`](Self::mdap_gains) pans a virtual source outside
    /// the speakers' own bases over.
    closed: Option<Box<SpeakerLayout>>,
}

impl TryFrom<SoundSystem> for SpeakerLayout {
    type Error = LayoutError;

    /// The layout of a standard speaker system's loudspeakers at the angles BS.2051 gives, in the
    /// system's channel order **without the LFE**, which has no direction: speaker `i` of the
    /// layout is the `i`-th channel that is not the LFE.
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
    /// Creates a layout of speakers at `directions`.
    ///
    /// This works out the pairs or triplets, and allocates, so call it while setting up. See
    /// [`SpeakerLayout`] for an example.
    ///
    /// # Errors
    ///
    /// Returns [`LayoutError`] for no speaker, more than [`MAX_CHANNELS`] (64), two in one
    /// direction, or all on one line.
    ///
    /// # Examples
    ///
    /// A list with no speaker, or with two in one direction, is refused:
    ///
    /// ```
    /// use tutti_dsp_spatial::{LayoutError, SpeakerLayout};
    /// use tutti_units::{Azimuth, Direction, Elevation};
    ///
    /// let ahead = Direction::new(Azimuth::new(0.0), Elevation::default());
    /// assert_eq!(SpeakerLayout::new(&[]).unwrap_err(), LayoutError::Empty);
    /// assert_eq!(
    ///     SpeakerLayout::new(&[ahead, ahead]).unwrap_err(),
    ///     LayoutError::Coincident { first: 0, second: 1 }
    /// );
    /// ```
    pub fn new(directions: &[Direction]) -> Result<Self, LayoutError> {
        let mut layout = Self::without_imaginary(directions)?;
        let added = imaginary(&layout, &coverage());
        if !added.is_empty() {
            let all: Vec<Direction> = directions.iter().chain(&added).copied().collect();
            // A layout of the most speakers has no room for an imaginary one, and stays open.
            layout.closed = Self::without_imaginary(&all).ok().map(Box::new);
        }
        Ok(layout)
    }

    /// A layout of speakers at `directions`, with no imaginary speakers.
    fn without_imaginary(directions: &[Direction]) -> Result<Self, LayoutError> {
        Ok(Self {
            set: DirectionSet::with_limit(directions, MAX_CHANNELS)?,
            closed: None,
        })
    }

    /// The two axes of the plane of a layout on one plane through the listener, `None` for a layout
    /// on the sphere.
    pub(crate) fn plane(&self) -> Option<[[f64; 3]; 2]> {
        self.set.plane()
    }

    /// Returns the number of speakers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.set.len()
    }

    /// Returns `false`: a layout has at least one speaker.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    /// Returns the speakers' directions, in the order given to [`new`](Self::new).
    #[must_use]
    pub fn directions(&self) -> &[Direction] {
        self.set.directions()
    }

    /// Returns `true` if the speakers lie in one plane through the listener, so sources are panned
    /// between pairs.
    #[must_use]
    pub fn is_planar(&self) -> bool {
        self.set.is_planar()
    }

    /// Returns the gain of each speaker that places a source at `direction`.
    ///
    /// The squares of the gains sum to 1. A direction that no pair or triplet contains (behind a
    /// stereo pair, below a dome, straight above a ring) goes to the nearest speaker by angle, at
    /// gain 1. Of two equally near, the first in the list wins. A NaN or infinite azimuth is the
    /// front.
    ///
    /// This does not allocate. See [`SpeakerLayout`] for an example.
    #[must_use]
    pub fn gains(&self, direction: Direction) -> VbapGains {
        VbapGains {
            gains: self.unit_gains(direction),
            len: self.set.len(),
        }
    }

    /// The gains of the base `direction` lies in, scaled to unit power, in the layout's order.
    fn unit_gains(&self, direction: Direction) -> [f64; MAX_CHANNELS] {
        Self::normalised(self.set.solve(direction))
    }

    /// The gains of the base `direction` lies in, or `None` when no pair or triplet contains it.
    pub(crate) fn covered_gains(&self, direction: Direction) -> Option<[f64; MAX_CHANNELS]> {
        self.set.covered(direction).map(Self::normalised)
    }

    /// Whether a pair or triplet of the layout contains `direction`.
    pub(crate) fn can_cover(&self, direction: Direction) -> bool {
        self.set.covered(direction).is_some()
    }

    /// The gains of a base's speakers, scaled to unit power.
    fn normalised(solution: Solution) -> [f64; MAX_CHANNELS] {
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
        gains
    }

    /// Returns the gain of each speaker for a source at `direction` that is `spread` wide.
    ///
    /// Use it for a source that should sound big rather than a point, such as rain or a crowd. A
    /// spread of 0 gives the same as [`gains`](Self::gains). This does not allocate.
    ///
    /// # Examples
    ///
    /// On four speakers in a square, a point source ahead uses only the front two. Spread, it
    /// reaches the back ones too:
    ///
    /// ```
    /// use tutti_dsp_spatial::{SpeakerLayout, SpreadAngle, VbapGains};
    /// use tutti_units::{Azimuth, Direction, Elevation};
    ///
    /// let at = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
    /// let quad = SpeakerLayout::new(&[at(45.0), at(135.0), at(-135.0), at(-45.0)]).unwrap();
    ///
    /// let point = quad.mdap_gains(at(0.0), SpreadAngle::POINT);
    /// let wide = quad.mdap_gains(at(0.0), SpreadAngle::new(60.0).unwrap());
    /// assert_eq!(point.as_slice()[1], 0.0); // the back left speaker
    /// assert!(wide.as_slice()[1] > 0.0);
    ///
    /// // Both are at unit power.
    /// let power = |g: &VbapGains| g.as_slice().iter().map(|g| g * g).sum::<f64>();
    /// assert!((power(&point) - 1.0).abs() < 1e-12);
    /// assert!((power(&wide) - 1.0).abs() < 1e-12);
    /// ```
    ///
    /// # Where the sound goes
    ///
    /// The source is copied to *virtual sources* on a circle `spread` degrees around `direction`. A
    /// flat layout has two, one to each side at the same height. Other layouts have [`RING`] of
    /// them, starting to the left. Each is panned as by `gains`, and their powers are averaged.
    ///
    /// So the width is the same wherever the source sits. A layout and a direction mirrored left to
    /// right give mirrored gains.
    ///
    /// # Near the edge of the layout
    ///
    /// A virtual source that falls outside every pair or triplet is lost, not moved to the nearest
    /// speaker. So the total power is exactly 1 only when they all fall inside the speakers, and
    /// below 1 near the edge.
    ///
    /// To do this the layout adds *imaginary speakers* when it is built, where the real ones do not
    /// surround the listener. A virtual source is panned over both, and the imaginary speakers'
    /// gains are dropped, as [`AmbisonicDecoder::allrad`](crate::AmbisonicDecoder::allrad) does. A
    /// layout of the most speakers has no room for imaginary ones, and drops such a virtual source
    /// likewise.
    ///
    /// If the spread is 0, or no virtual source lands anywhere, the source is panned by `gains`.
    ///
    /// # Background
    ///
    /// Pulkki, "Uniform spreading of amplitude panned virtual sources", 1999 (*multiple-direction
    /// amplitude panning*).
    pub fn mdap_gains(&self, direction: Direction, spread: SpreadAngle) -> VbapGains {
        let direction = finite_direction(direction);
        if spread == SpreadAngle::POINT {
            return self.gains(direction);
        }
        let sources = if self.set.is_planar() { 2 } else { RING };
        let mut power = [0.0; MAX_CHANNELS];
        for k in 0..sources {
            let v = virtual_source(direction, spread, k, sources);
            // A virtual source the speakers' own bases hold is panned by `gains`; one outside them is
            // panned over the layout closed by imaginary speakers, whose gains are dropped as AllRAD
            // drops them. One that not even the closed layout holds adds nothing.
            let gains = self.covered_gains(v).or_else(|| {
                self.closed
                    .as_ref()
                    .and_then(|closed| closed.covered_gains(v))
            });
            let Some(gains) = gains else {
                continue;
            };
            for (sum, g) in power.iter_mut().zip(gains).take(self.set.len()) {
                *sum += g * g;
            }
        }
        if power.iter().all(|&p| p == 0.0) {
            // No virtual source is in the layout: the source itself is panned.
            return self.gains(direction);
        }
        let mut gains = [0.0; MAX_CHANNELS];
        for (g, sum) in gains.iter_mut().zip(power) {
            *g = <f64 as Real>::sqrt(sum / sources as f64);
        }
        VbapGains {
            gains,
            len: self.set.len(),
        }
    }

    /// The layout closed over `probes`: this layout's speakers, then the imaginary speakers
    /// ([`imaginary`]) that put every probe in a pair or triplet. It is this layout when none are
    /// needed. The imaginary speakers' gains are the ones past [`len`](Self::len); a caller that
    /// wants the real speakers' alone drops them. Allocates.
    pub(crate) fn closed_over(&self, probes: &[Direction]) -> Self {
        let added = imaginary(self, probes);
        if added.is_empty() {
            return self.clone();
        }
        let all: Vec<Direction> = self.directions().iter().chain(&added).copied().collect();
        Self::without_imaginary(&all).unwrap_or_else(|_| self.clone())
    }
}

impl AsRef<[Direction]> for SpeakerLayout {
    fn as_ref(&self) -> &[Direction] {
        self.directions()
    }
}

impl<'a> IntoIterator for &'a SpeakerLayout {
    type Item = &'a Direction;
    type IntoIter = core::slice::Iter<'a, Direction>;

    fn into_iter(self) -> Self::IntoIter {
        self.directions().iter()
    }
}

/// The most imaginary speakers that close a layout: a zenith, a nadir and two more is more than any
/// layout needs.
const MAX_IMAGINARY: usize = 4;

/// The directions an imaginary speaker may take: the six axes (zenith, nadir, then the horizon's
/// four) and the eight diagonals of a cube; for a layout on one plane, twelve directions of the
/// plane 30 degrees apart.
fn candidates(layout: &SpeakerLayout) -> Vec<Direction> {
    if let Some([e1, e2]) = layout.plane() {
        return (0..12)
            .map(|k| {
                let angle = f64::from(k) * core::f64::consts::TAU / 12.0;
                let (s, c) = (<f64 as Real>::sin(angle), <f64 as Real>::cos(angle));
                direction_of([
                    c * e1[0] + s * e2[0],
                    c * e1[1] + s * e2[1],
                    c * e1[2] + s * e2[2],
                ])
            })
            .collect();
    }
    let mut vectors = alloc::vec![
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let diagonal = 1.0 / <f64 as Real>::sqrt(3.0);
    for z in [diagonal, -diagonal] {
        for x in [diagonal, -diagonal] {
            for y in [diagonal, -diagonal] {
                vectors.push([x, y, z]);
            }
        }
    }
    vectors.into_iter().map(direction_of).collect()
}

/// The directions a layout is closed over, for [`SpeakerLayout::mdap_gains`]: a 10 degree grid of
/// the sphere from 80 degrees below to 80 above the horizon, so that what is covered of it is
/// covered but for a sliver. The poles are not in it: a direction perpendicular to the plane of a
/// planar layout has no bearing and no pair holds it.
fn coverage() -> Vec<Direction> {
    let mut probes = Vec::new();
    for elevation in -8..=8 {
        for azimuth in 0..36 {
            probes.push(Direction::new(
                Azimuth::new(f64::from(azimuth) * 10.0 - 180.0),
                Elevation::clamped(f64::from(elevation) * 10.0),
            ));
        }
    }
    probes
}

/// The imaginary speakers that close `layout`'s triangulation over the `probes`: none when every
/// probe lies in a pair or triplet; otherwise, one at a time, the candidate farthest from the
/// speakers so far (the least cosine to the nearest), until all are covered, [`MAX_IMAGINARY`] are
/// in, or the layout is as wide as [`MAX_CHANNELS`].
pub(crate) fn imaginary(layout: &SpeakerLayout, probes: &[Direction]) -> Vec<Direction> {
    let covered =
        |layout: &SpeakerLayout| probes.iter().all(|&direction| layout.can_cover(direction));
    let candidates = candidates(layout);
    let mut closed = layout.clone();
    let mut added = Vec::new();
    while !covered(&closed) && added.len() < MAX_IMAGINARY {
        let nearest = |candidate: &Direction| {
            let c = unit_vector(*candidate);
            closed
                .directions()
                .iter()
                .map(|&d| {
                    let v = unit_vector(d);
                    v[0] * c[0] + v[1] * c[1] + v[2] * c[2]
                })
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let Some(farthest) = candidates
            .iter()
            .min_by(|a, b| nearest(a).total_cmp(&nearest(b)))
            .copied()
        else {
            break;
        };
        let all: Vec<Direction> = closed
            .directions()
            .iter()
            .copied()
            .chain([farthest])
            .collect();
        match SpeakerLayout::without_imaginary(&all) {
            Ok(wider) => closed = wider,
            Err(_) => break,
        }
        added.push(farthest);
    }
    added
}

/// The number of virtual sources that spread a source over a layout with height.
///
/// See [`SpeakerLayout::mdap_gains`].
pub const RING: usize = 8;

/// How wide a source is, as an angle in degrees from 0 to 180.
///
/// 0 is a point. A larger angle spreads the source over speakers further from its direction. See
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
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct SpreadAngle(f64);

impl SpreadAngle {
    /// A point source, 0 degrees.
    pub const POINT: SpreadAngle = SpreadAngle::MIN;
}

/// A spread is a param in degrees: a write outside `0..=180`, or a NaN, is refused.
#[cfg(feature = "param")]
impl tutti_param::ParamValue for SpreadAngle {
    type Encoding = tutti_param::ByUnit;
}

/// Virtual source `k` of `sources` round `direction`: the source's unit vector turned `spread`
/// away, in the direction that leaves it at angle `phi = 2 pi k / sources` from the bearing to the
/// left (the tangent along the horizon), toward up. A planar layout has two, `phi` 0 and `pi`: the
/// bearings to the left and to the right.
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
    direction_of(v)
}

/// The gain of each speaker for one source.
///
/// Multiply the source by each gain to get that speaker's signal. The squares of the gains sum to 1.
/// [`SpeakerLayout::gains`] sounds at most three speakers;
/// [`DbapLayout::gains`](crate::DbapLayout::gains) returns the same type with all of them sounding.
///
/// It implements [`Lerp`], so a [`Ramp`](tutti_dsp_interpolation::Ramp) of it glides from one
/// direction's gains to another's. A blend of two is not at unit power in between.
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

    /// Returns the gains, in the layout's speaker order.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.gains[..self.len]
    }

    /// Returns the gain of `speaker`, or `None` past the last speaker.
    ///
    /// See [`SpeakerLayout`] for an example.
    #[must_use]
    pub fn get(&self, speaker: usize) -> Option<f64> {
        self.as_slice().get(speaker).copied()
    }
}

impl AsRef<[f64]> for VbapGains {
    fn as_ref(&self) -> &[f64] {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a VbapGains {
    type Item = &'a f64;
    type IntoIter = core::slice::Iter<'a, f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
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

/// The saved form of [`SpeakerLayout`]: the argument of [`SpeakerLayout::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "SpeakerLayout")]
struct SpeakerLayoutForm {
    directions: Vec<Direction>,
}

#[cfg(feature = "serde")]
impl From<SpeakerLayout> for SpeakerLayoutForm {
    fn from(layout: SpeakerLayout) -> Self {
        Self {
            directions: layout.directions().to_vec(),
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<SpeakerLayoutForm> for SpeakerLayout {
    type Error = LayoutError;

    fn try_from(form: SpeakerLayoutForm) -> Result<Self, LayoutError> {
        Self::new(&form.directions)
    }
}
#[cfg(test)]
mod tests;
