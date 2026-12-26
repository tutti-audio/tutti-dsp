use alloc::boxed::Box;
use alloc::vec::Vec;

use tutti_buffers::{MAX_CHANNELS, SoundSystem};
use tutti_dsp_interpolation::{Lerp, lerp};
use tutti_units::{Azimuth, Direction, Elevation, Real, Unit};

use crate::direction_set::{
    DirectionSet, DirectionSetError, Solution, direction_of, dot, finite_direction, unit_vector,
};

/// A layout that cannot be panned to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum LayoutError {
    /// No speaker.
    #[error("a layout has at least one speaker")]
    Empty,
    /// More speakers than [`MAX_CHANNELS`] (64).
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

/// The speakers of a layout, at most [`MAX_CHANNELS`] (64), and the pairs or triplets (*bases*) a
/// source is panned between. Built before audio processing starts, which also closes a layout that
/// does not surround the listener with imaginary speakers for [`mdap_gains`](Self::mdap_gains);
/// [`gains`](Self::gains) and `mdap_gains` allocate nothing.
///
/// A layout whose speakers all lie in one plane through the listener (a horizontal ring) is cut
/// into *pairs* of neighbours and a source is panned by its direction in that plane (a source above
/// a horizontal ring is heard at its bearing). Any other layout is cut into *triplets*.
///
/// # Vector base amplitude panning
///
/// The panning is that of Pulkki, "Virtual Sound Source Positioning Using Vector Base Amplitude
/// Panning", JAES 45(6), 1997. A source in direction `p` is the sum of the unit vectors of the
/// speakers of a *base* (a pair on a plane, a triplet on a sphere) weighted by gains,
/// `p = g_1 l_1 + g_2 l_2 + g_3 l_3`, which is `g = L⁻¹ p` with the speakers' vectors as the
/// columns of `L`. The base the source lies inside is the one whose gains are all non-negative, and
/// the gains are scaled to unit power (`Σ g² = 1`) so a source keeps its loudness wherever it sits.
/// Which bases a layout is cut into is this crate's choice: a layout with height is cut into
/// non-overlapping triplets, the facets of the convex hull of the speakers' vectors, seen from the
/// listener at the origin.
///
/// [`mdap_gains`](Self::mdap_gains) spreads a source over several directions around its own
/// (Pulkki, "Uniform spreading of amplitude panned virtual sources", 1999); a virtual source
/// outside the speakers' bases is panned over imaginary speakers whose gains are dropped, as in
/// all-round ambisonic decoding.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::SpeakerLayout;
/// use tutti_units::{Azimuth, Direction, Elevation};
///
/// let direction = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
/// let stereo = SpeakerLayout::new(&[direction(30.0), direction(-30.0)]).unwrap();
///
/// // Straight ahead is between the two, equally.
/// let gains = stereo.gains(direction(0.0));
/// assert!((gains.as_slice()[0] - gains.as_slice()[1]).abs() < 1e-12);
/// // Behind the pair is no base: the nearest speaker takes it.
/// assert_eq!(stereo.gains(direction(180.0)).as_slice(), &[1.0, 0.0]);
/// ```
///
/// With the `serde` feature a layout saves as its list of directions and is read back through
/// [`new`](Self::new): the triangulation is made again, and a list of no direction, of more than
/// the most channels, with two that are one or all on one line is refused with the [`LayoutError`].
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
    /// A layout of speakers at `directions`.
    ///
    /// # Errors
    ///
    /// [`LayoutError`] for no speaker, more than 16, two in one direction, or all on one line.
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

    /// The gains that pan a source to `direction`, scaled to unit power. Every direction has an
    /// answer.
    ///
    /// A direction a pair or triplet contains is panned between its speakers. One no pair or
    /// triplet contains (behind a stereo pair, below a layout with nothing under the listener, on
    /// the axis of a ring) is panned to the speaker nearest it by angle, at gain 1, the lowest
    /// index of two that are as near. A direction whose azimuth is NaN or infinite is the front.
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
    /// **Imaginary speakers.** A virtual source that no pair or triplet of the layout contains (a
    /// source near the edge of a stereo pair, a source on the horizon of a bed with height and
    /// nothing below) is panned as [`AmbisonicDecoder::allrad`](crate::AmbisonicDecoder::allrad)
    /// pans its virtual speakers: the layout is closed by imaginary speakers when it is built, the
    /// virtual source is panned over the real and imaginary speakers together, and the imaginary
    /// speakers' gains are dropped. The energy of a virtual source where no speaker exists goes
    /// nowhere; it is not moved to the nearest speaker. So the summed power is exactly 1 only where
    /// every virtual source lies in the speakers' own bases, and below 1 near the edge of the
    /// layout. A virtual source the speakers' own bases contain is panned by them alone, as
    /// [`gains`](Self::gains) pans it, so a spread of 0 is always `gains`. A layout of the most
    /// speakers has no room for an imaginary one, and a virtual source outside it is dropped
    /// likewise.
    ///
    /// A source no pair or triplet of the layout contains is panned by [`gains`](Self::gains) when
    /// the spread is 0 and, at any other spread, when none of its virtual sources is in the layout
    /// or the layout closed by imaginary speakers.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_spatial::{SpeakerLayout, SpreadAngle};
    /// use tutti_units::{Azimuth, Direction, Elevation};
    ///
    /// let direction = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
    /// let quad = SpeakerLayout::new(&[direction(45.0), direction(135.0), direction(-135.0), direction(-45.0)]).unwrap();
    ///
    /// // A point source ahead is shared by the two front speakers; spread, it reaches the back too.
    /// let point = quad.mdap_gains(direction(0.0), SpreadAngle::POINT);
    /// let wide = quad.mdap_gains(direction(0.0), SpreadAngle::new(60.0).unwrap());
    /// assert_eq!(point.as_slice()[1], 0.0);
    /// assert!(wide.as_slice()[1] > 0.0);
    /// // Both are at unit power.
    /// let power = |g: &tutti_dsp_spatial::VbapGains| g.as_slice().iter().map(|g| g * g).sum::<f64>();
    /// assert!((power(&point) - 1.0).abs() < 1e-12 && (power(&wide) - 1.0).abs() < 1e-12);
    /// ```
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

/// The gain of each speaker of a layout for one source, at unit power: `Σ g² = 1`. VBAP has at most
/// three non-zero (the speakers of the base the source lies in);
/// [`DbapLayout::gains`](crate::DbapLayout::gains) returns the same type with every speaker
/// sounding.
///
/// It interpolates ([`Lerp`]), so a [`Ramp`](tutti_dsp_interpolation::Ramp) of it glides from one
/// direction's gains to another's. The blend of two power-normalised gains is not itself of unit
/// power in between.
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
