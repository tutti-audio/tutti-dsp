//! [`SpeakerLayout`] and [`VbapGains`]: vector base amplitude panning (Pulkki, "Virtual Sound Source
//! Positioning Using Vector Base Amplitude Panning", JAES 45(6), 1997).
//!
//! A source in direction `p` is the sum of the unit vectors of the speakers of a *base* (a pair on a
//! plane, a triplet on a sphere) weighted by gains, `p = g_1 l_1 + g_2 l_2 + g_3 l_3`, which is
//! `g = L⁻¹ p` with the speakers' vectors as the columns of `L`. The base the source lies inside is the
//! one whose gains are all non-negative, and the gains are scaled to unit power (`Σ g² = 1`) so a
//! source keeps its loudness wherever it sits. A layout with height is cut into non-overlapping
//! triplets, the facets of the convex hull of the speakers' vectors, seen from the listener at the
//! origin.

use alloc::boxed::Box;
use alloc::vec::Vec;

use libm::{atan2, cos, sin, sqrt};
use tutti_buffers::{MAX_CHANNELS, SoundSystem};
use tutti_dsp_interpolation::{Lerp, lerp};
use tutti_units::Direction;

/// The tolerance of a direction's membership of a base: a gain this far below zero is zero.
const MEMBERSHIP: f64 = 1e-9;
/// The angle below which two speakers are one: 1 micro-radian.
const COINCIDENT: f64 = 1e-6;
/// The length of a cross product below which two vectors are parallel.
const PARALLEL: f64 = 1e-9;

/// A layout that cannot be panned to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LayoutError {
    /// No speaker.
    #[error("a layout has at least one speaker")]
    Empty,
    /// More speakers than a bus holds ([`MAX_CHANNELS`]).
    #[error("{count} speakers is more than the {MAX_CHANNELS} a bus holds")]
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

/// A direction no base of the layout contains: the source is outside the speakers (behind a stereo
/// pair, below a layout with no speaker under the listener).
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[error("no pair or triplet of the layout contains the direction")]
pub struct UncoveredDirection {
    /// The direction asked for.
    pub direction: Direction,
}

/// The unit vector of `direction`: `x` ahead, `y` to the left, `z` up.
pub(crate) fn unit_vector(direction: Direction) -> [f64; 3] {
    let azimuth = direction.azimuth.to_radians().get();
    let elevation = direction.elevation.to_radians().get();
    let flat = cos(elevation);
    [flat * cos(azimuth), flat * sin(azimuth), sin(elevation)]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(a: [f64; 3]) -> f64 {
    sqrt(dot(a, a))
}

/// The inverse of the matrix whose columns are `a`, `b` and `c`, or `None` when they are
/// not independent.
fn inverse_of_columns(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<[[f64; 3]; 3]> {
    let (bc, ca, ab) = (cross(b, c), cross(c, a), cross(a, b));
    let det = dot(a, bc);
    if det.abs() < 1e-12 {
        return None;
    }
    // The rows of the inverse are the reciprocal vectors.
    Some([
        [bc[0] / det, bc[1] / det, bc[2] / det],
        [ca[0] / det, ca[1] / det, ca[2] / det],
        [ab[0] / det, ab[1] / det, ab[2] / det],
    ])
}

fn apply(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

/// A pair (arity 2, a plane) or triplet (arity 3, a sphere) of speakers and the inverse of their
/// direction matrix, in the layout's coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Base {
    speakers: [u8; 3],
    arity: u8,
    inverse: [[f64; 3]; 3],
}

/// What [`SpeakerLayout::solve`] found: the base and its gains before any scaling.
pub(crate) struct Solution {
    pub(crate) speakers: [usize; 3],
    pub(crate) arity: usize,
    /// The coordinates of the direction in the base, each at least zero.
    pub(crate) weights: [f64; 3],
}

/// The speakers of a layout, up to the 16 a bus holds, and the pairs or triplets a source is panned
/// between. Built once on the control side; [`gains`](Self::gains) allocates nothing.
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
    directions: Box<[Direction]>,
    /// The two axes of a planar layout's plane; `None` for a layout on the sphere.
    plane: Option<[[f64; 3]; 2]>,
    bases: Box<[Base]>,
}

impl SpeakerLayout {
    /// A layout of speakers at `directions`.
    ///
    /// # Errors
    ///
    /// [`LayoutError`] for no speaker, more than 16, two in one direction, or all on one line.
    pub fn new(directions: &[Direction]) -> Result<Self, LayoutError> {
        if directions.is_empty() {
            return Err(LayoutError::Empty);
        }
        if directions.len() > MAX_CHANNELS {
            return Err(LayoutError::TooMany {
                count: directions.len(),
            });
        }
        let vectors: Vec<[f64; 3]> = directions.iter().copied().map(unit_vector).collect();
        for (first, a) in vectors.iter().enumerate() {
            for (second, b) in vectors.iter().enumerate().skip(first + 1) {
                if norm(sub(*a, *b)) < COINCIDENT {
                    return Err(LayoutError::Coincident { first, second });
                }
            }
        }
        let (plane, bases) = if vectors.len() == 1 {
            (None, Vec::new())
        } else {
            Self::cut(&vectors)?
        };
        Ok(Self {
            directions: directions.into(),
            plane,
            bases: bases.into_boxed_slice(),
        })
    }

    /// The layout of a standard speaker system's loudspeakers at the angles BS.2051 gives, in the
    /// system's channel order **without the LFE**, which has no direction: speaker `i` of the layout is
    /// the `i`-th channel that is not the LFE.
    ///
    /// # Errors
    ///
    /// [`LayoutError`] as [`new`](Self::new).
    pub fn of_system(system: SoundSystem) -> Result<Self, LayoutError> {
        let directions: Vec<Direction> = system
            .arrangement()
            .as_slice()
            .iter()
            .filter_map(|&speaker| system.direction(speaker))
            .collect();
        Self::new(&directions)
    }

    /// Cuts two or more speakers into bases.
    #[allow(
        clippy::type_complexity,
        reason = "the plane and the bases are one result"
    )]
    fn cut(vectors: &[[f64; 3]]) -> Result<(Option<[[f64; 3]; 2]>, Vec<Base>), LayoutError> {
        // A plane through the listener holds every speaker, or none does.
        let mut normal = None;
        'search: for (i, a) in vectors.iter().enumerate() {
            for b in &vectors[i + 1..] {
                let n = cross(*a, *b);
                if norm(n) > PARALLEL {
                    let len = norm(n);
                    normal = Some([n[0] / len, n[1] / len, n[2] / len]);
                    break 'search;
                }
            }
        }
        let normal = normal.ok_or(LayoutError::Degenerate)?;
        if vectors.iter().all(|v| dot(normal, *v).abs() < PARALLEL) {
            Ok(Self::pairs(vectors, normal))
        } else {
            Ok((None, Self::triplets(vectors)?))
        }
    }

    /// The pairs of neighbours around the plane with the normal `normal`.
    fn pairs(vectors: &[[f64; 3]], normal: [f64; 3]) -> (Option<[[f64; 3]; 2]>, Vec<Base>) {
        let e1 = vectors[0];
        let e2 = cross(normal, e1);
        let coordinates = |v: [f64; 3]| [dot(v, e1), dot(v, e2)];
        let mut order: Vec<(f64, usize)> = vectors
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let [x, y] = coordinates(*v);
                (atan2(y, x), i)
            })
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut bases = Vec::new();
        for (k, &(angle, a)) in order.iter().enumerate() {
            let (next_angle, b) = order[(k + 1) % order.len()];
            // The angles ascend, so only the step from the last back to the first is negative.
            let gap = if next_angle > angle {
                next_angle - angle
            } else {
                next_angle - angle + core::f64::consts::TAU
            };
            if gap >= core::f64::consts::PI - MEMBERSHIP {
                continue;
            }
            let ([a1, a2], [b1, b2]) = (coordinates(vectors[a]), coordinates(vectors[b]));
            let det = a1 * b2 - b1 * a2;
            bases.push(Base {
                speakers: [a as u8, b as u8, 0],
                arity: 2,
                inverse: [
                    [b2 / det, -b1 / det, 0.0],
                    [-a2 / det, a1 / det, 0.0],
                    [0.0; 3],
                ],
            });
        }
        (Some([e1, e2]), bases)
    }

    /// The facets of the hull of the vectors that face away from the listener, without two
    /// overlapping each other.
    fn triplets(vectors: &[[f64; 3]]) -> Result<Vec<Base>, LayoutError> {
        let n = vectors.len();
        let mut bases: Vec<Base> = Vec::new();
        // The plane of each accepted facet, to find the facets that share one.
        let mut planes: Vec<([f64; 3], f64)> = Vec::new();
        for i in 0..n {
            for j in i + 1..n {
                for k in j + 1..n {
                    let normal = cross(sub(vectors[j], vectors[i]), sub(vectors[k], vectors[i]));
                    let len = norm(normal);
                    if len < PARALLEL {
                        continue;
                    }
                    let mut normal = [normal[0] / len, normal[1] / len, normal[2] / len];
                    let mut offset = dot(normal, vectors[i]);
                    if offset.abs() < PARALLEL {
                        // The triplet is coplanar with the listener: its vectors are not a base.
                        continue;
                    }
                    if offset < 0.0 {
                        normal = [-normal[0], -normal[1], -normal[2]];
                        offset = -offset;
                    }
                    // A facet has every other speaker on the listener's side of its plane.
                    let facet = (0..n)
                        .filter(|m| ![i, j, k].contains(m))
                        .all(|m| dot(normal, vectors[m]) <= offset + MEMBERSHIP);
                    let Some(inverse) = inverse_of_columns(vectors[i], vectors[j], vectors[k])
                    else {
                        continue;
                    };
                    if !facet {
                        continue;
                    }
                    // A coplanar facet whose centre lies inside one already taken is the other
                    // diagonal of the same polygon.
                    let centre = [
                        vectors[i][0] + vectors[j][0] + vectors[k][0],
                        vectors[i][1] + vectors[j][1] + vectors[k][1],
                        vectors[i][2] + vectors[j][2] + vectors[k][2],
                    ];
                    let overlaps = bases.iter().zip(&planes).any(|(taken, (n2, o2))| {
                        norm(sub(normal, *n2)) < 1e-6
                            && (offset - o2).abs() < 1e-6
                            && apply(&taken.inverse, centre)
                                .iter()
                                .all(|&g| g >= -MEMBERSHIP)
                    });
                    if !overlaps {
                        bases.push(Base {
                            speakers: [i as u8, j as u8, k as u8],
                            arity: 3,
                            inverse,
                        });
                        planes.push((normal, offset));
                    }
                }
            }
        }
        if bases.is_empty() {
            return Err(LayoutError::Degenerate);
        }
        Ok(bases)
    }

    /// The number of speakers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.directions.len()
    }

    /// Whether there is no speaker: never, a layout has at least one.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.directions.is_empty()
    }

    /// The speakers' directions, in the order the layout was built with.
    #[must_use]
    pub fn directions(&self) -> &[Direction] {
        &self.directions
    }

    /// Whether the speakers lie in one plane through the listener, so a source is panned between
    /// pairs.
    #[must_use]
    pub fn is_planar(&self) -> bool {
        self.plane.is_some()
    }

    /// The base the direction lies inside and its gains, each at least zero and not scaled; the
    /// base of the most inside (the largest smallest gain) when several contain it.
    pub(crate) fn solve(&self, direction: Direction) -> Result<Solution, UncoveredDirection> {
        let uncovered = UncoveredDirection { direction };
        if self.directions.len() == 1 {
            return Ok(Solution {
                speakers: [0; 3],
                arity: 1,
                weights: [1.0, 0.0, 0.0],
            });
        }
        let p = unit_vector(direction);
        let coordinates = match self.plane {
            Some([e1, e2]) => [dot(p, e1), dot(p, e2), 0.0],
            None => p,
        };
        let mut best: Option<(f64, &Base, [f64; 3])> = None;
        for base in &self.bases {
            let g = apply(&base.inverse, coordinates);
            let smallest = g[..usize::from(base.arity)]
                .iter()
                .fold(f64::INFINITY, |m, &x| m.min(x));
            if best.as_ref().is_none_or(|(s, _, _)| smallest > *s) {
                best = Some((smallest, base, g));
            }
        }
        let (smallest, base, mut g) = best.ok_or(uncovered)?;
        if smallest < -MEMBERSHIP {
            return Err(uncovered);
        }
        let arity = usize::from(base.arity);
        for w in &mut g[..arity] {
            *w = w.max(0.0);
        }
        if norm(g) < 1e-12 {
            // A source on the axis of a planar layout has no direction in its plane.
            return Err(uncovered);
        }
        Ok(Solution {
            speakers: base.speakers.map(usize::from),
            arity,
            weights: g,
        })
    }

    /// The gains that pan a source to `direction`, scaled to unit power.
    ///
    /// # Errors
    ///
    /// [`UncoveredDirection`] when no pair or triplet contains the direction.
    pub fn gains(&self, direction: Direction) -> Result<VbapGains, UncoveredDirection> {
        let solution = self.solve(direction)?;
        let power = sqrt(
            solution.weights[..solution.arity]
                .iter()
                .map(|g| g * g)
                .sum::<f64>(),
        );
        let mut gains = [0.0; MAX_CHANNELS];
        for (&speaker, &g) in solution
            .speakers
            .iter()
            .zip(&solution.weights)
            .take(solution.arity)
        {
            gains[speaker] = g / power;
        }
        Ok(VbapGains {
            gains,
            len: self.directions.len(),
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

/// All the gain on speaker `index` of a layout of `len`.
pub(crate) fn single(len: usize, index: usize) -> VbapGains {
    let mut gains = [0.0; MAX_CHANNELS];
    gains[index] = 1.0;
    VbapGains { gains, len }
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
}

#[cfg(test)]
mod tests;
