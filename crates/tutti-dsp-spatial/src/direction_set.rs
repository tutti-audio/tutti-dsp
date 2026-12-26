use alloc::boxed::Box;
use alloc::vec::Vec;

use tutti_units::{Azimuth, Direction, Elevation, Real};

mod hull;

use hull::HullError;

/// The tolerance of a direction's membership of a base: a coordinate this far below zero is zero.
const MEMBERSHIP: f64 = 1e-9;
/// The angle below which two directions are one: 1 micro-radian.
const COINCIDENT: f64 = 1e-6;
/// The length of a cross product below which two vectors are parallel.
const PARALLEL: f64 = 1e-9;

/// A set of directions that cannot be panned between.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum DirectionSetError {
    /// No direction.
    #[error("a set has at least one direction")]
    Empty,
    /// More directions than the set may hold.
    #[error("{count} directions is more than the {max} a set holds")]
    TooMany {
        /// The directions given.
        count: usize,
        /// The most the set holds.
        max: usize,
    },
    /// Two directions that are one, which no pair or triplet can separate.
    #[error("directions {first} and {second} are the same")]
    Coincident {
        /// The index of the first.
        first: usize,
        /// The index of the second.
        second: usize,
    },
    /// Directions all on one line through the listener (two opposite each other, say): no base has
    /// a direction to pan between.
    #[error("the directions lie on one line through the listener")]
    Degenerate,
}

/// `direction` with a NaN or infinite azimuth made 0 (the elevation is range-checked and always
/// finite). A finite direction is returned as it is.
pub(crate) fn finite_direction(direction: Direction) -> Direction {
    if direction.azimuth.get().is_finite() {
        direction
    } else {
        Direction::new(Azimuth::new(0.0), direction.elevation)
    }
}

/// The unit vector of `direction`: `x` ahead, `y` to the left, `z` up.
pub(crate) fn unit_vector(direction: Direction) -> [f64; 3] {
    let azimuth = direction.azimuth.to_radians().get();
    let elevation = direction.elevation.to_radians().get();
    let (sin, cos) = (<f64 as Real>::sin, <f64 as Real>::cos);
    let flat = cos(elevation);
    [flat * cos(azimuth), flat * sin(azimuth), sin(elevation)]
}

/// The direction of the vector `v`, the inverse of [`unit_vector`] up to the length of `v`.
pub(crate) fn direction_of(v: [f64; 3]) -> Direction {
    Direction::new(
        Azimuth::new(<f64 as Real>::atan2(v[1], v[0]).to_degrees()),
        elevation_of(v[2]),
    )
}

/// The elevation whose sine is `z`, which a rounding past 1 is clamped to.
pub(crate) fn elevation_of(z: f64) -> Elevation {
    Elevation::clamped(Real::asin(z.clamp(-1.0, 1.0)).to_degrees())
}

pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn norm(a: [f64; 3]) -> f64 {
    <f64 as Real>::sqrt(dot(a, a))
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

/// What two or more directions are cut into.
struct Cut {
    /// The two axes of the plane that holds every direction, where one does.
    plane: Option<[[f64; 3]; 2]>,
    bases: Vec<Base>,
}

/// A pair (arity 2, a plane) or triplet (arity 3, a sphere) of directions and the inverse of their
/// matrix, in the set's coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Base {
    vertices: [u32; 3],
    arity: u8,
    inverse: [[f64; 3]; 3],
    /// The unit vector at the middle of a triplet and the cosine of the angle from it to the
    /// farthest vertex, less the tolerance: a direction farther from the middle is not in the base.
    /// A pair has no cap (the cosine is below any dot product).
    centre: [f64; 3],
    reach: f64,
}

impl Base {
    fn triplet(vectors: &[[f64; 3]], vertices: [u32; 3]) -> Option<Self> {
        let [a, b, c] = vertices.map(|v| vectors[v as usize]);
        let inverse = inverse_of_columns(a, b, c)?;
        let sum = [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]];
        let len = norm(sum);
        let centre = [sum[0] / len, sum[1] / len, sum[2] / len];
        let widest = [a, b, c]
            .iter()
            .map(|&v| dot(centre, v))
            .fold(f64::INFINITY, f64::min);
        // A cap of 90 degrees or more is not convex on the sphere: no filter.
        let reach = if widest > 0.05 { widest - 1e-6 } else { -2.0 };
        Some(Self {
            vertices,
            arity: 3,
            inverse,
            centre,
            reach,
        })
    }
}

/// What [`DirectionSet::solve`] found: the base and the coordinates before any scaling.
pub(crate) struct Solution {
    pub(crate) vertices: [usize; 3],
    pub(crate) arity: usize,
    /// The coordinates of the direction in the base, each at least zero.
    pub(crate) weights: [f64; 3],
}

/// Distinct directions around a listener and the pairs or triplets of them that a source is panned
/// between. Built before audio processing starts; finding a source's base allocates nothing.
///
/// A set whose directions all lie in one plane through the listener (a horizontal ring) is cut into
/// *pairs* of neighbours and a source is placed by its direction in that plane (a source above a
/// horizontal ring is at its bearing). A set on one plane that does not pass through the listener
/// (a ring raised above the horizon) is one polygon, cut into triangles from its first corner. Any
/// other set is cut into *triplets*.
///
/// A *base* is the pair (in a plane) or triplet (on a sphere) of directions that a source direction
/// lies between.
///
/// # Bases
///
/// A source in direction `p` is the sum of the unit vectors of the directions of a base, weighted
/// by coordinates, `p = g_1 l_1 + g_2 l_2 + g_3 l_3`, which is `g = L⁻¹ p` with the vectors as the
/// columns of `L` (the vector base amplitude panning of Pulkki, "Virtual Sound Source Positioning
/// Using Vector Base Amplitude Panning", JAES 45(6), 1997). The base the source lies inside is the
/// one whose coordinates are all non-negative. Which bases a set is cut into is this crate's
/// choice: a set with height is cut into non-overlapping triplets, the facets of the convex hull of
/// the vectors seen from the listener at the origin, found by inserting the vectors one at a time
/// (`hull`), so the cost of building is quadratic in the set and nothing is searched at a source's
/// direction but the bases themselves.
///
/// A set holds up to [`MAX`](Self::MAX) directions, enough for the largest published HRTF
/// measurement sets (440 to 2818 directions, as tabulated in "HRTF Field: Unifying Measured HRTF
/// Magnitude Representation with Neural Fields", arXiv:2210.15196).
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::DirectionSet;
/// use tutti_units::{Azimuth, Direction, Elevation};
///
/// let direction = |azimuth, elevation| {
///     Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
/// };
/// // A cube's corners: a source on the top face is inside one of its triplets.
/// let set = DirectionSet::new(&[
///     direction(45.0, 35.0), direction(135.0, 35.0), direction(-135.0, 35.0), direction(-45.0, 35.0),
///     direction(45.0, -35.0), direction(135.0, -35.0), direction(-135.0, -35.0), direction(-45.0, -35.0),
/// ])
/// .unwrap();
/// assert_eq!(set.len(), 8);
/// ```
///
/// With the `serde` feature a set saves as its list of directions and is read back through
/// [`new`](Self::new), which refuses what it refuses: none, more than [`MAX`](Self::MAX), two that
/// are one, or all on one line.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "DirectionSetForm", try_from = "DirectionSetForm")
)]
pub struct DirectionSet {
    directions: Box<[Direction]>,
    /// The two axes of a planar set's plane; `None` for a set on the sphere.
    plane: Option<[[f64; 3]; 2]>,
    bases: Box<[Base]>,
}

impl DirectionSet {
    /// The most directions a set holds: 4096.
    pub const MAX: usize = 4096;

    /// A set of `directions`.
    ///
    /// # Errors
    ///
    /// [`DirectionSetError`] for none, more than [`MAX`](Self::MAX), two that are one, or all on
    /// one line.
    pub fn new(directions: &[Direction]) -> Result<Self, DirectionSetError> {
        Self::with_limit(directions, Self::MAX)
    }

    pub(crate) fn with_limit(
        directions: &[Direction],
        max: usize,
    ) -> Result<Self, DirectionSetError> {
        if directions.is_empty() {
            return Err(DirectionSetError::Empty);
        }
        if directions.len() > max {
            return Err(DirectionSetError::TooMany {
                count: directions.len(),
                max,
            });
        }
        let vectors: Vec<[f64; 3]> = directions.iter().copied().map(unit_vector).collect();
        for (first, a) in vectors.iter().enumerate() {
            for (second, b) in vectors.iter().enumerate().skip(first + 1) {
                if norm(sub(*a, *b)) < COINCIDENT {
                    return Err(DirectionSetError::Coincident { first, second });
                }
            }
        }
        let Cut { plane, bases } = if vectors.len() == 1 {
            Cut {
                plane: None,
                bases: Vec::new(),
            }
        } else {
            Self::cut(&vectors)?
        };
        Ok(Self {
            directions: directions.into(),
            plane,
            bases: bases.into_boxed_slice(),
        })
    }

    /// Cuts two or more directions into bases.
    fn cut(vectors: &[[f64; 3]]) -> Result<Cut, DirectionSetError> {
        // A plane through the listener holds every direction, or none does.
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
        let normal = normal.ok_or(DirectionSetError::Degenerate)?;
        if vectors.iter().all(|v| dot(normal, *v).abs() < PARALLEL) {
            Ok(Self::pairs(vectors, normal))
        } else {
            Ok(Cut {
                plane: None,
                bases: Self::triplets(vectors)?,
            })
        }
    }

    /// The pairs of neighbours around the plane with the normal `normal`.
    fn pairs(vectors: &[[f64; 3]], normal: [f64; 3]) -> Cut {
        let e1 = vectors[0];
        let e2 = cross(normal, e1);
        let coordinates = |v: [f64; 3]| [dot(v, e1), dot(v, e2)];
        let mut order: Vec<(f64, usize)> = vectors
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let [x, y] = coordinates(*v);
                (<f64 as Real>::atan2(y, x), i)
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
                vertices: [a as u32, b as u32, 0],
                arity: 2,
                inverse: [
                    [b2 / det, -b1 / det, 0.0],
                    [-a2 / det, a1 / det, 0.0],
                    [0.0; 3],
                ],
                centre: [0.0; 3],
                reach: -2.0,
            });
        }
        Cut {
            plane: Some([e1, e2]),
            bases,
        }
    }

    /// The facets of the hull of the vectors that face away from the listener.
    fn triplets(vectors: &[[f64; 3]]) -> Result<Vec<Base>, DirectionSetError> {
        let faces = match hull::facets(vectors) {
            Ok(faces) => faces,
            Err(HullError::Flat) => Self::polygon(vectors)?,
            Err(HullError::Inconsistent) => return Err(DirectionSetError::Degenerate),
        };
        let bases: Vec<Base> = faces
            .into_iter()
            .filter(|&[i, j, k]| {
                let [a, b, c] = [i, j, k].map(|v| vectors[v as usize]);
                let n = cross(sub(b, a), sub(c, a));
                // The plane of the facet passes the listener on the side of the other vectors.
                dot(n, a) > PARALLEL * norm(n)
            })
            .filter_map(|face| Base::triplet(vectors, face))
            .collect();
        if bases.is_empty() {
            return Err(DirectionSetError::Degenerate);
        }
        Ok(bases)
    }

    /// The vectors in one plane that does not pass through the listener: a fan of triangles over
    /// the polygon they are the corners of, in order around it.
    fn polygon(vectors: &[[f64; 3]]) -> Result<Vec<[u32; 3]>, DirectionSetError> {
        let a = vectors[0];
        let b = vectors[1];
        let c = vectors
            .iter()
            .max_by(|x, y| {
                norm(cross(sub(b, a), sub(**x, a))).total_cmp(&norm(cross(sub(b, a), sub(**y, a))))
            })
            .copied()
            .unwrap_or(a);
        let n = cross(sub(b, a), sub(c, a));
        let len = norm(n);
        if len < PARALLEL {
            return Err(DirectionSetError::Degenerate);
        }
        // Facing away from the listener, so the corners ascend counter-clockwise from outside.
        let sign = if dot(n, a) < 0.0 { -1.0 } else { 1.0 };
        let normal = [sign * n[0] / len, sign * n[1] / len, sign * n[2] / len];
        let n = vectors.len() as f64;
        let mut middle = [0.0; 3];
        for v in vectors {
            for (m, x) in middle.iter_mut().zip(v) {
                *m += x / n;
            }
        }
        let e1 = sub(a, middle);
        let e2 = cross(normal, e1);
        let mut order: Vec<(f64, u32)> = vectors
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let d = sub(*v, middle);
                (<f64 as Real>::atan2(dot(d, e2), dot(d, e1)), i as u32)
            })
            .collect();
        order.sort_by(|x, y| x.0.total_cmp(&y.0));
        Ok(order
            .windows(2)
            .skip(1)
            .map(|w| [order[0].1, w[0].1, w[1].1])
            .collect())
    }

    /// The two axes of the plane of a set on one plane through the listener, `None` for a set on
    /// the sphere.
    pub(crate) fn plane(&self) -> Option<[[f64; 3]; 2]> {
        self.plane
    }

    /// The number of directions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.directions.len()
    }

    /// Whether there is no direction: never, a set has at least one.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.directions.is_empty()
    }

    /// The directions, in the order the set was built with.
    #[must_use]
    pub fn directions(&self) -> &[Direction] {
        &self.directions
    }

    /// Whether the directions lie in one plane through the listener, so a source is placed between
    /// pairs.
    #[must_use]
    pub fn is_planar(&self) -> bool {
        self.plane.is_some()
    }

    /// The base the direction lies inside and its coordinates, each at least zero and not scaled;
    /// the base of the most inside (the largest smallest coordinate) when several contain it.
    /// `None` when no base contains it, or its azimuth is NaN or infinite. Allocates nothing; the
    /// cost is one dot product for each base and a matrix product for each base the direction is
    /// near.
    pub(crate) fn covered(&self, direction: Direction) -> Option<Solution> {
        if !direction.azimuth.get().is_finite() {
            return None;
        }
        if self.directions.len() == 1 {
            return Some(Solution {
                vertices: [0; 3],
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
            if self.plane.is_none() && dot(p, base.centre) < base.reach {
                continue;
            }
            let g = apply(&base.inverse, coordinates);
            let smallest = g[..usize::from(base.arity)]
                .iter()
                .fold(f64::INFINITY, |m, &x| m.min(x));
            if best.as_ref().is_none_or(|(s, _, _)| smallest > *s) {
                best = Some((smallest, base, g));
            }
        }
        let (smallest, base, mut g) = best?;
        if smallest < -MEMBERSHIP {
            return None;
        }
        let arity = usize::from(base.arity);
        for w in &mut g[..arity] {
            *w = w.max(0.0);
        }
        if norm(g) < 1e-12 {
            // A source on the axis of a planar set has no direction in its plane.
            return None;
        }
        Some(Solution {
            vertices: base.vertices.map(|v| v as usize),
            arity,
            weights: g,
        })
    }

    /// The base for every direction: [`covered`](Self::covered) where a base contains it, otherwise
    /// the one direction of the set nearest to it by angle (the lowest index when two are as near),
    /// at full weight. A direction that is NaN or infinite is the front (see [`finite_direction`]).
    /// Allocates nothing.
    pub(crate) fn solve(&self, direction: Direction) -> Solution {
        let direction = finite_direction(direction);
        self.covered(direction).unwrap_or_else(|| {
            let p = unit_vector(direction);
            let mut nearest = (f64::NEG_INFINITY, 0);
            for (k, &d) in self.directions.iter().enumerate() {
                let cosine = dot(p, unit_vector(d));
                if cosine > nearest.0 {
                    nearest = (cosine, k);
                }
            }
            Solution {
                vertices: [nearest.1; 3],
                arity: 1,
                weights: [1.0, 0.0, 0.0],
            }
        })
    }
}

/// The saved form of [`DirectionSet`]: the argument of [`DirectionSet::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "DirectionSet")]
struct DirectionSetForm {
    directions: Vec<Direction>,
}

#[cfg(feature = "serde")]
impl From<DirectionSet> for DirectionSetForm {
    fn from(set: DirectionSet) -> Self {
        Self {
            directions: set.directions().to_vec(),
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<DirectionSetForm> for DirectionSet {
    type Error = DirectionSetError;

    fn try_from(form: DirectionSetForm) -> Result<Self, DirectionSetError> {
        Self::new(&form.directions)
    }
}
#[cfg(test)]
mod tests;
