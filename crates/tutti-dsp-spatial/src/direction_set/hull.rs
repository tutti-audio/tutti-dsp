//! The convex hull of unit vectors, by insertion one point at a time (the visible-faces-and-horizon step of the
//! quickhull of Barber, Dobkin and Huhdanpaa, ACM Transactions on Mathematical Software 22(4), 1996; the
//! points here are inserted in order, and every point of a sphere is a vertex of the hull, so no point
//! is ever inside).
//!
//! A point sees a face when it lies more than [`VISIBLE`] beyond the face's plane; the visible faces
//! are found from the face the point sees most by walking the faces' neighbours, so a point on the
//! circle of a face (the rings of a measurement grid are cocircular) sees only the faces it is
//! strictly beyond and the quadrilaterals of the grid are cut into two triangles by whichever
//! diagonal arrives first.

use alloc::vec::Vec;

use super::{cross, dot, norm, sub};

/// The distance beyond a face's plane at which a point sees the face. Points of a sphere that are
/// 1 micro-radian apart or more lie beyond a neighbouring face by about 1e-8; cocircular points by
/// the rounding of the plane, about 1e-16.
const VISIBLE: f64 = 1e-12;
/// The volume (of the parallelepiped) below which four vectors are in one plane.
const FLAT: f64 = 1e-12;
/// No neighbour.
const NONE: u32 = u32::MAX;

/// Why a set has no hull of triangles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HullError {
    /// Every point is in one plane: the hull is a polygon.
    Flat,
    /// A point sees no face, or the visible faces have no closed horizon.
    Inconsistent,
}

#[derive(Clone, Copy, Debug)]
struct Face {
    /// The vertices, counter-clockwise seen from outside.
    vertices: [u32; 3],
    normal: [f64; 3],
    offset: f64,
    /// The face across the edge from `vertices[e]` to `vertices[e + 1]`.
    across: [u32; 3],
    alive: bool,
}

impl Face {
    fn new(vectors: &[[f64; 3]], vertices: [u32; 3]) -> Option<Self> {
        let [a, b, c] = vertices.map(|v| vectors[v as usize]);
        let n = cross(sub(b, a), sub(c, a));
        let len = norm(n);
        if len < 1e-15 {
            return None;
        }
        let normal = [n[0] / len, n[1] / len, n[2] / len];
        Some(Self {
            vertices,
            normal,
            offset: dot(normal, a),
            across: [NONE; 3],
            alive: true,
        })
    }

    fn height(&self, p: [f64; 3]) -> f64 {
        dot(self.normal, p) - self.offset
    }

    fn edge_to(&self, face: u32) -> Option<usize> {
        self.across.iter().position(|&f| f == face)
    }
}

/// The triangles of the hull of `vectors`, each counter-clockwise from outside (the normal away from
/// the centre of the hull).
pub(super) fn facets(vectors: &[[f64; 3]]) -> Result<Vec<[u32; 3]>, HullError> {
    let seed = tetrahedron(vectors)?;
    let mut faces: Vec<Face> = Vec::with_capacity(2 * vectors.len() + 8);
    let mut free: Vec<u32> = Vec::new();
    let centre = {
        let mut c = [0.0; 3];
        for &i in &seed {
            for (c, v) in c.iter_mut().zip(vectors[i as usize]) {
                *c += v / 4.0;
            }
        }
        c
    };
    for skip in 0..4 {
        let mut v: Vec<u32> = (0..4).filter(|&k| k != skip).map(|k| seed[k]).collect();
        let mut face = Face::new(vectors, [v[0], v[1], v[2]]).ok_or(HullError::Inconsistent)?;
        if face.height(centre) > 0.0 {
            v.swap(1, 2);
            face = Face::new(vectors, [v[0], v[1], v[2]]).ok_or(HullError::Inconsistent)?;
        }
        faces.push(face);
    }
    for f in 0..4 {
        for e in 0..3 {
            let (a, b) = (faces[f].vertices[e], faces[f].vertices[(e + 1) % 3]);
            let twin = (0..4).find(|&g| {
                g != f
                    && (0..3)
                        .any(|k| faces[g].vertices[k] == b && faces[g].vertices[(k + 1) % 3] == a)
            });
            faces[f].across[e] = twin.ok_or(HullError::Inconsistent)? as u32;
        }
    }
    let mut mark: Vec<bool> = alloc::vec![false; faces.len()];
    for (point, &p) in vectors.iter().enumerate() {
        if seed.contains(&(point as u32)) {
            continue;
        }
        insert(vectors, &mut faces, &mut free, &mut mark, point as u32, p)?;
    }
    Ok(faces
        .iter()
        .filter(|f| f.alive)
        .map(|f| f.vertices)
        .collect())
}

/// One point that is not inside the hull: the faces it sees are replaced by the cone from the point
/// to the horizon (the edges between a face it sees and one it does not).
fn insert(
    vectors: &[[f64; 3]],
    faces: &mut Vec<Face>,
    free: &mut Vec<u32>,
    mark: &mut Vec<bool>,
    point: u32,
    p: [f64; 3],
) -> Result<(), HullError> {
    let (start, height) = faces
        .iter()
        .enumerate()
        .filter(|(_, f)| f.alive)
        .map(|(i, f)| (i as u32, f.height(p)))
        .fold((NONE, f64::NEG_INFINITY), |best, x| {
            if x.1 > best.1 { x } else { best }
        });
    if start == NONE || height <= VISIBLE {
        return Err(HullError::Inconsistent);
    }
    mark.resize(faces.len(), false);
    let mut visible = alloc::vec![start];
    mark[start as usize] = true;
    let mut next = 0;
    while next < visible.len() {
        let f = faces[visible[next] as usize];
        next += 1;
        for g in f.across {
            if g != NONE && !mark[g as usize] && faces[g as usize].height(p) > VISIBLE {
                mark[g as usize] = true;
                visible.push(g);
            }
        }
    }
    // The horizon: (from, to, the face outside, its edge back to the visible one).
    let mut horizon: Vec<(u32, u32, u32, usize)> = Vec::new();
    for &f in &visible {
        let face = faces[f as usize];
        for e in 0..3 {
            let g = face.across[e];
            if !mark[g as usize] {
                let back = faces[g as usize]
                    .edge_to(f)
                    .ok_or(HullError::Inconsistent)?;
                horizon.push((face.vertices[e], face.vertices[(e + 1) % 3], g, back));
            }
        }
    }
    for &f in &visible {
        mark[f as usize] = false;
        faces[f as usize].alive = false;
        free.push(f);
    }
    let mut created: Vec<u32> = Vec::with_capacity(horizon.len());
    for &(a, b, outside, back) in &horizon {
        let mut face = Face::new(vectors, [a, b, point]).ok_or(HullError::Inconsistent)?;
        face.across[0] = outside;
        let at = if let Some(slot) = free.pop() {
            faces[slot as usize] = face;
            slot
        } else {
            faces.push(face);
            mark.push(false);
            (faces.len() - 1) as u32
        };
        faces[outside as usize].across[back] = at;
        created.push(at);
    }
    for (i, &(_, b, _, _)) in horizon.iter().enumerate() {
        let j = horizon
            .iter()
            .position(|&(a, _, _, _)| a == b)
            .ok_or(HullError::Inconsistent)?;
        faces[created[i] as usize].across[1] = created[j];
        faces[created[j] as usize].across[2] = created[i];
    }
    Ok(())
}

/// Four of the vectors that are not in one plane, spread widely so the first faces are well
/// conditioned: the two farthest apart from the first, the one farthest from their line, and the one
/// farthest from their plane.
fn tetrahedron(vectors: &[[f64; 3]]) -> Result<[u32; 4], HullError> {
    let far = |score: &dyn Fn(&[f64; 3]) -> f64| -> (u32, f64) {
        vectors
            .iter()
            .enumerate()
            .map(|(i, v)| (i as u32, score(v)))
            .fold((0, f64::NEG_INFINITY), |b, x| if x.1 > b.1 { x } else { b })
    };
    let a = 0;
    let va = vectors[0];
    let (b, _) = far(&|v| norm(sub(*v, va)));
    let vb = vectors[b as usize];
    let (c, line) = far(&|v| norm(cross(sub(vb, va), sub(*v, va))));
    if line < 1e-9 {
        return Err(HullError::Flat);
    }
    let vc = vectors[c as usize];
    let n = cross(sub(vb, va), sub(vc, va));
    let (d, volume) = far(&|v| dot(n, sub(*v, va)).abs());
    if volume < FLAT {
        return Err(HullError::Flat);
    }
    Ok([a, b, c, d])
}
