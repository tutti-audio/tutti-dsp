use tutti_units::{Azimuth, Elevation};

use super::*;

fn direction(azimuth: f64, elevation: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
}

/// `n` directions spread over the sphere on a spiral: height `1 - (2k + 1)/n`, which cuts the sphere
/// into bands of equal area, and the golden angle between azimuths.
fn spiral(n: usize) -> Vec<Direction> {
    let golden = core::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    (0..n)
        .map(|k| {
            let z = 1.0 - (2 * k + 1) as f64 / n as f64;
            let azimuth = (k as f64 * golden).to_degrees();
            direction(
                (azimuth + 180.0).rem_euclid(360.0) - 180.0,
                Real::asin(z).to_degrees(),
            )
        })
        .collect()
}

/// A measurement grid as the databases lay one out: rings of equal elevation with equal azimuth
/// steps, the points of a ring and of the next one cocircular and each quadrilateral between them
/// planar, with a point at each pole.
fn rings(azimuths: usize, elevations: &[f64]) -> Vec<Direction> {
    let mut grid = vec![direction(0.0, 90.0), direction(0.0, -90.0)];
    for &elevation in elevations {
        for k in 0..azimuths {
            let azimuth = -180.0 + 360.0 * k as f64 / azimuths as f64;
            grid.push(direction(azimuth, elevation));
        }
    }
    grid
}

/// The directions of a fixed pseudo-random walk over the sphere, from an inline generator.
fn probes(n: usize) -> Vec<Direction> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let z = 2.0 * next() - 1.0;
            direction(360.0 * next() - 180.0, Real::asin(z).to_degrees())
        })
        .collect()
}

/// The bases of a set that closes round the listener tile the sphere: the closed hull of `n` vertices
/// has `2n - 4` triangles (Euler's formula: `V - E + F = 2` with `3F = 2E`), and each direction is the
/// non-negative combination of the vertices of the base `solve` returns, exactly.
fn assert_tiles(set: &DirectionSet, probes: &[Direction]) {
    assert_eq!(set.bases.len(), 2 * set.len() - 4);
    for &direction in probes {
        let solution = set.solve(direction);
        let p = unit_vector(direction);
        let mut sum = [0.0; 3];
        for (&vertex, &w) in solution
            .vertices
            .iter()
            .zip(&solution.weights)
            .take(solution.arity)
        {
            assert!(w >= 0.0);
            let v = unit_vector(set.directions()[vertex]);
            for (s, v) in sum.iter_mut().zip(v) {
                *s += w * v;
            }
        }
        assert!(
            norm(sub(sum, p)) < 1e-9,
            "{direction:?}: {sum:?} against {p:?}"
        );
    }
}

/// The cube's hull has twelve triangles (two to a face, one diagonal each), the octahedron's eight, a
/// ring as many pairs as speakers, and a stereo pair one.
#[test]
fn the_bases_are_the_facets_of_the_hull() {
    let elevation = Real::asin(1.0 / 3.0f64.sqrt()).to_degrees();
    let cube: Vec<Direction> = [45.0, 135.0, -135.0, -45.0]
        .iter()
        .flat_map(|&a| [direction(a, elevation), direction(a, -elevation)])
        .collect();
    assert_eq!(DirectionSet::new(&cube).unwrap().bases.len(), 12);
    let octahedron = DirectionSet::new(&[
        direction(0.0, 0.0),
        direction(90.0, 0.0),
        direction(180.0, 0.0),
        direction(-90.0, 0.0),
        direction(0.0, 90.0),
        direction(0.0, -90.0),
    ])
    .unwrap();
    assert_eq!(octahedron.bases.len(), 8);
    let ring = |azimuths: &[f64]| {
        let d: Vec<Direction> = azimuths.iter().map(|&a| direction(a, 0.0)).collect();
        DirectionSet::new(&d).unwrap()
    };
    assert_eq!(ring(&[0.0, 72.0, 144.0, -144.0, -72.0]).bases.len(), 5);
    assert_eq!(ring(&[30.0, -30.0]).bases.len(), 1);
    assert!(ring(&[30.0, -30.0]).is_planar() && !octahedron.is_planar());
}

/// Several hundred directions spread over the sphere: the triangles tile it, and every probe is the
/// combination of its base's vertices.
#[test]
fn a_spiral_of_several_hundred_directions_tiles_the_sphere() {
    for n in [200, 450, 1250] {
        let set = DirectionSet::new(&spiral(n)).unwrap();
        assert_tiles(&set, &probes(3000));
    }
}

/// A grid of rings, as a measurement database lays one out, is full of cocircular points and planar
/// quadrilaterals: the hull still tiles the sphere.
#[test]
fn a_grid_of_rings_with_planar_quadrilaterals_tiles_the_sphere() {
    let elevations: Vec<f64> = (-7..=7).map(|k| f64::from(k) * 12.0).collect();
    let set = DirectionSet::new(&rings(36, &elevations)).unwrap();
    assert_eq!(set.len(), 2 + 36 * 15);
    assert_tiles(&set, &probes(3000));
    // Each measured direction is its own base's only vertex with weight.
    for (k, &direction) in set.directions().iter().enumerate() {
        let solution = set.solve(direction);
        let heavy: Vec<usize> = solution
            .vertices
            .iter()
            .zip(&solution.weights)
            .take(solution.arity)
            .filter(|(_, w)| **w > 1e-9)
            .map(|(&v, _)| v)
            .collect();
        assert_eq!(heavy, [k]);
    }
}

/// A set with nothing below the horizon covers the directions above it and not the ones below.
#[test]
fn a_dome_covers_what_is_above_it_and_not_what_is_below() {
    let elevations: Vec<f64> = (0..6).map(|k| f64::from(k) * 15.0).collect();
    let mut dome = rings(24, &elevations);
    dome.remove(1);
    let set = DirectionSet::new(&dome).unwrap();
    for direction in probes(2000) {
        let above = direction.elevation.get() > 0.0;
        let found = set.covered(direction);
        if above {
            assert!(found.is_some(), "{direction:?}");
        } else if direction.elevation.get() < -1.0 {
            assert!(found.is_none(), "{direction:?}");
        }
    }
}

/// A ring raised above the horizon is one polygon: covered from its corners to the pole it faces,
/// and its triangles are the fan of the corners.
#[test]
fn a_raised_ring_is_one_polygon() {
    let ring: Vec<Direction> = (0..8)
        .map(|k| direction(f64::from(k) * 45.0, 40.0))
        .collect();
    let set = DirectionSet::new(&ring).unwrap();
    assert_eq!(set.bases.len(), 6);
    for direction in [
        direction(0.0, 90.0),
        direction(10.0, 70.0),
        direction(100.0, 60.0),
        direction(-170.0, 50.0),
    ] {
        assert!(set.covered(direction).is_some(), "{direction:?}");
    }
    assert!(set.covered(direction(0.0, 0.0)).is_none());
}

/// The set holds [`DirectionSet::MAX`] directions and refuses one more, by name.
#[test]
fn the_bound_is_the_largest_set_and_one_more_is_refused() {
    let full = spiral(DirectionSet::MAX);
    let set = DirectionSet::new(&full).unwrap();
    assert_eq!(set.len(), DirectionSet::MAX);
    assert_tiles(&set, &probes(500));
    let mut more = full;
    more.push(direction(0.0, 0.0));
    assert_eq!(
        DirectionSet::new(&more),
        Err(DirectionSetError::TooMany {
            count: DirectionSet::MAX + 1,
            max: DirectionSet::MAX
        })
    );
}

/// Two directions that are one, no direction, and directions on one line are refused by name.
#[test]
fn a_bad_set_is_refused_by_name() {
    assert_eq!(DirectionSet::new(&[]), Err(DirectionSetError::Empty));
    assert_eq!(
        DirectionSet::new(&[
            direction(0.0, 0.0),
            direction(90.0, 0.0),
            direction(0.0, 0.0)
        ]),
        Err(DirectionSetError::Coincident {
            first: 0,
            second: 2
        })
    );
    assert_eq!(
        DirectionSet::new(&[direction(0.0, 0.0), direction(180.0, 0.0)]),
        Err(DirectionSetError::Degenerate)
    );
}

/// The nearest direction of `set` to `direction` by angle, the lowest index of two as near.
fn nearest(set: &DirectionSet, direction: Direction) -> usize {
    let p = unit_vector(direction);
    let mut best = (f64::NEG_INFINITY, 0);
    for (k, &d) in set.directions().iter().enumerate() {
        let cosine = dot(p, unit_vector(d));
        if cosine > best.0 {
            best = (cosine, k);
        }
    }
    best.1
}

/// **Every direction has a base.** On a 3 degree grid including the poles, a set of every shape (a
/// stereo pair, a ring, a raised ring, a dome, a closed sphere, one direction) answers: where a base
/// contains the direction the answer is `covered`'s, unchanged; where none does it is the one
/// nearest direction at full weight, the lowest index of two as near.
#[test]
fn every_direction_has_a_base_and_a_covered_one_keeps_its_own() {
    let elevations: Vec<f64> = (0..6).map(|k| f64::from(k) * 15.0).collect();
    let mut dome = rings(24, &elevations);
    dome.remove(1);
    let sets = [
        DirectionSet::new(&[direction(30.0, 0.0), direction(-30.0, 0.0)]).unwrap(),
        DirectionSet::new(&[
            direction(0.0, 0.0),
            direction(90.0, 0.0),
            direction(180.0, 0.0),
            direction(-90.0, 0.0),
        ])
        .unwrap(),
        DirectionSet::new(
            &(0..8)
                .map(|k| direction(f64::from(k) * 45.0, 40.0))
                .collect::<Vec<_>>(),
        )
        .unwrap(),
        DirectionSet::new(&dome).unwrap(),
        DirectionSet::new(&spiral(60)).unwrap(),
        DirectionSet::new(&[direction(20.0, 10.0)]).unwrap(),
    ];
    for (k, set) in sets.iter().enumerate() {
        let mut uncovered = 0;
        for azimuth in (-180..180).step_by(3) {
            for elevation in (-90..=90).step_by(3) {
                let direction = direction(f64::from(azimuth), f64::from(elevation));
                let solution = set.solve(direction);
                let heavy = &solution.weights[..solution.arity];
                assert!(heavy.iter().all(|w| w.is_finite() && *w >= 0.0));
                assert!(solution.vertices.iter().all(|&v| v < set.len()));
                if let Some(covered) = set.covered(direction) {
                    assert_eq!(solution.vertices, covered.vertices, "{k} {direction:?}");
                    assert_eq!(solution.weights, covered.weights, "{k} {direction:?}");
                    assert_eq!(solution.arity, covered.arity);
                } else {
                    uncovered += 1;
                    assert_eq!(solution.arity, 1);
                    assert_eq!(solution.weights, [1.0, 0.0, 0.0]);
                    assert_eq!(
                        solution.vertices[0],
                        nearest(set, direction),
                        "{k} {direction:?}"
                    );
                }
            }
        }
        // A pair has nothing behind it, a ring nothing on its axis, a raised ring nothing below it and a
        // dome nothing under it; a closed sphere and one direction are covered everywhere.
        assert_eq!(uncovered > 0, k < 4, "set {k}");
    }
}

/// A direction whose azimuth is NaN or infinite is the front.
#[test]
fn a_direction_that_is_not_finite_is_the_front() {
    let set = DirectionSet::new(&spiral(40)).unwrap();
    for azimuth in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let (got, front) = (
            set.solve(direction(azimuth, 25.0)),
            set.solve(direction(0.0, 25.0)),
        );
        assert_eq!(got.vertices, front.vertices);
        assert_eq!(got.weights, front.weights);
        assert!(set.covered(direction(azimuth, 25.0)).is_none());
    }
}
