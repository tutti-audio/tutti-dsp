use tutti_buffers::{AmbisonicFormat, Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_close, noise};
use tutti_units::{Azimuth, Elevation};

use super::*;
use crate::ambisonic::{Harmonics, degree_of};
use crate::speaker_layout::unit_vector;
use crate::testing::render;

fn order(n: u8) -> AmbisonicOrder {
    AmbisonicOrder::new(n).unwrap()
}

fn at(azimuth: f64, elevation: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
}

fn harmonics(order: AmbisonicOrder, d: Direction) -> Vec<f64> {
    Harmonics::new(AmbisonicFormat::ambix(order), d)
        .unwrap()
        .as_slice()
        .to_vec()
}

/// The direction of the unit vector `v`.
fn direction_of(v: [f64; 3]) -> Direction {
    at(
        v[1].atan2(v[0]).to_degrees(),
        v[2].clamp(-1.0, 1.0).asin().to_degrees(),
    )
}

/// The rotations the tests use: a front and a roll, spread over the sphere.
fn rotations() -> Vec<(Direction, f64)> {
    vec![
        (at(0.0, 0.0), 0.0),
        (at(70.0, 0.0), 0.0),
        (at(0.0, 40.0), 0.0),
        (at(0.0, 0.0), 35.0),
        (at(-130.0, 25.0), 62.0),
        (at(170.0, -50.0), -110.0),
    ]
}

fn directions() -> Vec<Direction> {
    let n = noise(24, 21);
    (0..12)
        .map(|i| at(n[2 * i] * 180.0, n[2 * i + 1] * 85.0))
        .collect()
}

/// The rotation carries a source straight ahead to the front it is built with, whatever the roll.
#[test]
fn the_front_is_carried_to_the_front() {
    for (front, roll) in rotations() {
        let r = cartesian(
            front.azimuth.to_radians().get(),
            -front.elevation.to_radians().get(),
            roll.to_radians(),
        );
        let ahead = [r[0][0], r[1][0], r[2][0]];
        let want = unit_vector(front);
        for (a, b) in ahead.iter().zip(want) {
            assert!((a - b).abs() < 1e-12, "{front:?} roll {roll}");
        }
    }
}

/// `Harmonics(R d) = M Harmonics(d)` for every direction, rotation and order: the matrix rotates the
/// encoded direction of a plane wave, in all three orders.
#[test]
fn the_matrix_rotates_the_encoded_direction() {
    for n in 1..=3u8 {
        for (front, roll) in rotations() {
            let rotation = Rotation::new(order(n), front, ArcDegrees::new(roll));
            let r = cartesian(
                front.azimuth.to_radians().get(),
                -front.elevation.to_radians().get(),
                roll.to_radians(),
            );
            for d in directions() {
                let p = unit_vector(d);
                let rp = [
                    r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
                    r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
                    r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
                ];
                let before = harmonics(order(n), d);
                let want = harmonics(order(n), direction_of(rp));
                for (i, want) in want.iter().enumerate() {
                    let got: f64 = before
                        .iter()
                        .enumerate()
                        .map(|(j, y)| rotation.get(i, j) * y)
                        .sum();
                    assert!(
                        (got - want).abs() < 1e-10,
                        "order {n} {front:?} roll {roll} channel {i}"
                    );
                }
            }
        }
    }
}

/// A turn of the front along the horizon by `t` carries bearing `phi` to `phi + t`, the figure the
/// docs state.
#[test]
fn a_turn_along_the_horizon_adds_to_the_bearing() {
    let rotation = Rotation::new(order(3), at(70.0, 0.0), ArcDegrees::new(0.0));
    let before = harmonics(order(3), at(20.0, 0.0));
    let after = harmonics(order(3), at(90.0, 0.0));
    for (i, want) in after.iter().enumerate() {
        let got: f64 = before
            .iter()
            .enumerate()
            .map(|(j, y)| rotation.get(i, j) * y)
            .sum();
        assert!((got - want).abs() < 1e-12, "channel {i}");
    }
}

/// The matrix is orthogonal and block diagonal by degree, so it preserves the energy of every degree
/// of any field, and its transpose is its inverse.
#[test]
fn the_matrix_is_orthogonal_and_keeps_each_degrees_energy() {
    for (front, roll) in rotations() {
        let rotation = Rotation::new(order(3), front, ArcDegrees::new(roll));
        let inverse = rotation.inverse();
        for i in 0..16 {
            for j in 0..16 {
                let product: f64 = (0..16)
                    .map(|k| inverse.get(i, k) * rotation.get(k, j))
                    .sum();
                assert!(
                    (product - f64::from(u8::from(i == j))).abs() < 1e-12,
                    "({i}, {j})"
                );
                if degree_of(i) != degree_of(j) {
                    assert_eq!(rotation.get(i, j), 0.0, "({i}, {j}) crosses degrees");
                }
            }
        }
        let field = noise(16, 77);
        for n in 0..=3usize {
            let range = n * n..(n + 1) * (n + 1);
            let energy = |v: &[f64]| v[range.clone()].iter().map(|x| x * x).sum::<f64>();
            let rotated: Vec<f64> = (0..16)
                .map(|i| (0..16).map(|j| rotation.get(i, j) * field[j]).sum())
                .collect();
            assert!(
                (energy(&rotated) - energy(&field)).abs() < 1e-12,
                "degree {n}"
            );
        }
    }
}

fn rotate(rotator: &mut AmbisonicRotator, input: &[f64], cut: usize) -> Vec<f64> {
    render(
        order(rotator.order.get()).channels(),
        order(rotator.order.get()).channels(),
        input,
        cut,
        |b| rotator.process(b),
    )
}

/// Through blocks: a plane wave encoded at `d` and rotated is the plane wave encoded at `R d`.
#[test]
fn a_rotated_plane_wave_is_the_wave_from_the_rotated_direction() {
    let (front, roll) = (at(-130.0, 25.0), 62.0f64);
    let r = cartesian(
        front.azimuth.to_radians().get(),
        -front.elevation.to_radians().get(),
        roll.to_radians(),
    );
    let signal = noise(100, 6);
    for d in directions() {
        let p = unit_vector(d);
        let rp = [
            r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
            r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
            r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
        ];
        let wave = |direction: Direction| {
            let h = harmonics(order(3), direction);
            h.iter()
                .flat_map(|y| signal.iter().map(move |x| x * y))
                .collect::<Vec<f64>>()
        };
        let mut rotator = AmbisonicRotator::new(
            Rotation::new(order(3), front, ArcDegrees::new(roll)),
            Samples::new(32),
        );
        let out = rotate(&mut rotator, &wave(d), 37);
        assert_close(&out, &wave(direction_of(rp)), 1e-10);
    }
}

/// The blend of the glide is the straight line between the two matrices, and any cut renders the same
/// bits through it.
#[test]
fn the_glide_is_linear_and_any_cut_renders_the_same_bits() {
    let (a, b) = (
        Rotation::new(order(2), at(0.0, 0.0), ArcDegrees::new(0.0)),
        Rotation::new(order(2), at(80.0, 20.0), ArcDegrees::new(15.0)),
    );
    let field = noise(9 * 300, 31);
    let run = |cut| {
        let mut rotator = AmbisonicRotator::new(a, Samples::new(100));
        rotator.retarget(&b).unwrap();
        rotate(&mut rotator, &field, cut)
    };
    let whole = run(300);
    for cut in [1, 5, 64, 129] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
    // Frame `k - 1` of the glide is step `k` of 100: `(a + (b - a) k / 100) x`.
    for k in [1usize, 25, 50, 100] {
        let t = k as f64 / 100.0;
        for i in 0..9 {
            let want: f64 = (0..9)
                .map(|j| (a.get(i, j) + (b.get(i, j) - a.get(i, j)) * t) * field[j * 300 + k - 1])
                .sum();
            assert!(
                (whole[i * 300 + k - 1] - want).abs() < 1e-12,
                "step {k} channel {i}"
            );
        }
    }
}

/// A rotation of another order cannot aim the rotator, and a block of another width is refused.
#[test]
fn another_order_or_width_is_refused() {
    let mut rotator = AmbisonicRotator::new(
        Rotation::new(order(1), at(0.0, 0.0), ArcDegrees::new(0.0)),
        Samples::new(8),
    );
    let wrong = Rotation::new(order(2), at(0.0, 0.0), ArcDegrees::new(0.0));
    assert_eq!(
        rotator.retarget(&wrong),
        Err(OrderMismatch {
            expected: 1,
            found: 2
        })
    );
    let input = [0.0f64; 9];
    let mut output = [0.0f64; 9];
    let mut block = Block::new(
        Planes::new(&input, order(2).channels()).unwrap(),
        PlanesMut::new(&mut output, order(2).channels()).unwrap(),
    )
    .unwrap();
    assert!(rotator.process(&mut block).is_err());
}
