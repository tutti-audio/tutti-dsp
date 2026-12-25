use tutti_buffers::{AmbisonicFormat, Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_close, noise};
use tutti_units::{Azimuth, Elevation};

use super::*;
use crate::ambisonic::{Harmonics, degree_of};
use crate::direction_set::{direction_of, unit_vector};
use tutti_dsp_fixtures::render;

fn order(n: u8) -> AmbisonicOrder {
    AmbisonicOrder::new(n).unwrap()
}

fn direction(azimuth: f64, elevation: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
}

fn harmonics(order: AmbisonicOrder, d: Direction) -> Vec<f64> {
    Harmonics::new(AmbisonicFormat::ambix(order), d)
        .unwrap()
        .as_slice()
        .to_vec()
}

/// The rotations the tests use: a front and a roll, spread over the sphere.
fn rotations() -> Vec<(Direction, f64)> {
    vec![
        (direction(0.0, 0.0), 0.0),
        (direction(70.0, 0.0), 0.0),
        (direction(0.0, 40.0), 0.0),
        (direction(0.0, 0.0), 35.0),
        (direction(-130.0, 25.0), 62.0),
        (direction(170.0, -50.0), -110.0),
    ]
}

fn directions() -> Vec<Direction> {
    let n = noise(24, 21);
    (0..12)
        .map(|i| direction(n[2 * i] * 180.0, n[2 * i + 1] * 85.0))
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
/// encoded direction of a plane wave, at every order above 0.
#[test]
fn the_matrix_rotates_the_encoded_direction() {
    for n in 1..=AmbisonicOrder::MAX.get() {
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
    let rotation = Rotation::new(order(3), direction(70.0, 0.0), ArcDegrees::new(0.0));
    let before = harmonics(order(3), direction(20.0, 0.0));
    let after = harmonics(order(3), direction(90.0, 0.0));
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
        let rotation = Rotation::new(AmbisonicOrder::MAX, front, ArcDegrees::new(roll));
        let inverse = rotation.inverse();
        for i in 0..MAX_CHANNELS {
            for j in 0..MAX_CHANNELS {
                let product: f64 = (0..MAX_CHANNELS)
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
        |_, b| rotator.process(b).unwrap(),
    )
}

/// Through blocks: a plane wave encoded at `d` and rotated is the plane wave encoded at `R d`.
#[test]
fn a_rotated_plane_wave_is_the_wave_from_the_rotated_direction() {
    let (front, roll) = (direction(-130.0, 25.0), 62.0f64);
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
        Rotation::new(order(2), direction(0.0, 0.0), ArcDegrees::new(0.0)),
        Rotation::new(order(2), direction(80.0, 20.0), ArcDegrees::new(15.0)),
    );
    let field = noise(9 * 300, 31);
    let run = |cut| {
        let mut rotator = AmbisonicRotator::new(a, Samples::new(100));
        rotator.retarget(direction(80.0, 20.0), ArcDegrees::new(15.0));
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

/// A block of another width than the rotator's order is refused.
#[test]
fn another_width_is_refused() {
    let mut rotator = AmbisonicRotator::new(
        Rotation::new(order(1), direction(0.0, 0.0), ArcDegrees::new(0.0)),
        Samples::new(8),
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

/// An azimuth or a roll that is NaN or infinite is 0, in the rotation and in the
/// rotator's retarget, so a rotator never holds one and every matrix is finite.
#[test]
fn an_angle_that_is_not_finite_is_zero() {
    let bad = |azimuth: f64, elevation: f64| {
        Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
    };
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            Rotation::new(order(3), bad(value, 0.0), ArcDegrees::new(0.0)),
            Rotation::new(order(3), direction(0.0, 0.0), ArcDegrees::new(0.0))
        );
        assert_eq!(
            Rotation::new(order(3), direction(40.0, 10.0), ArcDegrees::new(value)),
            Rotation::new(order(3), direction(40.0, 10.0), ArcDegrees::new(0.0))
        );
        let mut nan = AmbisonicRotator::new(
            Rotation::new(order(3), direction(10.0, 5.0), ArcDegrees::new(3.0)),
            Samples::new(16),
        );
        let mut zero = nan.clone();
        nan.retarget(bad(value, 0.0), ArcDegrees::new(value));
        zero.retarget(direction(0.0, 0.0), ArcDegrees::new(0.0));
        let field = noise(16 * 100, 8);
        let out = rotate(&mut nan, &field, 64);
        assert!(out.iter().all(|v| v.is_finite()), "{value}");
        assert_eq!(out, rotate(&mut zero, &field, 64), "{value}");
    }
}

/// A glide between two rotations is not itself a rotation: turning a field through half a turn, a
/// field at the left (`y = 1`) is `y = 1 - 2 k / n` at step `k`, the energy `(1 - 2 k / n)^2` of the
/// input's falling to nothing at the middle of the glide and back to the input's at its end.
#[test]
fn a_glide_does_not_preserve_energy_until_it_lands() {
    let n = 100;
    let mut rotator = AmbisonicRotator::new(
        Rotation::new(order(1), direction(0.0, 0.0), ArcDegrees::new(0.0)),
        Samples::new(n),
    );
    rotator.retarget(direction(180.0, 0.0), ArcDegrees::new(0.0));
    // A source at the left, `w = y = 1`, for every frame (channels `w y z x`).
    let frames = n + 20;
    let mut field = vec![0.0; 4 * frames];
    field[..frames].fill(1.0);
    field[frames..2 * frames].fill(1.0);
    let out = rotate(&mut rotator, &field, 64);
    let y = &out[frames..2 * frames];
    for k in 1..=n {
        let want = 1.0 - 2.0 * k as f64 / n as f64;
        assert!((y[k - 1] - want).abs() < 1e-12, "step {k}");
    }
    assert!(y[n / 2 - 1].abs() < 1e-12);
    // Landed: the source is at the right, with the energy of the input.
    assert!((y[frames - 1] + 1.0).abs() < 1e-12);
}

/// `advance` is a run of silence, bit for bit, wherever in the glide it ends.
#[test]
fn advance_matches_rendering_silence_along_the_glide() {
    let channels = order(2).channels().count();
    let x = noise(channels * 128, 3);
    for skipped in [0usize, 1, 63, 199, 200, 201, 5_000] {
        let level = Rotation::new(order(2), direction(0.0, 0.0), ArcDegrees::new(0.0));
        let mut ran = AmbisonicRotator::new(level, Samples::new(200));
        ran.retarget(direction(-120.0, 50.0), ArcDegrees::new(30.0));
        let mut skip = ran.clone();
        rotate(&mut ran, &vec![0.0; channels * skipped], 100);
        skip.advance(Samples::new(skipped));
        assert_eq!(
            rotate(&mut skip, &x, 61),
            rotate(&mut ran, &x, 61),
            "{skipped}"
        );
    }
}

/// Once the glide has arrived, the matrix is the one `jump_to_target` sets, bit for bit: by running
/// to the arrival, and by `advance` across it.
#[test]
fn an_arrived_glide_is_the_jumped_one_bit_for_bit() {
    let steps = 16;
    let channels = order(3).channels().count();
    let x = noise(channels * 64, 3);
    let bits = |y: &[f64]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for pair in rotations().windows(2) {
        let [(first, roll), (next, turned)] = [pair[0], pair[1]];
        let start = Rotation::new(order(3), first, ArcDegrees::new(roll));
        let mut moving = AmbisonicRotator::new(start, Samples::new(steps));
        moving.retarget(next, ArcDegrees::new(turned));
        let mut jumped = moving.clone();
        jumped.jump_to_target();
        let want = rotate(&mut jumped, &x, 64);

        let got = rotate(&mut moving.clone(), &x, 64);
        for (got, want) in got.chunks(64).zip(want.chunks(64)) {
            assert_eq!(
                bits(&got[steps - 1..]),
                bits(&want[steps - 1..]),
                "{pair:?}"
            );
        }
        for skipped in [steps - 1, steps, steps + 5] {
            let mut ran = moving.clone();
            rotate(&mut ran, &vec![0.0; channels * skipped], 7);
            let mut skip = moving.clone();
            skip.advance(Samples::new(skipped));
            assert_eq!(
                bits(&rotate(&mut ran, &x, 64)),
                bits(&want),
                "{pair:?} {skipped}"
            );
            assert_eq!(
                bits(&rotate(&mut skip, &x, 64)),
                bits(&want),
                "{pair:?} {skipped}"
            );
        }
    }
}
