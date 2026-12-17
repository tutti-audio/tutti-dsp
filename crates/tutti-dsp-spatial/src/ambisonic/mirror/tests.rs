use tutti_buffers::{AmbisonicFormat, Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_close, noise};
use tutti_units::{ArcDegrees, Azimuth, Direction, Elevation};

use super::*;
use crate::ambisonic::{Harmonics, Rotation};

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

fn directions() -> Vec<Direction> {
    let n = noise(40, 5);
    (0..20)
        .map(|i| at(n[2 * i] * 180.0, n[2 * i + 1] * 89.0))
        .collect()
}

/// The direction of `d` reflected in the plane normal to `axis`, by the geometry of the angles.
fn reflected(axis: MirrorAxis, d: Direction) -> Direction {
    let (az, el) = (d.azimuth.get(), d.elevation.get());
    match axis {
        MirrorAxis::X => at(180.0 - az, el),
        MirrorAxis::Y => at(-az, el),
        MirrorAxis::Z => at(az, -el),
    }
}

fn signs(mirror: &AmbisonicMirror) -> Vec<f64> {
    mirror
        .order()
        .channels()
        .indices()
        .map(|c| if mirror.flips(c) { -1.0 } else { 1.0 })
        .collect()
}

fn run(mirror: &AmbisonicMirror, x: &[f64]) -> Vec<f64> {
    let channels = mirror.order().channels();
    let mut y = vec![0.0; x.len()];
    let mut block = Block::new(
        Planes::new(x, channels).unwrap(),
        PlanesMut::new(&mut y, channels).unwrap(),
    )
    .unwrap();
    mirror.process(&mut block).unwrap();
    y
}

/// The first-order signs, written out by hand for the AmbiX channels `w y z x`: a reflection in `y`
/// negates `y`, in `z` negates `z` and in `x` negates `x`.
#[test]
fn first_order_signs_are_the_ones_of_the_axis() {
    let o = order(1);
    assert_eq!(
        signs(&AmbisonicMirror::new(o, MirrorAxis::Y)),
        [1.0, -1.0, 1.0, 1.0]
    );
    assert_eq!(
        signs(&AmbisonicMirror::new(o, MirrorAxis::Z)),
        [1.0, 1.0, -1.0, 1.0]
    );
    assert_eq!(
        signs(&AmbisonicMirror::new(o, MirrorAxis::X)),
        [1.0, 1.0, 1.0, -1.0]
    );
}

/// Degree 2 by hand, ACN `v t r s u` = `(2,-2) (2,-1) (2,0) (2,1) (2,2)` with `v ~ xy`, `t ~ yz`,
/// `r ~ 3z²-1`, `s ~ xz`, `u ~ x²-y²`: a reflection in `x` negates the products with one `x`
/// (`xy`, `xz`), in `y` the products with one `y` (`xy`, `yz`), in `z` those with one `z` (`yz`, `xz`).
#[test]
fn second_order_signs_are_the_parities_of_the_products() {
    let o = order(2);
    let tail = |axis| signs(&AmbisonicMirror::new(o, axis))[4..].to_vec();
    assert_eq!(tail(MirrorAxis::X), [-1.0, 1.0, 1.0, -1.0, 1.0]);
    assert_eq!(tail(MirrorAxis::Y), [-1.0, -1.0, 1.0, 1.0, 1.0]);
    assert_eq!(tail(MirrorAxis::Z), [1.0, -1.0, 1.0, -1.0, 1.0]);
}

/// The harmonics of the reflected direction are the harmonics of the direction times the signs, at
/// every order up to the cap and every axis. The encoder's harmonics are the oracle.
#[test]
fn the_reflected_direction_has_the_signed_harmonics() {
    for n in 0..=3 {
        for axis in [MirrorAxis::X, MirrorAxis::Y, MirrorAxis::Z] {
            let mirror = AmbisonicMirror::new(order(n), axis);
            let s = signs(&mirror);
            for d in directions() {
                let want = harmonics(order(n), reflected(axis, d));
                let got: Vec<f64> = harmonics(order(n), d)
                    .iter()
                    .zip(&s)
                    .map(|(h, s)| h * s)
                    .collect();
                assert_close(&got, &want, 1e-12);
            }
        }
    }
}

/// Mirroring twice is the identity, and every degree keeps its energy.
#[test]
fn mirroring_twice_is_the_identity_and_the_energy_is_kept() {
    let o = order(3);
    let x = noise(16 * 5, 9);
    for axis in [MirrorAxis::X, MirrorAxis::Y, MirrorAxis::Z] {
        let mirror = AmbisonicMirror::new(o, axis);
        let once = run(&mirror, &x);
        assert_eq!(run(&mirror, &once), x);
        for degree in 0..=3usize {
            let energy = |v: &[f64]| -> f64 {
                (degree * degree..(degree + 1) * (degree + 1))
                    .map(|c| v[c * 5..(c + 1) * 5].iter().map(|s| s * s).sum::<f64>())
                    .sum()
            };
            assert_eq!(energy(&once), energy(&x));
        }
    }
}

/// The mirror of a rotated field is the field of the reflected, rotated source: `S R h(d)` is the
/// harmonics of the reflection of `R d`, where `R d` is read from the rotated first-order channels.
#[test]
fn mirroring_a_rotated_field_reflects_the_rotated_source() {
    let o = order(3);
    let rotation = Rotation::new(o, at(-130.0, 25.0), ArcDegrees::new(62.0)).unwrap();
    for axis in [MirrorAxis::X, MirrorAxis::Y, MirrorAxis::Z] {
        let s = signs(&AmbisonicMirror::new(o, axis));
        for d in directions() {
            let h = harmonics(o, d);
            let rotated: Vec<f64> = (0..16)
                .map(|i| (0..16).map(|j| rotation.get(i, j) * h[j]).sum())
                .collect();
            let (y, z, x) = (rotated[1], rotated[2], rotated[3]);
            let carried = at(
                y.atan2(x).to_degrees(),
                z.clamp(-1.0, 1.0).asin().to_degrees(),
            );
            let got: Vec<f64> = rotated.iter().zip(&s).map(|(r, s)| r * s).collect();
            assert_close(&got, &harmonics(o, reflected(axis, carried)), 1e-11);
        }
    }
}

/// A NaN is the frame it is in and nothing more: the mirror has no state.
#[test]
fn a_nan_stays_in_its_frame() {
    let o = order(1);
    let mirror = AmbisonicMirror::new(o, MirrorAxis::Y);
    let mut x = vec![1.0; 4 * 3];
    // Channel 1 is the second plane, frames 3..6; the NaN is its second frame.
    x[4] = f64::NAN;
    let y = run(&mirror, &x);
    assert!(y[4].is_nan());
    assert_eq!(y.iter().filter(|v| v.is_nan()).count(), 1);
}

/// A block of the wrong width is refused.
#[test]
fn a_block_of_another_width_is_refused() {
    let mirror = AmbisonicMirror::new(order(1), MirrorAxis::Y);
    let x = [0.0f64; 9 * 2];
    let mut y = [0.0f64; 9 * 2];
    let mut block = Block::new(
        Planes::new(&x, order(2).channels()).unwrap(),
        PlanesMut::new(&mut y, order(2).channels()).unwrap(),
    )
    .unwrap();
    assert!(mirror.process(&mut block).is_err());
}
