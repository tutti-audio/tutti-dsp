use tutti_dsp_fixtures::{assert_close, noise, render};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Azimuth, Elevation};

use super::*;
use crate::direction_set::direction_of;

fn order(n: u8) -> AmbisonicOrder {
    AmbisonicOrder::new(n).unwrap()
}

fn direction(azimuth: f64, elevation: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
}

fn dominance(db: f64) -> Dominance {
    Dominance::new(db).unwrap()
}

fn sn3d_format() -> AmbisonicFormat {
    AmbisonicFormat::ambix(order(1))
}

/// The harmonics `w y z x` of `d`, from the encoder that is the oracle.
fn harmonics(format: AmbisonicFormat, d: Direction) -> Vec<f64> {
    crate::Harmonics::new(format, d)
        .unwrap()
        .as_slice()
        .to_vec()
}

/// The cartesian `(x, y, z)` of `d`.
fn cartesian(d: Direction) -> [f64; 3] {
    let h = harmonics(sn3d_format(), d);
    [h[3], h[1], h[2]]
}

fn zoom(zoom: &mut AmbisonicZoom, input: &[f64], cut: usize) -> Vec<f64> {
    let channels = zoom.format().channels();
    render(channels, channels, input, cut, |_, b| {
        zoom.process(b).unwrap()
    })
}

/// Zooms one frame.
fn zoom_frame(format: AmbisonicFormat, axis: Direction, db: f64, frame: [f64; 4]) -> Vec<f64> {
    let mut z = AmbisonicZoom::new(format, axis, dominance(db), Samples::new(8)).unwrap();
    zoom(&mut z, &frame, 1)
}

fn directions() -> Vec<Direction> {
    let n = noise(30, 3);
    (0..15)
        .map(|i| direction(n[2 * i] * 180.0, n[2 * i + 1] * 85.0))
        .collect()
}

/// At zero dominance the output is the input, bit for bit, whatever the direction.
#[test]
fn zero_dominance_is_the_identity() {
    let x = noise(4 * 50, 17);
    for axis in directions() {
        let mut z =
            AmbisonicZoom::new(sn3d_format(), axis, Dominance::NEUTRAL, Samples::new(8)).unwrap();
        assert_eq!(zoom(&mut z, &x, 50), x);
    }
}

/// The front gains `e^p` and the back `e^-p`, `λ = 10^(dB/20)`: closed form on the axis.
#[test]
fn the_gain_is_lambda_ahead_and_its_inverse_behind() {
    let db = 6.0;
    let lambda = 10f64.powf(db / 20.0);
    let front = direction(0.0, 0.0);
    let ahead = zoom_frame(sn3d_format(), front, db, [1.0, 0.0, 0.0, 1.0]); // w y z x, planes of one frame
    assert_close(&ahead, &[lambda, 0.0, 0.0, lambda], 1e-12);
    let behind = zoom_frame(sn3d_format(), front, db, [1.0, 0.0, 0.0, -1.0]);
    assert_close(&behind, &[1.0 / lambda, 0.0, 0.0, -1.0 / lambda], 1e-12);
    // A source to the side: `w' = cosh p`, from the same boost, and it moves forward.
    let p = lambda.ln();
    let side = zoom_frame(sn3d_format(), front, db, [1.0, 1.0, 0.0, 0.0]);
    assert_close(&side, &[p.cosh(), 1.0, 0.0, p.sinh()], 1e-12);
}

/// A plane wave zoomed is the plane wave from the aberrated direction at the stated gain: the encoder
/// is the oracle for the direction. Both scalings.
#[test]
fn a_plane_wave_moves_to_the_aberrated_direction_at_the_stated_gain() {
    for format in [
        AmbisonicFormat::ambix(order(1)),
        AmbisonicFormat::new(
            order(1),
            tutti_buffers::AmbisonicOrdering::Acn,
            tutti_buffers::AmbisonicNormalization::N3d,
        )
        .unwrap(),
    ] {
        for axis in directions() {
            for db in [-12.0, 3.0, 9.5] {
                let p = db * core::f64::consts::LN_10 / 20.0;
                let (cosh, sinh, beta) = (p.cosh(), p.sinh(), p.tanh());
                let u = cartesian(axis);
                for d in directions() {
                    let v = cartesian(d);
                    let c: f64 = (0..3).map(|i| u[i] * v[i]).sum();
                    let along = (c + beta) / (1.0 + beta * c);
                    let scale_across = 1.0 / (cosh * (1.0 + beta * c));
                    let moved: [f64; 3] =
                        core::array::from_fn(|i| along * u[i] + (v[i] - c * u[i]) * scale_across);
                    let gain = cosh + sinh * c;
                    let want: Vec<f64> = harmonics(format, direction_of(moved))
                        .iter()
                        .map(|h| h * gain)
                        .collect();
                    let got =
                        zoom_frame(format, axis, db, harmonics(format, d).try_into().unwrap());
                    assert_close(&got, &want, 1e-10);
                }
            }
        }
    }
}

/// `w² - |v|²` is conserved for any four numbers, not only a plane wave: the metric of the boost, with
/// the `1/3` the N3D scaling puts on the directional channels.
#[test]
fn the_lorentz_invariant_is_conserved() {
    let x = noise(4 * 64, 5);
    for (format, k2) in [
        (AmbisonicFormat::ambix(order(1)), 1.0),
        (
            AmbisonicFormat::new(
                order(1),
                tutti_buffers::AmbisonicOrdering::Acn,
                tutti_buffers::AmbisonicNormalization::N3d,
            )
            .unwrap(),
            3.0,
        ),
    ] {
        let invariant = |v: &[f64], i: usize| {
            v[i] * v[i] - (v[64 + i].powi(2) + v[128 + i].powi(2) + v[192 + i].powi(2)) / k2
        };
        for axis in directions() {
            let mut z = AmbisonicZoom::new(format, axis, dominance(14.0), Samples::new(8)).unwrap();
            let y = zoom(&mut z, &x, 64);
            for i in 0..64 {
                let (a, b) = (invariant(&x, i), invariant(&y, i));
                assert!(
                    (a - b).abs() < 1e-12 * (1.0 + a.abs()),
                    "frame {i}: {a} vs {b}"
                );
            }
        }
    }
}

/// A plane wave has `w² - |v|² = 0` and keeps it.
#[test]
fn a_plane_wave_stays_null() {
    for axis in directions() {
        for d in directions() {
            let y = zoom_frame(
                sn3d_format(),
                axis,
                20.0,
                harmonics(sn3d_format(), d).try_into().unwrap(),
            );
            let null = y[0] * y[0] - y[1] * y[1] - y[2] * y[2] - y[3] * y[3];
            assert!(null.abs() < 1e-9 * y[0] * y[0], "{null}");
        }
    }
}

/// Zooming by `p` and then by `-p` along one axis is the identity.
#[test]
fn zooming_by_p_then_minus_p_is_the_identity() {
    let x = noise(4 * 40, 8);
    for axis in directions() {
        let mut a =
            AmbisonicZoom::new(sn3d_format(), axis, dominance(11.0), Samples::new(8)).unwrap();
        let mut b =
            AmbisonicZoom::new(sn3d_format(), axis, dominance(-11.0), Samples::new(8)).unwrap();
        let there = zoom(&mut a, &x, 40);
        assert_close(&zoom(&mut b, &there, 40), &x, 1e-12);
    }
}

/// A target glides linearly from the matrix before it, and any cut of the stream renders the same
/// bits.
#[test]
fn the_glide_renders_the_same_bits_under_any_cut() {
    let x = noise(4 * 300, 12);
    let run = |cut| {
        let mut z = AmbisonicZoom::new(
            sn3d_format(),
            direction(0.0, 0.0),
            Dominance::NEUTRAL,
            Samples::new(100),
        )
        .unwrap();
        z.retarget(direction(70.0, 20.0), dominance(12.0)).unwrap();
        zoom(&mut z, &x, cut)
    };
    let whole = run(300);
    for cut in [1, 7, 64, 129] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
    // The glide ends on the target: past 100 frames the output is the boost of the target.
    let mut z = AmbisonicZoom::new(
        sn3d_format(),
        direction(70.0, 20.0),
        dominance(12.0),
        Samples::new(100),
    )
    .unwrap();
    let steady = zoom(&mut z, &x, 300);
    for i in 0..4 {
        for f in 100..300 {
            assert!((whole[i * 300 + f] - steady[i * 300 + f]).abs() < 1e-12);
        }
    }
}

/// A NaN in the input is in the four channels of its own frame and nowhere else.
#[test]
fn a_nan_stays_in_its_frame() {
    let mut x = noise(4 * 20, 2);
    x[20 + 7] = f64::NAN;
    let mut z = AmbisonicZoom::new(
        sn3d_format(),
        direction(30.0, 0.0),
        dominance(6.0),
        Samples::new(8),
    )
    .unwrap();
    let y = zoom(&mut z, &x, 20);
    let bad: Vec<usize> = (0..20)
        .filter(|&f| (0..4).any(|c| y[c * 20 + f].is_nan()))
        .collect();
    assert_eq!(bad, [7]);
}

/// Another order, a scaling the coders refuse, a direction that is not finite and a block of another
/// width are refused by name.
#[test]
fn what_cannot_zoom_is_refused() {
    let front = direction(0.0, 0.0);
    let steps = Samples::new(8);
    assert_eq!(
        AmbisonicZoom::new(
            AmbisonicFormat::ambix(order(2)),
            front,
            Dominance::NEUTRAL,
            steps
        )
        .unwrap_err(),
        ZoomError::Order { found: order(2) }
    );
    assert!(matches!(
        AmbisonicZoom::new(
            AmbisonicFormat::fuma(order(1)).unwrap(),
            front,
            Dominance::NEUTRAL,
            steps
        ),
        Err(ZoomError::Format(_))
    ));
    let nan = Direction::new(Azimuth::new(f64::NAN), Elevation::default());
    assert_eq!(
        AmbisonicZoom::new(sn3d_format(), nan, Dominance::NEUTRAL, steps).unwrap_err(),
        ZoomError::NonFinite(NonFiniteAngle)
    );
    let mut z = AmbisonicZoom::new(sn3d_format(), front, Dominance::NEUTRAL, steps).unwrap();
    assert_eq!(z.retarget(nan, Dominance::NEUTRAL), Err(NonFiniteAngle));
    let x = [0.0f64; 9];
    let mut y = [0.0f64; 9];
    let mut block = Block::new(
        tutti_buffers::Planes::new(&x, order(2).channels()).unwrap(),
        tutti_buffers::PlanesMut::new(&mut y, order(2).channels()).unwrap(),
    )
    .unwrap();
    assert!(z.process(&mut block).is_err());
}

#[test]
fn a_dominance_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: Dominance::new,
        get: Dominance::get,
        valid: &[-40.0, -6.0, 0.0, 6.0, 40.0],
        invalid: &[40.001, -40.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
}

/// Once the glide has arrived, the matrix is the one `jump_to_target` sets, bit for bit.
#[test]
fn an_arrived_glide_is_the_jumped_one_bit_for_bit() {
    let steps = 16;
    let x = noise(4 * 64, 3);
    let bits = |y: &[f64]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (i, pair) in directions().windows(2).enumerate() {
        let mut moving = AmbisonicZoom::new(
            sn3d_format(),
            pair[0],
            dominance(i as f64 - 7.0),
            Samples::new(steps),
        )
        .unwrap();
        moving.retarget(pair[1], dominance(7.5 - i as f64)).unwrap();
        let mut jumped = moving.clone();
        jumped.jump_to_target();
        let want = zoom(&mut jumped, &x, 64);
        let got = zoom(&mut moving, &x, 64);
        for (got, want) in got.chunks(64).zip(want.chunks(64)) {
            assert_eq!(
                bits(&got[steps - 1..]),
                bits(&want[steps - 1..]),
                "{pair:?}"
            );
        }
    }
}
