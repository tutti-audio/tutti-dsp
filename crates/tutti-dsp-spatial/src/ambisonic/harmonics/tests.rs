use tutti_buffers::{AmbisonicNormalization, AmbisonicOrder, AmbisonicOrdering, Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_close, noise};
use tutti_units::{Azimuth, Elevation};

use super::*;
use tutti_dsp_fixtures::render;

fn format(order: u8) -> AmbisonicFormat {
    AmbisonicFormat::ambix(AmbisonicOrder::new(order).unwrap())
}

fn direction(azimuth: f64, elevation: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(elevation).unwrap())
}

fn directions() -> Vec<Direction> {
    let mut all = vec![
        direction(0.0, 0.0),
        direction(90.0, 0.0),
        direction(0.0, 90.0),
        direction(-135.0, -40.0),
    ];
    for (i, &v) in noise(40, 9).iter().enumerate().step_by(2) {
        all.push(direction(v * 180.0, noise(40, 9)[i + 1] * 89.0));
    }
    all
}

/// The AmbiX paper's table of the real spherical harmonics in SN3D and ACN order up to third order, as
/// closed forms of the azimuth `phi` and the elevation `theta`.
fn table(phi: f64, theta: f64) -> [f64; 16] {
    let (sp, cp, s2p, c2p) = (phi.sin(), phi.cos(), (2.0 * phi).sin(), (2.0 * phi).cos());
    let (s3p, c3p) = ((3.0 * phi).sin(), (3.0 * phi).cos());
    let (st, ct) = (theta.sin(), theta.cos());
    let r3 = 3.0f64.sqrt();
    [
        1.0,
        sp * ct,
        st,
        cp * ct,
        r3 / 2.0 * s2p * ct * ct,
        r3 / 2.0 * sp * (2.0 * theta).sin(),
        0.5 * (3.0 * st * st - 1.0),
        r3 / 2.0 * cp * (2.0 * theta).sin(),
        r3 / 2.0 * c2p * ct * ct,
        (5.0f64 / 8.0).sqrt() * s3p * ct.powi(3),
        (15.0f64).sqrt() / 2.0 * s2p * st * ct * ct,
        (3.0f64 / 8.0).sqrt() * sp * ct * (5.0 * st * st - 1.0),
        0.5 * st * (5.0 * st * st - 3.0),
        (3.0f64 / 8.0).sqrt() * cp * ct * (5.0 * st * st - 1.0),
        (15.0f64).sqrt() / 2.0 * c2p * st * ct * ct,
        (5.0f64 / 8.0).sqrt() * c3p * ct.powi(3),
    ]
}

/// The harmonics are the AmbiX table's, channel by channel, to third order, in SN3D.
#[test]
fn the_harmonics_are_the_ambix_table_in_sn3d() {
    for d in directions() {
        let want = table(d.azimuth.to_radians().get(), d.elevation.to_radians().get());
        let got = Harmonics::new(format(3), d).unwrap();
        assert_close(got.as_slice(), &want, 1e-12);
    }
}

/// A lower order is the first channels of a higher one.
#[test]
fn a_lower_order_is_the_start_of_a_higher_one() {
    for d in directions() {
        let full = Harmonics::new(format(3), d).unwrap();
        for order in 0..3u8 {
            let low = Harmonics::new(format(order), d).unwrap();
            assert_eq!(low.as_slice(), &full.as_slice()[..low.as_slice().len()]);
        }
    }
}

/// N3D is SN3D times `sqrt(2n + 1)` in degree `n`.
#[test]
fn n3d_is_sn3d_scaled_by_the_root_of_the_degree() {
    let n3d = AmbisonicFormat::new(
        AmbisonicOrder::new(3).unwrap(),
        AmbisonicOrdering::Acn,
        AmbisonicNormalization::N3d,
    )
    .unwrap();
    for d in directions() {
        let sn3d = Harmonics::new(format(3), d).unwrap();
        let scaled = Harmonics::new(n3d, d).unwrap();
        for (acn, (a, b)) in sn3d.as_slice().iter().zip(scaled.as_slice()).enumerate() {
            let n = f64::from(degree_of(acn));
            assert!(
                (b - a * (2.0 * n + 1.0).sqrt()).abs() < 1e-12,
                "channel {acn}"
            );
        }
    }
}

/// In SN3D the squares of a degree's channels sum to 1 for a plane wave from anywhere (the addition
/// theorem, `Σ_m Y_nm(d)² = P_n(1) = 1`); in N3D they sum to `2n + 1`.
#[test]
fn a_degrees_squares_sum_to_one_in_sn3d() {
    for d in directions() {
        let h = Harmonics::new(format(3), d).unwrap();
        for n in 0..=3usize {
            let sum: f64 = h.as_slice()[n * n..(n + 1) * (n + 1)]
                .iter()
                .map(|y| y * y)
                .sum();
            assert!((sum - 1.0).abs() < 1e-12, "degree {n}: {sum}");
        }
    }
}

/// The formats this crate does not code are refused by name.
#[test]
fn a_format_that_is_not_acn_with_sn3d_or_n3d_is_refused() {
    let order = AmbisonicOrder::new(1).unwrap();
    for format in [
        AmbisonicFormat::fuma(order).unwrap(),
        AmbisonicFormat::new(order, AmbisonicOrdering::Acn, AmbisonicNormalization::MaxN).unwrap(),
        AmbisonicFormat::new(order, AmbisonicOrdering::FuMa, AmbisonicNormalization::Sn3d).unwrap(),
    ] {
        let err = Harmonics::new(format, direction(0.0, 0.0)).unwrap_err();
        let HarmonicsError::Format(err) = err else {
            panic!("not a format refusal: {err:?}");
        };
        assert_eq!(err.ordering, format.ordering());
        assert!(AmbisonicEncoder::new(format, direction(0.0, 0.0), Samples::new(8)).is_err());
    }
}

fn encode(encoder: &mut AmbisonicEncoder, input: &[f64], cut: usize) -> Vec<f64> {
    render(
        ChannelCount::MONO,
        encoder.format().channels(),
        input,
        cut,
        |_, b| encoder.process(b).unwrap(),
    )
}

/// A plane wave `x(t)` from a direction is `x(t) Y_c(d)` in channel `c`, to third order, in both
/// scalings: the encoder's output against the table.
#[test]
fn a_plane_wave_encodes_to_its_signal_times_the_harmonics() {
    let signal = noise(200, 4);
    for d in directions() {
        let mut encoder = AmbisonicEncoder::new(format(3), d, Samples::new(16)).unwrap();
        let out = encode(&mut encoder, &signal, 200);
        let want = table(d.azimuth.to_radians().get(), d.elevation.to_radians().get());
        for (c, y) in want.iter().enumerate() {
            let expected: Vec<f64> = signal.iter().map(|x| x * y).collect();
            assert_close(&out[c * 200..(c + 1) * 200], &expected, 1e-12);
        }
    }
}

/// A new direction glides: at step `k` of `n` the gains are `from + (to - from) k / n`, and the glide
/// lands on the harmonics of the new direction.
#[test]
fn the_gains_glide_linearly_and_land_on_the_new_harmonics() {
    let (a, b) = (direction(0.0, 0.0), direction(90.0, 30.0));
    let mut encoder = AmbisonicEncoder::new(format(1), a, Samples::new(10)).unwrap();
    encoder.retarget(b);
    let out = encode(&mut encoder, &[1.0; 20], 20);
    let (from, to) = (
        Harmonics::new(format(1), a).unwrap(),
        Harmonics::new(format(1), b).unwrap(),
    );
    for c in 0..4 {
        for k in 1..=10usize {
            let want =
                from.as_slice()[c] + (to.as_slice()[c] - from.as_slice()[c]) * k as f64 / 10.0;
            assert!(
                (out[c * 20 + k - 1] - want).abs() < 1e-12,
                "channel {c} step {k}"
            );
        }
        assert!((out[c * 20 + 19] - to.as_slice()[c]).abs() < 1e-12);
    }
}

/// Any cut of the stream renders the same bits, through a glide.
#[test]
fn any_cut_renders_the_same_bits() {
    let signal = noise(500, 8);
    let run = |cut| {
        let mut encoder =
            AmbisonicEncoder::new(format(3), direction(10.0, 5.0), Samples::new(200)).unwrap();
        encoder.retarget(direction(-120.0, 50.0));
        encode(&mut encoder, &signal, cut)
    };
    let whole = run(500);
    for cut in [1, 63, 64, 65, 250] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
}

/// A block of another shape is refused before the glide moves.
#[test]
fn a_wrong_block_is_refused() {
    let mut encoder =
        AmbisonicEncoder::new(format(1), direction(0.0, 0.0), Samples::new(8)).unwrap();
    encoder.retarget(direction(90.0, 0.0));
    let input = [1.0f64; 8];
    let mut output = [0.0f64; 8 * 3];
    let mut block = Block::new(
        Planes::mono(&input),
        PlanesMut::new(&mut output, ChannelCount::from_count(3)).unwrap(),
    )
    .unwrap();
    assert!(encoder.process(&mut block).is_err());
    assert_eq!(output, [0.0; 24]);
}

/// A direction whose azimuth is NaN or infinite is refused by `new` and by the harmonics, and is the
/// front for the encoder's retarget: nothing is a NaN, and a later finite direction renders finite, at
/// the harmonics of that direction.
#[test]
fn a_direction_that_is_not_finite_is_refused_by_new_and_the_front_for_retarget() {
    let bad = |azimuth: f64| Direction::new(Azimuth::new(azimuth), Elevation::default());
    let f = format(3);
    for azimuth in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            Harmonics::new(f, bad(azimuth)),
            Err(HarmonicsError::NonFinite(NonFiniteAngle))
        );
        assert!(matches!(
            AmbisonicEncoder::new(f, bad(azimuth), Samples::new(8)),
            Err(HarmonicsError::NonFinite(_))
        ));
        let mut encoder = AmbisonicEncoder::new(f, direction(10.0, 5.0), Samples::new(8)).unwrap();
        let mut front = encoder.clone();
        encoder.retarget(bad(azimuth));
        front.retarget(direction(0.0, 0.0));
        let input = [1.0; 64];
        assert_eq!(
            encode(&mut encoder.clone(), &input, 16),
            encode(&mut front, &input, 16)
        );
        encoder.retarget(direction(40.0, 0.0));
        let out = encode(&mut encoder, &[1.0; 64], 16);
        assert!(out.iter().all(|v| v.is_finite()), "azimuth {azimuth}");
        // The glide lands on the finite direction, from the one the encoder was at.
        let want = Harmonics::new(f, direction(40.0, 0.0)).unwrap();
        for (c, w) in want.as_slice().iter().enumerate() {
            assert!((out[c * 64 + 63] - w).abs() < 1e-12, "channel {c}");
        }
    }
}

/// A direction sent again before every block is the target already set: the glide keeps going and
/// lands in its steps, where a restart each block would never arrive.
#[test]
fn a_direction_sent_again_every_block_lands_in_the_steps() {
    let mut encoder =
        AmbisonicEncoder::new(format(1), direction(0.0, 0.0), Samples::new(64)).unwrap();
    let target = direction(90.0, 0.0);
    let out = render(
        ChannelCount::MONO,
        format(1).channels(),
        &[1.0f64; 160],
        16,
        |_, b| {
            encoder.retarget(target);
            encoder.process(b).unwrap();
        },
    );
    let want = Harmonics::new(format(1), target).unwrap();
    for (c, w) in want.as_slice().iter().enumerate() {
        assert!((out[c * 160 + 159] - w).abs() < 1e-12, "channel {c}");
        assert!(
            (out[c * 160 + 63] - w).abs() < 1e-12,
            "channel {c} at the last step"
        );
    }
}

/// `advance` is a run of silence, bit for bit, wherever in the glide it ends.
#[test]
fn advance_matches_rendering_silence_along_the_glide() {
    let x = noise(128, 3);
    for skipped in [0usize, 1, 63, 199, 200, 201, 5_000] {
        let mut ran =
            AmbisonicEncoder::new(format(3), direction(10.0, 5.0), Samples::new(200)).unwrap();
        ran.retarget(direction(-120.0, 50.0));
        let mut skip = ran.clone();
        encode(&mut ran, &vec![0.0; skipped], 100);
        skip.advance(Samples::new(skipped));
        assert_eq!(
            encode(&mut skip, &x, 61),
            encode(&mut ran, &x, 61),
            "{skipped}"
        );
    }
}

/// Once the glide has arrived, the gains are those `jump_to_target` sets, bit for bit: by running to
/// the arrival, and by `advance` across it.
#[test]
fn an_arrived_glide_is_the_jumped_one_bit_for_bit() {
    let steps = 16;
    let x = noise(64, 3);
    let bits = |y: &[f64]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for pair in directions().windows(2) {
        let mut moving = AmbisonicEncoder::new(format(3), pair[0], Samples::new(steps)).unwrap();
        moving.retarget(pair[1]);
        let mut jumped = moving.clone();
        jumped.jump_to_target();
        let want = encode(&mut jumped, &x, 64);

        let got = encode(&mut moving.clone(), &x, 64);
        for (got, want) in got.chunks(64).zip(want.chunks(64)) {
            assert_eq!(
                bits(&got[steps - 1..]),
                bits(&want[steps - 1..]),
                "{pair:?}"
            );
        }
        for skipped in [steps - 1, steps, steps + 5] {
            let mut ran = moving.clone();
            encode(&mut ran, &vec![0.0; skipped], 7);
            let mut skip = moving.clone();
            skip.advance(Samples::new(skipped));
            assert_eq!(
                bits(&encode(&mut ran, &x, 64)),
                bits(&want),
                "{pair:?} {skipped}"
            );
            assert_eq!(
                bits(&encode(&mut skip, &x, 64)),
                bits(&want),
                "{pair:?} {skipped}"
            );
        }
    }
}
