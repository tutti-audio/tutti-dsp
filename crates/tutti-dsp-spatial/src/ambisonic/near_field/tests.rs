use core::f64::consts::PI;

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fixtures::{assert_tail_covers, noise, render};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;

const RATE: SampleRate = SampleRate::HZ_48000;
const C: f64 = 343.0;

fn order(n: u8) -> AmbisonicOrder {
    AmbisonicOrder::new(n).unwrap()
}

fn radius(r: f64) -> NearFieldRadius {
    NearFieldRadius::new(r).unwrap()
}

fn filter(degree: u8, source: f64, speaker: f64) -> NearFieldFilter {
    NearFieldFilter::new(
        order(degree),
        radius(source),
        radius(speaker),
        Speed::SOUND_IN_AIR_20C,
        RATE,
    )
}

fn magnitude(z: Complex64) -> f64 {
    Real::hypot(z.re, z.im)
}

/// `x |h_m(x)|`, the modulus of the spherical Hankel function of order `m` times its argument, by the
/// upward recurrence `f_{n+1} = (2n + 1) / x f_n - f_{n-1}` of the spherical Bessel functions `j` and
/// `y` (DLMF 10.51.1, for `n >= 1`), from their closed forms of order 0 and 1 (DLMF 10.49.3 and
/// 10.49.5: `j_0 = sin x / x`, `j_1 = sin x / x^2 - cos x / x`, `y_0 = -cos x / x`,
/// `y_1 = -cos x / x^2 - sin x / x`): `|h|^2 = j^2 + y^2`.
fn hankel_scaled(m: usize, x: f64) -> f64 {
    let (sin, cos) = (Real::sin(x), Real::cos(x));
    let mut j = [sin / x, sin / (x * x) - cos / x];
    let mut y = [-cos / x, -cos / (x * x) - sin / x];
    for n in 1..m {
        let k = (2 * n + 1) as f64 / x;
        j = [j[1], k * j[1] - j[0]];
        y = [y[1], k * y[1] - y[0]];
    }
    x * Real::hypot(j[m.min(1)], y[m.min(1)])
}

/// The ratio of the near field of a source at `r` to the one at `R`, `|F_m| (r) / |F_m| (R)`, at `omega`.
fn hankel_ratio(m: usize, r: f64, big_r: f64, omega: f64) -> f64 {
    hankel_scaled(m, omega * r / C) / hankel_scaled(m, omega * big_r / C)
}

#[test]
fn the_hankel_oracle_is_the_closed_form_of_the_first_orders() {
    // `x |h_1(x)| = sqrt(1 + 1 / x^2)` and `x |h_2(x)| = sqrt(1 + 3 / x^2 + 9 / x^4)`.
    for x in [0.3, 1.0, 4.0, 25.0] {
        assert!((hankel_scaled(0, x) - 1.0).abs() < 1e-12);
        let one = Real::sqrt(1.0 + 1.0 / (x * x));
        assert!((hankel_scaled(1, x) - one).abs() < 1e-12 * one);
        let two = Real::sqrt(1.0 + 3.0 / (x * x) + 9.0 / (x * x * x * x));
        assert!((hankel_scaled(2, x) - two).abs() < 1e-12 * two);
    }
}

#[test]
fn the_roots_are_the_reverse_bessel_polynomial_times_c_over_r() {
    // Adriaensen prints the factors of `F_m` in `X = c / (s r)`: `1 + 3.6778 X + 6.4595 X^2` and
    // `1 + 2.3222 X` for `m = 3`, and `1 + 3 X + 3 X^2` for `m = 2`. With `c / r = 1` a factor
    // `1 + u X + v X^2` has the zeros of `s^2 + u s + v`.
    let unit = |degree| {
        NearFieldFilter::new(
            order(degree),
            radius(1.0),
            radius(2.0),
            Speed::new(1.0).unwrap(),
            RATE,
        )
        .analog()
    };
    let zeros: Vec<Complex64> = unit(3).zeros().collect();
    assert_eq!(zeros.len(), 3);
    assert!((zeros[0].re + 2.3222).abs() < 5e-5 && zeros[0].im == 0.0);
    let pair = zeros[1];
    assert!((-2.0 * pair.re - 3.6778).abs() < 5e-5);
    assert!((pair.re * pair.re + pair.im * pair.im - 6.4595).abs() < 2e-4);
    // The coefficients are Daniel's `a_{m,i} = (m + i)! / ((m - i)! i! 2^i)` (1, 6, 15, 15 for `m = 3`):
    // the elementary symmetric functions of the zeros, up to sign.
    let all: Vec<Complex64> = unit(3).zeros().collect();
    let e1: Complex64 = all.iter().sum();
    let e2 = all[0] * all[1] + all[0] * all[2] + all[1] * all[2];
    let e3 = all[0] * all[1] * all[2];
    assert!(
        (e1.re + 6.0).abs() < 1e-9 && (e2.re - 15.0).abs() < 1e-9 && (e3.re + 15.0).abs() < 1e-9
    );
    let zeros: Vec<Complex64> = unit(2).zeros().collect();
    assert!((-2.0 * zeros[0].re - 3.0).abs() < 1e-9);
    assert!((zeros[0].re * zeros[0].re + zeros[0].im * zeros[0].im - 3.0).abs() < 1e-9);
    let zeros: Vec<Complex64> = unit(1).zeros().collect();
    assert!((zeros[0].re + 1.0).abs() < 1e-12);
    // The poles are the same roots at `c / R`, half of them here.
    let poles: Vec<Complex64> = unit(1).poles().collect();
    assert!((poles[0].re + 0.5).abs() < 1e-12);
}

#[test]
fn degree_zero_is_the_identity() {
    let f = filter(0, 0.5, 3.0);
    assert_eq!(f.analog().order(), 0);
    for hz in [0.0, 100.0, 5_000.0, 24_000.0] {
        assert_eq!(f.response(Hz::new(hz)), Complex64::new(1.0, 0.0));
    }
    assert_eq!(f.poles().count(), 0);
    assert_eq!(f.tail(), Tail::None);
    let mut compensator = NearFieldCompensator::<f64>::new(
        order(0),
        radius(0.5),
        radius(3.0),
        Speed::SOUND_IN_AIR_20C,
        RATE,
    );
    let x = noise(64, 1);
    let y = render(ChannelCount::MONO, ChannelCount::MONO, &x, 64, |_, b| {
        compensator.process(b).unwrap();
    });
    assert_eq!(x, y);
}

#[test]
fn the_analog_magnitude_is_the_ratio_of_spherical_hankel_functions() {
    for m in 1..=3usize {
        for (r, big_r) in [(0.5, 3.0), (1.5, 2.5), (4.0, 1.0), (0.1, 10.0)] {
            let analog = filter(m as u8, r, big_r).analog();
            for hz in [5.0, 40.0, 200.0, 1_000.0, 4_000.0, 15_000.0] {
                let omega = 2.0 * PI * hz;
                let want = hankel_ratio(m, r, big_r, omega);
                let got = magnitude(analog.response(omega));
                assert!(
                    (got - want).abs() < 1e-9 * want,
                    "m {m}, r {r}, R {big_r}, {hz} Hz: {got} against {want}"
                );
            }
        }
    }
}

#[test]
fn the_digital_response_is_the_analog_one_at_the_warped_frequency() {
    for m in 1..=3u8 {
        for (r, big_r) in [(0.5, 3.0), (1.5, 2.5), (4.0, 1.0)] {
            let f = filter(m, r, big_r);
            let analog = f.analog();
            for hz in [1.0, 30.0, 300.0, 3_000.0, 12_000.0, 20_000.0] {
                let warped = 2.0 * RATE.get() * Real::tan(PI * hz / RATE.get());
                let want = analog.response(warped);
                let got = f.response(Hz::new(hz));
                assert!(
                    magnitude(got - want) < 1e-9 * magnitude(want),
                    "m {m}, r {r}, R {big_r}, {hz} Hz: {got} against {want}"
                );
            }
        }
    }
}

#[test]
fn the_digital_poles_are_inside_the_unit_circle() {
    for rate in [SampleRate::HZ_44100, RATE, SampleRate::HZ_96000] {
        for m in 1..=AmbisonicOrder::MAX.get() {
            for (r, big_r) in [
                (0.01, 100.0),
                (0.5, 3.0),
                (3.0, 3.0),
                (100.0, 0.01),
                (2.0, 1000.0),
            ] {
                let f = NearFieldFilter::new(
                    order(m),
                    radius(r),
                    radius(big_r),
                    Speed::SOUND_IN_AIR_20C,
                    rate,
                );
                let poles: Vec<Complex64> = f.poles().collect();
                assert_eq!(poles.len(), usize::from(m));
                for p in poles {
                    assert!(magnitude(p) < 1.0, "m {m}, r {r}, R {big_r}: pole {p}");
                }
            }
        }
    }
}

#[test]
fn the_digital_poles_are_the_bilinear_image_of_the_analog_poles() {
    // `z = (1 + s / 2 fs) / (1 - s / 2 fs)`.
    let f = filter(3, 1.0, 2.0);
    let k = 2.0 * RATE.get();
    let mut want: Vec<Complex64> = f
        .analog()
        .poles()
        .map(|s| (Complex64::new(1.0, 0.0) + s / k) / (Complex64::new(1.0, 0.0) - s / k))
        .collect();
    let mut got: Vec<Complex64> = f.poles().collect();
    let order = |a: &Complex64, b: &Complex64| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im));
    want.sort_by(order);
    got.sort_by(order);
    for (g, w) in got.iter().zip(&want) {
        assert!(magnitude(g - w) < 1e-12, "{g} against {w}");
    }
}

#[test]
fn the_gain_tends_to_one_at_high_frequency() {
    for m in 1..=3u8 {
        let f = filter(m, 0.5, 3.0);
        // The analog filter: the ratio of the polynomials tends to its leading coefficients, 1.
        let analog = f.analog();
        for omega in [1e6, 1e8] {
            let off = magnitude(analog.response(omega)) - 1.0;
            assert!(off.abs() < 20.0 * (C / 0.5) / omega, "m {m}: {off}");
        }
        // The bilinear map puts the analog infinity at Nyquist: the gain there is exactly 1.
        let nyquist = f.response(Hz::new(RATE.get() / 2.0));
        assert!(magnitude(nyquist - Complex64::new(1.0, 0.0)) < 1e-9);
    }
}

#[test]
fn the_gain_at_dc_is_the_radius_ratio_to_the_degree() {
    for m in 1..=3u8 {
        let f = filter(m, 0.5, 3.0);
        let dc = f.response(Hz::new(0.0));
        assert!((dc.re - 6.0f64.powi(i32::from(m))).abs() < 1e-9 * 6.0f64.powi(i32::from(m)));
        assert!(dc.im.abs() < 1e-12);
    }
}

#[test]
fn at_low_frequency_the_gain_grows_as_c_over_omega_r_to_the_degree() {
    // With the loudspeakers at 1 km and the source at 1 cm, the band from 60 Hz to 240 Hz is far
    // above `c / R` (0.3 rad/s) and far below `c / r` (34 000 rad/s), where `F_m` is its last term,
    // `(2m)! / (m! 2^m) (c / omega r)^m`: `(2m - 1)!!` times the power. The gain falls `6 m` dB an
    // octave.
    let (r, big_r) = (0.01, 1000.0);
    for m in 1..=3u8 {
        let f = filter(m, r, big_r);
        let double_factorial = [1.0, 3.0, 15.0][usize::from(m) - 1];
        let mut previous: Option<f64> = None;
        for hz in [60.0, 120.0, 240.0] {
            let omega = 2.0 * PI * hz;
            let want = double_factorial * (C / (omega * r)).powi(i32::from(m));
            let got = magnitude(f.response(Hz::new(hz)));
            assert!(
                (got / want - 1.0).abs() < 3e-2,
                "m {m}, {hz} Hz: {got} against {want}"
            );
            if let Some(lower) = previous {
                let octave_db = 20.0 * Real::log10(lower / got);
                let want_db = 20.0 * Real::log10(2.0) * f64::from(m);
                assert!(
                    (octave_db - want_db).abs() < 0.25,
                    "m {m}, {hz} Hz: {octave_db} dB an octave against {want_db}"
                );
            }
            previous = Some(got);
        }
    }
}

#[test]
fn a_source_at_the_loudspeaker_radius_needs_no_correction() {
    for m in 1..=3u8 {
        let f = filter(m, 2.0, 2.0);
        for hz in [0.0, 50.0, 3_000.0] {
            assert_eq!(f.response(Hz::new(hz)), Complex64::new(1.0, 0.0));
        }
        let mut compensator = NearFieldCompensator::<f64>::new(
            order(m),
            radius(2.0),
            radius(2.0),
            Speed::SOUND_IN_AIR_20C,
            RATE,
        );
        let channels = order(m).channels();
        let x = noise(channels.count() * 50, 3);
        let y = render(channels, channels, &x, 50, |_, b| {
            compensator.process(b).unwrap();
        });
        assert_eq!(x, y);
    }
}

#[test]
fn a_source_and_its_inverse_cancel() {
    // `H` for (r, R) times `H` for (R, r) is `F(r) / F(R) F(R) / F(r) = 1`.
    for m in 1..=3u8 {
        let (forward, inverse) = (filter(m, 0.7, 2.5), filter(m, 2.5, 0.7));
        for hz in [10.0, 700.0, 9_000.0] {
            let both = forward.response(Hz::new(hz)) * inverse.response(Hz::new(hz));
            assert!(magnitude(both - Complex64::new(1.0, 0.0)) < 1e-9);
        }
    }
}

#[test]
fn the_time_response_is_the_impulse_response_of_the_digital_filter() {
    // The first frames of the impulse response from the difference equations: `y0 = 1 + e0`, then
    // the recursion on `w`, by an independent direct evaluation of `1 + E(z) / A(z)`.
    let f = filter(2, 1.0, 3.0);
    let section = f.sections[0];
    let mut w = [0.0f64; 8];
    for n in 0..8 {
        let delta = |k: usize| if n >= k && n - k == 0 { 1.0 } else { 0.0 };
        let mut v = section.e[0] * delta(0);
        v += if n >= 1 { section.e[1] * delta(1) } else { 0.0 };
        v += if n >= 2 { section.e[2] * delta(2) } else { 0.0 };
        v -= if n >= 1 { section.a[0] * w[n - 1] } else { 0.0 };
        v -= if n >= 2 { section.a[1] * w[n - 2] } else { 0.0 };
        w[n] = v;
    }
    let mut compensator = NearFieldCompensator::<f64>::new(
        order(2),
        radius(1.0),
        radius(3.0),
        Speed::SOUND_IN_AIR_20C,
        RATE,
    );
    let channels = order(2).channels();
    // Channel 4 (degree 2, index -2) carries an impulse.
    let mut x = vec![0.0; channels.count() * 8];
    x[4 * 8] = 1.0;
    let y = render(channels, channels, &x, 8, |_, b| {
        compensator.process(b).unwrap()
    });
    for n in 0..8 {
        let want = w[n] + if n == 0 { 1.0 } else { 0.0 };
        assert!((y[4 * 8 + n] - want).abs() < 1e-15, "frame {n}");
    }
}

#[test]
fn splitting_the_block_anywhere_gives_the_same_bits() {
    let ord = order(3);
    let channels = ord.channels();
    let frames = 211;
    let input: Vec<f32> = noise(channels.count() * frames, 8)
        .iter()
        .map(|&v| v as f32)
        .collect();
    let fresh_compensator = || {
        NearFieldCompensator::<f32>::new(
            ord,
            radius(0.8),
            radius(2.0),
            Speed::SOUND_IN_AIR_20C,
            RATE,
        )
    };
    let mut whole = fresh_compensator();
    let want = render(channels, channels, &input, frames, |_, b| {
        whole.process(b).unwrap();
    });
    for cut in [1, 2, 3, 7, 64, 100, 210] {
        let mut split = fresh_compensator();
        let got = render(channels, channels, &input, cut, |_, b| {
            split.process(b).unwrap();
        });
        let same = got
            .iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "cut {cut}");
    }
}

#[test]
fn a_block_that_wrote_a_nan_is_passed_on_and_the_state_is_cleared_after_it() {
    let ord = order(2);
    let channels = ord.channels();
    let fresh_compensator = || {
        NearFieldCompensator::<f64>::new(
            ord,
            radius(0.8),
            radius(2.0),
            Speed::SOUND_IN_AIR_20C,
            RATE,
        )
    };
    let mut hit = fresh_compensator();
    let mut bad = noise(channels.count() * 16, 4);
    bad[2 * 16 + 5] = f64::NAN;
    let out = render(channels, channels, &bad, 16, |_, b| hit.process(b).unwrap());
    // The NaN is in the output of its channel from its frame on, and in no other channel.
    assert!(out[2 * 16 + 5..3 * 16].iter().all(|v| v.is_nan()));
    assert!(out[..2 * 16].iter().all(|v| v.is_finite()));
    assert!(out[3 * 16..].iter().all(|v| v.is_finite()));
    // The next block of the channel that was hit is as if its filter were new; the others carry the
    // state they had.
    let next = noise(channels.count() * 16, 5);
    let mut fresh = fresh_compensator();
    let want = render(channels, channels, &next, 16, |_, b| {
        fresh.process(b).unwrap()
    });
    let got = render(channels, channels, &next, 16, |_, b| {
        hit.process(b).unwrap()
    });
    assert_eq!(got[2 * 16..3 * 16], want[2 * 16..3 * 16]);
    assert_ne!(got[16..2 * 16], want[16..2 * 16]);
}

#[test]
fn the_tail_covers_the_ring_out() {
    let ord = order(3);
    let channels = ord.channels();
    let fresh_compensator = || {
        NearFieldCompensator::<f32>::new(
            ord,
            radius(1.0),
            radius(2.0),
            Speed::SOUND_IN_AIR_20C,
            RATE,
        )
    };
    let Tail::Finite(tail) = fresh_compensator().tail(tutti_units::Db::new(-60.0)) else {
        panic!("a stable filter has a finite tail");
    };
    for burst in [1usize, 256] {
        let frames = burst + tail.get() + 4_096;
        let mut input = vec![0.0f32; channels.count() * frames];
        for c in 1..channels.count() {
            for v in &mut input[c * frames..c * frames + burst] {
                *v = 1.0;
            }
        }
        let mut compensator = fresh_compensator();
        let out = render(channels, channels, &input, 1_000, |_, b| {
            compensator.process(b).unwrap();
        });
        let planes: Vec<&[f32]> = out.chunks(frames).skip(1).collect();
        let sent = vec![1.0f32; burst];
        assert_tail_covers("near field", &sent, tail.get(), TAIL_FLOOR, &planes);
    }
    // Each channel past the first is its own filter: the worst input of one is run through all.
    let frames = 2 * tail.get() + 1;
    let strike = |x: &[f32]| -> Vec<Vec<f32>> {
        let n = x.len();
        let mut input = vec![0.0f32; channels.count() * n];
        for c in 1..channels.count() {
            input[c * n..(c + 1) * n].copy_from_slice(x);
        }
        let mut compensator = fresh_compensator();
        let out = render(channels, channels, &input, 1_000, |_, b| {
            compensator.process(b).unwrap();
        });
        out.chunks(n).skip(1).map(<[f32]>::to_vec).collect()
    };
    let h = strike(&tutti_dsp_fixtures::impulse::<f32>(frames));
    let responses: Vec<&[f32]> = h.iter().map(Vec::as_slice).collect();
    tutti_dsp_fixtures::assert_tail_covers_worst_input(
        "near field",
        &responses,
        tail.get(),
        TAIL_FLOOR,
        tail.get(),
        strike,
    );
}

#[test]
fn a_block_of_the_wrong_width_is_refused() {
    let mut compensator = NearFieldCompensator::<f32>::new(
        order(2),
        radius(1.0),
        radius(2.0),
        Speed::SOUND_IN_AIR_20C,
        RATE,
    );
    let (input, mut output) = ([0.0f32; 16], [0.0f32; 16]);
    let mut block = Block::new(
        Planes::new(&input, order(1).channels()).unwrap(),
        PlanesMut::new(&mut output, order(1).channels()).unwrap(),
    )
    .unwrap();
    assert!(compensator.process(&mut block).is_err());
    assert!(compensator.filter(order(3)).is_none());
    assert_eq!(
        compensator.filter(order(2)).map(|f| f.degree()),
        Some(order(2))
    );
}

#[test]
fn a_radius_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: NearFieldRadius::new,
        get: NearFieldRadius::get,
        valid: &[0.01, 0.5, 2.0, 1000.0],
        invalid: &[
            0.0,
            0.009,
            1000.1,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
    });
}

/// `x` through the filter of degree `degree` (the first channel of that degree) of a compensator in
/// `f64`: the other channels are silent.
fn run_degree(
    ord: AmbisonicOrder,
    (source, speaker): (f64, f64),
    rate: SampleRate,
    degree: usize,
    x: &[f64],
) -> Vec<f64> {
    let channels = ord.channels();
    let n = x.len();
    let mut input = vec![0.0f64; channels.count() * n];
    input[degree * degree * n..degree * degree * n + n].copy_from_slice(x);
    let mut compensator = NearFieldCompensator::<f64>::new(
        ord,
        radius(source),
        radius(speaker),
        Speed::SOUND_IN_AIR_20C,
        rate,
    );
    let out = render(channels, channels, &input, 1_000, |_, b| {
        compensator.process(b).unwrap();
    });
    out[degree * degree * n..degree * degree * n + n].to_vec()
}

/// The tail of every degree's filter covers the worst input of peak 1, for sources and loudspeakers
/// from 5 cm to 1 km, at three rates, and is within 2.5 times the sum of the response (and 8
/// frames): a filter of two sections costs the cascade's Chernoff slack.
#[test]
fn the_tail_of_each_degree_covers_the_worst_input_and_is_near_the_sum_of_the_response() {
    for rate in [SampleRate::HZ_22050, RATE, SampleRate::HZ_192000] {
        for radii in [
            (0.5, 2.0),
            (2.0, 0.5),
            (0.05, 1_000.0),
            (1.0, 1.0),
            (1_000.0, 0.05),
        ] {
            for degree in 1..=3usize {
                let ord = order(degree as u8);
                let filter = NearFieldFilter::new(
                    order(degree as u8),
                    radius(radii.0),
                    radius(radii.1),
                    Speed::SOUND_IN_AIR_20C,
                    rate,
                );
                let tail = match filter.tail() {
                    Tail::Finite(tail) => tail.get(),
                    // Equal radii make the filter the identity.
                    Tail::None => 0,
                    other => panic!("{radii:?} degree {degree} at {rate:?}: {other:?}"),
                };
                if tail > 200_000 {
                    continue;
                }
                let length = tail.max(64);
                let mut x = vec![0.0; tail + length + 1];
                x[0] = 1.0;
                let h = run_degree(ord, radii, rate, degree, &x);
                let name = format!("{radii:?} degree {degree} at {rate:?}");
                tutti_dsp_fixtures::assert_tail_covers_worst_input(
                    &name,
                    &[&h],
                    tail,
                    TAIL_FLOOR,
                    length,
                    |x| vec![run_degree(ord, radii, rate, degree, x)],
                );
                let floor = TAIL_FLOOR.to_amplitude().get();
                let mut sum = 0.0;
                let mut measured = 0;
                for (k, v) in h.iter().enumerate().rev() {
                    sum += v.abs();
                    if sum > floor {
                        measured = k;
                        break;
                    }
                }
                assert!(
                    tail as f64 <= 2.5 * measured as f64 + 8.0,
                    "{name}: stated {tail}, measured {measured}"
                );
            }
        }
    }
}

/// Every order the type has builds and runs, and each channel has the filter of its degree: a
/// source at twice the loudspeakers' radius has the gain `(1 / 2)^m` at DC on degree `m`.
#[test]
fn a_compensator_of_every_order_runs_each_degrees_filter() {
    for n in 0..=AmbisonicOrder::MAX.get() {
        let channels = order(n).channels();
        let mut compensator = NearFieldCompensator::<f64>::new(
            order(n),
            radius(2.0),
            radius(1.0),
            Speed::SOUND_IN_AIR_20C,
            RATE,
        );
        let frames = 48_000;
        let input = vec![1.0f64; channels.count() * frames];
        let out = render(channels, channels, &input, 512, |_, b| {
            compensator.process(b).unwrap();
        });
        for (c, plane) in out.chunks(frames).enumerate() {
            let degree = i32::from(degree_of(c));
            let want = 0.5f64.powi(degree);
            let got = plane[frames - 1];
            assert!(
                (got - want).abs() < 1e-6 * want,
                "order {n}, channel {c}: {got} against {want}"
            );
        }
    }
}

/// In `f32` audio the gain at DC is `(R / r)^m` for radii far from the listener, where the poles
/// are within one part in ten thousand of `z = 1`: a second-order denominator narrowed to `f32`
/// there has a wrong gain at DC or a pole outside the circle.
#[test]
fn f32_audio_has_the_radius_ratio_at_dc_for_distant_radii() {
    // Forty seconds: fourteen time constants of the slowest pole here, degree 1 at 1 km.
    const BLOCKS: usize = 3_750;
    const FRAMES: usize = 512;
    let field = order(3);
    let channels = field.channels();
    for (source, speaker) in [(299.7_f64, 300.0_f64), (10.0, 100.0), (100.0, 1000.0)] {
        let mut compensator = NearFieldCompensator::<f32>::new(
            field,
            radius(source),
            radius(speaker),
            Speed::SOUND_IN_AIR_20C,
            RATE,
        );
        let input = vec![1.0f32; channels.count() * FRAMES];
        let mut output = vec![0.0f32; channels.count() * FRAMES];
        for _ in 0..BLOCKS {
            let mut block = Block::new(
                Planes::new(&input, channels).unwrap(),
                PlanesMut::new(&mut output, channels).unwrap(),
            )
            .unwrap();
            compensator.process(&mut block).unwrap();
        }
        for (c, plane) in output.chunks(FRAMES).enumerate() {
            let want = f64::powi(speaker / source, i32::from(degree_of(c)));
            let got = f64::from(plane[FRAMES - 1]);
            assert!(
                (got - want).abs() < 1e-4 * want,
                "{source} m to {speaker} m, channel {c}: {got} against {want}"
            );
        }
    }
}

/// A floor deeper than the one the filters' tails are measured to counts for as many times longer
/// as it is deeper.
#[test]
fn a_deeper_floor_counts_for_longer() {
    let compensator = NearFieldCompensator::<f32>::new(
        order(3),
        radius(1.0),
        radius(2.0),
        Speed::SOUND_IN_AIR_20C,
        RATE,
    );
    let frames = |db: f64| {
        let tail = compensator.tail(tutti_units::Db::new(db));
        tail.samples().expect("a finite tail").get()
    };
    let measured = frames(TAIL_FLOOR.get());
    assert_eq!(frames(TAIL_FLOOR.get() * 2.0), measured * 2);
    assert_eq!(frames(TAIL_FLOOR.get() * 1.5), (measured * 3).div_ceil(2));
}
