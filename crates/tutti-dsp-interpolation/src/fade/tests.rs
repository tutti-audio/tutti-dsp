//! The fade laws against their closed forms. The spec is the oracle: the
//! figures are the smootherstep, the sine/cosine pair and the raised cosine
//! written out here.

use super::*;

const LENGTHS: [usize; 8] = [1, 2, 3, 7, 64, 240, 1000, 4800];

fn smootherstep(x: f64) -> f64 {
    x * x * x * (6.0 * x * x - 15.0 * x + 10.0)
}

fn gains(law: FadeLaw, k: usize, len: usize) -> (f64, f64) {
    law.gains(Samples::new(k), Samples::new(len))
}

/// `EqualAmplitude`'s incoming gain is the smootherstep of `(k + 1) / (len +
/// 1)`, computed here in `f64`, at every frame of fades of many lengths, and
/// its outgoing gain the complement. Both gains stay in `[0, 1]`.
#[test]
fn equal_amplitude_is_the_smootherstep_at_every_frame() {
    for len in LENGTHS {
        for k in 0..len {
            let (out, inn) = gains(FadeLaw::EqualAmplitude, k, len);
            assert!(
                (0.0..=1.0).contains(&out) && (0.0..=1.0).contains(&inn),
                "{k}/{len}: ({out:?}, {inn:?})"
            );
            let want = smootherstep((k + 1) as f64 / (len + 1) as f64);
            assert!((inn - want).abs() < 1e-14, "{k}/{len}: {inn:?}");
            assert!((out - (1.0 - want)).abs() < 1e-14, "{k}/{len}: {out:?}");
        }
    }
}

/// At a position that is a dyadic fraction every step of the polynomial is
/// exact in binary: `gains(0, 3)` is `x = 1/4`, `x³(6x² − 15x + 10) =
/// 0.103515625`.
#[test]
fn equal_amplitude_is_the_smootherstep_exactly_at_dyadic_positions() {
    for (k, len, want) in [
        (0usize, 3usize, 0.103_515_625f64),
        (1, 3, 0.5),
        (2, 3, 0.896_484_375),
        (0, 7, 0.016_052_246_093_75),
        (5, 7, 0.896_484_375),
    ] {
        let (out, inn) = gains(FadeLaw::EqualAmplitude, k, len);
        assert_eq!(inn, want, "{k}/{len}");
        assert_eq!(out, 1.0 - want, "{k}/{len}: the complement");
    }
}

/// `EqualAmplitude` sums to one at every frame, the gains mirror about the
/// middle, and no frame is wholly old or wholly new.
#[test]
fn equal_amplitude_sums_to_one_and_mirrors() {
    for len in LENGTHS {
        for k in 0..len {
            let (out, inn) = gains(FadeLaw::EqualAmplitude, k, len);
            assert!((out + inn - 1.0).abs() <= 1e-14, "{k}/{len}");
            // The smootherstep mirrors to its rounding.
            let (mirror_out, mirror_in) = gains(FadeLaw::EqualAmplitude, len - 1 - k, len);
            assert!((out - mirror_in).abs() <= 1e-14, "{k}/{len}");
            assert!((inn - mirror_out).abs() <= 1e-14, "{k}/{len}");
        }
    }
}

/// `EqualPower`'s squares sum to one at every frame, and the gains are the
/// sine/cosine pair of the smootherstep, computed here in `f64`.
#[test]
fn equal_power_is_the_cosine_sine_pair_of_the_smootherstep() {
    for len in LENGTHS {
        for k in 0..len {
            let (out, inn) = gains(FadeLaw::EqualPower, k, len);
            assert!((out * out + inn * inn - 1.0).abs() < 1e-14, "{k}/{len}");
            let angle =
                smootherstep((k + 1) as f64 / (len + 1) as f64) * std::f64::consts::FRAC_PI_2;
            assert!((out - angle.cos()).abs() < 1e-14, "{k}/{len}: {out:?}");
            assert!((inn - angle.sin()).abs() < 1e-14, "{k}/{len}: {inn:?}");
        }
    }
}

/// A fade's position is strictly inside `(0, 1)`: the first frame already
/// hears some of the incoming signal and the last still some of the outgoing,
/// for both laws, at the lengths a 5 ms fade has at 44.1, 48 and 96 kHz.
#[test]
fn no_frame_of_a_fade_is_wholly_old_or_wholly_new() {
    for n in [221usize, 240, 480] {
        for law in [
            FadeLaw::EqualAmplitude,
            FadeLaw::EqualPower,
            FadeLaw::RaisedCosine,
        ] {
            let (out0, in0) = gains(law, 0, n);
            let (out_last, in_last) = gains(law, n - 1, n);
            assert!(in0 > 0.0 && out0 <= 1.0, "{law:?} first frame of {n}");
            assert!(
                out_last > 0.0 && in_last <= 1.0,
                "{law:?} last frame of {n}"
            );
        }
    }
}

/// The gains in `f32` stay in `0..=1` and sit within a few `f32` ulps (the smootherstep cancels near 1) of the `f64` figures, so the
/// clamp keeps a cosine of a quarter turn from reading as a small negative gain.
#[test]
fn an_f32_fade_stays_in_range_and_follows_the_f64_one() {
    for len in LENGTHS {
        for k in 0..len {
            for law in [
                FadeLaw::EqualAmplitude,
                FadeLaw::EqualPower,
                FadeLaw::RaisedCosine,
            ] {
                let (out, inn): (f32, f32) = law.gains(Samples::new(k), Samples::new(len));
                let (want_out, want_in) = gains(law, k, len);
                assert!((0.0..=1.0).contains(&out) && (0.0..=1.0).contains(&inn));
                assert!(
                    (f64::from(out) - want_out).abs() < 4e-6,
                    "{law:?} {k}/{len}: {out} vs {want_out}"
                );
                assert!((f64::from(inn) - want_in).abs() < 4e-6, "{law:?} {k}/{len}");
            }
        }
    }
}

/// At position 0 the outgoing signal is alone and at 1 the incoming one, exactly, for both laws
/// and both floats; a position outside the range reads as the nearest end and NaN as 0.
#[test]
fn gains_at_the_ends_are_exact() {
    for law in [
        FadeLaw::EqualAmplitude,
        FadeLaw::EqualPower,
        FadeLaw::RaisedCosine,
    ] {
        assert_eq!(law.gains_at::<f64>(0.0), (1.0, 0.0), "{law:?}");
        assert_eq!(law.gains_at::<f64>(1.0), (0.0, 1.0), "{law:?}");
        assert_eq!(law.gains_at::<f32>(0.0), (1.0, 0.0), "{law:?}");
        assert_eq!(law.gains_at::<f32>(1.0), (0.0, 1.0), "{law:?}");
        assert_eq!(law.gains_at::<f64>(-3.0), (1.0, 0.0), "{law:?}");
        assert_eq!(law.gains_at::<f64>(7.0), (0.0, 1.0), "{law:?}");
        assert_eq!(law.gains_at::<f64>(f64::NAN), (1.0, 0.0), "{law:?}");
    }
}

/// At the midpoint `EqualAmplitude` gives one half each and `EqualPower` gives 1/sqrt(2) each.
#[test]
fn gains_at_the_midpoint_is_each_laws_figure() {
    let (out, inn) = FadeLaw::EqualAmplitude.gains_at::<f64>(0.5);
    assert_eq!((out, inn), (0.5, 0.5));
    let (out, inn) = FadeLaw::EqualPower.gains_at::<f64>(0.5);
    assert!(
        (out - core::f64::consts::FRAC_1_SQRT_2).abs() < 1e-15,
        "{out:?}"
    );
    assert!(
        (inn - core::f64::consts::FRAC_1_SQRT_2).abs() < 1e-15,
        "{inn:?}"
    );
}

/// Across the whole range the gains of `EqualAmplitude` sum to 1 and those of `EqualPower` have
/// squares that sum to 1.
#[test]
fn gains_at_every_position_sum_as_the_law_says() {
    for i in 0..=1000 {
        let x = f64::from(i) / 1000.0;
        let (out, inn) = FadeLaw::EqualAmplitude.gains_at::<f64>(x);
        assert!((out + inn - 1.0).abs() <= 1e-14, "{x}");
        let (out, inn) = FadeLaw::EqualPower.gains_at::<f64>(x);
        assert!((out * out + inn * inn - 1.0).abs() <= 1e-14, "{x}");
    }
}

/// `gains(k, n)` is `gains_at((k + 1) / (n + 1))` bit for bit.
#[test]
fn gains_is_gains_at_the_frame_position() {
    for len in LENGTHS {
        for k in 0..len {
            for law in [
                FadeLaw::EqualAmplitude,
                FadeLaw::EqualPower,
                FadeLaw::RaisedCosine,
            ] {
                let by_frame = gains(law, k, len);
                let by_position = law.gains_at::<f64>((k + 1) as f64 / (len + 1) as f64);
                assert_eq!(by_frame, by_position, "{law:?} {k}/{len}");
            }
        }
    }
}

/// `RaisedCosine`'s incoming gain is `(1 - cos(pi x)) / 2` of the position itself, at thirds and
/// quarters (where the cosine is known) and at every frame, its outgoing gain the mirror, and the
/// two sum to one.
#[test]
fn raised_cosine_is_the_hann_halves_of_the_position() {
    let quarter = (1.0 - core::f64::consts::FRAC_1_SQRT_2) / 2.0;
    for (x, incoming) in [
        (0.0, 0.0),
        (0.25, quarter),
        (1.0 / 3.0, 0.25),
        (0.5, 0.5),
        (2.0 / 3.0, 0.75),
        (0.75, 1.0 - quarter),
        (1.0, 1.0),
    ] {
        let (out, inn) = FadeLaw::RaisedCosine.gains_at::<f64>(x);
        assert!((inn - incoming).abs() < 1e-15, "{x}: {inn:?}");
        assert!((out - (1.0 - incoming)).abs() < 1e-15, "{x}: {out:?}");
    }
    for len in LENGTHS {
        for k in 0..len {
            let (out, inn) = gains(FadeLaw::RaisedCosine, k, len);
            let angle = core::f64::consts::PI * (k + 1) as f64 / (len + 1) as f64;
            assert!((inn - (1.0 - angle.cos()) / 2.0).abs() < 1e-14, "{k}/{len}");
            assert!((out - (1.0 + angle.cos()) / 2.0).abs() < 1e-14, "{k}/{len}");
            assert!((out + inn - 1.0).abs() <= 1e-15, "{k}/{len}");
        }
    }
}
