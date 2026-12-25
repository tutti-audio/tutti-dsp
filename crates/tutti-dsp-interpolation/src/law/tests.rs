//! Each law against its closed form. The spec is the oracle: the expected
//! figures are written out here, not read from another implementation.

use tutti_units::Normalized;

use super::Law;
use crate::{Curvature, Decades, Exponent};

const LAWS: [Law; 10] = [
    Law::Linear,
    Law::Hold,
    Law::PowerIn(Exponent::new(2.0).unwrap()),
    Law::PowerOut(Exponent::new(3.0).unwrap()),
    Law::PowerInOut(Exponent::new(2.0).unwrap()),
    Law::PowerIn(Exponent::new(1.7).unwrap()),
    Law::Exp(Curvature::new(3.0).unwrap()),
    Law::Exp(Curvature::new(-2.5).unwrap()),
    Law::Smootherstep,
    Law::Logarithmic(Decades::new(2.4).unwrap()),
];

fn normalized(t: f64) -> Normalized {
    Normalized::new(t).unwrap()
}

fn eval(law: Law, t: f64) -> f64 {
    law.eval(normalized(t)).get()
}

/// Every law starts at 0 and ends at 1, and the midpoints that are binary
/// fractions are exact: a quadratic's is a quarter, the smootherstep's is a
/// half, and an in-out power is half at the middle.
#[test]
fn every_law_runs_from_0_to_1_and_the_dyadic_midpoints_are_exact() {
    for law in LAWS {
        assert_eq!(eval(law, 0.0), 0.0, "{law:?} at 0");
        assert_eq!(eval(law, 1.0), 1.0, "{law:?} at 1");
    }
    assert_eq!(eval(Law::Linear, 0.5), 0.5);
    assert_eq!(eval(Law::Hold, 0.5), 0.0);
    assert_eq!(eval(Law::PowerIn(Exponent::new(2.0).unwrap()), 0.5), 0.25);
    assert_eq!(eval(Law::PowerOut(Exponent::new(2.0).unwrap()), 0.5), 0.75);
    assert_eq!(eval(Law::PowerInOut(Exponent::new(2.0).unwrap()), 0.5), 0.5);
    assert_eq!(eval(Law::Smootherstep, 0.5), 0.5);
}

/// The unit steps: `Linear` is `t`, `Hold` is 0 until the end.
#[test]
fn linear_is_t_and_hold_steps_at_the_end() {
    for t in [0.0, 0.125, 0.5, 0.75, 1.0] {
        assert_eq!(eval(Law::Linear, t), t);
    }
    for t in [0.0, 0.25, 0.75, 1.0_f64.next_down()] {
        assert_eq!(eval(Law::Hold, t), 0.0, "Hold at {t}");
    }
    assert_eq!(eval(Law::Hold, 1.0), 1.0);
}

/// The integer exponents are multiplications: exact in binary fractions.
/// `t^p` at 1/2 is `2^-p`; `1 - (1 - t)^p` at 1/2 is `1 - 2^-p`; the
/// in-out law is `2^(p-1) t^p` below 1/2, so at 1/4 it is `2^(p-1) 4^-p`.
#[test]
fn integer_powers_are_exact() {
    for (p, p_in) in [
        (1.0, 0.5),
        (2.0, 0.25),
        (3.0, 0.125),
        (4.0, 0.0625),
        (5.0, 0.03125),
    ] {
        assert_eq!(
            eval(Law::PowerIn(Exponent::new(p).unwrap()), 0.5),
            p_in,
            "PowerIn({p})"
        );
        assert_eq!(
            eval(Law::PowerOut(Exponent::new(p).unwrap()), 0.5),
            1.0 - p_in,
            "PowerOut({p}) at 1/2"
        );
    }
    for (p, at_quarter) in [
        (2.0, 0.125),
        (3.0, 0.0625),
        (4.0, 0.03125),
        (5.0, 0.015_625),
    ] {
        let law = Law::PowerInOut(Exponent::new(p).unwrap());
        assert_eq!(eval(law, 0.25), at_quarter, "PowerInOut({p}) at 1/4");
        assert_eq!(eval(law, 0.75), 1.0 - at_quarter, "PowerInOut({p}) at 3/4");
        assert_eq!(eval(law, 0.5), 0.5, "PowerInOut({p}) at 1/2");
    }
}

/// An exponent of one half is the square root (exact: `sqrt(1/4) = 1/2`), and
/// any other exponent is `t^p` to within a few `f64` ulps.
#[test]
fn other_exponents_follow_the_power() {
    assert_eq!(eval(Law::PowerIn(Exponent::new(0.5).unwrap()), 0.25), 0.5);
    for (p, t) in [(1.7, 0.3), (0.3, 0.9), (7.5, 0.6)] {
        let want = f64::powf(t, p);
        assert!(
            (eval(Law::PowerIn(Exponent::new(p).unwrap()), t) - want).abs() < 1e-15,
            "PowerIn({p}) at {t}"
        );
        let want = 1.0 - f64::powf(1.0 - t, p);
        assert!(
            (eval(Law::PowerOut(Exponent::new(p).unwrap()), t) - want).abs() < 1e-15,
            "PowerOut({p}) at {t}"
        );
    }
}

/// `Exp(k)` is `(e^(kt) - 1) / (e^k - 1)`, so with `k = ln(to / from)` the
/// value is geometric: `from · (to / from)^t`.
#[test]
fn exp_is_the_exponential_and_geometric_at_log_ratio() {
    for k in [3.0f64, -2.5, 0.5, 20.0] {
        for t in [0.1f64, 0.5, 0.9] {
            let want = (k * t).exp_m1() / k.exp_m1();
            assert!(
                (eval(Law::Exp(Curvature::new(k).unwrap()), t) - want).abs() < 1e-15,
                "Exp({k}) at {t}"
            );
        }
    }
    let (from, to) = (100.0f64, 1600.0f64);
    let k = (to / from).ln();
    for t in [0.25, 0.5, 0.75] {
        let want = from * (to / from).powf(t);
        let got = from + (to - from) * eval(Law::Exp(Curvature::new(k).unwrap()), t);
        assert!(
            (got - want).abs() < 1e-12 * want,
            "geometric at {t}: {got} vs {want}"
        );
    }
}

/// `Exp` near zero curvature is linear: `(e^(kt) - 1) / (e^k - 1)` is
/// `t (1 + k (t - 1) / 2)` to first order in `k`, never `0 / 0`; at `k = 0`
/// it is `t` exactly.
#[test]
fn exp_near_zero_curvature_is_linear() {
    assert_eq!(eval(Law::Exp(Curvature::new(0.0).unwrap()), 0.3), 0.3);
    assert_eq!(eval(Law::Exp(Curvature::new(-0.0).unwrap()), 0.3), 0.3);
    for k in [1e-3, -1e-3, 1e-9, -1e-12, 1e-300] {
        let got = eval(Law::Exp(Curvature::new(k).unwrap()), 0.3);
        assert!((got - 0.3).abs() <= k.abs(), "Exp({k}): {got}");
    }
}

/// The extreme curvatures a `Curvature` holds are evaluated as they are, not
/// clamped, and the ratio never reaches `inf / inf`.
#[test]
fn the_extreme_curvatures_stay_finite_and_monotone() {
    for k in [64.0, -64.0] {
        let law = Law::Exp(Curvature::new(k).unwrap());
        let mut last = 0.0;
        for i in 0..=100 {
            let v = eval(law, f64::from(i) / 100.0);
            assert!(
                v.is_finite() && v >= last && v <= 1.0,
                "Exp({k}) at {i}: {v}"
            );
            last = v;
        }
        assert_eq!(eval(law, 1.0), 1.0);
    }
}

/// A progress is a `Normalized`, so the law never sees an out-of-range or
/// NaN one: `Normalized` refuses it, and `clamped` pins it (a NaN is 0), which
/// is what every caller that builds a progress from a quotient uses.
#[test]
fn a_progress_outside_the_unit_interval_is_refused_or_clamped() {
    assert_eq!(Normalized::new(-0.5), None);
    assert_eq!(Normalized::new(2.0), None);
    assert_eq!(Normalized::new(f64::NAN), None);
    for law in LAWS {
        assert_eq!(
            law.eval(Normalized::clamped(-0.5)),
            law.eval(normalized(0.0)),
            "{law:?}"
        );
        assert_eq!(
            law.eval(Normalized::clamped(2.0)),
            law.eval(normalized(1.0)),
            "{law:?}"
        );
        assert_eq!(
            law.eval(Normalized::clamped(f64::NAN)),
            normalized(0.0),
            "{law:?}"
        );
    }
}

/// Every law meets its closed form (`f64`, within a few ulps; `Exp` and a
/// non-integer power go through libm) and is monotone. The smootherstep's
/// Horner form is monotone to the last bit and stays within `[0, 1]` near 1,
/// where its terms cancel.
#[test]
fn every_law_meets_its_closed_form() {
    use Law as S;
    let closed = |s: S, t: f64| -> f64 {
        match s {
            S::Linear => t,
            S::Hold => f64::from(u8::from(t >= 1.0)),
            S::PowerIn(p) => t.powf(p.get()),
            S::PowerOut(p) => 1.0 - (1.0 - t).powf(p.get()),
            S::PowerInOut(p) if t < 0.5 => 2f64.powf(p.get() - 1.0) * t.powf(p.get()),
            S::PowerInOut(p) => 1.0 - (2.0 - 2.0 * t).powf(p.get()) / 2.0,
            S::Exp(k) => ((k.get() * t).exp() - 1.0) / (k.get().exp() - 1.0),
            S::Smootherstep => t * t * t * (6.0 * t * t - 15.0 * t + 10.0),
            S::Logarithmic(d) => (1.0 + t.ln() / (d.get() * core::f64::consts::LN_10)).max(0.0),
        }
    };
    let shapes = [
        S::Linear,
        S::Hold,
        S::PowerIn(Exponent::new(2.0).unwrap()),
        S::PowerIn(Exponent::new(0.5).unwrap()),
        S::PowerIn(Exponent::new(5.0).unwrap()),
        S::PowerIn(Exponent::new(1.7).unwrap()),
        S::PowerOut(Exponent::new(3.0).unwrap()),
        S::PowerInOut(Exponent::new(2.0).unwrap()),
        S::PowerInOut(Exponent::new(4.0).unwrap()),
        S::Exp(Curvature::new(5.0).unwrap()),
        S::Smootherstep,
        S::Exp(Curvature::new(-3.0).unwrap()),
        S::Logarithmic(Decades::new(2.4).unwrap()),
        S::Logarithmic(Decades::new(4.8).unwrap()),
    ];
    for s in shapes {
        let mut prev = 0.0f64;
        for i in 0..=1000 {
            let t = f64::from(i) / 1000.0;
            let v = eval(s, t);
            assert!(
                (v - closed(s, t)).abs() < 1e-12,
                "{s:?} at {t}: {v} vs {}",
                closed(s, t)
            );
            assert!((0.0..=1.0).contains(&v), "{s:?} at {t}: {v}");
            assert!(v >= prev, "{s:?} is monotone at {t}");
            prev = v;
        }
    }
}

/// `Linear` returns its progress bit for bit, with no narrowing on the way.
#[test]
fn linear_returns_its_progress_bit_for_bit_in_f64() {
    for n in [1u32, 3, 7, 64, 97, 128, 1000] {
        for i in 0..n {
            let t = normalized(f64::from(i + 1) / f64::from(n));
            assert_eq!(Law::Linear.eval(t).get().to_bits(), t.get().to_bits());
        }
    }
}

/// `Exp(k)` at the midpoint is `1 / (e^(k/2) + 1)`, since
/// `(e^(k/2) - 1) / (e^k - 1)` factors with `e^k - 1 = (e^(k/2) - 1)(e^(k/2) + 1)`.
/// A power law at `1/4` with exponent `1.5` is `(1/2)^3 = 1/8`, and at `1/2`
/// with exponent `2.5` it is `2^-2.5`.
#[test]
fn exp_midpoint_and_fractional_power_meet_their_closed_forms() {
    for k in [4.0f64, -4.0, 1.0, 12.0] {
        let want = 1.0 / ((k / 2.0).exp() + 1.0);
        let got = eval(Law::Exp(Curvature::new(k).unwrap()), 0.5);
        assert!(
            (got - want).abs() < 1e-15,
            "Exp({k}) midpoint: {got} vs {want}"
        );
    }
    let got = eval(Law::PowerIn(Exponent::new(1.5).unwrap()), 0.25);
    assert!((got - 0.125).abs() < 1e-16, "0.25^1.5: {got}");
    let got = eval(Law::PowerIn(Exponent::new(2.5).unwrap()), 0.5);
    let want = 2f64.powf(-2.5);
    assert!((got - want).abs() < 1e-16, "0.5^2.5: {got} vs {want}");
}

/// SoundFont 2.04's modulator full scale (§8.4.1: 960 cB), in decades of an amplitude squared.
const SQUARE_LAW_96_DB: Law = Law::Logarithmic(Decades::new(96.0 / 40.0).unwrap());

/// The convex source type of SoundFont 2.04 §8.2.4 at controller values out of 127, against
/// `1 + (20 / 96) log10(value^2 / max^2)`, and the points a decade and two decades down, which
/// are `1 - 5/12` and `1 - 10/12`. Two decades and a half down is below the floor.
#[test]
fn logarithmic_is_the_soundfont_convex_source_curve() {
    for value in 1..=127u32 {
        let t = f64::from(value) / 127.0;
        let want = (1.0 + 20.0 / 96.0 * (t * t).log10()).max(0.0);
        let got = eval(SQUARE_LAW_96_DB, t);
        assert!((got - want).abs() < 1e-14, "at {value}: {got} vs {want}");
    }
    assert!((eval(SQUARE_LAW_96_DB, 0.1) - 7.0 / 12.0).abs() < 1e-15);
    assert!((eval(SQUARE_LAW_96_DB, 0.01) - 1.0 / 6.0).abs() < 1e-15);
    assert_eq!(eval(SQUARE_LAW_96_DB, 10f64.powf(-2.5)), 0.0);
    assert!(eval(SQUARE_LAW_96_DB, 10f64.powf(-2.3)) > 0.0);
}

/// The concave source type is the convex one with start and end reversed (§8.2.4), so
/// `1 - g(1 - t)` is `-(20 / 96) log10((max - value)^2 / max^2)`, clipped to 1.
#[test]
fn the_mirror_of_logarithmic_is_the_soundfont_concave_source_curve() {
    for value in 0..=127u32 {
        let t = f64::from(value) / 127.0;
        let rest = f64::from(127 - value) / 127.0;
        let want = (-20.0 / 96.0 * (rest * rest).log10()).min(1.0);
        let got = 1.0 - eval(SQUARE_LAW_96_DB, 1.0 - t);
        assert!((got - want).abs() < 1e-14, "at {value}: {got} vs {want}");
    }
}

/// SoundFont 2.04 §8.1.2, the envelope attack: applied to a decibel parameter the result is
/// linear in amplitude. With a full scale of 96 dB (§9.1.7) the level `g` is `96 (g - 1)` dB,
/// whose amplitude is the progress itself, down to the floor at -96 dB.
#[test]
fn logarithmic_on_a_decibel_scale_is_linear_in_amplitude() {
    let law = Law::Logarithmic(Decades::new(96.0 / 20.0).unwrap());
    for t in [1e-4, 0.001, 0.25, 0.5, 0.75, 0.999] {
        let decibels = 96.0 * (eval(law, t) - 1.0);
        let amplitude = 10f64.powf(decibels / 20.0);
        assert!((amplitude - t).abs() < 1e-12 * t, "at {t}: {amplitude}");
    }
    assert_eq!(eval(law, 1e-5), 0.0);
}

/// Every shape of law at both extremes of its parameter, for the `f32` tests.
const EVERY_SHAPE: [Law; 18] = [
    Law::Linear,
    Law::Hold,
    Law::PowerIn(Exponent::new(2.0).unwrap()),
    Law::PowerIn(Exponent::new(0.5).unwrap()),
    Law::PowerIn(Exponent::new(1.7).unwrap()),
    Law::PowerOut(Exponent::new(3.0).unwrap()),
    Law::PowerOut(Exponent::new(5.0).unwrap()),
    Law::PowerInOut(Exponent::new(2.0).unwrap()),
    Law::PowerInOut(Exponent::new(7.3).unwrap()),
    Law::Exp(Curvature::new(3.0).unwrap()),
    Law::Exp(Curvature::new(-2.5).unwrap()),
    Law::Exp(Curvature::new(64.0).unwrap()),
    Law::Exp(Curvature::new(-64.0).unwrap()),
    Law::Smootherstep,
    Law::Logarithmic(Decades::new(2.4).unwrap()),
    Law::Logarithmic(Decades::new(4.8).unwrap()),
    // Outside what an `f32` holds: 0 in it, and saturated.
    Law::Logarithmic(Decades::new(1e-300).unwrap()),
    Law::Logarithmic(Decades::new(1e300).unwrap()),
];

const GRID: usize = 1024;

fn grid() -> impl Iterator<Item = f32> {
    (0..=GRID).map(|i| i as f32 / GRID as f32)
}

#[test]
fn eval_in_f32_meets_the_closed_forms() {
    assert_eq!(Law::Linear.eval_in(0.25_f32), 0.25);
    assert_eq!(
        Law::PowerIn(Exponent::new(2.0).unwrap()).eval_in(0.5_f32),
        0.25
    );
    assert_eq!(
        Law::PowerOut(Exponent::new(2.0).unwrap()).eval_in(0.5_f32),
        0.75
    );
    assert_eq!(Law::Smootherstep.eval_in(0.5_f32), 0.5);
}

#[test]
fn eval_in_f32_runs_from_0_to_1_for_every_law() {
    for law in EVERY_SHAPE {
        assert_eq!(law.eval_in(0.0_f32), 0.0, "{law:?} at 0");
        assert_eq!(law.eval_in(1.0_f32), 1.0, "{law:?} at 1");
    }
}

#[test]
fn eval_in_f32_pins_nan_to_0_and_clamps_out_of_range() {
    for law in EVERY_SHAPE {
        assert_eq!(law.eval_in(f32::NAN), 0.0, "{law:?} at NaN");
        assert_eq!(law.eval_in(-3.0_f32), 0.0, "{law:?} below 0");
        assert_eq!(law.eval_in(f32::NEG_INFINITY), 0.0, "{law:?} at -inf");
        assert_eq!(law.eval_in(7.0_f32), 1.0, "{law:?} above 1");
        assert_eq!(law.eval_in(f32::INFINITY), 1.0, "{law:?} at inf");
    }
}

#[test]
fn eval_in_f32_is_monotone_within_0_and_1() {
    for law in EVERY_SHAPE {
        let mut prev = 0.0_f32;
        for t in grid() {
            let y = law.eval_in(t);
            assert!((0.0..=1.0).contains(&y), "{law:?} at {t} left 0..=1: {y}");
            assert!(y >= prev, "{law:?} fell at {t}: {y} < {prev}");
            prev = y;
        }
    }
}

/// Each `f32` operation rounds to half an ulp and each `libm` function is
/// within an ulp, and a law is a handful of them on values within `0..=1`, so
/// the `f32` figure is within `BOUND` (8 ulps of 1.0) of the `f64` one over
/// the grid; `Exp(±64)` is the widest case, its exponent argument `k·t` up to
/// 64 being exact on this dyadic grid.
#[test]
fn eval_in_f32_is_within_8_ulps_of_the_f64_law() {
    const BOUND: f64 = 8.0 * f32::EPSILON as f64;
    for law in EVERY_SHAPE {
        for t in grid() {
            let wide = law.eval_in(f64::from(t));
            let narrow = f64::from(law.eval_in(t));
            assert!(
                (narrow - wide).abs() <= BOUND,
                "{law:?} at {t}: f32 {narrow} vs f64 {wide}"
            );
        }
    }
}

#[test]
fn a_law_parameter_crosses_into_the_eval_float_as_its_value() {
    use tutti_units::Real;
    assert_eq!(f32::from_unit(Curvature::new(-64.0).unwrap()), -64.0_f32);
    assert_eq!(f32::from_unit(Curvature::new(2.5).unwrap()), 2.5_f32);
    assert_eq!(f32::from_unit(Exponent::new(0.5).unwrap()), 0.5_f32);
    assert_eq!(f64::from_unit(Exponent::new(7.3).unwrap()), 7.3_f64);
}

/// A law's serde form carries its parameter, which reads back through its own check: an exponent
/// of zero or a curvature past 64 is refused.
#[cfg(feature = "serde")]
#[test]
fn a_law_round_trips_and_refuses_a_bad_parameter() {
    for law in [
        Law::Linear,
        Law::Hold,
        Law::PowerInOut(Exponent::new(2.5).unwrap()),
        Law::Exp(Curvature::new(-3.0).unwrap()),
        Law::Smootherstep,
        Law::Logarithmic(Decades::new(2.4).unwrap()),
    ] {
        let json = serde_json::to_string(&law).unwrap();
        assert_eq!(serde_json::from_str::<Law>(&json).unwrap(), law, "{json}");
    }
    assert!(serde_json::from_str::<Law>(r#"{"PowerIn":0.0}"#).is_err());
    assert!(serde_json::from_str::<Law>(r#"{"Exp":65.0}"#).is_err());
    assert!(serde_json::from_str::<Law>(r#"{"Logarithmic":0.0}"#).is_err());
}

fn assert_send_sync_copy<T: Send + Sync + Copy + 'static>() {}

/// A law and its parameters cross to an audio thread and into a shared cell.
#[test]
fn a_law_and_its_parameters_are_send_sync_and_copy() {
    assert_send_sync_copy::<Law>();
    assert_send_sync_copy::<Curvature>();
    assert_send_sync_copy::<Exponent>();
    assert_send_sync_copy::<Decades>();
}

/// `inverse_in(y)` is the least `t` with `g(t) >= y`: `g` reaches `y` there and is below it just
/// before. The ends are exact.
#[test]
fn inverse_is_the_first_progress_that_reaches_a_level() {
    for law in LAWS {
        assert_eq!(law.inverse_in(0.0_f64), 0.0, "{law:?}");
        assert_eq!(law.inverse_in(1.0_f64), 1.0, "{law:?}");
        assert_eq!(law.inverse_in(f64::NAN), 0.0, "{law:?}");
        for y in [1e-6, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0 - 1e-6] {
            let t = law.inverse_in(y);
            assert!(law.eval_in(t) >= y - 1e-9, "{law:?} {y}: {t}");
            assert!(law.eval_in(t - 1e-6) < y + 1e-9, "{law:?} {y}: {t}");
        }
    }
    // The closed forms, written out.
    let two = Law::PowerIn(Exponent::new(2.0).unwrap());
    assert_eq!(two.inverse_in(0.25_f64), 0.5);
    let exp = Law::Exp(Curvature::new(3.0).unwrap());
    let want = (0.5 * 3.0_f64.exp_m1()).ln_1p() / 3.0;
    assert!((exp.inverse_in(0.5_f64) - want).abs() < 1e-15);
}

/// A power too small for the float still pins both ends: `0^p = 0` and `1^p = 1` for every `p > 0`.
#[test]
fn an_exponent_too_small_for_the_float_keeps_the_ends() {
    let p = Exponent::new(1e-300).unwrap();
    for law in [Law::PowerIn(p), Law::PowerOut(p), Law::PowerInOut(p)] {
        assert_eq!(law.eval_in(0.0_f32), 0.0, "{law:?}");
        assert_eq!(law.eval_in(1.0_f32), 1.0, "{law:?}");
    }
}

/// `expm1(kt) / expm1(k)` tends to `t` as `k` goes to 0, down to the smallest curvature, where
/// `k t` is no longer representable; the inverse tends to `y`.
#[test]
fn the_smallest_curvature_reads_as_a_straight_line() {
    for k in [5e-324, -5e-324] {
        let law = Law::Exp(Curvature::new(k).unwrap());
        for t in [0.25, 0.5, 0.75] {
            assert_eq!(law.eval_in(t), t, "{k:e} {t}");
            assert_eq!(law.inverse_in(t), t, "{k:e} {t}");
        }
    }
}
