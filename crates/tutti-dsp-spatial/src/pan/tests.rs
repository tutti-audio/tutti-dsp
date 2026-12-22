use tutti_units::{Pan, Real};

use super::*;

const POSITIONS: [f64; 9] = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0];

fn pan_at(p: f64) -> Pan {
    Pan::new(p).unwrap()
}

/// The linear law is `((1 - p) / 2, (1 + p) / 2)`, and its gains sum to 1: constant amplitude.
#[test]
fn the_linear_law_is_its_formula_and_holds_the_amplitude_constant() {
    for p in POSITIONS {
        let (l, r) = pan_gains::<f64>(pan_at(p), PanLaw::Linear);
        assert!((l - (1.0 - p) / 2.0).abs() < 1e-15 && (r - (1.0 + p) / 2.0).abs() < 1e-15);
        assert!((l + r - 1.0).abs() < 1e-15, "amplitude at {p}");
    }
    assert!(!PanLaw::Linear.is_constant_power());
}

/// The square-root law is `sqrt((1 -+ p) / 2)`, and its squares sum to 1: constant power.
#[test]
fn the_square_root_law_is_its_formula_and_holds_the_power_constant() {
    for p in POSITIONS {
        let (l, r) = pan_gains::<f64>(pan_at(p), PanLaw::SquareRoot);
        assert!((l - ((1.0 - p) / 2.0).sqrt()).abs() < 1e-15);
        assert!((r - ((1.0 + p) / 2.0).sqrt()).abs() < 1e-15);
        assert!((l * l + r * r - 1.0).abs() < 1e-15, "power at {p}");
    }
    assert!(PanLaw::SquareRoot.is_constant_power());
}

/// RP-036: `left = cos(pi/4 (1 + p))`... the quarter turn runs from 0 at the left to pi/2 at the
/// right, so the left gain is the cosine and the right the sine of `pi (1 + p) / 4`.
#[test]
fn the_sine_law_is_the_quarter_turn_and_holds_the_power_constant() {
    for p in POSITIONS {
        let (l, r) = pan_gains::<f64>(pan_at(p), PanLaw::Sine);
        let angle = core::f64::consts::PI * (1.0 + p) / 4.0;
        assert!((l - angle.cos()).abs() < 1e-15 && (r - angle.sin()).abs() < 1e-15);
        assert!((l * l + r * r - 1.0).abs() < 1e-15, "power at {p}");
    }
    assert!(PanLaw::Sine.is_constant_power());
}

/// The centre is 6 dB down on each side under a constant-amplitude law and 3 dB down under a
/// constant-power one.
#[test]
fn the_centre_is_six_decibels_down_under_the_amplitude_law_and_three_under_the_power_laws() {
    let level = |law| 20.0 * pan_gains::<f64>(Pan::default(), law).0.log10();
    assert!((level(PanLaw::Linear) + 6.0206).abs() < 1e-3);
    assert!((level(PanLaw::SquareRoot) + 3.0103).abs() < 1e-3);
    assert!((level(PanLaw::Sine) + 3.0103).abs() < 1e-3);
}

/// Every law puts the whole source on the speaker at an end, exactly, and mirrors about the centre.
#[test]
fn the_ends_are_exact_and_the_laws_mirror() {
    for law in [
        PanLaw::Linear,
        PanLaw::SquareRoot,
        PanLaw::Sine,
        PanLaw::Compromise,
    ] {
        assert_eq!(pan_gains::<f64>(Pan::LEFT, law), (1.0, 0.0), "{law:?}");
        assert_eq!(pan_gains::<f64>(Pan::RIGHT, law), (0.0, 1.0), "{law:?}");
        for p in POSITIONS {
            let (l, r) = pan_gains::<f64>(pan_at(p), law);
            let (ml, mr) = pan_gains::<f64>(pan_at(-p), law);
            assert!(
                (l - mr).abs() < 1e-15 && (r - ml).abs() < 1e-15,
                "{law:?} at {p}"
            );
        }
    }
}

/// The `f32` gains are the formula at `f32`'s width.
#[test]
fn the_gains_follow_the_width_of_the_signal() {
    let (l, r) = pan_gains::<f32>(pan_at(0.5), PanLaw::SquareRoot);
    assert!((f64::from(l) - 0.25f64.sqrt()).abs() < 1e-7);
    assert!((f64::from(r) - 0.75f64.sqrt()).abs() < 1e-7);
}

/// The balance law `left = min(1, 1 - b)`, `right = min(1, 1 + b)`: unity on both sides at the
/// centre, the far side falling linearly to silence at either end, a balance past an end read as
/// that end, and a NaN as unity on both sides. The points are dyadic, so the figures are exact at
/// both widths.
fn the_balance_law<F: Real>() {
    let points = [
        (-f64::INFINITY, (1.0, 0.0)),
        (-2.0, (1.0, 0.0)),
        (-1.0, (1.0, 0.0)),
        (-0.75, (1.0, 0.25)),
        (-0.5, (1.0, 0.5)),
        (0.0, (1.0, 1.0)),
        (0.25, (0.75, 1.0)),
        (0.5, (0.5, 1.0)),
        (1.0, (0.0, 1.0)),
        (1.5, (0.0, 1.0)),
        (f64::INFINITY, (0.0, 1.0)),
        (f64::NAN, (1.0, 1.0)),
    ];
    for (b, (left, right)) in points {
        let (l, r) = balance_gains_in(F::from_design(b));
        assert_eq!((l.into(), r.into()), (left, right), "{b}");
    }
}

#[test]
fn the_balance_law_holds_at_f32_and_f64() {
    the_balance_law::<f32>();
    the_balance_law::<f64>();
}

/// The balance is not a pan: it never raises a side over unity, and leaves the near side whole
/// where a pan law drops it, so at the centre both sides are 0 dB and not -3 or -6.
#[test]
fn a_balance_keeps_the_near_side_at_unity() {
    for b in POSITIONS {
        let (l, r) = balance_gains_in(b);
        assert!(l <= 1.0 && r <= 1.0, "{b}");
        assert_eq!(l.max(r), 1.0, "{b}");
        // It mirrors about the centre.
        let (ml, mr) = balance_gains_in(-b);
        assert_eq!((l, r), (mr, ml), "{b}");
    }
}

/// The compromise law is the geometric mean of the sine and linear laws, `sqrt(sine * linear)` on
/// each side, and it holds neither the power nor the amplitude constant.
#[test]
fn the_compromise_law_is_the_geometric_mean_of_sine_and_linear() {
    for p in POSITIONS {
        let (l, r) = pan_gains::<f64>(pan_at(p), PanLaw::Compromise);
        let angle = core::f64::consts::PI * (1.0 + p) / 4.0;
        assert!(
            (l - (angle.cos() * (1.0 - p) / 2.0).sqrt()).abs() < 1e-15,
            "{p}"
        );
        assert!(
            (r - (angle.sin() * (1.0 + p) / 2.0).sqrt()).abs() < 1e-15,
            "{p}"
        );
    }
    assert!(!PanLaw::Compromise.is_constant_power());
    // Inside the ends the power is under 1 and over the linear law's, and the sum of the gains is
    // over the linear law's and under the sine law's.
    for p in &POSITIONS[1..8] {
        let (l, r) = pan_gains::<f64>(pan_at(*p), PanLaw::Compromise);
        let (sl, sr) = pan_gains::<f64>(pan_at(*p), PanLaw::Sine);
        let (ll, lr) = pan_gains::<f64>(pan_at(*p), PanLaw::Linear);
        let power = l * l + r * r;
        assert!(power < 1.0 && power > ll * ll + lr * lr, "power at {p}");
        assert!(l + r > ll + lr && l + r < sl + sr, "sum at {p}");
    }
}

/// The centre is 4.5 dB down on each side (`2^(-3/4)`, 4.515 dB: half way in decibels between the
/// power laws' 3.01 and the linear law's 6.02), and the ends are exact.
#[test]
fn the_compromise_law_puts_the_centre_four_and_a_half_decibels_down() {
    let (l, r) = pan_gains::<f64>(Pan::default(), PanLaw::Compromise);
    assert!((l - 2f64.powf(-0.75)).abs() < 1e-15 && l == r);
    let db = 20.0 * l.log10();
    assert!((db + 4.5).abs() < 0.02, "{db}");
    // Half way between the two others, in decibels.
    let level = |law| 20.0 * pan_gains::<f64>(Pan::default(), law).0.log10();
    assert!((db - (level(PanLaw::Sine) + level(PanLaw::Linear)) / 2.0).abs() < 1e-12);
    assert_eq!(pan_gains::<f64>(Pan::LEFT, PanLaw::Compromise), (1.0, 0.0));
    assert_eq!(pan_gains::<f64>(Pan::RIGHT, PanLaw::Compromise), (0.0, 1.0));
}
