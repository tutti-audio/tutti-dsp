use tutti_units::Pan;

use super::*;

const POSITIONS: [f64; 9] = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0];

fn at(p: f64) -> Pan {
    Pan::new(p).unwrap()
}

/// The linear law is `((1 - p) / 2, (1 + p) / 2)`, and its gains sum to 1: constant amplitude.
#[test]
fn the_linear_law_is_its_formula_and_holds_the_amplitude_constant() {
    for p in POSITIONS {
        let (l, r) = pan_gains::<f64>(at(p), PanLaw::Linear);
        assert!((l - (1.0 - p) / 2.0).abs() < 1e-15 && (r - (1.0 + p) / 2.0).abs() < 1e-15);
        assert!((l + r - 1.0).abs() < 1e-15, "amplitude at {p}");
    }
    assert!(!PanLaw::Linear.is_constant_power());
}

/// The square-root law is `sqrt((1 -+ p) / 2)`, and its squares sum to 1: constant power.
#[test]
fn the_square_root_law_is_its_formula_and_holds_the_power_constant() {
    for p in POSITIONS {
        let (l, r) = pan_gains::<f64>(at(p), PanLaw::SquareRoot);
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
        let (l, r) = pan_gains::<f64>(at(p), PanLaw::Sine);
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
    for law in [PanLaw::Linear, PanLaw::SquareRoot, PanLaw::Sine] {
        assert_eq!(pan_gains::<f64>(Pan::LEFT, law), (1.0, 0.0), "{law:?}");
        assert_eq!(pan_gains::<f64>(Pan::RIGHT, law), (0.0, 1.0), "{law:?}");
        for p in POSITIONS {
            let (l, r) = pan_gains::<f64>(at(p), law);
            let (ml, mr) = pan_gains::<f64>(at(-p), law);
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
    let (l, r) = pan_gains::<f32>(at(0.5), PanLaw::SquareRoot);
    assert!((f64::from(l) - 0.25f64.sqrt()).abs() < 1e-7);
    assert!((f64::from(r) - 0.75f64.sqrt()).abs() < 1e-7);
}
