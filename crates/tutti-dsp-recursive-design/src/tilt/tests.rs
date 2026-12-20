use super::*;
use crate::testing::{db as gain_db, direct_response, magnitude, response};
use core::f64::consts::PI;
use num_complex::Complex64;
use tutti_dsp_lti::Lti;
use tutti_units::Tail;

const RATE: SampleRate = SampleRate::HZ_48000;

/// The squared analog tilt `(A^2 x^2 + 1) / (x^2 + A^2)` for `A = 10^(db / 40)`, at the frequency
/// ratio `x`, as a magnitude.
fn analog_tilt(db: f64, x: f64) -> f64 {
    let a2 = 10.0_f64.powf(db / 20.0);
    ((a2 * x * x + 1.0) / (x * x + a2)).sqrt()
}

/// The ratio the bilinear transform prewarped at `fc` gives frequency `f`.
fn warped(fc: f64, f: f64) -> f64 {
    (PI * f / RATE.get()).tan() / (PI * fc / RATE.get()).tan()
}

fn tilt(fc: f64, db: f64) -> Sos {
    Tilt::new(Db::new(db)).design(Hz::new(fc), RATE).unwrap()
}

/// The tilt is `-gain / 2` at DC and `+gain / 2` at Nyquist (the bilinear transform's image of 0 and
/// infinity) and 1 at the centre, to 1e-12.
#[test]
fn the_tilt_is_half_the_gain_down_at_dc_up_at_nyquist_and_unity_at_the_centre() {
    for fc in [30.0f64, 500.0, 4000.0, 15000.0, 23000.0] {
        for db in [-24.0f64, -6.0, 6.0, 24.0] {
            let sos = tilt(fc, db);
            let half = 10.0_f64.powf(db / 40.0);
            let tag = format!("fc {fc} gain {db}");
            assert!(
                (magnitude(&sos, 0.0) * half - 1.0).abs() < 1e-12,
                "{tag} DC"
            );
            assert!(
                (magnitude(&sos, RATE.get() / 2.0) / half - 1.0).abs() < 1e-12,
                "{tag} Nyquist"
            );
            assert!((magnitude(&sos, fc) - 1.0).abs() < 1e-12, "{tag} centre");
            assert!(
                (gain_db(&sos, 0.0) + db / 2.0).abs() < 1e-9,
                "{tag}: -gain / 2 dB at DC"
            );
        }
    }
}

/// At every frequency the tilt is the analog `(A^2 x^2 + 1) / (x^2 + A^2)` at the ratio `x = tan(pi f
/// / fs) / tan(pi fc / fs)` (the bilinear image), to 1e-12 relative.
#[test]
fn the_tilt_is_the_bilinear_image_of_the_analog_shelf() {
    for fc in [100.0f64, 1000.0, 8000.0, 20000.0] {
        for db in [-18.0f64, -6.0, 6.0, 18.0] {
            let sos = tilt(fc, db);
            for f in [
                20.0, 150.0, 700.0, 2000.0, 6000.0, 13000.0, 21000.0, 23900.0,
            ] {
                let want = analog_tilt(db, warped(fc, f));
                let got = magnitude(&sos, f);
                assert!(
                    (got - want).abs() < 1e-12 * want,
                    "fc {fc} gain {db} at {f}: {got} vs {want}"
                );
            }
        }
    }
}

/// The tilt is one first-order section with its pole inside the circle, in both forms with one
/// response, and a tilt of the opposite gain undoes it.
#[test]
fn the_tilt_is_one_stable_first_order_section_and_its_opposite_undoes_it() {
    for fc in [30.0f64, 1000.0, 23000.0] {
        for db in [-18.0f64, 18.0] {
            let sos = tilt(fc, db);
            let inverse = tilt(fc, -db);
            assert_eq!(sos.len(), 1);
            let b = sos.sections().next().unwrap();
            assert!(b.b2 == 0.0 && b.a2 == 0.0 && b.spectral_radius() < 1.0);
            assert!(sos.is_stable());
            for f in [1.0, 40.0, 900.0, 7000.0, 19000.0, 23900.0] {
                let product = response(&sos, f) * response(&inverse, f);
                assert!(
                    (product - Complex64::new(1.0, 0.0)).norm_sqr().sqrt() < 1e-12,
                    "fc {fc} gain {db} at {f}"
                );
                let (a, d) = (response(&sos, f), direct_response(&sos, f));
                assert!((a - d).norm_sqr().sqrt() < 1e-9, "forms at {f}: {a} {d}");
            }
        }
    }
}

/// A gain at the limit either way is a stable section, a gain past it or not a number is refused,
/// and so is a centre the rate cannot take.
#[test]
fn the_design_refuses_what_the_rate_or_the_range_cannot_take() {
    for db in [-MAX_GAIN.get(), MAX_GAIN.get()] {
        assert!(tilt(1000.0, db).is_stable());
    }
    for centre in [24000.0f64, 30000.0, 0.0, -10.0, f64::NAN] {
        let err = Tilt::new(Db::new(6.0)).design(Hz::new(centre), RATE);
        assert!(
            matches!(err, Err(DesignError::Cutoff { .. })),
            "tilt {centre}"
        );
    }
    for gain in [200.5f64, -250.0, f64::NAN, f64::INFINITY] {
        let err = Tilt::new(Db::new(gain)).design(Hz::new(1000.0), RATE);
        assert!(matches!(err, Err(DesignError::Gain(_))), "tilt {gain}");
    }
}

/// The tilt's tail covers its impulse response: the declared frames reach the last frame of the
/// `f64` impulse response at the floor of its peak, and not many more.
#[test]
fn the_tilt_tail_covers_the_impulse_response() {
    for fc in [30.0f64, 500.0, 4_000.0, 15_000.0, 23_000.0] {
        for db in [-24.0f64, -6.0, 6.0, 24.0] {
            let sos = tilt(fc, db);
            let Tail::Finite(declared) = sos.tail(Db::new(-60.0)) else {
                panic!("fc {fc} gain {db}");
            };
            let b = sos.sections().next().unwrap();
            let mut z = 0.0f64;
            let h: Vec<f64> = (0..declared.get() * 3 + 500)
                .map(|n| {
                    let x = if n == 0 { 1.0 } else { 0.0 };
                    let y = b.b0 * x + z;
                    z = b.b1 * x - b.a1 * y;
                    y
                })
                .collect();
            let peak = h.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let last = h.iter().rposition(|v| v.abs() >= 1e-3 * peak).unwrap() + 1;
            assert!(
                declared.get() >= last,
                "fc {fc} gain {db}: {} under {last}",
                declared.get()
            );
            assert!(
                declared.get() as f64 <= 1.3 * last as f64 + 8.0,
                "fc {fc} gain {db}: {} over {last}",
                declared.get()
            );
        }
    }
}

/// The getter returns what the constructor took.
#[test]
fn the_getter_returns_the_constructors_argument() {
    assert_eq!(Tilt::new(Db::new(-4.5)).gain(), Db::new(-4.5));
}

/// Inside the ranges the clamped tilt is the fallible one, bit for bit, over rates, the centre band
/// and gains to the largest; outside them it is the tilt at the nearest bound, never a section
/// swapped for the identity, and it is stable.
#[test]
fn a_clamped_tilt_is_the_tilt_inside_the_ranges_and_at_the_bound_outside_them() {
    for rate in [4_000.0, 48_000.0, 768_000.0] {
        let rate = SampleRate::new(rate).unwrap();
        let band = tutti_dsp_section::cutoff_range(rate);
        let (low, high) = (band.start().get(), band.end().get());
        let centres: Vec<Hz> = (0..=8)
            .map(|i| Hz::new(low * (high / low).powf(f64::from(i) / 8.0)))
            .collect();
        for &centre in &centres {
            for g in [-200.0, -60.0, -6.0, 0.0, 1e-3, 6.0, 60.0, 200.0] {
                let exact = Tilt::new(Db::new(g)).design(centre, rate).unwrap();
                let clamped = Tilt::new(Db::new(g)).design_clamped(centre, rate);
                assert_eq!(clamped, exact);
                assert!(clamped.is_stable());
                // A swapped-in identity is flat; the tilt is `-g / 2` dB at DC.
                assert!((gain_db(&clamped, 0.0) + g / 2.0).abs() < 1e-6 * g.abs().max(1.0));
            }
            for (asked, edge) in [
                (1e9, 200.0),
                (f64::INFINITY, 200.0),
                (-1e9, -200.0),
                (f64::NAN, 0.0),
            ] {
                assert_eq!(
                    Tilt::new(Db::new(asked)).design_clamped(centre, rate),
                    Tilt::new(Db::new(edge)).design(centre, rate).unwrap()
                );
            }
        }
        for (asked, edge) in [
            (0.0, *band.start()),
            (-4.0, *band.start()),
            (f64::NAN, *band.start()),
            (1e12, *band.end()),
        ] {
            let tilt = Tilt::new(Db::new(6.0));
            assert_eq!(
                tilt.design_clamped(Hz::new(asked), rate),
                tilt.design(edge, rate).unwrap()
            );
        }
    }
}
