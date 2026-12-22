use super::*;
use crate::jacobi::{Modulus, cd, complete_k};
use crate::testing::{gain_db, mapped, pass_end_db};
use tutti_dsp_lti::Lti;
use tutti_units::Db;

const RATE: SampleRate = SampleRate::HZ_48000;
const FC: f64 = 1_000.0;
const ORDERS: [u8; 8] = [1, 2, 3, 4, 5, 8, 11, 16];
const RESPONSES: [FilterType; 2] = [FilterType::LowPass, FilterType::HighPass];

fn order(n: u8) -> Order {
    Order::new(n).unwrap()
}

fn tolerances(ripple_db: f64, attenuation_db: f64) -> EllipticTolerances {
    EllipticTolerances::new(
        PassbandRipple::new(Db::new(ripple_db)).unwrap(),
        StopbandAttenuation::new(Db::new(attenuation_db)).unwrap(),
    )
    .unwrap()
}

fn elliptic(filter_type: FilterType, n: u8, ripple: f64, attenuation: f64) -> Elliptic {
    Elliptic::new(filter_type, order(n), tolerances(ripple, attenuation)).unwrap()
}

/// The passband edge is `-ripple` dB, the stopband edge the design reports is `-attenuation` dB, and
/// every point past it is at or under it.
#[test]
fn elliptic_edges_are_the_ripple_and_the_attenuation() {
    for response in RESPONSES {
        for n in ORDERS {
            for (r, a) in [(0.5, 40.0), (1.0, 60.0), (0.1, 90.0)] {
                let design = elliptic(response, n, r, a);
                let sos = design.design(Hz::new(FC), RATE).unwrap();
                assert_eq!(sos.len(), order(n).sections());
                assert!(
                    sos.spectral_radius().unwrap() < 1.0,
                    "{response:?} {n} {r} {a}"
                );
                let passband = gain_db(&sos, FC);
                assert!((passband + r).abs() < 1e-8, "{response:?} {n}: {passband}");
                let edge = design.stopband_edge(Hz::new(FC), RATE).unwrap();
                let stopband = gain_db(&sos, edge.get());
                assert!(
                    (stopband + a).abs() < 1e-7,
                    "{response:?} {n} {r} {a}: {stopband}"
                );
                let omega = design.selectivity().get().recip();
                for step in 0..400 {
                    let outside = gain_db(
                        &sos,
                        mapped(response, omega * (1.0 + 0.05 * f64::from(step)), FC, RATE),
                    );
                    assert!(
                        outside <= -a + 1e-7,
                        "{response:?} {n} step {step}: {outside}"
                    );
                }
            }
        }
    }
}

/// The passband's maxima are 0 dB, at `cd((2j - 1) K / N, k)`; its minima `-ripple` dB, at `cd(2 j K
/// / N, k)`; nothing in it exceeds 0 dB. DC is 0 dB for an odd order and `-ripple` dB for an even
/// one.
#[test]
fn elliptic_passband_maximum_is_0_db_and_its_minima_are_the_ripple() {
    for response in RESPONSES {
        for n in ORDERS {
            let (r, a) = (0.8, 55.0);
            let design = elliptic(response, n, r, a);
            let sos = design.design(Hz::new(FC), RATE).unwrap();
            let m = Modulus::new(design.selectivity().get());
            let order = usize::from(n);
            for j in 1..=order.div_ceil(2) {
                let omega = cd((2 * j - 1) as f64 / order as f64 * complete_k(m), m);
                let got = gain_db(&sos, mapped(response, omega, FC, RATE));
                assert!(got.abs() < 1e-7, "max {response:?} {n} j {j}: {got}");
            }
            for j in 0..=order / 2 {
                let omega = cd(2.0 * j as f64 / order as f64 * complete_k(m), m);
                let got = gain_db(&sos, mapped(response, omega, FC, RATE));
                assert!((got + r).abs() < 1e-7, "min {response:?} {n} j {j}: {got}");
            }
            for step in 0..=500 {
                let got = gain_db(
                    &sos,
                    mapped(response, f64::from(step) / 500.0, FC, RATE).max(1e-3),
                );
                assert!(
                    got < 1e-7 && got > -r - 1e-7,
                    "{response:?} {n} {step}: {got}"
                );
            }
            let end = pass_end_db(&sos, response);
            let want = if order % 2 == 1 { 0.0 } else { -r };
            assert!((end - want).abs() < 1e-7, "{response:?} {n}: DC {end}");
        }
    }
}

/// The zeros are at `1 / (k cd((2i - 1) K / N, k))` times the passband edge: nulls.
#[test]
fn elliptic_zeros_are_at_the_mapped_cd_frequencies() {
    for response in RESPONSES {
        for n in ORDERS {
            let design = elliptic(response, n, 1.0, 60.0);
            let sos = design.design(Hz::new(FC), RATE).unwrap();
            let m = Modulus::new(design.selectivity().get());
            let order = usize::from(n);
            for i in 1..=order / 2 {
                let zeta = cd((2 * i - 1) as f64 / order as f64 * complete_k(m), m);
                let got = gain_db(&sos, mapped(response, 1.0 / (m.k() * zeta), FC, RATE));
                assert!(got < -250.0, "{response:?} {n} i {i}: {got} dB");
            }
        }
    }
}

/// The degree equation `N = K(k) K'(k1) / (K'(k) K(k1))` holds for the selectivity of every order,
/// with the complete integrals from the mean (independent of the theta series the modulus came
/// from).
#[test]
fn elliptic_selectivity_solves_the_degree_equation() {
    for n in ORDERS {
        for (r, a) in [(0.5, 40.0), (1.0, 60.0), (0.1, 90.0), (3.0, 40.0)] {
            let design = elliptic(FilterType::LowPass, n, r, a);
            let m = Modulus::new(design.selectivity().get());
            let eps = |db: f64| (10.0_f64.powf(db / 10.0) - 1.0).sqrt();
            let k1 = Modulus::new(eps(r) / eps(a));
            let got = complete_k(m) * complete_k(k1.complement())
                / (complete_k(m.complement()) * complete_k(k1));
            assert!(
                (got - f64::from(n)).abs() < 1e-9 * f64::from(n),
                "{n} {r} {a}: {got}"
            );
        }
    }
}

/// The order that meets a specification is the degree equation's, rounded up (Smith, "Elliptic
/// Filters"): for a passband edge `wp`, a stopband edge `ws` (`k = wp / ws`), a ripple and an
/// attenuation, the design of order `ceil(K(k) K'(k1) / (K'(k) K(k1)))` is at or under `-A` dB at
/// `ws` and the passband's ripple is the stated one, and the design of one order less is not under
/// `-A` there.
#[test]
fn elliptic_meets_a_specification_at_the_order_the_degree_equation_gives() {
    let eps = |db: f64| (10.0_f64.powf(db / 10.0) - 1.0).sqrt();
    for (r, a, edge) in [
        (1.0, 40.0, 1.5),
        (0.5, 60.0, 1.25),
        (0.1, 70.0, 2.0),
        (2.0, 50.0, 1.15),
    ] {
        let k = Modulus::new(1.0 / edge);
        let k1 = Modulus::new(eps(r) / eps(a));
        let n = (complete_k(k) * complete_k(k1.complement())
            / (complete_k(k.complement()) * complete_k(k1)))
        .ceil() as u8;
        let stop = mapped(FilterType::LowPass, edge, FC, RATE);
        let met = elliptic(FilterType::LowPass, n, r, a)
            .design(Hz::new(FC), RATE)
            .unwrap();
        // Everything past the stopband edge is at or under `-A`, and the passband holds its ripple.
        for step in 0..100 {
            let f = mapped(
                FilterType::LowPass,
                edge * (1.0 + 0.04 * f64::from(step)),
                FC,
                RATE,
            );
            assert!(
                gain_db(&met, f) <= -a + 1e-7,
                "order {n} at step {step}: {}",
                gain_db(&met, f)
            );
        }
        assert!(gain_db(&met, stop) <= -a + 1e-7);
        assert!((gain_db(&met, FC) + r).abs() < 1e-8);
        let short = elliptic(FilterType::LowPass, n - 1, r, a)
            .design(Hz::new(FC), RATE)
            .unwrap();
        let worst = (0..100)
            .map(|step| {
                gain_db(
                    &short,
                    mapped(
                        FilterType::LowPass,
                        edge * (1.0 + 0.04 * f64::from(step)),
                        FC,
                        RATE,
                    ),
                )
            })
            .fold(f64::MIN, f64::max);
        assert!(
            worst > -a,
            "order {}: {worst} dB already meets the stopband",
            n - 1
        );
    }
}

/// A larger order is steeper: the stopband edge moves in toward the passband edge.
#[test]
fn elliptic_stopband_edge_narrows_with_the_order() {
    let edge = |n| {
        elliptic(FilterType::LowPass, n, 1.0, 60.0)
            .stopband_edge(Hz::new(FC), RATE)
            .unwrap()
            .get()
    };
    assert!(edge(3) > edge(5) && edge(5) > edge(8) && edge(8) > FC);
}

/// A cutoff outside `(0, Nyquist)` is refused by the design and by the stopband edge, and a
/// tolerance whose attenuation is not above its ripple is not one.
#[test]
fn bad_settings_are_refused_by_name() {
    for cutoff in [0.0, -1.0, 24_000.0, 30_000.0, f64::NAN] {
        let design = elliptic(FilterType::LowPass, 4, 1.0, 40.0);
        let hz = Hz::new(cutoff);
        assert!(matches!(
            design.design(hz, RATE),
            Err(DesignError::Cutoff { .. })
        ));
        assert!(matches!(
            design.stopband_edge(hz, RATE),
            Err(DesignError::Cutoff { .. })
        ));
    }
    for (r, a) in [(1.0, 1.0), (2.0, 1.0)] {
        assert_eq!(
            EllipticTolerances::new(
                PassbandRipple::new(Db::new(r)).unwrap(),
                StopbandAttenuation::new(Db::new(a)).unwrap()
            ),
            Err(DesignError::Tolerances {
                ripple: Db::new(r),
                attenuation: Db::new(a)
            })
        );
    }
}

/// Every pole is inside the unit circle for every order, at every rate up to 192 kHz and for
/// cutoffs from 1 Hz to a part in a million under Nyquist, at the tolerances that put the poles
/// nearest the circle (a narrow transition: little ripple, much attenuation, and the reverse).
#[test]
fn every_pole_is_inside_the_unit_circle() {
    for rate in crate::testing::RATES {
        let nyquist = rate.get() / 2.0;
        for fc in [
            1.0,
            10.0,
            100.0,
            0.25 * nyquist,
            0.9 * nyquist,
            0.999 * nyquist,
            nyquist * (1.0 - 1e-6),
        ] {
            for n in 1..=16u8 {
                for response in RESPONSES {
                    for (r, a) in [(1e-3, 150.0), (20.0, 20.5), (0.1, 60.0), (3.0, 150.0)] {
                        // A transition too narrow for `f64` is not a design: skipped, and pinned by
                        // its own test.
                        let Ok(design) = Elliptic::new(response, order(n), tolerances(r, a)) else {
                            continue;
                        };
                        let sos = design.design(Hz::new(fc), rate).unwrap();
                        assert_eq!(sos.len(), order(n).sections());
                        let radius = sos.spectral_radius().unwrap();
                        assert!(
                            radius < 1.0,
                            "{response:?} {n} at {fc} Hz, {rate:?}, ({r}, {a}): radius {radius}"
                        );
                        if fc >= 100.0 {
                            let direct = sos
                                .sections()
                                .map(|s| s.spectral_radius())
                                .fold(0.0, f64::max);
                            assert!(
                                direct < 1.0,
                                "direct form {response:?} {n} at {fc} Hz: {direct}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The two forms of every section are one transfer function, derived apart, at a cutoff far below
/// the rate too, where the direct form's response is the poorly conditioned one.
#[test]
fn the_direct_and_state_variable_forms_have_one_response() {
    use crate::testing::{direct_response, log_grid, response};
    for rate in [crate::testing::RATES[1], crate::testing::RATES[4]] {
        for fc in [200.0, 3_000.0, 0.4 * rate.get()] {
            for n in [1u8, 2, 5, 8, 15, 16] {
                for kind in RESPONSES {
                    let sos = elliptic(kind, n, 0.5, 70.0)
                        .design(Hz::new(fc), rate)
                        .unwrap();
                    for f in log_grid(60.0, 0.49 * rate.get(), 30) {
                        let (a, b) = (response(&sos, f), direct_response(&sos, f));
                        assert!(
                            (a - b).norm_sqr().sqrt() <= 1e-8 * (1.0 + a.norm_sqr().sqrt()),
                            "{kind:?} {n} at {fc} Hz, {f} Hz: {a} against {b}"
                        );
                    }
                }
            }
        }
    }
}

/// A transition narrower than `f64` can place is not a design: `new` refuses it, at the orders and
/// tolerances where the selectivity reaches 1 (a 16th-order filter whose attenuation is half a
/// decibel over a 20 dB ripple), and takes every specification whose figures the tests above pin.
/// The refusal is where the design stops being accurate: every accepted one has its edges at the
/// stated gains to 1e-4 dB, and its poles inside the circle.
#[test]
fn a_transition_too_narrow_to_place_is_refused() {
    for (filter_type, n, ripple, attenuation) in [
        (FilterType::LowPass, 16, 20.0, 20.5),
        (FilterType::HighPass, 15, 1.0, 3.0),
        (FilterType::LowPass, 16, 0.1, 0.5),
    ] {
        let refused = Elliptic::new(filter_type, order(n), tolerances(ripple, attenuation));
        assert!(
            matches!(refused, Err(DesignError::Selectivity { selectivity, max })
                if max == Elliptic::MAX_SELECTIVITY && selectivity >= max),
            "{n} {ripple} {attenuation}: {refused:?}"
        );
    }
    for n in 1..=16u8 {
        for r in [1e-3, 0.01, 0.1, 1.0, 3.0, 10.0, 20.0] {
            for a in [0.5, 1.0, 3.0, 10.0, 20.5, 25.0, 40.0, 60.0, 90.0, 150.0] {
                let (Some(ripple), Some(attenuation)) = (
                    PassbandRipple::new(Db::new(r)),
                    StopbandAttenuation::new(Db::new(a)),
                ) else {
                    continue;
                };
                let Ok(t) = EllipticTolerances::new(ripple, attenuation) else {
                    continue;
                };
                let Ok(design) = Elliptic::new(FilterType::LowPass, order(n), t) else {
                    continue;
                };
                let sos = design.design(Hz::new(FC), RATE).unwrap();
                let edge = design.stopband_edge(Hz::new(FC), RATE).unwrap();
                assert!(
                    (gain_db(&sos, FC) + r).abs() < 1e-4,
                    "{n} {r} {a}: passband edge"
                );
                assert!(
                    (gain_db(&sos, edge.get()) + a).abs() < 1e-4,
                    "{n} {r} {a}: stopband edge"
                );
                assert!(sos.spectral_radius().unwrap() < 1.0, "{n} {r} {a}");
            }
        }
    }
}

/// The getters return what the constructor took.
#[test]
fn the_getters_return_the_constructors_arguments() {
    let t = tolerances(0.5, 60.0);
    let design = Elliptic::new(FilterType::HighPass, order(6), t).unwrap();
    assert_eq!(
        (design.filter_type(), design.order(), design.tolerances()),
        (FilterType::HighPass, order(6), t)
    );
}
