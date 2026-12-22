use super::*;
use crate::testing::{gain_db, mapped, pass_end_db};
use core::f64::consts::PI;
use tutti_dsp_lti::Lti;

const RATE: SampleRate = SampleRate::HZ_48000;
const FC: f64 = 1_000.0;
const ORDERS: [u8; 8] = [1, 2, 3, 4, 5, 8, 11, 16];
const RESPONSES: [FilterType; 2] = [FilterType::LowPass, FilterType::HighPass];

fn order(n: u8) -> Order {
    Order::new(n).unwrap()
}

fn ripple(db: f64) -> PassbandRipple {
    PassbandRipple::new(Db::new(db)).unwrap()
}

fn attenuation(db: f64) -> StopbandAttenuation {
    StopbandAttenuation::new(Db::new(db)).unwrap()
}

/// The gain at the passband edge is `-ripple` dB, to 1e-9 dB, at every order, in both responses.
#[test]
fn chebyshev_i_gain_at_the_passband_edge_is_exactly_the_ripple() {
    for response in RESPONSES {
        for n in ORDERS {
            for r in [0.1, 1.0, 3.0, 20.0] {
                let sos = ChebyshevI::new(response, order(n), ripple(r))
                    .design(Hz::new(FC), RATE)
                    .unwrap();
                assert_eq!(sos.len(), order(n).sections());
                assert!(sos.spectral_radius().unwrap() < 1.0, "{response:?} {n} {r}");
                let got = gain_db(&sos, FC);
                assert!((got + r).abs() < 1e-9, "{response:?} {n} {r}: {got}");
            }
        }
    }
}

/// The Chebyshev polynomial of degree N is `+-1` at `w = cos(k pi / N)` (the gain is `-ripple` dB)
/// and `0` at `cos((2k - 1) pi / 2N)` (the gain is 0 dB): the passband's N extrema alternate
/// between the two. DC is 0 dB for an odd order and `-ripple` dB for an even one.
#[test]
fn chebyshev_i_passband_extrema_alternate_between_0_db_and_minus_ripple() {
    for response in RESPONSES {
        for n in ORDERS {
            let r = 1.5;
            let sos = ChebyshevI::new(response, order(n), ripple(r))
                .design(Hz::new(FC), RATE)
                .unwrap();
            let order = usize::from(n);
            for k in 0..=order / 2 {
                let omega = (PI * k as f64 / order as f64).cos();
                let got = gain_db(&sos, mapped(response, omega, FC, RATE));
                assert!((got + r).abs() < 1e-8, "min {response:?} {n} k {k}: {got}");
            }
            for k in 1..=order.div_ceil(2) {
                let omega = (PI * (2 * k - 1) as f64 / (2 * order) as f64).cos();
                let got = gain_db(&sos, mapped(response, omega, FC, RATE));
                assert!(got.abs() < 1e-8, "max {response:?} {n} k {k}: {got}");
            }
            let end = pass_end_db(&sos, response);
            let want = if order % 2 == 1 { 0.0 } else { -r };
            assert!((end - want).abs() < 1e-8, "{response:?} {n}: DC {end}");
        }
    }
}

/// The passband is equiripple of exactly the stated ripple: over a dense grid of it the gain never
/// rises above 0 dB nor falls under `-ripple` dB, and both are reached.
#[test]
fn chebyshev_i_passband_is_equiripple_of_the_stated_ripple() {
    for response in RESPONSES {
        for n in [2u8, 3, 6, 7, 12] {
            for r in [0.25, 1.0, 6.0] {
                let sos = ChebyshevI::new(response, order(n), ripple(r))
                    .design(Hz::new(FC), RATE)
                    .unwrap();
                let gains: Vec<f64> = (0..=4_000)
                    .map(|i| {
                        gain_db(
                            &sos,
                            mapped(response, f64::from(i) / 4_000.0, FC, RATE).max(1e-3),
                        )
                    })
                    .collect();
                let (top, bottom) = gains
                    .iter()
                    .fold((f64::MIN, f64::MAX), |(t, b), &g| (t.max(g), b.min(g)));
                assert!(top < 1e-9, "{response:?} {n} {r}: peaks at {top} dB");
                assert!(
                    bottom > -r - 1e-9,
                    "{response:?} {n} {r}: troughs at {bottom} dB"
                );
                assert!(
                    top > -1e-4 && bottom < -r + 1e-4,
                    "{response:?} {n} {r}: [{bottom}, {top}] misses the ripple"
                );
            }
        }
    }
}

/// The order that meets a specification is the textbook's `N = ceil(acosh(sqrt((10^(A/10) - 1) /
/// (10^(r/10) - 1))) / acosh(ws / wp))` (Smith, "Chebyshev Filters"): the design of that order is
/// at or under `-A` dB at the stopband edge `ws`, and the design of one order less is not.
#[test]
fn chebyshev_i_meets_a_specification_at_the_order_the_formula_gives() {
    let power = |db: f64| 10.0_f64.powf(db / 10.0) - 1.0;
    for (r, a, edge) in [
        (1.0, 40.0, 2.0),
        (0.5, 60.0, 1.6),
        (3.0, 50.0, 3.0),
        (0.1, 80.0, 1.3),
    ] {
        let n = (libm::acosh((power(a) / power(r)).sqrt()) / libm::acosh(edge)).ceil() as u8;
        let stop = mapped(FilterType::LowPass, edge, FC, RATE);
        let met = ChebyshevI::new(FilterType::LowPass, order(n), ripple(r))
            .design(Hz::new(FC), RATE)
            .unwrap();
        assert!(
            gain_db(&met, stop) <= -a + 1e-9,
            "order {n}: {} dB at the stopband edge",
            gain_db(&met, stop)
        );
        let short = ChebyshevI::new(FilterType::LowPass, order(n - 1), ripple(r))
            .design(Hz::new(FC), RATE)
            .unwrap();
        assert!(
            gain_db(&short, stop) > -a,
            "order {}: {} dB meets it",
            n - 1,
            gain_db(&short, stop)
        );
    }
}

/// The gain at the stopband edge is `-attenuation` dB and the stopband never rises above it; the
/// passband end is 0 dB.
#[test]
fn chebyshev_ii_gain_at_the_stopband_edge_is_exactly_the_attenuation() {
    for response in RESPONSES {
        for n in ORDERS {
            for a in [20.0, 40.0, 80.0, 150.0] {
                let sos = ChebyshevII::new(response, order(n), attenuation(a))
                    .design(Hz::new(FC), RATE)
                    .unwrap();
                assert_eq!(sos.len(), order(n).sections());
                assert!(sos.spectral_radius().unwrap() < 1.0, "{response:?} {n} {a}");
                // A gain of 150 dB down is a magnitude of 3e-8 found from terms of order 1: the
                // decibel figure is good to a part in 1e9 of the depth, not of 1 dB.
                let got = gain_db(&sos, FC);
                assert!(
                    (got + a).abs() < 1e-9 * a.max(10.0),
                    "{response:?} {n} {a}: {got}"
                );
                assert!(pass_end_db(&sos, response).abs() < 1e-9, "{response:?} {n}");
                for step in 0..200 {
                    let omega = 1.0 + 0.05 * f64::from(step);
                    let outside = gain_db(&sos, mapped(response, omega, FC, RATE));
                    assert!(
                        outside <= -a + 1e-9 * a.max(10.0),
                        "{response:?} {n} w {omega}: {outside}"
                    );
                }
            }
        }
    }
}

/// The stopband is equiripple of exactly the stated attenuation: `T_N(wc / w)` is `+-1` at `w = wc
/// / cos(k pi / N)`, `k = 0 ..`, so every one of the stopband's peaks (between its zeros) is `-A`
/// dB, and the nulls between them are at `wc / cos((2k - 1) pi / 2N)`.
#[test]
fn chebyshev_ii_stopband_is_equiripple_of_the_stated_attenuation() {
    for response in RESPONSES {
        for n in ORDERS {
            let a = 47.0;
            let sos = ChebyshevII::new(response, order(n), attenuation(a))
                .design(Hz::new(FC), RATE)
                .unwrap();
            let order = usize::from(n);
            // The peaks, `k = 0` the edge itself, up to the largest `k` with `cos(k pi / N) > 0`.
            for k in 0..=(order - 1) / 2 + usize::from(order % 2 == 0) {
                let cos = (PI * k as f64 / order as f64).cos();
                if cos <= 1e-6 {
                    continue;
                }
                let got = gain_db(&sos, mapped(response, 1.0 / cos, FC, RATE));
                assert!((got + a).abs() < 1e-7, "peak {response:?} {n} k {k}: {got}");
            }
            // The nulls, one for each pair of poles.
            for k in 1..=order / 2 {
                let omega = 1.0 / (PI * (2 * k - 1) as f64 / (2 * order) as f64).cos();
                let got = gain_db(&sos, mapped(response, omega, FC, RATE));
                assert!(got < -250.0, "{response:?} {n} k {k}: {got} dB");
            }
        }
    }
}

/// Every pole is inside the unit circle, for every order, at every rate up to 192 kHz and for
/// cutoffs from 1 Hz to a part in a million under Nyquist, at the ripple and attenuation that put
/// the poles nearest the circle (the largest ripple, the smallest attenuation, whose Q is highest),
/// in the state-variable form and, where the direct form can place them, in direct form.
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
                    let designs = [
                        ChebyshevI::new(response, order(n), ripple(20.0)).design(Hz::new(fc), rate),
                        ChebyshevI::new(response, order(n), ripple(1e-3)).design(Hz::new(fc), rate),
                        ChebyshevII::new(response, order(n), attenuation(1e-3))
                            .design(Hz::new(fc), rate),
                        ChebyshevII::new(response, order(n), attenuation(150.0))
                            .design(Hz::new(fc), rate),
                    ];
                    for design in designs {
                        let sos = design.unwrap();
                        assert_eq!(sos.len(), order(n).sections());
                        let radius = sos.spectral_radius().unwrap();
                        assert!(
                            radius < 1.0,
                            "{response:?} {n} at {fc} Hz, {rate:?}: radius {radius}"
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

/// The two forms of every section are one transfer function (the bilinear image of the stage, and
/// the stage as a state-variable filter, derived apart), for the zeros of a type II filter too.
#[test]
fn the_direct_and_state_variable_forms_have_one_response() {
    use crate::testing::{direct_response, log_grid, response};
    for rate in [crate::testing::RATES[1], crate::testing::RATES[4]] {
        for fc in [200.0, 3_000.0, 0.4 * rate.get()] {
            for n in [1u8, 2, 5, 8, 15, 16] {
                for kind in RESPONSES {
                    for sos in [
                        ChebyshevI::new(kind, order(n), ripple(2.0))
                            .design(Hz::new(fc), rate)
                            .unwrap(),
                        ChebyshevII::new(kind, order(n), attenuation(45.0))
                            .design(Hz::new(fc), rate)
                            .unwrap(),
                    ] {
                        for f in log_grid(60.0, 0.49 * rate.get(), 30) {
                            let (a, b) = (response(&sos, f), direct_response(&sos, f));
                            assert!(
                                (a - b).norm_sqr().sqrt() <= 1e-9 * (1.0 + a.norm_sqr().sqrt()),
                                "{kind:?} {n} at {fc} Hz, {f} Hz: {a} against {b}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The getters return what the constructors took.
#[test]
fn the_getters_return_the_constructors_arguments() {
    let ripple = PassbandRipple::new(Db::new(0.5)).unwrap();
    let one = ChebyshevI::new(FilterType::HighPass, order(7), ripple);
    assert_eq!(
        (one.filter_type(), one.order(), one.ripple()),
        (FilterType::HighPass, order(7), ripple)
    );
    let attenuation = StopbandAttenuation::new(Db::new(70.0)).unwrap();
    let two = ChebyshevII::new(FilterType::LowPass, order(4), attenuation);
    assert_eq!(
        (two.filter_type(), two.order(), two.attenuation()),
        (FilterType::LowPass, order(4), attenuation)
    );
}
