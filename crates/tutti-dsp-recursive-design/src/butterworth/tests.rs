use super::*;
use crate::testing::{RATES, direct_response, gain_db, log_grid, magnitude, response};
use crate::{MAX_SECTIONS, Order};
use tutti_dsp_lti::Lti;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

fn order(n: u8) -> Order {
    Order::new(n).unwrap()
}

/// The Linkwitz-Riley order that squares a Butterworth filter of order `half`: `2 * half`.
fn lr_order(half: u8) -> LinkwitzRileyOrder {
    LinkwitzRileyOrder::new(2 * half).unwrap()
}

fn butterworth(filter_type: FilterType, n: u8, fc: f64, rate: SampleRate) -> Sos {
    Butterworth::new(filter_type, order(n))
        .design(Hz::new(fc), rate)
        .unwrap()
}

/// `tan(w / 2) / g` for the cutoff `fc`: the frequency `f` in units of the prewarped cutoff.
fn x(f: f64, fc: f64, rate: SampleRate) -> f64 {
    let t = |f: f64| (core::f64::consts::PI * f / rate.get()).tan();
    t(f) / t(fc)
}

/// The analog Butterworth magnitude at the bilinear image of `f` (Smith, "Butterworth Lowpass
/// Filter Design"): `1 / sqrt(1 + x^2N)` for a lowpass and `1 / sqrt(1 + x^-2N)` for a highpass.
fn analytic(filter_type: FilterType, n: u8, fc: f64, f: f64, rate: SampleRate) -> f64 {
    let x = x(f, fc, rate);
    let power = match filter_type {
        FilterType::LowPass => x.powf(2.0 * f64::from(n)),
        FilterType::HighPass => x.powf(-2.0 * f64::from(n)),
    };
    1.0 / (1.0 + power).sqrt()
}

/// Every design answers `1 / sqrt(1 + x^2N)` at the prewarped frequency, to 1e-8 of the figure (a
/// part in 1e8 of the gain at the ends of the stopband), for both responses, at orders 1 to 16,
/// at four cutoffs and at three rates.
#[test]
fn the_butterworth_magnitude_is_the_analog_one_at_the_prewarped_frequency() {
    for rate in [RATES[1], RATES[2], RATES[4]] {
        for fc in [80.0, 1_000.0, 7_000.0, 0.45 * rate.get()] {
            for n in 1..=16 {
                for response_kind in [FilterType::LowPass, FilterType::HighPass] {
                    let sos = butterworth(response_kind, n, fc, rate);
                    for f in log_grid(30.0, 0.495 * rate.get(), 40) {
                        let want = analytic(response_kind, n, fc, f, rate);
                        let got = magnitude(&sos, f);
                        assert!(
                            (got - want).abs() <= 1e-8 * want.max(1e-6) + 1e-12,
                            "{response_kind:?} order {n} at {fc} Hz, {f} Hz, {rate:?}: {got} against {want}"
                        );
                    }
                }
            }
        }
    }
}

/// The gain at the cutoff is `-3.0103 dB` (half the power, `10 log10 (1 / 2)`) at every order,
/// both responses, every rate: the prewarp puts the analog edge exactly on the cutoff.
#[test]
fn the_gain_at_the_cutoff_is_minus_3_0103_db() {
    let half_power = 10.0 * 0.5_f64.log10();
    assert!((half_power + 3.0103).abs() < 1e-4);
    for rate in RATES {
        for fc in [40.0, 1_000.0, 0.4 * rate.get(), 0.49 * rate.get()] {
            for n in 1..=16 {
                for response_kind in [FilterType::LowPass, FilterType::HighPass] {
                    let sos = butterworth(response_kind, n, fc, rate);
                    let got = gain_db(&sos, fc);
                    assert!(
                        (got - half_power).abs() < 1e-9,
                        "{response_kind:?} order {n} at {fc} Hz, {rate:?}: {got} dB"
                    );
                }
            }
        }
    }
}

/// The passband is maximally flat (Smith, "Butterworth Lowpass Filter Design"): the first `2N - 1`
/// derivatives of `|H|^2` at DC are zero, so `1 - |H|^2` is `x^2N` to leading order and doubling
/// `x` multiplies it by `2^2N`. At the highpass's Nyquist the same holds in `1 / x`.
#[test]
fn the_passband_is_maximally_flat() {
    let rate = SampleRate::HZ_96000;
    let fc = 10_000.0;
    let t = |f: f64| (core::f64::consts::PI * f / rate.get()).tan();
    for n in 1..=4u8 {
        // `1 - |H|^2 = x^2N / (1 + x^2N)`: the ratio at `x = 0.1` and `x = 0.05` is `2^2N` times the
        // ratio of the two denominators.
        let power = |x: f64| x.powf(2.0 * f64::from(n));
        let want = 2.0_f64.powf(2.0 * f64::from(n)) * (1.0 + power(0.05)) / (1.0 + power(0.1));
        // Lowpass at DC: `x` is 0.05 and 0.1; highpass at Nyquist: `1 / x` is 0.05 and 0.1.
        let lowpass = butterworth(FilterType::LowPass, n, fc, rate);
        let highpass = butterworth(FilterType::HighPass, n, fc, rate);
        let at_x = |x: f64| (x * t(fc)).atan() * rate.get() / core::f64::consts::PI;
        let at_inverse = |u: f64| (t(fc) / u).atan() * rate.get() / core::f64::consts::PI;
        let loss = |sos: &Sos, f: f64| 1.0 - magnitude(sos, f).powi(2);
        let low = loss(&lowpass, at_x(0.1)) / loss(&lowpass, at_x(0.05));
        let high = loss(&highpass, at_inverse(0.1)) / loss(&highpass, at_inverse(0.05));
        assert!(
            (low / want - 1.0).abs() < 1e-3,
            "lowpass order {n}: {low} against {want}"
        );
        assert!(
            (high / want - 1.0).abs() < 1e-3,
            "highpass order {n}: {high} against {want}"
        );
        // The loss is under `x^2N`, the next power's coefficient being 1: nothing of a lower power.
        let first = 1.0 - magnitude(&lowpass, at_x(0.05)).powi(2);
        assert!(first < 1.0001 * power(0.05), "order {n}: {first}");
    }
}

/// Far into the stopband the slope is `-20 N dB` a decade: from 1 kHz to 10 kHz, a decade of the
/// prewarped frequency at a 10 Hz cutoff, a lowpass of order `N` loses `20 N` dB. A highpass is
/// the mirror: a decade down from 1 Hz to 0.1 Hz (below the 10 kHz cutoff) loses the same.
#[test]
fn the_stopband_falls_20_n_db_a_decade() {
    let rate = SampleRate::HZ_192000;
    for n in 1..=16u8 {
        let lowpass = butterworth(FilterType::LowPass, n, 10.0, rate);
        let slope = gain_db(&lowpass, 10_000.0) - gain_db(&lowpass, 1_000.0);
        // The analog decade is in `tan`, which is a decade to 1 part in 1e-3 at these frequencies.
        let decade = x(10_000.0, 10.0, rate) / x(1_000.0, 10.0, rate);
        let want = -20.0 * f64::from(n) * decade.log10();
        assert!(
            (slope - want).abs() < 1e-3,
            "lowpass order {n}: {slope} against {want}"
        );
        let highpass = butterworth(FilterType::HighPass, n, 10_000.0, rate);
        let slope = gain_db(&highpass, 1.0) - gain_db(&highpass, 10.0);
        assert!(
            (slope + 20.0 * f64::from(n)).abs() < 0.01 * f64::from(n),
            "highpass order {n}: {slope}"
        );
    }
}

/// The poles of every section are the analog prototype's, `exp(j pi (2m + N + 1) / 2N)` on the unit
/// circle, scaled by the prewarped cutoff (`g p` lowpass, `g / p` highpass) and taken through
/// `z = (1 + s) / (1 - s)` (Smith, "Bilinear Transformation").
#[test]
fn the_section_poles_are_the_bilinear_image_of_the_prototype_poles() {
    let rate = SampleRate::HZ_48000;
    let fc = 3_000.0;
    let g = (core::f64::consts::PI * fc / rate.get()).tan();
    for n in 1..=16u8 {
        for response_kind in [FilterType::LowPass, FilterType::HighPass] {
            let sos = butterworth(response_kind, n, fc, rate);
            let mut got: Vec<Complex64> = sos
                .sections()
                .flat_map(|section| section.poles())
                .filter(|p| p.norm_sqr() > 0.0)
                .collect();
            // A first-order section has a second pole at the origin, which is dropped; the others
            // are conjugate pairs.
            let want: Vec<Complex64> = (0..n)
                .map(|m| {
                    let angle = core::f64::consts::PI * f64::from(2 * m + n + 1) / f64::from(2 * n);
                    let p = Complex64::new(angle.cos(), angle.sin());
                    let s = match response_kind {
                        FilterType::LowPass => p * g,
                        FilterType::HighPass => Complex64::new(g, 0.0) / p,
                    };
                    (1.0 + s) / (1.0 - s)
                })
                .collect();
            assert_eq!(got.len(), want.len(), "order {n}");
            // Each prototype pole has a pole of the design within rounding, each used once.
            for q in &want {
                let nearest = (0..got.len())
                    .min_by(|&a, &b| (got[a] - q).norm_sqr().total_cmp(&(got[b] - q).norm_sqr()))
                    .unwrap();
                let p = got.swap_remove(nearest);
                assert!(
                    (p - q).norm_sqr().sqrt() < 1e-12,
                    "{response_kind:?} order {n}: {p} against {q}"
                );
            }
        }
    }
}

/// A design makes `ceil(N / 2)` sections, and a Linkwitz-Riley filter of order `2N` twice that,
/// within the room a cascade has.
#[test]
fn a_design_makes_a_section_for_each_pair_of_poles() {
    let rate = SampleRate::HZ_48000;
    for n in 1..=16u8 {
        let b = butterworth(FilterType::LowPass, n, 1_000.0, rate);
        assert_eq!(b.len(), order(n).sections(), "Butterworth {n}");
        let lr = LinkwitzRiley::new(FilterType::HighPass, lr_order(n))
            .design(Hz::new(1_000.0), rate)
            .unwrap();
        assert_eq!(lr.len(), 2 * order(n).sections(), "Linkwitz-Riley {n}");
        assert!(lr.len() <= MAX_SECTIONS);
    }
}

/// A Linkwitz-Riley filter of order `2N` is the Butterworth magnitude squared (`-6.02 dB` at the
/// cutoff, exactly `1 / 2`), and its sections are the Butterworth ones twice.
#[test]
fn linkwitz_riley_is_butterworth_squared() {
    let rate = SampleRate::HZ_96000;
    let fc = 2_500.0;
    for n in 1..=8u8 {
        for response_kind in [FilterType::LowPass, FilterType::HighPass] {
            let lr = LinkwitzRiley::new(response_kind, lr_order(n))
                .design(Hz::new(fc), rate)
                .unwrap();
            let b = butterworth(response_kind, n, fc, rate);
            assert_eq!(lr.len(), 2 * b.len());
            for (i, section) in lr.sections().enumerate() {
                assert_eq!(section, b.sections().nth(i / 2).unwrap(), "section {i}");
            }
            assert!(
                (magnitude(&lr, fc) - 0.5).abs() < 1e-12,
                "order {n}: -6.02 dB at the cutoff"
            );
            assert!((gain_db(&lr, fc) + 6.0206).abs() < 1e-3);
            for f in log_grid(50.0, 40_000.0, 25) {
                let want = analytic(response_kind, n, fc, f, rate).powi(2);
                assert!(
                    (magnitude(&lr, f) - want).abs() < 1e-8 * want.max(1e-6) + 1e-12,
                    "{f} Hz"
                );
            }
        }
    }
}

/// A Linkwitz-Riley lowpass and highpass of order `2N` (Butterworth order `N`) have unit magnitude summed when
/// `N` is even (they are in phase at every frequency), and their difference does when `N` is odd
/// (in antiphase); the sum or difference is the allpass of the Butterworth filter squared.
#[test]
fn the_linkwitz_riley_pair_sums_to_an_allpass() {
    let rate = SampleRate::HZ_48000;
    for fc in [60.0, 700.0, 5_000.0, 15_000.0] {
        for n in 1..=8u8 {
            let low = LinkwitzRiley::new(FilterType::LowPass, lr_order(n))
                .design(Hz::new(fc), rate)
                .unwrap();
            let high = LinkwitzRiley::new(FilterType::HighPass, lr_order(n))
                .design(Hz::new(fc), rate)
                .unwrap();
            for f in log_grid(10.0, 23_000.0, 60) {
                let (l, h) = (response(&low, f), response(&high, f));
                let combined = if n % 2 == 0 { l + h } else { l - h };
                assert!(
                    (combined.norm_sqr().sqrt() - 1.0).abs() < 1e-9,
                    "order {n} at {fc} Hz, {f} Hz: {}",
                    combined.norm_sqr().sqrt()
                );
            }
        }
    }
}

/// Every pole of every design is inside the unit circle, for every order, at every rate up to 192
/// kHz and for cutoffs from the lowest to a part in a million under Nyquist, in the state-variable
/// form (which is exact at a low cutoff) and, where the direct form can place them, in direct form.
#[test]
fn every_pole_is_inside_the_unit_circle() {
    for rate in RATES {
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
                for response_kind in [FilterType::LowPass, FilterType::HighPass] {
                    for half in [false, true] {
                        let design = if half {
                            LinkwitzRiley::new(response_kind, lr_order(n)).design(Hz::new(fc), rate)
                        } else {
                            Butterworth::new(response_kind, order(n)).design(Hz::new(fc), rate)
                        };
                        let sos = design.unwrap();
                        let radius = sos.spectral_radius().unwrap();
                        assert!(
                            radius < 1.0,
                            "{response_kind:?} {n} at {fc} Hz, {rate:?}: radius {radius}"
                        );
                        assert!(sos.is_stable());
                        if fc >= 100.0 {
                            let direct = sos
                                .sections()
                                .map(|s| s.spectral_radius())
                                .fold(0.0, f64::max);
                            assert!(direct < 1.0, "direct form: {direct}");
                        }
                    }
                }
            }
        }
    }
}

/// The two forms of a section are one transfer function, derived separately (the bilinear image of
/// the analog stage, and the stage as a state-variable filter): their responses agree to 1e-9 of
/// `1 + |H|`, first-order sections included, at every order.
#[test]
fn the_direct_and_state_variable_forms_have_one_response() {
    for rate in [RATES[1], RATES[4]] {
        for fc in [150.0, 2_000.0, 0.4 * rate.get()] {
            for n in 1..=16u8 {
                for response_kind in [FilterType::LowPass, FilterType::HighPass] {
                    let sos = butterworth(response_kind, n, fc, rate);
                    for f in log_grid(60.0, 0.49 * rate.get(), 30) {
                        let (a, b) = (response(&sos, f), direct_response(&sos, f));
                        assert!(
                            (a - b).norm_sqr().sqrt() <= 1e-9 * (1.0 + a.norm_sqr().sqrt()),
                            "{response_kind:?} {n} at {fc} Hz, {f} Hz, {rate:?}: {a} against {b}"
                        );
                    }
                }
            }
        }
    }
}

/// A cutoff the rate refuses fails at the design, in both families, with the cutoff and Nyquist.
#[test]
fn a_design_refuses_a_cutoff_the_rate_cannot_take() {
    let rate = SampleRate::HZ_48000;
    for fc in [0.0, -10.0, 24_000.0, 40_000.0, f64::NAN, f64::INFINITY] {
        for result in [
            Butterworth::new(FilterType::LowPass, order(4)).design(Hz::new(fc), rate),
            LinkwitzRiley::new(FilterType::HighPass, lr_order(2)).design(Hz::new(fc), rate),
        ] {
            assert!(
                matches!(result, Err(DesignError::Cutoff { nyquist, .. }) if nyquist == Hz::new(24_000.0)),
                "{fc}"
            );
        }
    }
}

/// `LinkwitzRileyOrder` keeps the range-checked shape: the even orders `2..=32` build, an odd one,
/// 0 and anything past 32 are refused, and nothing clamps.
#[test]
fn a_linkwitz_riley_order_is_even_and_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: LinkwitzRileyOrder::new,
        get: LinkwitzRileyOrder::get,
        valid: &[2, 4, 8, 30, 32],
        invalid: &[0, 1, 3, 5, 31, 33, 34, 255],
    });
}

/// The books' LR4 is order 4 and squares the Butterworth filter of order 2, in every order's
/// sections.
#[test]
fn a_linkwitz_riley_order_is_the_books_number() {
    for total in (2..=32u8).step_by(2) {
        let order = LinkwitzRileyOrder::new(total).unwrap();
        assert_eq!(order.butterworth().get(), total / 2);
        let sos = LinkwitzRiley::new(FilterType::LowPass, order)
            .design(Hz::new(1_000.0), SampleRate::HZ_48000)
            .unwrap();
        assert_eq!(sos.len(), order.sections(), "LR{total}");
    }
    // By hand: LR2 squares a first-order section, LR4 a second-order one, LR6 a first and a
    // second, LR8 two second-order ones; each twice.
    let sections = |total| LinkwitzRileyOrder::new(total).unwrap().sections();
    assert_eq!([2, 4, 6, 8].map(sections), [2, 2, 4, 4]);
}

/// The getters return what the constructors took.
#[test]
fn the_getters_return_the_constructors_arguments() {
    let design = Butterworth::new(FilterType::HighPass, order(5));
    assert_eq!(
        (design.filter_type(), design.order()),
        (FilterType::HighPass, order(5))
    );
    let design = LinkwitzRiley::new(FilterType::LowPass, lr_order(2));
    assert_eq!(
        (design.filter_type(), design.order()),
        (FilterType::LowPass, lr_order(2))
    );
}
