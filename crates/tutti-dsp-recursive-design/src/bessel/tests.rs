use super::*;
use crate::testing::{RATES, direct_response, gain_db, response};
use core::f64::consts::PI;
use tutti_dsp_lti::Lti;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

fn order(n: u8) -> Order {
    Order::new(n).unwrap()
}

fn bessel(filter_type: FilterType, n: u8, by: NormalizedBy) -> Bessel {
    Bessel::new(filter_type, BesselOrder::new(n).unwrap(), by)
}

/// `(2n - k)! / (2^(n - k) k! (n - k)!)`, the coefficient of `s^k` in the order-`n` reverse Bessel
/// polynomial, in exact integers (`32!` fits `u128`).
fn coefficient(n: u32, k: u32) -> u128 {
    let factorial = |m: u32| (1..=u128::from(m)).product::<u128>();
    factorial(2 * n - k) / ((1u128 << (n - k)) * factorial(k) * factorial(n - k))
}

/// `theta_n(j w)` from the closed-form coefficients.
fn theta_at(n: u32, w: f64) -> Complex64 {
    (0..=n).fold(Complex64::new(0.0, 0.0), |sum, k| {
        sum + Complex64::new(0.0, w).powu(k) * coefficient(n, k) as f64
    })
}

/// The group delay `-d arg H / d w` of the analog prototype at `w`: a pole `p` adds `-Re p / (Re p^2 +
/// (w - Im p)^2)`.
fn analog_delay(filter: &Bessel, w: f64) -> f64 {
    filter
        .analog()
        .poles()
        .map(|p| -p.re / (p.re * p.re + (w - p.im) * (w - p.im)))
        .sum()
}

/// The coefficients the reverse Bessel polynomials print as for orders 1 to 5 (Wikipedia, "Bessel
/// polynomials"), and the closed form agrees with every printed one.
#[test]
fn the_closed_form_is_the_printed_table() {
    let printed: [&[u128]; 5] = [
        &[1, 1],
        &[3, 3, 1],
        &[15, 15, 6, 1],
        &[105, 105, 45, 10, 1],
        &[945, 945, 420, 105, 15, 1],
    ];
    for (n, row) in printed.iter().enumerate() {
        for (k, &value) in row.iter().enumerate() {
            assert_eq!(
                coefficient(n as u32 + 1, k as u32),
                value,
                "n {} k {k}",
                n + 1
            );
        }
    }
}

/// The product `prod (s - p)` over the found poles has the closed-form coefficients, for every
/// order: the poles are the roots of the reverse Bessel polynomial.
#[test]
fn the_poles_expand_to_the_closed_form_polynomial() {
    for n in 1..=12u8 {
        let filter = bessel(FilterType::LowPass, n, NormalizedBy::Delay);
        let mut polynomial = vec![Complex64::new(1.0, 0.0)];
        for p in filter.analog().poles() {
            // Multiply by (s - p).
            let mut next = vec![Complex64::new(0.0, 0.0); polynomial.len() + 1];
            for (i, &c) in polynomial.iter().enumerate() {
                next[i + 1] += c;
                next[i] -= c * p;
            }
            polynomial = next;
        }
        for (k, c) in polynomial.iter().enumerate() {
            let expected = coefficient(u32::from(n), k as u32) as f64;
            assert!(
                (c.re - expected).abs() <= 1e-9 * expected && c.im.abs() <= 1e-9 * expected,
                "n {n} k {k}: {c} against {expected}"
            );
        }
    }
}

/// The third-order poles and -3 dB frequency as printed (Wikipedia, "Bessel filter"): the real
/// pole -2.3222, the pair -1.8389 +/- 1.7544 j, and the half-power point 1.756.
#[test]
fn the_third_order_poles_and_half_power_point_are_the_printed_ones() {
    let delay = bessel(FilterType::LowPass, 3, NormalizedBy::Delay);
    let poles: Vec<_> = delay.analog().poles().collect();
    assert!((poles[0].re + 2.3222).abs() < 5e-5 && poles[0].im == 0.0);
    assert!((poles[1].re + 1.8389).abs() < 5e-5 && (poles[1].im - 1.7544).abs() < 5e-5);
    assert_eq!(poles[2], poles[1].conj());
    assert!((half_power_frequency(3) - 1.756).abs() < 5e-4);
    // The -3 dB form is the same poles over that frequency.
    let flat = bessel(FilterType::LowPass, 3, NormalizedBy::Magnitude3Db);
    let scaled: Vec<_> = flat.analog().poles().collect();
    assert!((scaled[0].re * half_power_frequency(3) - poles[0].re).abs() < 1e-12);
}

/// The analog filter has DC gain 1, a half-power point at the edge for `Magnitude3Db`, and the
/// gain of `theta_n(0) / theta_n(j)` at the edge for `Delay`, from the closed-form polynomial and
/// not from the poles.
#[test]
fn the_analog_gain_at_the_edge_is_the_stated_one() {
    for n in 1..=12u8 {
        for by in [NormalizedBy::Delay, NormalizedBy::Magnitude3Db] {
            let analog = bessel(FilterType::LowPass, n, by).analog();
            assert!((analog.response(0.0).re - 1.0).abs() < 1e-9, "n {n}");
            let edge = analog.response(1.0).norm_sqr();
            let expected = match by {
                NormalizedBy::Magnitude3Db => 0.5,
                _ => {
                    1.0 / theta_at(u32::from(n), 1.0).norm_sqr()
                        * coefficient(u32::from(n), 0) as f64
                        * coefficient(u32::from(n), 0) as f64
                }
            };
            assert!(
                (edge - expected).abs() < 1e-8 * expected,
                "n {n} {by:?}: {edge}"
            );
        }
    }
}

/// Delay-normalised, order 1 is `1 / (1 + s)`, whose gain at `s = j` is `|H|^2 = 1 / 2`, the -3 dB
/// point to rounding (-3.0103 dB); every higher order has its edge above half power.
#[test]
fn the_delay_normalised_edge_is_exactly_minus_three_db_at_order_one_and_above_it_after() {
    let edge = |n| {
        bessel(FilterType::LowPass, n, NormalizedBy::Delay)
            .analog()
            .response(1.0)
            .norm_sqr()
    };
    assert!((edge(1) - 0.5).abs() < 1e-12, "{}", edge(1));
    assert!((10.0 * edge(1).log10() + 3.0103).abs() < 1e-4);
    for n in 2..=12 {
        assert!(edge(n) > 0.5 + 1e-3, "order {n}: {}", edge(n));
    }
}

/// The group delay at DC is exactly 1 and flat to order `2n`: `tau(w) - 1` falls as `w^(2n)`, so
/// doubling `w` multiplies it by `4^n`; for order 3 it is `-w^6 / 225 + w^8 / 1125` (printed,
/// Wikipedia, "Bessel filter").
#[test]
fn the_group_delay_is_maximally_flat_at_dc() {
    for n in 1..=4u8 {
        let filter = bessel(FilterType::LowPass, n, NormalizedBy::Delay);
        assert!((analog_delay(&filter, 0.0) - 1.0).abs() < 1e-11, "n {n}");
        if n >= 2 {
            let (small, large) = (
                analog_delay(&filter, 0.2) - 1.0,
                analog_delay(&filter, 0.4) - 1.0,
            );
            let ratio = large / small;
            let expected = 4.0_f64.powi(i32::from(n));
            assert!(
                (ratio / expected - 1.0).abs() < 0.3,
                "n {n}: ratio {ratio} against {expected}"
            );
        }
    }
    let third = bessel(FilterType::LowPass, 3, NormalizedBy::Delay);
    let w: f64 = 0.4;
    let printed = 1.0 - w.powi(6) / 225.0 + w.powi(8) / 1125.0;
    // The next printed term is of order w^10 / 1e4; the difference is that small.
    assert!((analog_delay(&third, w) - printed).abs() < 1e-7);
}

/// The digital design has the gain at the cutoff the normalization states, to rounding, for a
/// lowpass and a highpass: -3.0103 dB, or the analog `|theta_n(0) / theta_n(j)|`.
#[test]
fn the_digital_gain_at_the_cutoff_is_the_stated_one() {
    for rate in RATES {
        for n in [1u8, 2, 3, 4, 7, 10, 12] {
            for filter_type in [FilterType::LowPass, FilterType::HighPass] {
                let fc = 0.07 * rate.get();
                let flat = bessel(filter_type, n, NormalizedBy::Magnitude3Db)
                    .design(Hz::new(fc), rate)
                    .unwrap();
                assert!(
                    (gain_db(&flat, fc) + 10.0 * 2.0_f64.log10()).abs() < 1e-9,
                    "{filter_type:?} {n}"
                );
                let delay = bessel(filter_type, n, NormalizedBy::Delay)
                    .design(Hz::new(fc), rate)
                    .unwrap();
                let nn = u32::from(n);
                let expected = 10.0
                    * (coefficient(nn, 0) as f64 * coefficient(nn, 0) as f64
                        / theta_at(nn, 1.0).norm_sqr())
                    .log10();
                assert!(
                    (gain_db(&delay, fc) - expected).abs() < 1e-8,
                    "{filter_type:?} {n}"
                );
            }
        }
    }
}

/// The poles are inside the unit circle, the section count is `ceil(n / 2)`, and the lowpass has
/// unit DC gain and the highpass none (and unit gain at Nyquist).
#[test]
fn the_design_is_stable_with_the_gains_of_its_type() {
    for rate in RATES {
        for n in 1..=12u8 {
            let low = bessel(FilterType::LowPass, n, NormalizedBy::Delay)
                .design(Hz::new(1_000.0), rate)
                .unwrap();
            assert_eq!(low.len(), order(n).sections());
            assert!(low.spectral_radius().unwrap() < 1.0, "n {n}");
            assert!((response(&low, 0.0).re - 1.0).abs() < 1e-9, "n {n}");
            let high = bessel(FilterType::HighPass, n, NormalizedBy::Magnitude3Db)
                .design(Hz::new(1_000.0), rate)
                .unwrap();
            assert!(high.spectral_radius().unwrap() < 1.0, "n {n}");
            assert!(response(&high, 0.0).norm_sqr() < 1e-18, "n {n}");
            assert!(
                (response(&high, rate.get() / 2.0).norm_sqr() - 1.0).abs() < 1e-9,
                "n {n}"
            );
        }
    }
}

/// A cutoff outside `(0, Nyquist)` is refused by name.
#[test]
fn a_cutoff_outside_the_band_is_refused() {
    let filter = bessel(FilterType::LowPass, 4, NormalizedBy::Delay);
    for cutoff in [0.0, 24_000.0, 30_000.0] {
        assert!(matches!(
            filter.design(Hz::new(cutoff), SampleRate::HZ_48000),
            Err(DesignError::Cutoff { .. })
        ));
    }
}

/// The digital group delay is the analog one carried through the bilinear map: `tau_d(w) =
/// tau_a(W) (1 + (g W)^2) / (2 g)` samples for the prewarped edge `g = tan(pi fc / fs)` and `W = tan(w / 2) /
/// g`. At DC that is `1 / (2 tan(pi fc / fs))` against the analog `fs / (2 pi fc)`: 3.3% short at a
/// tenth of the rate, 0.13% at a fiftieth.
#[test]
fn the_digital_delay_is_the_analog_one_through_the_bilinear_map() {
    let rate = SampleRate::HZ_48000;
    let delay_at = |sos: &Sos, f: f64| {
        let step = 1e-3;
        let (a, b) = (response(sos, f - step), response(sos, f + step));
        -(b / a).arg() / (2.0 * PI * 2.0 * step) * rate.get()
    };
    for n in [2u8, 4, 6] {
        let filter = bessel(FilterType::LowPass, n, NormalizedBy::Delay);
        for fc in [rate.get() / 50.0, rate.get() / 10.0] {
            let sos = filter.design(Hz::new(fc), rate).unwrap();
            let g = (PI * fc / rate.get()).tan();
            for f in [0.05 * fc, 0.3 * fc, 0.8 * fc] {
                let omega = 2.0 * PI * f / rate.get();
                let w = (omega / 2.0).tan() / g;
                let expected = analog_delay(&filter, w) * (1.0 + g * g * w * w) / (2.0 * g);
                let got = delay_at(&sos, f);
                assert!(
                    (got - expected).abs() < 2e-5 * expected,
                    "n {n} fc {fc} f {f}: {got} against {expected}"
                );
            }
            let at_dc = delay_at(&sos, 0.01);
            let analog = rate.get() / (2.0 * PI * fc);
            let ratio = at_dc / analog;
            let predicted = (PI * fc / rate.get()) / (PI * fc / rate.get()).tan();
            assert!((ratio - predicted).abs() < 2e-4, "n {n} fc {fc}: {ratio}");
        }
    }
}

/// The two forms of the response agree: the state-variable cascade and the direct-form one.
#[test]
fn the_two_section_forms_agree() {
    let rate = SampleRate::HZ_48000;
    for n in [3u8, 8, 12] {
        let sos = bessel(FilterType::LowPass, n, NormalizedBy::Magnitude3Db)
            .design(Hz::new(3_000.0), rate)
            .unwrap();
        for f in [100.0, 1_000.0, 3_000.0, 9_000.0] {
            let (a, b) = (response(&sos, f), direct_response(&sos, f));
            assert!((a - b).norm_sqr() < 1e-16, "n {n} f {f}");
        }
    }
}

/// `BesselOrder` keeps the range-checked shape of `tutti_units::Unit`, and its `Order` is the
/// same number.
#[test]
fn a_bessel_order_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: BesselOrder::new,
        get: BesselOrder::get,
        valid: &[1, 2, 11, 12],
        invalid: &[0, 13, 16, 255],
    });
    assert_eq!(BesselOrder::new(7).unwrap().order().get(), 7);
}

/// The sections come with the first-order one first for an odd order, then by `Q` rising: the
/// damping `k = 1 / Q` of the state-variable form falls along the cascade.
#[test]
fn the_sections_rise_in_q() {
    for n in 3..=12u8 {
        let sos = bessel(FilterType::LowPass, n, NormalizedBy::Delay)
            .design(Hz::new(2_000.0), SampleRate::HZ_48000)
            .unwrap();
        let first = usize::from(n % 2);
        let dampings: Vec<f64> = sos.stages().iter().skip(first).map(|s| s.parts.k).collect();
        assert!(
            dampings.windows(2).all(|p| p[0] > p[1]),
            "n {n}: {dampings:?}"
        );
        if first == 1 {
            assert_eq!(sos.stages()[0].direct.a2, 0.0);
        }
    }
}

/// Inside the cutoff range the clamped design is the fallible design at every order, type,
/// normalization and rate; outside it is the design at the nearest edge.
#[test]
fn a_clamped_design_is_the_design_inside_the_band_and_at_the_edge_outside_it() {
    for rate in [4_000.0, 48_000.0, 768_000.0] {
        let rate = SampleRate::new(rate).unwrap();
        let band = tutti_dsp_section::cutoff_range(rate);
        for filter_type in [FilterType::LowPass, FilterType::HighPass] {
            for by in [NormalizedBy::Delay, NormalizedBy::Magnitude3Db] {
                for n in 1..=BesselOrder::MAX.get() {
                    let filter = bessel(filter_type, n, by);
                    for cutoff in [
                        *band.start(),
                        Hz::new(1_000.0f64.min(band.end().get())),
                        *band.end(),
                    ] {
                        assert_eq!(
                            filter.design_clamped(cutoff, rate),
                            filter.design(cutoff, rate).unwrap()
                        );
                    }
                    assert_eq!(
                        filter.design_clamped(Hz::new(f64::NAN), rate),
                        filter.design(*band.start(), rate).unwrap()
                    );
                    assert_eq!(
                        filter.design_clamped(Hz::new(1e12), rate),
                        filter.design(*band.end(), rate).unwrap()
                    );
                    assert!(filter.design(Hz::new(1e12), rate).is_err());
                }
            }
        }
    }
}
