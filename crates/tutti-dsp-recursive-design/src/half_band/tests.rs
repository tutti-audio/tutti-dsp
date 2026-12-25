use super::*;
use core::f64::consts::PI;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

const RATE: SampleRate = SampleRate::HZ_96000;

fn order(n: u8) -> HalfBandOrder {
    HalfBandOrder::new(n).unwrap()
}

fn width(w: f64) -> TransitionWidth {
    TransitionWidth::new(w).unwrap()
}

fn filter(n: u8, w: f64) -> PolyphaseHalfBand {
    PolyphaseHalfBand::new(order(n), width(w)).unwrap()
}

/// `|H|^2` at `f` Hz of a filter running at `RATE`.
fn power(filter: &PolyphaseHalfBand, f: f64) -> f64 {
    filter.response(Hz::new(f), RATE).norm_sqr()
}

const SPECS: [(u8, f64); 7] = [
    (1, 0.2),
    (3, 0.2),
    (5, 0.1),
    (7, 0.05),
    (9, 0.02),
    (11, 0.1),
    (15, 0.03),
];

/// The coefficients are `(order - 1) / 2` numbers in `0..1`, ascending, dealt alternately to the
/// two branches (`A0` the even positions): stable all-pass sections.
#[test]
fn the_coefficients_are_stable_ascending_and_dealt_alternately() {
    for (n, w) in SPECS {
        let f = filter(n, w);
        let a = f.coefficients();
        assert_eq!(a.len(), usize::from(n - 1) / 2);
        assert!(a.iter().all(|&x| x > 0.0 && x < 1.0), "{n} {a:?}");
        assert!(a.windows(2).all(|p| p[0] < p[1]), "{n} {a:?}");
        let even: Vec<f64> = f.branch(Branch::A0).collect();
        let odd: Vec<f64> = f.branch(Branch::A1).collect();
        assert_eq!(even.len() + odd.len(), a.len());
        for (i, &x) in a.iter().enumerate() {
            let branch = if i % 2 == 0 { &even } else { &odd };
            assert_eq!(branch[i / 2], x);
        }
    }
}

/// Both branches are all-pass: `|A(e^jw)| = 1` at every frequency, however the coefficients came.
#[test]
fn each_branch_is_all_pass() {
    for (n, w) in SPECS {
        let f = filter(n, w);
        for i in 0..=2000 {
            let frequency = RATE.get() / 2.0 * f64::from(i) / 2000.0;
            for branch in [Branch::A0, Branch::A1] {
                let h = f.branch_response(branch, Hz::new(frequency), RATE);
                assert!(
                    (h.norm_sqr() - 1.0).abs() < 1e-12,
                    "{n} {branch:?} {frequency}"
                );
            }
        }
    }
}

/// The response is power complementary, `|H(w)|^2 + |H(pi - w)|^2 = 1`, which puts the gain at a
/// quarter of the rate at `1/sqrt 2`, DC at 1 and Nyquist at 0. Any real coefficients in the
/// two-branch structure have this property, so it checks the structure and its sign convention
/// (`A0 + z^-1 A1`), not the coefficients; the stopband test pins those.
#[test]
fn the_response_is_power_complementary() {
    for (n, w) in SPECS {
        let f = filter(n, w);
        for i in 0..=1000 {
            let frequency = RATE.get() / 2.0 * f64::from(i) / 1000.0;
            let sum = power(&f, frequency) + power(&f, RATE.get() / 2.0 - frequency);
            assert!((sum - 1.0).abs() < 1e-9, "{n} {w}: {sum} at {frequency}");
        }
        assert!((power(&f, RATE.get() / 4.0) - 0.5).abs() < 1e-9, "{n} {w}");
        assert!((power(&f, 0.0) - 1.0).abs() < 1e-12);
        assert!(power(&f, RATE.get() / 2.0) < 1e-20);
    }
}

/// The stopband attenuation is the stated one, measured on a dense grid: the gain over the
/// stopband stays under it, reaches it (equiripple: the peaks are at the bound) and equals it
/// exactly at the stopband edge; the passband ripple likewise at the passband edge.
#[test]
fn the_stopband_and_passband_meet_the_stated_figures() {
    for (n, w) in SPECS {
        let f = filter(n, w);
        let bound = 10.0_f64.powf(-f.stopband_attenuation().get() / 10.0);
        let floor = 10.0_f64.powf(-f.passband_ripple().get() / 10.0);
        let mut peak = 0.0_f64;
        let mut lowest = 1.0_f64;
        let steps = 40_000;
        let edge = f.stopband_edge() * RATE.get();
        for i in 0..=steps {
            let frequency = edge + (RATE.get() / 2.0 - edge) * f64::from(i) / f64::from(steps);
            peak = peak.max(power(&f, frequency));
            let pass = f.passband_edge() * RATE.get() * f64::from(i) / f64::from(steps);
            lowest = lowest.min(power(&f, pass));
        }
        assert!(peak <= bound * (1.0 + 1e-6), "{n} {w}: {peak} over {bound}");
        assert!(
            peak >= bound * (1.0 - 1e-3),
            "{n} {w}: {peak} under {bound}"
        );
        assert!(
            lowest >= floor * (1.0 - 1e-9),
            "{n} {w}: {lowest} under {floor}"
        );
        assert!(
            lowest <= floor * (1.0 + 1e-3) + 1e-12,
            "{n} {w}: {lowest} over {floor}"
        );
        let at_edge = power(&f, edge);
        assert!(
            (at_edge / bound - 1.0).abs() < 1e-6,
            "{n} {w}: {at_edge} against {bound}"
        );
    }
}

/// The order-1 filter has no coefficient and is `(1 + z^-1) / 2`, `|H| = cos(w / 2)`.
#[test]
fn the_order_one_filter_is_a_two_point_average() {
    let f = filter(1, 0.2);
    assert!(f.coefficients().is_empty());
    for frequency in [1_000.0, 20_000.0, 47_000.0] {
        let expected = (std::f64::consts::PI * frequency / RATE.get())
            .cos()
            .powi(2);
        assert!((power(&f, frequency) - expected).abs() < 1e-12);
    }
}

/// A higher order or a wider transition gives more attenuation.
#[test]
fn attenuation_grows_with_the_order_and_the_width() {
    let attenuation = |n: u8, w: f64| filter(n, w).stopband_attenuation().get();
    for w in [0.03, 0.1, 0.2] {
        let all: Vec<f64> = (1..=15u8).step_by(2).map(|n| attenuation(n, w)).collect();
        assert!(all.windows(2).all(|p| p[0] < p[1]), "{w}: {all:?}");
    }
    for n in [3u8, 7, 15] {
        assert!(
            attenuation(n, 0.05) < attenuation(n, 0.1) && attenuation(n, 0.1) < attenuation(n, 0.2),
            "{n}"
        );
    }
}

/// `for_attenuation` returns the lowest order that reaches the figure, and the next lower one does
/// not.
#[test]
fn an_attenuation_picks_the_lowest_order_that_reaches_it() {
    for (db, w) in [(40.0, 0.1), (60.0, 0.08), (90.0, 0.1), (100.0, 0.15)] {
        let target = StopbandAttenuation::new(Db::new(db)).unwrap();
        let f = PolyphaseHalfBand::for_attenuation(target, width(w)).unwrap();
        assert!(f.stopband_attenuation().get() >= db, "{db} {w}");
        let n = f.order().get();
        if n > 1 {
            assert!(
                filter(n - 2, w).stopband_attenuation().get() < db,
                "{db} {w}"
            );
        }
    }
}

#[test]
fn what_cannot_be_designed_is_refused_by_name() {
    let target = StopbandAttenuation::new(Db::new(120.0)).unwrap();
    assert!(matches!(
        PolyphaseHalfBand::for_attenuation(target, width(0.005)),
        Err(HalfBandError::Unreachable { .. }) | Err(HalfBandError::TooNarrow { .. })
    ));
    assert!(matches!(
        PolyphaseHalfBand::new(order(15), width(1e-12)),
        Err(HalfBandError::TooNarrow { .. })
    ));
}

/// The DC group delay is the analog sum of the sections' `2 (1 - a) / (1 + a)`: it matches the
/// slope of the phase of the response.
#[test]
fn the_group_delay_at_dc_is_the_phase_slope() {
    for (n, w) in SPECS {
        let f = filter(n, w);
        let step = 1.0;
        let (a, b) = (
            f.response(Hz::new(-step), RATE),
            f.response(Hz::new(step), RATE),
        );
        let slope = -(b / a).arg() / (2.0 * std::f64::consts::PI * 2.0 * step) * RATE.get();
        assert!(
            (slope - f.group_delay_at_dc()).abs() < 1e-6,
            "{n} {w}: {slope}"
        );
    }
    // `(1 + z^-1) / 2` delays by half a sample.
    assert!((filter(1, 0.2).group_delay_at_dc() - 0.5).abs() < 1e-15);
}

/// The range-checked types keep the shape `tutti_units::Unit` gives them.
#[test]
fn the_range_types_keep_their_shape() {
    check_range_contract(&RangeContract {
        new: HalfBandOrder::new,
        get: HalfBandOrder::get,
        valid: &[1, 3, 7, 15],
        invalid: &[0, 2, 4, 16, 17, 255],
    });
    assert_eq!(HalfBandOrder::new(7).unwrap().coefficients(), 3);
    check_range_contract(&RangeContract {
        new: TransitionWidth::new,
        get: TransitionWidth::get,
        valid: &[1e-6, 0.1, 0.4999],
        invalid: &[0.0, 0.5, -0.1, 1.0, f64::NAN, f64::INFINITY],
    });
}

/// The coefficients by the theta series of the nome (Valenzuela and Constantinides, "Digital
/// Signal Processing Schemes for Efficient Interpolation and Decimation", 1983), which shares no
/// arithmetic with the design: its terms only shrink, and are exact however wide the transition.
fn by_theta_series(n: u8, w: f64) -> Vec<f64> {
    let t = (PI * (0.25 - 0.5 * w)).tan();
    let k = t * t;
    let kc_root = (1.0 - k * k).sqrt().sqrt();
    // The nome of `k`, from `e = (1 - sqrt(k')) / (2 (1 + sqrt(k')))`, without the
    // cancellation in `1 - sqrt(k')` for a small `k`.
    let e = 0.5 * k * k / ((1.0 + kc_root) * (1.0 + kc_root) * (1.0 + kc_root * kc_root));
    let q = [1.0, 2.0, 15.0, 150.0, 1707.0, 20910.0, 268_616.0]
        .iter()
        .zip((0..).map(|i| e.powi(4 * i + 1)))
        .map(|(c, p)| c * p)
        .sum::<f64>();
    (1..=i32::from(n / 2))
        .map(|c| {
            let angle = PI * f64::from(c) / f64::from(n);
            let sign = |i: i32| if i % 2 == 0 { 1.0 } else { -1.0 };
            let num: f64 = (0..60)
                .map(|i| sign(i) * q.powi(i * (i + 1)) * (f64::from(2 * i + 1) * angle).sin())
                .sum();
            let den: f64 = (1..60)
                .map(|i| sign(i) * q.powi(i * i) * (f64::from(2 * i) * angle).cos())
                .sum();
            let ww = num * q.sqrt().sqrt() / (den + 0.5);
            let ww = ww * ww;
            // `ww / k` with `q^(1/4)` against `k`, whole for a small `k`.
            let x = ((1.0 - ww * k) * (1.0 - ww / k)).sqrt() / (1.0 + ww);
            (1.0 - x) / (1.0 + x)
        })
        .collect()
}

/// Transitions from the narrowest a design takes to the widest a [`TransitionWidth`] holds.
fn widths() -> Vec<f64> {
    let mut widths = vec![1e-5, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.45];
    widths.extend((2..=16).map(|e| 0.5 - 10f64.powi(-e)));
    widths.push(0.5f64.next_down());
    widths
}

#[test]
fn every_design_has_its_coefficients_and_stops_its_stop_band() {
    let mut designed = 0;
    for n in (1..=15u8).step_by(2) {
        for w in widths() {
            let Ok(f) = PolyphaseHalfBand::new(order(n), width(w)) else {
                continue;
            };
            designed += 1;
            let a = f.coefficients();
            let inside = |x: f64| x > 0.0 && x < 1.0 && (x as f32) > 0.0 && (x as f32) < 1.0;
            assert!(a.iter().all(|&x| inside(x)), "{n} {w}: {a:?}");
            assert!(a.windows(2).all(|p| p[0] < p[1]), "{n} {w}: {a:?}");
            // Where the nome is under 1/2 the series is good to rounding.
            if w >= 0.01 {
                for (got, want) in a.iter().zip(by_theta_series(n, w)) {
                    assert!(
                        (got - want).abs() <= 1e-9 * want,
                        "{n} {w}: {got} against {want}"
                    );
                }
            }
            assert!((power(&f, 0.0) - 1.0).abs() < 1e-12, "{n} {w}");
            // The stop band's gain is under the figure stated, to the rounding of the sum of the
            // two branches.
            let limit = 10f64.powf(-f.stopband_attenuation().get() / 20.0) * (1.0 + 1e-6) + 1e-14;
            for i in 0..=400 {
                let edge = f.stopband_edge() * RATE.get();
                let at = edge + (RATE.get() / 2.0 - edge) * f64::from(i) / 400.0;
                let gain = power(&f, at).sqrt();
                assert!(gain <= limit, "{n} {w} at {at}: {gain}");
            }
        }
    }
    assert!(designed > 150, "{designed}");
}
