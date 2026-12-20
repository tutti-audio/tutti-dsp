use core::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

use super::*;
use crate::cutoff_range;
use crate::testing::{Polar, impulse, run};
use tutti_dsp_fixtures::noise;

const RATES: [SampleRate; 3] = [
    SampleRate::HZ_44100,
    SampleRate::HZ_48000,
    SampleRate::HZ_192000,
];
const CUTOFFS: [f64; 4] = [20.0, 440.0, 1_000.0, 8_000.0];

fn nyquist(rate: SampleRate) -> Hz {
    Hz::new(rate.get() / 2.0)
}

/// Julius O. Smith's bilinear lowpass with the corner prewarped: gain 1 at DC, 0 at Nyquist and
/// `1 / sqrt 2` at the cutoff, at every rate and cutoff.
#[test]
fn the_lowpass_has_unit_dc_gain_a_null_at_nyquist_and_half_power_at_the_cutoff() {
    for rate in RATES {
        for fc in CUTOFFS {
            let lowpass = FirstOrder::<f64>::lowpass(Hz::new(fc), rate).unwrap();
            assert!((lowpass.response(Hz::ZERO, rate).modulus() - 1.0).abs() < 1e-12);
            assert!(lowpass.response(nyquist(rate), rate).modulus() < 1e-12);
            let at_cutoff = lowpass.response(Hz::new(fc), rate).modulus();
            assert!((at_cutoff - FRAC_1_SQRT_2).abs() < 1e-12, "{fc} at {rate}");
        }
    }
}

#[test]
fn the_highpass_has_a_null_at_dc_unit_gain_at_nyquist_and_half_power_at_the_cutoff() {
    for rate in RATES {
        for fc in CUTOFFS {
            let highpass = FirstOrder::<f64>::highpass(Hz::new(fc), rate).unwrap();
            assert!(highpass.response(Hz::ZERO, rate).modulus() < 1e-12);
            assert!((highpass.response(nyquist(rate), rate).modulus() - 1.0).abs() < 1e-12);
            let at_cutoff = highpass.response(Hz::new(fc), rate).modulus();
            assert!((at_cutoff - FRAC_1_SQRT_2).abs() < 1e-12, "{fc} at {rate}");
        }
    }
}

/// Smith, "Allpass Filter Sections": unit gain at every frequency, phase 0 at DC, a quarter turn
/// behind at the break frequency and a half turn behind at Nyquist.
#[test]
fn the_allpass_has_unit_gain_and_a_quarter_turn_of_phase_at_its_break_frequency() {
    let rate = SampleRate::HZ_48000;
    for fb in CUTOFFS {
        let allpass = FirstOrder::<f64>::allpass(Hz::new(fb), rate).unwrap();
        for f in [1.0, 100.0, 1_000.0, 5_000.0, 20_000.0, 23_999.0] {
            let gain = allpass.response(Hz::new(f), rate).modulus();
            assert!((gain - 1.0).abs() < 1e-12, "{f} Hz of break {fb}");
        }
        assert!(allpass.response(Hz::ZERO, rate).argument().abs() < 1e-12);
        let at_break = allpass.response(Hz::new(fb), rate);
        assert!((at_break.argument() + FRAC_PI_2).abs() < 1e-12);
        let at_nyquist = allpass.response(nyquist(rate), rate);
        assert!((at_nyquist.re + 1.0).abs() < 1e-12 && at_nyquist.im.abs() < 1e-12);
    }
}

/// Smith, "DC Blocker": a zero at DC, `2 / (1 + R)` at Nyquist, and a constant input decaying as
/// `R^n` with `R = exp(-2 pi fc / fs)`.
#[test]
fn the_dc_blocker_removes_a_constant_as_r_to_the_n() {
    let rate = SampleRate::HZ_48000;
    let corner = Hz::new(120.0);
    let blocker = FirstOrder::<f64>::dc_blocker(corner, rate).unwrap();
    let r = (-2.0 * PI * 120.0 / 48_000.0f64).exp();
    assert_eq!(blocker.pole(), r);
    assert!(blocker.response(Hz::ZERO, rate).modulus() < 1e-12);
    let at_nyquist = blocker.response(nyquist(rate), rate).modulus();
    assert!((at_nyquist - 2.0 / (1.0 + r)).abs() < 1e-12);
    // A unit step: y[0] = 1 and y[n] = R^n.
    let y = run(&blocker, &[1.0; 400]);
    for (n, y) in y.iter().enumerate() {
        assert!((y - r.powi(n as i32)).abs() < 1e-12, "frame {n}");
    }
}

/// At the cutoff the DC blocker is `1 / sqrt 2` down to the order of `fc / fs`.
#[test]
fn the_dc_blocker_is_near_half_power_at_a_corner_far_under_the_rate() {
    let rate = SampleRate::HZ_48000;
    let blocker = FirstOrder::<f64>::dc_blocker(Hz::new(20.0), rate).unwrap();
    let at_corner = blocker.response(Hz::new(20.0), rate).modulus();
    assert!((at_corner - FRAC_1_SQRT_2).abs() < 2e-3, "{at_corner}");
}

/// Smith, "Low and High Shelf Filters": the plateau gains are the shelf's gain and 1, and the gain
/// at the cutoff is the geometric mean, half the decibels.
#[test]
fn a_shelf_has_its_gain_on_one_side_unity_on_the_other_and_half_the_decibels_at_the_cutoff() {
    let rate = SampleRate::HZ_48000;
    for gain_db in [12.0, 6.0, -9.0, -18.0] {
        let linear = 10f64.powf(gain_db / 20.0);
        let fc = Hz::new(1_000.0);
        let low = FirstOrder::<f64>::low_shelf(fc, Db::new(gain_db), rate).unwrap();
        assert!((low.response(Hz::ZERO, rate).modulus() - linear).abs() < 1e-12);
        assert!((low.response(nyquist(rate), rate).modulus() - 1.0).abs() < 1e-12);
        assert!((low.response(fc, rate).modulus() - linear.sqrt()).abs() < 1e-12);
        let high = FirstOrder::<f64>::high_shelf(fc, Db::new(gain_db), rate).unwrap();
        assert!((high.response(Hz::ZERO, rate).modulus() - 1.0).abs() < 1e-12);
        assert!((high.response(nyquist(rate), rate).modulus() - linear).abs() < 1e-12);
        assert!((high.response(fc, rate).modulus() - linear.sqrt()).abs() < 1e-12);
    }
}

#[test]
fn a_shelf_of_zero_decibels_is_the_identity() {
    let rate = SampleRate::HZ_48000;
    let flat = FirstOrder::<f64>::low_shelf(Hz::new(500.0), Db::UNITY, rate).unwrap();
    for f in [0.0, 300.0, 9_000.0] {
        let h = flat.response(Hz::new(f), rate);
        assert!((h.re - 1.0).abs() < 1e-12 && h.im.abs() < 1e-12);
    }
}

/// The transposed direct form II of `tick` realizes the same difference equation as direct form
/// I, `y[n] = b0 x[n] + b1 x[n-1] - a1 y[n-1]` (Smith, "The Four Direct Forms").
#[test]
fn tick_realizes_the_difference_equation() {
    let rate = SampleRate::HZ_48000;
    let section = FirstOrder::<f64>::low_shelf(Hz::new(700.0), Db::new(8.0), rate).unwrap();
    let x = noise(500, 7);
    let got = run(&section, &x);
    let (mut x1, mut y1) = (0.0, 0.0);
    for (n, &x) in x.iter().enumerate() {
        let y = section.b0 * x + section.b1 * x1 - section.a1 * y1;
        assert!((got[n] - y).abs() < 1e-12, "frame {n}");
        (x1, y1) = (x, y);
    }
}

#[test]
fn a_cutoff_outside_zero_to_nyquist_is_refused() {
    let rate = SampleRate::HZ_48000;
    let refused = |r: Result<FirstOrder<f32>, DesignError>| matches!(r, Err(DesignError::Cutoff { nyquist, .. }) if nyquist == Hz::new(24_000.0));
    for fc in [0.0, -1.0, 24_000.0, 30_000.0, f64::NAN, f64::INFINITY] {
        let cutoff = Hz::new(fc);
        assert!(refused(FirstOrder::lowpass(cutoff, rate)), "{fc}");
        assert!(refused(FirstOrder::highpass(cutoff, rate)), "{fc}");
        assert!(refused(FirstOrder::allpass(cutoff, rate)), "{fc}");
        assert!(refused(FirstOrder::dc_blocker(cutoff, rate)), "{fc}");
        assert!(
            refused(FirstOrder::low_shelf(cutoff, Db::UNITY, rate)),
            "{fc}"
        );
        assert!(
            refused(FirstOrder::high_shelf(cutoff, Db::UNITY, rate)),
            "{fc}"
        );
    }
    assert!(FirstOrder::<f32>::lowpass(Hz::new(23_999.0), rate).is_ok());
}

#[test]
fn a_gain_that_is_not_finite_or_is_past_200_decibels_is_refused() {
    let rate = SampleRate::HZ_48000;
    for gain in [f64::NAN, f64::INFINITY, 201.0, -201.0] {
        let refused = FirstOrder::<f32>::high_shelf(Hz::new(1_000.0), Db::new(gain), rate);
        assert!(matches!(refused, Err(DesignError::Gain(_))), "{gain}");
    }
    assert!(FirstOrder::<f32>::high_shelf(Hz::new(1_000.0), Db::new(200.0), rate).is_ok());
}

/// The lerp ends are the designs, and between two stable designs the poles stay inside the unit
/// circle (the interval `-1..1` is convex).
#[test]
fn blending_two_designs_ends_on_them_and_stays_stable() {
    let rate = SampleRate::HZ_48000;
    let a = FirstOrder::<f64>::lowpass(Hz::new(100.0), rate).unwrap();
    let b = FirstOrder::<f64>::highpass(Hz::new(15_000.0), rate).unwrap();
    assert_eq!(a.lerp(&b, 0, 8), a);
    assert_eq!(a.lerp(&b, 8, 8), b);
    for k in 0..=8 {
        assert!(a.lerp(&b, k, 8).spectral_radius() < 1.0);
    }
}

/// The reported tail covers the true ring-out: no frame after it carries more than the floor of
/// the peak of the impulse response, and a pole on the unit circle is unbounded.
#[test]
fn the_tail_covers_the_impulse_response_to_the_floor() {
    let rate = SampleRate::HZ_48000;
    for fc in [30.0, 500.0, 6_000.0] {
        let section = FirstOrder::<f64>::lowpass(Hz::new(fc), rate).unwrap();
        let Tail::Finite(frames) = section.tail(Db::new(-60.0)) else {
            panic!("a lowpass has a finite tail");
        };
        let frames = frames.get();
        let h = impulse(&section, frames + 4000);
        let peak = h.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let floor = peak * 1e-3;
        assert!(h[frames..].iter().all(|v| v.abs() <= floor), "{fc} Hz");
    }
    let fixed = FirstOrder::<f64> {
        b0: 1.0,
        b1: 0.0,
        a1: -1.0,
    };
    assert_eq!(fixed.tail(Db::new(-60.0)), Tail::Unbounded);
}

/// The word a state reads is the one the transposed form stores: after one frame `x` from
/// silence, `y = b0 x` and the word is `b1 x - a1 y`.
#[test]
fn the_state_reads_back_its_word() {
    let section = FirstOrder::<f64> {
        b0: 0.5,
        b1: 0.25,
        a1: -0.5,
    };
    let mut state = FirstOrderState::default();
    assert_eq!(state.get(), 0.0);
    let y = section.tick(&mut state, 2.0);
    assert_eq!(y, 1.0);
    assert_eq!(state.get(), 0.25 * 2.0 + 0.5 * 1.0);
}

/// `distance` is the sum of the absolute changes of the three coefficients, so a ramp by a rate
/// counts the steps a set takes, and it is not finite when a coefficient is not.
#[test]
fn the_distance_is_the_sum_of_the_coefficient_changes() {
    let from = FirstOrder::<f64> {
        b0: 0.5,
        b1: 0.25,
        a1: -0.5,
    };
    let to = FirstOrder::<f64> {
        b0: 0.75,
        b1: -0.25,
        a1: 0.25,
    };
    // 0.25 + 0.5 + 0.75.
    assert_eq!(from.distance(&to), 1.5);
    assert_eq!(to.distance(&from), 1.5);
    assert_eq!(from.distance(&from), 0.0);
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(!from.distance(&FirstOrder { a1: bad, ..to }).is_finite());
    }
}

/// Inside the band the clamped DC blocker is the fallible one, bit for bit; outside it is the
/// design at the nearest edge, which the fallible one refuses.
#[test]
fn the_clamped_dc_blocker_is_the_dc_blocker_at_the_nearest_edge() {
    for rate in RATES {
        let band = cutoff_range(rate);
        for f in [*band.start(), Hz::new(20.0), Hz::new(440.0), *band.end()] {
            assert_eq!(
                FirstOrder::<f64>::dc_blocker_clamped(f, rate),
                FirstOrder::<f64>::dc_blocker(f, rate).unwrap()
            );
        }
        for (asked, edge) in [
            (Hz::new(0.0), *band.start()),
            (Hz::new(-3.0), *band.start()),
            (Hz::new(f64::NAN), *band.start()),
            (Hz::new(rate.get()), *band.end()),
            (Hz::new(f64::INFINITY), *band.end()),
        ] {
            assert_eq!(
                FirstOrder::<f64>::dc_blocker_clamped(asked, rate),
                FirstOrder::<f64>::dc_blocker(edge, rate).unwrap()
            );
            assert!(FirstOrder::<f64>::dc_blocker(asked, rate).is_err());
        }
    }
}
