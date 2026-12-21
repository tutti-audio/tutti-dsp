use core::f64::consts::PI;

use super::*;
use crate::negligible;
use crate::testing::{Polar, impulse, run};
use tutti_dsp_fixtures::{noise, sine};

const RATES: [SampleRate; 3] = [
    SampleRate::HZ_44100,
    SampleRate::HZ_48000,
    SampleRate::HZ_192000,
];
const CENTRES: [f64; 4] = [60.0, 440.0, 1_000.0, 9_000.0];

fn q(raw: f64) -> Q {
    Q::new(raw).unwrap()
}

fn nyquist(rate: SampleRate) -> Hz {
    Hz::new(rate.get() / 2.0)
}

fn gain(section: &SecondOrder<f64>, f: Hz, rate: SampleRate) -> f64 {
    section.response(f, rate).modulus()
}

/// Every design below is checked on a grid of rates, centres and `Q`s.
fn grid(mut check: impl FnMut(Hz, Q, SampleRate)) {
    for rate in RATES {
        for fc in CENTRES {
            for raw in [0.3, 0.8, 2.0, 12.0] {
                check(Hz::new(fc), q(raw), rate);
            }
        }
    }
}

/// Cookbook, LPF: gain 1 at DC, 0 at Nyquist, `Q` at the cutoff.
#[test]
fn the_lowpass_has_unit_dc_gain_a_null_at_nyquist_and_a_peak_of_q_at_the_cutoff() {
    grid(|fc, q, rate| {
        let section = SecondOrder::<f64>::lowpass(fc, q, rate).unwrap();
        assert!((gain(&section, Hz::ZERO, rate) - 1.0).abs() < 1e-9);
        assert!(gain(&section, nyquist(rate), rate) < 1e-9);
        let want = q.get();
        assert!(
            (gain(&section, fc, rate) - want).abs() < 1e-9 * want,
            "{fc:?} {q:?}"
        );
    });
}

#[test]
fn the_highpass_has_a_null_at_dc_unit_gain_at_nyquist_and_a_peak_of_q_at_the_cutoff() {
    grid(|fc, q, rate| {
        let section = SecondOrder::<f64>::highpass(fc, q, rate).unwrap();
        assert!(gain(&section, Hz::ZERO, rate) < 1e-9);
        assert!((gain(&section, nyquist(rate), rate) - 1.0).abs() < 1e-9);
        let want = q.get();
        assert!((gain(&section, fc, rate) - want).abs() < 1e-9 * want);
    });
}

/// Cookbook, BPF: 0 dB at the centre for the constant peak gain form, `Q` for the constant skirt
/// gain form, and zero at DC and Nyquist for both.
#[test]
fn the_bandpasses_have_their_peak_at_the_centre_and_nulls_at_dc_and_nyquist() {
    grid(|fc, q, rate| {
        let peak = SecondOrder::<f64>::bandpass(fc, q, rate).unwrap();
        let skirt = SecondOrder::<f64>::bandpass_constant_skirt_gain(fc, q, rate).unwrap();
        assert!((gain(&peak, fc, rate) - 1.0).abs() < 1e-9);
        assert!((gain(&skirt, fc, rate) - q.get()).abs() < 1e-9 * q.get());
        for section in [peak, skirt] {
            assert!(gain(&section, Hz::ZERO, rate) < 1e-9);
            assert!(gain(&section, nyquist(rate), rate) < 1e-9);
        }
    });
}

#[test]
fn the_notch_is_null_at_the_centre_and_unity_at_dc_and_nyquist() {
    grid(|fc, q, rate| {
        let section = SecondOrder::<f64>::notch(fc, q, rate).unwrap();
        assert!(gain(&section, fc, rate) < 1e-9);
        assert!((gain(&section, Hz::ZERO, rate) - 1.0).abs() < 1e-9);
        assert!((gain(&section, nyquist(rate), rate) - 1.0).abs() < 1e-9);
    });
}

/// Cookbook, APF: unit gain at every frequency and a half turn of phase at the centre.
#[test]
fn the_allpass_has_unit_gain_everywhere_and_a_half_turn_at_the_centre() {
    grid(|fc, q, rate| {
        let section = SecondOrder::<f64>::allpass(fc, q, rate).unwrap();
        for f in [0.0, 30.0, 500.0, 4_000.0, 15_000.0] {
            assert!((gain(&section, Hz::new(f), rate) - 1.0).abs() < 1e-9);
        }
        // The direct form evaluated at 60 Hz and 192 kHz cancels terms of the order `w^2 = 1e-5`.
        let at_centre = section.response(fc, rate);
        assert!(
            (at_centre.re + 1.0).abs() < 1e-7 && at_centre.im.abs() < 1e-7,
            "{fc:?} {q:?} {rate:?}: {at_centre:?}"
        );
    });
}

/// Cookbook, peakingEQ: `10^(gain / 20)` at the centre, 1 at DC and at Nyquist.
#[test]
fn the_peaking_filter_has_its_gain_at_the_centre_and_unity_at_the_ends() {
    for gain_db in [12.0, 3.0, -6.0, -20.0] {
        let want = 10f64.powf(gain_db / 20.0);
        grid(|fc, q, rate| {
            let section = SecondOrder::<f64>::peaking(fc, q, Db::new(gain_db), rate).unwrap();
            assert!((gain(&section, fc, rate) - want).abs() < 1e-9 * want.max(1.0));
            assert!((gain(&section, Hz::ZERO, rate) - 1.0).abs() < 1e-9);
            assert!((gain(&section, nyquist(rate), rate) - 1.0).abs() < 1e-9);
        });
    }
}

/// Cookbook, lowShelf and highShelf: the plateau gains are the shelf's gain and 1, and the gain
/// at the cutoff is `A = 10^(gain / 40)`, half the decibels, whatever the `Q`.
#[test]
fn a_shelf_has_its_gain_on_one_side_unity_on_the_other_and_half_the_decibels_at_the_cutoff() {
    for gain_db in [12.0, 4.0, -9.0, -24.0] {
        let linear = 10f64.powf(gain_db / 20.0);
        grid(|fc, q, rate| {
            let g = Db::new(gain_db);
            let low = SecondOrder::<f64>::low_shelf(fc, q, g, rate).unwrap();
            assert!((gain(&low, Hz::ZERO, rate) - linear).abs() < 1e-9 * linear.max(1.0));
            assert!((gain(&low, nyquist(rate), rate) - 1.0).abs() < 1e-9);
            assert!((gain(&low, fc, rate) - linear.sqrt()).abs() < 1e-9 * linear.max(1.0));
            let high = SecondOrder::<f64>::high_shelf(fc, q, g, rate).unwrap();
            assert!((gain(&high, Hz::ZERO, rate) - 1.0).abs() < 1e-9);
            assert!((gain(&high, nyquist(rate), rate) - linear).abs() < 1e-9 * linear.max(1.0));
            assert!((gain(&high, fc, rate) - linear.sqrt()).abs() < 1e-9 * linear.max(1.0));
        });
    }
}

/// Smith, "Elementary Filter Sections": the poles are `R e^(+-jw)`, and the gain at `w` is
/// the unit the design scales it to.
#[test]
fn the_resonator_has_its_poles_at_r_e_to_the_plus_minus_jw_and_unit_gain_there() {
    for rate in RATES {
        for (f, r) in [(100.0, 0.9), (1_000.0, 0.99), (8_000.0, 0.5), (500.0, 0.0)] {
            let section = SecondOrder::<f64>::resonator(Hz::new(f), r, rate).unwrap();
            let w = 2.0 * PI * f / rate.get();
            let [p, n] = section.poles();
            if r > 0.0 {
                assert!((p.re - r * w.cos()).abs() < 1e-12 && (p.im - r * w.sin()).abs() < 1e-12);
                assert!((n.re - r * w.cos()).abs() < 1e-12 && (n.im + r * w.sin()).abs() < 1e-12);
            }
            assert!((section.spectral_radius() - r).abs() < 1e-9);
            assert!((gain(&section, Hz::new(f), rate) - 1.0).abs() < 1e-9);
        }
    }
}

/// The lowpass poles lie on a circle of radius `sqrt((1 - alpha) / (1 + alpha))`, `alpha =
/// sin w / (2 Q)`, for a `Q` above one half, where they are complex.
#[test]
fn the_lowpass_pole_radius_is_the_closed_form() {
    grid(|fc, q, rate| {
        if q.get() > 0.5 {
            let section = SecondOrder::<f64>::lowpass(fc, q, rate).unwrap();
            let w = 2.0 * PI * fc.get() / rate.get();
            let alpha = w.sin() / (2.0 * q.get());
            let want = ((1.0 - alpha) / (1.0 + alpha)).sqrt();
            assert!((section.spectral_radius() - want).abs() < 1e-12);
        }
    });
}

#[test]
fn every_design_is_stable() {
    grid(|fc, q, rate| {
        let g = Db::new(10.0);
        let sections = [
            SecondOrder::<f64>::lowpass(fc, q, rate),
            SecondOrder::highpass(fc, q, rate),
            SecondOrder::bandpass(fc, q, rate),
            SecondOrder::notch(fc, q, rate),
            SecondOrder::allpass(fc, q, rate),
            SecondOrder::peaking(fc, q, g, rate),
            SecondOrder::low_shelf(fc, q, -g, rate),
            SecondOrder::high_shelf(fc, q, g, rate),
        ];
        for section in sections {
            assert!(section.unwrap().spectral_radius() < 1.0);
        }
    });
}

/// `tick` realizes direct form I, `y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2
/// y[n-2]`.
#[test]
fn tick_realizes_the_difference_equation() {
    let rate = SampleRate::HZ_48000;
    let s = SecondOrder::<f64>::peaking(Hz::new(900.0), q(1.4), Db::new(9.0), rate).unwrap();
    let x = noise(600, 3);
    let got = run(&s, &x);
    let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
    for (n, &x) in x.iter().enumerate() {
        let y = s.b0 * x + s.b1 * x1 + s.b2 * x2 - s.a1 * y1 - s.a2 * y2;
        assert!((got[n] - y).abs() < 1e-12, "frame {n}");
        (x2, x1, y2, y1) = (x1, x, y1, y);
    }
}

#[test]
fn a_first_order_section_is_the_second_order_section_with_no_second_terms() {
    let rate = SampleRate::HZ_48000;
    let first = FirstOrder::<f64>::low_shelf(Hz::new(300.0), Db::new(6.0), rate).unwrap();
    let second = SecondOrder::from(first);
    let x = noise(200, 5);
    for (a, b) in run(&first, &x).iter().zip(run(&second, &x)) {
        assert!((a - b).abs() < 1e-12);
    }
    for f in [0.0, 100.0, 10_000.0] {
        let (a, b) = (
            first.response(Hz::new(f), rate),
            second.response(Hz::new(f), rate),
        );
        assert!((a.re - b.re).abs() < 1e-12 && (a.im - b.im).abs() < 1e-12);
    }
}

#[test]
fn a_cutoff_outside_zero_to_nyquist_is_refused_by_every_design() {
    let rate = SampleRate::HZ_48000;
    let refused = |r: Result<SecondOrder<f32>, DesignError>| matches!(r, Err(DesignError::Cutoff { nyquist, .. }) if nyquist == Hz::new(24_000.0));
    let g = Db::UNITY;
    for f in [0.0, -5.0, 24_000.0, 1e9, f64::NAN] {
        let f = Hz::new(f);
        assert!(refused(SecondOrder::lowpass(f, Q::BUTTERWORTH, rate)));
        assert!(refused(SecondOrder::highpass(f, Q::BUTTERWORTH, rate)));
        assert!(refused(SecondOrder::bandpass(f, Q::BUTTERWORTH, rate)));
        assert!(refused(SecondOrder::bandpass_constant_skirt_gain(
            f,
            Q::BUTTERWORTH,
            rate
        )));
        assert!(refused(SecondOrder::notch(f, Q::BUTTERWORTH, rate)));
        assert!(refused(SecondOrder::allpass(f, Q::BUTTERWORTH, rate)));
        assert!(refused(SecondOrder::peaking(f, Q::BUTTERWORTH, g, rate)));
        assert!(refused(SecondOrder::low_shelf(f, Q::BUTTERWORTH, g, rate)));
        assert!(refused(SecondOrder::high_shelf(f, Q::BUTTERWORTH, g, rate)));
        assert!(refused(SecondOrder::resonator(f, 0.5, rate)));
    }
}

#[test]
fn a_gain_or_a_radius_that_cannot_design_a_section_is_refused() {
    let rate = SampleRate::HZ_48000;
    let f = Hz::new(1_000.0);
    for g in [f64::NAN, f64::NEG_INFINITY, 250.0] {
        let r = SecondOrder::<f32>::peaking(f, Q::BUTTERWORTH, Db::new(g), rate);
        assert!(matches!(r, Err(DesignError::Gain(_))), "{g}");
        let r = SecondOrder::<f32>::low_shelf(f, Q::BUTTERWORTH, Db::new(g), rate);
        assert!(matches!(r, Err(DesignError::Gain(_))), "{g}");
    }
    for radius in [1.0, 1.5, -0.1, f64::NAN] {
        let r = SecondOrder::<f32>::resonator(f, radius, rate);
        assert!(matches!(r, Err(DesignError::Radius(_))), "{radius}");
    }
}

#[test]
fn blending_two_stable_designs_stays_stable() {
    let rate = SampleRate::HZ_48000;
    let a = SecondOrder::<f64>::lowpass(Hz::new(80.0), q(30.0), rate).unwrap();
    let b = SecondOrder::<f64>::highpass(Hz::new(18_000.0), q(30.0), rate).unwrap();
    assert_eq!(a.lerp(&b, 0, 16), a);
    assert_eq!(a.lerp(&b, 16, 16), b);
    for k in 0..=16 {
        assert!(a.lerp(&b, k, 16).spectral_radius() < 1.0, "step {k}");
    }
}

/// The reported tail covers the true ring-out: nothing after it is above the floor of the peak of
/// the impulse response; and a pole on the circle is unbounded.
#[test]
fn the_tail_covers_the_impulse_response_to_the_floor() {
    let rate = SampleRate::HZ_48000;
    for (fc, raw) in [(100.0, 0.5), (1_000.0, 8.0), (6_000.0, 30.0), (200.0, 0.2)] {
        let section = SecondOrder::<f64>::lowpass(Hz::new(fc), q(raw), rate).unwrap();
        let Tail::Finite(frames) = section.tail(Db::new(-60.0)) else {
            panic!("a lowpass has a finite tail");
        };
        let frames = frames.get();
        let h = impulse(&section, frames + 20_000);
        let peak = h.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(
            h[frames..].iter().all(|v| v.abs() <= peak * 1e-3),
            "{fc} Hz, Q {raw}"
        );
    }
    let ring = SecondOrder::<f64> {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: -2.0,
        a2: 1.0,
    };
    assert_eq!(ring.tail(Db::new(-60.0)), Tail::Unbounded);
}

/// The words a state reads are the two the transposed form stores: after one frame `x` from
/// silence, `y = b0 x`, `s0 = b1 x - a1 y` and `s1 = b2 x - a2 y`.
#[test]
fn the_state_reads_back_its_words() {
    let section = SecondOrder::<f64> {
        b0: 0.5,
        b1: 0.25,
        b2: 0.125,
        a1: -0.5,
        a2: 0.25,
    };
    let mut state = SecondOrderState::default();
    assert_eq!(state.get(), [0.0, 0.0]);
    let y = section.tick(&mut state, 2.0);
    assert_eq!(y, 1.0);
    assert_eq!(state.get(), [0.5 + 0.5, 0.25 - 0.25]);
}

/// `distance` is the sum of the absolute changes of the five coefficients, and it is not finite
/// when a coefficient is not.
#[test]
fn the_distance_is_the_sum_of_the_coefficient_changes() {
    let from = SecondOrder::<f64> {
        b0: 1.0,
        b1: 0.5,
        b2: 0.25,
        a1: -1.0,
        a2: 0.5,
    };
    let to = SecondOrder::<f64> {
        b0: 0.5,
        b1: 0.5,
        b2: -0.25,
        a1: -0.5,
        a2: 0.75,
    };
    // 0.5 + 0 + 0.5 + 0.5 + 0.25.
    assert_eq!(from.distance(&to), 1.75);
    assert_eq!(to.distance(&from), 1.75);
    assert_eq!(from.distance(&from), 0.0);
    for bad in [f64::NAN, f64::NEG_INFINITY] {
        assert!(!from.distance(&SecondOrder { b2: bad, ..to }).is_finite());
    }
}

/// The tick before the end of a ring took the states to 0, as it was.
fn tick_before<F: Real>(c: &SecondOrder<F>, state: &mut SecondOrderState<F>, x: F) -> F {
    let [s0, s1] = state.0;
    let y = c.b0 * x + s0;
    state.0 = [c.b1 * x - c.a1 * y + s1, c.b2 * x - c.a2 * y];
    y
}

/// A signal whose two states are never both under [`negligible()`] has the bits of the tick before
/// the end of a ring, in the output and in the states, over every response, `Q`, cutoff and rate
/// here.
fn unchanged_where_the_states_stay_above<F: Real>() {
    let signals: [Vec<f64>; 3] = [
        noise(8_000, 7),
        sine(8_000, Hz::new(440.0), SampleRate::HZ_48000),
        (0..8_000)
            .map(|n| if n % 2_000 < 1_000 { 1.0 } else { -0.25 })
            .collect(),
    ];
    let gain = Db::new(9.0);
    let mut frames = 0;
    for rate in RATES {
        for fc in [60.0, 440.0, 1_000.0, 9_000.0, 15_000.0] {
            for raw in [0.3, 0.8, 2.0, 12.0] {
                let (fc, q) = (Hz::new(fc), q(raw));
                let designs = [
                    SecondOrder::<F>::lowpass(fc, q, rate).unwrap(),
                    SecondOrder::<F>::highpass(fc, q, rate).unwrap(),
                    SecondOrder::<F>::bandpass(fc, q, rate).unwrap(),
                    SecondOrder::<F>::notch(fc, q, rate).unwrap(),
                    SecondOrder::<F>::allpass(fc, q, rate).unwrap(),
                    SecondOrder::<F>::peaking(fc, q, gain, rate).unwrap(),
                    SecondOrder::<F>::low_shelf(fc, q, -gain, rate).unwrap(),
                    SecondOrder::<F>::high_shelf(fc, q, gain, rate).unwrap(),
                ];
                for c in designs {
                    for signal in &signals {
                        let (mut new, mut old) =
                            (SecondOrderState::default(), SecondOrderState::default());
                        for &x in signal {
                            let x = F::from_design(x);
                            let (got, want) = (c.tick(&mut new, x), tick_before(&c, &mut old, x));
                            assert_eq!(got.into().to_bits(), want.into().to_bits());
                            assert_eq!(new, old);
                            frames += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(frames > 1_000_000);
}

#[test]
fn the_end_of_a_ring_changes_no_bit_of_a_signal_that_stays_above_the_level() {
    unchanged_where_the_states_stay_above::<f32>();
    unchanged_where_the_states_stay_above::<f64>();
}

/// A ring is the tick before the end of a ring until both states are under the level, and 0 from the
/// frame that leaves them there.
#[test]
fn a_ring_is_unchanged_down_to_the_level_and_then_0() {
    let c = SecondOrder::<f32>::lowpass(Hz::new(200.0), q(0.5), SampleRate::HZ_48000).unwrap();
    let level = negligible::<f32>();
    let (mut new, mut old) = (SecondOrderState::default(), SecondOrderState::default());
    c.tick(&mut new, 1.0);
    tick_before(&c, &mut old, 1.0);
    let mut ended = None;
    flush_denormals::with_no_denormals(|| {
        for n in 0..4_000 {
            c.tick(&mut new, 0.0);
            tick_before(&c, &mut old, 0.0);
            if old.0.iter().all(|v| v.abs() < level) {
                ended = Some(n);
                break;
            }
            assert_eq!(new, old);
        }
    });
    assert!(ended.is_some_and(|n| n > 100), "the ring reaches the level");
    assert_eq!(new.0, [0.0; 2]);
}
