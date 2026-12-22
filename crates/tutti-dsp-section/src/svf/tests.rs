use core::f64::consts::PI;

use super::*;
use crate::testing::{Polar, impulse, run};
use crate::{MAX_GAIN, negligible};
use tutti_dsp_fixtures::{noise, sine};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

const RATES: [SampleRate; 3] = [
    SampleRate::HZ_44100,
    SampleRate::HZ_48000,
    SampleRate::HZ_192000,
];
const CENTRES: [f64; 4] = [60.0, 440.0, 1_000.0, 9_000.0];
const QS: [f64; 4] = [0.3, 0.8, 2.0, 12.0];

fn q(raw: f64) -> Q {
    Q::new(raw).unwrap()
}

fn nyquist(rate: SampleRate) -> Hz {
    Hz::new(rate.get() / 2.0)
}

fn grid(mut check: impl FnMut(Hz, Q, SampleRate)) {
    for rate in RATES {
        for fc in CENTRES {
            for raw in QS {
                check(Hz::new(fc), q(raw), rate);
            }
        }
    }
}

fn close(a: Complex64, b: Complex64, tolerance: f64) -> bool {
    let diff = Complex64::new(a.re - b.re, a.im - b.im);
    diff.modulus() <= tolerance * (1.0 + b.modulus())
}

/// The figures of each response, as the Cookbook gives them for the biquad: the gain at DC,
/// Nyquist and the centre.
#[test]
fn each_response_has_the_gains_of_its_prototype() {
    grid(|fc, q, rate| {
        let gain = |s: &Svf<f64>, f: Hz| s.response(f, rate).modulus();
        let ny = nyquist(rate);
        let lowpass = Svf::<f64>::lowpass(fc, q, rate).unwrap();
        assert!((gain(&lowpass, Hz::ZERO) - 1.0).abs() < 1e-9);
        assert!(gain(&lowpass, ny) < 1e-9);
        assert!((gain(&lowpass, fc) - q.get()).abs() < 1e-9 * q.get());
        let highpass = Svf::<f64>::highpass(fc, q, rate).unwrap();
        assert!(gain(&highpass, Hz::ZERO) < 1e-9);
        assert!((gain(&highpass, ny) - 1.0).abs() < 1e-9);
        assert!((gain(&highpass, fc) - q.get()).abs() < 1e-9 * q.get());
        let peak = Svf::<f64>::bandpass(fc, q, rate).unwrap();
        assert!((gain(&peak, fc) - 1.0).abs() < 1e-9);
        let skirt = Svf::<f64>::bandpass_constant_skirt_gain(fc, q, rate).unwrap();
        assert!((gain(&skirt, fc) - q.get()).abs() < 1e-9 * q.get());
        for band in [peak, skirt] {
            assert!(gain(&band, Hz::ZERO) < 1e-9 && gain(&band, ny) < 1e-9);
        }
        let notch = Svf::<f64>::notch(fc, q, rate).unwrap();
        assert!(gain(&notch, fc) < 1e-9);
        assert!((gain(&notch, Hz::ZERO) - 1.0).abs() < 1e-9);
        let allpass = Svf::<f64>::allpass(fc, q, rate).unwrap();
        for f in [0.0, 80.0, 1_500.0, 12_000.0] {
            assert!((gain(&allpass, Hz::new(f)) - 1.0).abs() < 1e-9);
        }
    });
}

#[test]
fn the_peaking_filter_and_the_shelves_have_the_gains_of_the_cookbook() {
    for gain_db in [12.0, 4.0, -9.0, -24.0] {
        let linear = 10f64.powf(gain_db / 20.0);
        let g = Db::new(gain_db);
        grid(|fc, q, rate| {
            let gain = |s: &Svf<f64>, f: Hz| s.response(f, rate).modulus();
            let tol = 1e-9 * linear.max(1.0);
            let bell = Svf::<f64>::peaking(fc, q, g, rate).unwrap();
            assert!((gain(&bell, fc) - linear).abs() < tol);
            assert!((gain(&bell, Hz::ZERO) - 1.0).abs() < 1e-9);
            assert!((gain(&bell, nyquist(rate)) - 1.0).abs() < 1e-9);
            let low = Svf::<f64>::low_shelf(fc, q, g, rate).unwrap();
            assert!((gain(&low, Hz::ZERO) - linear).abs() < tol);
            assert!((gain(&low, nyquist(rate)) - 1.0).abs() < 1e-9);
            assert!((gain(&low, fc) - linear.sqrt()).abs() < tol);
            let high = Svf::<f64>::high_shelf(fc, q, g, rate).unwrap();
            assert!((gain(&high, Hz::ZERO) - 1.0).abs() < 1e-9);
            assert!((gain(&high, nyquist(rate)) - linear).abs() < tol);
            assert!((gain(&high, fc) - linear.sqrt()).abs() < tol);
        });
    }
}

/// The SVF of a design and the biquad of the same name and `Q` are one transfer function: their
/// responses agree to `1e-9` of `1 + |H|` (`f64`, the error being the direct form's conditioning
/// at a low cutoff), at frequencies from 3 Hz to Nyquist.
#[test]
fn the_svf_has_the_response_of_the_biquad_of_the_same_design() {
    let frequencies = [
        3.0, 40.0, 300.0, 1_000.0, 2_500.0, 8_000.0, 15_000.0, 20_000.0,
    ];
    for gain_db in [9.0, -9.0] {
        grid(|fc, q, rate| {
            let g = Db::new(gain_db);
            let pairs = [
                (Svf::lowpass(fc, q, rate), SecondOrder::lowpass(fc, q, rate)),
                (
                    Svf::highpass(fc, q, rate),
                    SecondOrder::highpass(fc, q, rate),
                ),
                (
                    Svf::bandpass(fc, q, rate),
                    SecondOrder::bandpass(fc, q, rate),
                ),
                (
                    Svf::bandpass_constant_skirt_gain(fc, q, rate),
                    SecondOrder::bandpass_constant_skirt_gain(fc, q, rate),
                ),
                (Svf::notch(fc, q, rate), SecondOrder::notch(fc, q, rate)),
                (Svf::allpass(fc, q, rate), SecondOrder::allpass(fc, q, rate)),
                (
                    Svf::peaking(fc, q, g, rate),
                    SecondOrder::peaking(fc, q, g, rate),
                ),
                (
                    Svf::low_shelf(fc, q, g, rate),
                    SecondOrder::low_shelf(fc, q, g, rate),
                ),
                (
                    Svf::high_shelf(fc, q, g, rate),
                    SecondOrder::high_shelf(fc, q, g, rate),
                ),
            ];
            for (n, (svf, biquad)) in pairs.into_iter().enumerate() {
                let (svf, biquad): (Svf<f64>, SecondOrder<f64>) = (svf.unwrap(), biquad.unwrap());
                for f in frequencies {
                    let f = Hz::new(f);
                    assert!(
                        close(svf.response(f, rate), biquad.response(f, rate), 1e-9),
                        "response {n} at {f:?}, {fc:?}, {q:?}, {rate}"
                    );
                }
            }
        });
    }
}

/// `From<Svf> for SecondOrder` is the same transfer function in direct-form coefficients.
#[test]
fn the_direct_form_of_an_svf_has_its_response() {
    let rate = SampleRate::HZ_48000;
    let svf = Svf::<f64>::peaking(Hz::new(700.0), q(1.3), Db::new(7.0), rate).unwrap();
    let biquad = SecondOrder::from(svf);
    for f in [10.0, 700.0, 5_000.0, 22_000.0] {
        let f = Hz::new(f);
        assert!(close(biquad.response(f, rate), svf.response(f, rate), 1e-9));
    }
}

/// The recurrence of `SvfCoefficients::tick` runs the biquad's difference equation: the same
/// output on noise to `1e-9` at moderate cutoffs, where both forms are well conditioned.
#[test]
fn the_svf_recurrence_agrees_with_the_biquad_on_a_signal() {
    let x = noise(2_000, 21);
    for rate in [SampleRate::HZ_44100, SampleRate::HZ_48000] {
        for fc in [300.0, 1_500.0, 8_000.0] {
            for raw in [0.5, 2.0, 8.0] {
                let svf = Svf::<f64>::peaking(Hz::new(fc), q(raw), Db::new(8.0), rate).unwrap();
                let from_svf = run(&SvfCoefficients::from(svf), &x);
                let from_biquad = run(&SecondOrder::from(svf), &x);
                for (n, (a, b)) in from_svf.iter().zip(&from_biquad).enumerate() {
                    assert!((a - b).abs() < 1e-9, "{fc} Hz, Q {raw}: frame {n}");
                }
            }
        }
    }
}

/// A lowpass of a few hertz at 192 kHz in `f32` still converges to its DC gain of 1: the
/// integrators keep the small terms the direct form's coefficients lose.
#[test]
fn a_low_cutoff_in_f32_converges_to_the_dc_gain() {
    let rate = SampleRate::HZ_192000;
    let svf = Svf::<f32>::lowpass(Hz::new(20.0), Q::BUTTERWORTH, rate).unwrap();
    let section = SvfCoefficients::from(svf);
    let mut state = SvfState::default();
    let mut y = 0.0f32;
    // Twenty radians of the 20 Hz corner (1 / (2 pi 20) seconds each): the Butterworth envelope
    // `exp(-w t / sqrt 2)` is under `1e-6` by then.
    for _ in 0..(20.0 * 192_000.0 / (2.0 * PI * 20.0)) as usize {
        y = section.tick(&mut state, 1.0);
    }
    assert!((y - 1.0).abs() < 1e-3, "{y}");
}

/// The poles of the lowpass of damping `k` at prewarped gain `g` have `|z|^2 = (1 - g k + g^2) /
/// (1 + g k + g^2)` for a `Q` above one half, and the set recovers them.
#[test]
fn the_pole_radius_is_the_closed_form() {
    grid(|fc, q, rate| {
        if q.get() > 0.5 {
            let svf = Svf::<f64>::lowpass(fc, q, rate).unwrap();
            let g = (PI * fc.get() / rate.get()).tan();
            let k = 1.0 / q.get();
            let want = ((1.0 - g * k + g * g) / (1.0 + g * k + g * g)).sqrt();
            assert!((svf.spectral_radius() - want).abs() < 1e-12);
            let set = SvfCoefficients::from(svf);
            let Tail::Finite(frames) = set.tail(Db::new(-60.0)) else {
                panic!("finite");
            };
            let h = impulse(&set, frames.get() + 30_000);
            let peak = h.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(
                h[frames.get()..].iter().all(|v| v.abs() <= peak * 1e-3),
                "{fc:?} {q:?}"
            );
        }
    });
}

/// `from_parts` over the values a named response solves is that response, and a value that cannot
/// make a stable filter is refused.
#[test]
fn a_design_from_its_parts_is_the_named_response_and_refuses_what_cannot_be_stable() {
    let rate = SampleRate::HZ_48000;
    let g = crate::design::prewarp(Hz::new(700.0), rate).unwrap();
    let k = 1.0 / 3.0;
    let parts = SvfParts {
        g,
        k,
        m0: 0.0,
        m1: 0.0,
        m2: 1.0,
    };
    assert_eq!(
        Svf::<f64>::from_parts(parts).unwrap(),
        Svf::lowpass(Hz::new(700.0), q(3.0), rate).unwrap()
    );
    assert_eq!(
        Svf::<f64>::from_parts(SvfParts {
            m0: 1.0,
            m1: -k,
            m2: -1.0,
            ..parts
        })
        .unwrap(),
        Svf::highpass(Hz::new(700.0), q(3.0), rate).unwrap()
    );
    for (g, k) in [
        (0.0, k),
        (-g, k),
        (f64::NAN, k),
        (g, 0.0),
        (g, -k),
        (g, f64::INFINITY),
    ] {
        let refused = Svf::<f64>::from_parts(SvfParts { g, k, ..parts });
        assert!(
            matches!(refused, Err(DesignError::Integrator { .. })),
            "{g} {k}: {refused:?}"
        );
    }
    for weight in [f64::NAN, f64::INFINITY] {
        let refused = Svf::<f64>::from_parts(SvfParts {
            m1: weight,
            ..parts
        });
        assert_eq!(refused, Err(DesignError::Mix), "{weight}");
    }
}

#[test]
fn the_identity_set_passes_its_input_and_has_no_tail() {
    let x = noise(50, 4);
    assert_eq!(run(&SvfCoefficients::<f64>::IDENTITY, &x), x);
    assert_eq!(
        SvfCoefficients::<f64>::IDENTITY.tail(Db::new(-60.0)),
        Tail::None
    );
}

/// The ends of a blend are the sets, and every set between two designs of a stable filter keeps
/// its poles inside the circle.
#[test]
fn blending_two_sets_ends_on_them_and_stays_stable() {
    let rate = SampleRate::HZ_48000;
    let a = SvfCoefficients::from(Svf::<f64>::lowpass(Hz::new(30.0), q(8.0), rate).unwrap());
    let b = SvfCoefficients::from(Svf::<f64>::highpass(Hz::new(12_000.0), q(8.0), rate).unwrap());
    assert_eq!(a.lerp(&b, 0, 16), a);
    assert_eq!(a.lerp(&b, 16, 16), b);
    for k in 1..16 {
        let mid = a.lerp(&b, k, 16);
        let (g, kk) = mid.prototype();
        assert!(g > 0.0 && kk > 0.0, "step {k}");
        assert!(
            !matches!(mid.tail(Db::new(-60.0)), Tail::Unbounded),
            "step {k}"
        );
    }
}

#[test]
fn a_cutoff_or_a_gain_that_cannot_design_a_filter_is_refused() {
    let rate = SampleRate::HZ_48000;
    for f in [0.0, -1.0, 24_000.0, f64::NAN] {
        let f = Hz::new(f);
        assert!(matches!(
            Svf::<f32>::lowpass(f, Q::BUTTERWORTH, rate),
            Err(DesignError::Cutoff { .. })
        ));
        assert!(matches!(
            Svf::<f32>::allpass(f, Q::BUTTERWORTH, rate),
            Err(DesignError::Cutoff { .. })
        ));
        assert!(matches!(
            Svf::<f32>::low_shelf(f, Q::BUTTERWORTH, Db::UNITY, rate),
            Err(DesignError::Cutoff { .. })
        ));
    }
    for g in [f64::NAN, 300.0, -300.0] {
        let r = Svf::<f32>::peaking(Hz::new(500.0), Q::BUTTERWORTH, Db::new(g), rate);
        assert!(matches!(r, Err(DesignError::Gain(_))), "{g}");
        let r = Svf::<f32>::high_shelf(Hz::new(500.0), Q::BUTTERWORTH, Db::new(g), rate);
        assert!(matches!(r, Err(DesignError::Gain(_))), "{g}");
    }
}

/// A sine through the recurrence comes out at the gain of the design's response.
#[test]
fn a_sine_comes_out_at_the_gain_of_the_response() {
    let rate = SampleRate::HZ_48000;
    let svf = Svf::<f64>::bandpass(Hz::new(1_000.0), q(3.0), rate).unwrap();
    let section = SvfCoefficients::from(svf);
    for f in [250.0, 1_000.0, 3_000.0] {
        let y = run(&section, &sine(48_000, Hz::new(f), rate));
        let tail = &y[24_000..];
        let amplitude = (2.0 * tail.iter().map(|v| v * v).sum::<f64>() / tail.len() as f64).sqrt();
        let want = svf.response(Hz::new(f), rate).modulus();
        assert!((amplitude - want).abs() < 1e-6, "{f} Hz");
    }
}

/// The words a state reads are the two integrators: after one frame `x` from silence the
/// trapezoidal step gives `ic1eq = 2 a2 x` and `ic2eq = 2 a3 x`.
#[test]
fn the_state_reads_back_its_integrators() {
    let set = SvfCoefficients::<f64> {
        d: 0.5,
        a2: 0.25,
        a3: 0.125,
        m0: 0.0,
        m1: 0.0,
        m2: 1.0,
    };
    let mut state = SvfState::default();
    assert_eq!(state.get(), [0.0, 0.0]);
    set.tick(&mut state, 2.0);
    assert_eq!(state.get(), [1.0, 0.5]);
}

/// `distance` is the sum of the absolute changes of the six coefficients, and it is not finite
/// when a coefficient is not.
#[test]
fn the_distance_is_the_sum_of_the_coefficient_changes() {
    let from = SvfCoefficients::<f64> {
        d: 0.5,
        a2: 0.25,
        a3: 0.125,
        m0: 0.0,
        m1: 0.5,
        m2: 1.0,
    };
    let to = SvfCoefficients::<f64> {
        d: 0.25,
        a2: 0.5,
        a3: 0.125,
        m0: 1.0,
        m1: -0.5,
        m2: 0.5,
    };
    // 0.25 + 0.25 + 0 + 1 + 1 + 0.5.
    assert_eq!(from.distance(&to), 3.0);
    assert_eq!(to.distance(&from), 3.0);
    assert_eq!(from.distance(&from), 0.0);
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(
            !from
                .distance(&SvfCoefficients { m2: bad, ..to })
                .is_finite()
        );
    }
}

/// One sample at a time with the cutoff moved by `with_integrator_gain` is the block path of a
/// filter at a constant cutoff, bit for bit: the same `g`, the same `k` and mix, the same
/// recurrence.
#[test]
fn the_per_sample_path_is_the_block_path_at_a_constant_cutoff() {
    use crate::Filter;
    use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    use tutti_units::Samples;

    fn check<F: Real + tutti_buffers::Float>(input: &[F]) {
        let rate = SampleRate::HZ_48000;
        for (cutoff, raw) in [(80.0, 0.7), (1_000.0, 5.0), (15_000.0, 30.0)] {
            let design = Svf::<F>::lowpass(Hz::new(cutoff), q(raw), rate).unwrap();
            // Redesigned from a different cutoff each sample, ending on `cutoff`.
            let other = Svf::<F>::lowpass(Hz::new(3_000.0), q(raw), rate).unwrap();
            let g = IntegratorGain::from_cutoff(Hz::new(cutoff), rate).unwrap();
            let per_sample = SvfCoefficients::from(other.with_integrator_gain(g));
            assert_eq!(per_sample, SvfCoefficients::from(design));
            let mut state = SvfState::default();
            let each: Vec<F> = input
                .iter()
                .map(|&x| per_sample.tick(&mut state, x))
                .collect();
            let mut filter = Filter::new(ChannelCount::MONO, per_sample, Samples::new(16));
            let mut block_out = vec![F::ZERO; input.len()];
            let mut block = Block::new(
                Planes::new(input, ChannelCount::MONO).unwrap(),
                PlanesMut::new(&mut block_out, ChannelCount::MONO).unwrap(),
            )
            .unwrap();
            filter.process(&mut block).unwrap();
            assert!(each == block_out, "{cutoff} Hz, Q {raw}");
        }
    }
    check::<f64>(&noise(2_000, 5));
    let narrow: Vec<f32> = noise(2_000, 5).into_iter().map(|x| x as f32).collect();
    check::<f32>(&narrow);
}

#[test]
fn an_integrator_gain_is_finite_and_above_zero() {
    check_range_contract(&RangeContract {
        new: IntegratorGain::new,
        get: IntegratorGain::get,
        valid: &[f64::MIN_POSITIVE, 1e-3, 1.0, 4.2, f64::MAX],
        invalid: &[0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
}

/// A cutoff is placed by `tan(pi f / rate)`, and one at or beyond Nyquist is refused with the
/// named error.
#[test]
fn an_integrator_gain_from_a_cutoff_is_the_prewarp() {
    let rate = SampleRate::HZ_48000;
    for f in [20.0, 1_000.0, 12_000.0, 20_000.0] {
        let g = IntegratorGain::from_cutoff(Hz::new(f), rate).unwrap();
        assert_eq!(g.get(), prewarp(Hz::new(f), rate).unwrap());
    }
    for f in [0.0, -5.0, 24_000.0, f64::NAN] {
        assert!(matches!(
            IntegratorGain::from_cutoff(Hz::new(f), rate),
            Err(DesignError::Cutoff { .. })
        ));
    }
}

/// A cutoff that changes every sample between the extremes (20 Hz and 20 kHz at 48 kHz, `g` from
/// 0.0013 to 4.2), or sweeps through them as a sine of 1 kHz or 7 kHz, on noise in `-1..1`, keeps
/// a lowpass finite with the output under `3 + 6 sqrt(Q)`. The gain of a resonance grows with `Q`,
/// so the bound does. Measured over 100,000 frames the largest outputs (alternating every sample,
/// the worst of the three) are 2.3 at `Q` 0.5, 5.7 at 2, 15.1 at 10 and 46.4 at 100, against
/// bounds of 7.2, 11.5, 22.0 and 63: at least 1.3 times the measurement. The recurrence is
/// time-varying, so the bound is a measurement over these cases and not a proof.
#[test]
fn an_svf_retargeted_every_sample_stays_bounded() {
    let rate = SampleRate::HZ_48000;
    let input = noise(100_000, 9);
    for raw in [0.5, 2.0, 10.0, 100.0] {
        let bound = 3.0 + 6.0 * <f64 as Real>::sqrt(raw);
        let svf = Svf::<f64>::lowpass(Hz::new(1_000.0), q(raw), rate).unwrap();
        for mode in 0..3 {
            let mut state = SvfState::default();
            for (n, &x) in input.iter().enumerate() {
                let cutoff = match mode {
                    0 => [20.0, 20_000.0][n % 2],
                    _ => {
                        let modulator_hz = if mode == 1 { 1_000.0 } else { 7_000.0 };
                        let phase = 2.0 * PI * modulator_hz * n as f64 / 48_000.0;
                        // Geometric sweep from 20 Hz to 20 kHz.
                        20.0 * <f64 as Real>::powf(1_000.0, 0.5 + 0.5 * phase.sin())
                    }
                };
                let g = IntegratorGain::from_cutoff(Hz::new(cutoff), rate).unwrap();
                let coefficients = SvfCoefficients::from(svf.with_integrator_gain(g));
                let y = coefficients.tick(&mut state, x);
                assert!(y.is_finite(), "Q {raw}, mode {mode}, frame {n}");
                assert!(y.abs() < bound, "Q {raw}, mode {mode}, frame {n}: {y}");
            }
        }
    }
}

/// The coefficients of step `k` of `n` are each `a (1 - t) + b t` with `t = k / n` taken in `f64`
/// and rounded to the width, and step `n` is the target: the values a `Ramp` of a design gives
/// for any `F: Real`, with no `Lerp` bound on `F`.
#[test]
fn a_ramp_of_coefficients_is_the_linear_blend_of_each_coefficient() {
    fn check<F: Real>() {
        let rate = SampleRate::HZ_48000;
        let from = SvfCoefficients::from(Svf::<F>::lowpass(Hz::new(200.0), q(0.7), rate).unwrap());
        let to = SvfCoefficients::from(Svf::<F>::highpass(Hz::new(5_000.0), q(4.0), rate).unwrap());
        let n = 16;
        for k in 0..=n {
            let t = F::from_design(f64::from(k) / f64::from(n));
            let blend = |a: F, b: F| a * (F::ONE - t) + b * t;
            let expected = SvfCoefficients {
                d: blend(from.d, to.d),
                a2: blend(from.a2, to.a2),
                a3: blend(from.a3, to.a3),
                m0: blend(from.m0, to.m0),
                m1: blend(from.m1, to.m1),
                m2: blend(from.m2, to.m2),
            };
            assert_eq!(from.lerp(&to, k, n), expected, "step {k}");
        }
        assert_eq!(from.lerp(&to, n, n), to);
    }
    check::<f32>();
    check::<f64>();
}

type Design<F> = (
    fn(Hz, Q, SampleRate) -> Result<Svf<F>, DesignError>,
    fn(Hz, Q, SampleRate) -> Svf<F>,
);

fn designs<F: Real>() -> [Design<F>; 6] {
    [
        (Svf::lowpass, Svf::lowpass_clamped),
        (Svf::highpass, Svf::highpass_clamped),
        (Svf::bandpass, Svf::bandpass_clamped),
        (
            Svf::bandpass_constant_skirt_gain,
            Svf::bandpass_constant_skirt_gain_clamped,
        ),
        (Svf::notch, Svf::notch_clamped),
        (Svf::allpass, Svf::allpass_clamped),
    ]
}

const EXTREME_RATES: [f64; 5] = [8_000.0, 44_100.0, 192_000.0, 768_000.0, 3.0];

fn extreme_rates() -> impl Iterator<Item = SampleRate> {
    EXTREME_RATES
        .into_iter()
        .map(|r| SampleRate::new(r).unwrap())
}

#[test]
fn a_clamped_design_inside_the_ranges_is_the_fallible_design() {
    for (design, clamped) in designs::<f64>() {
        grid(|fc, q, rate| {
            assert_eq!(clamped(fc, q, rate), design(fc, q, rate).unwrap());
        });
    }
    for (design, clamped) in designs::<f32>() {
        grid(|fc, q, rate| {
            assert_eq!(clamped(fc, q, rate), design(fc, q, rate).unwrap());
        });
    }
}

#[test]
fn a_clamped_design_outside_the_ranges_is_the_design_at_the_nearest_edge() {
    for (design, clamped) in designs::<f64>() {
        for rate in extreme_rates() {
            let band = Svf::<f64>::cutoff_range(rate);
            let (low, high) = (*band.start(), *band.end());
            let (min_q, max_q) = (Svf::<f64>::MIN_Q, Svf::<f64>::MAX_Q);
            let cases = [
                (Hz::new(0.0), q(1.0), low, q(1.0)),
                (Hz::new(-50.0), q(1.0), low, q(1.0)),
                (Hz::new(f64::NEG_INFINITY), q(1.0), low, q(1.0)),
                (Hz::new(f64::NAN), q(1.0), low, q(1.0)),
                (Hz::new(rate.get()), q(1.0), high, q(1.0)),
                (Hz::new(f64::INFINITY), q(1.0), high, q(1.0)),
                (high, Q::MIN, high, min_q),
                (low, Q::new(1e-3).unwrap(), low, min_q),
                (low, Q::MAX, low, max_q),
                (low, Q::new(1e6).unwrap(), low, max_q),
            ];
            for (cutoff, resonance, edge, edge_q) in cases {
                assert_eq!(
                    clamped(cutoff, resonance, rate),
                    design(edge, edge_q, rate).unwrap(),
                    "cutoff {cutoff:?}, q {resonance:?}, rate {rate:?}",
                );
            }
        }
    }
}

#[test]
fn a_clamped_design_at_every_corner_is_stable_and_finite_in_both_floats() {
    fn corners<F: Real>() {
        for (_, clamped) in designs::<F>() {
            for rate in extreme_rates() {
                let band = Svf::<F>::cutoff_range(rate);
                for cutoff in [*band.start(), *band.end(), Hz::new(f64::NAN)] {
                    for resonance in [Svf::<F>::MIN_Q, Q::BUTTERWORTH, Svf::<F>::MAX_Q] {
                        let svf = clamped(cutoff, resonance, rate);
                        assert!(
                            svf.spectral_radius() < 1.0,
                            "radius {} at {cutoff:?}, {resonance:?}, {rate:?}",
                            svf.spectral_radius()
                        );
                        let set = SvfCoefficients::from(svf);
                        let mut state = SvfState::default();
                        for x in noise(7, 512) {
                            let y = set.tick(&mut state, F::from_design(x));
                            assert!(y.is_finite(), "{cutoff:?}, {resonance:?}, {rate:?}");
                        }
                    }
                }
            }
        }
    }
    corners::<f32>();
    corners::<f64>();
}

#[test]
fn the_cutoff_range_lies_inside_what_the_fallible_designs_accept() {
    for rate in extreme_rates() {
        let band = Svf::<f64>::cutoff_range(rate);
        assert!(band.start() <= band.end());
        for edge in [*band.start(), *band.end()] {
            assert!(Svf::<f64>::lowpass(edge, Q::BUTTERWORTH, rate).is_ok());
        }
    }
    let rate = SampleRate::HZ_48000;
    assert_eq!(
        *Svf::<f64>::cutoff_range(rate).start(),
        Svf::<f64>::MIN_CUTOFF
    );
    assert_eq!(
        Svf::<f64>::cutoff_range(rate).end().get(),
        Svf::<f64>::MAX_CUTOFF_OF_RATE * 48_000.0
    );
}

type GainDesign<F> = (
    fn(Hz, Q, Db, SampleRate) -> Result<Svf<F>, DesignError>,
    fn(Hz, Q, Db, SampleRate) -> Svf<F>,
);

fn gain_designs<F: Real>() -> [GainDesign<F>; 3] {
    [
        (Svf::peaking, Svf::peaking_clamped),
        (Svf::low_shelf, Svf::low_shelf_clamped),
        (Svf::high_shelf, Svf::high_shelf_clamped),
    ]
}

const GAINS: [f64; 6] = [-24.0, -6.0, 0.0, 3.0, 12.0, 24.0];

/// Inside the ranges, where the damping needs no move, a clamped gain design is the fallible one.
#[test]
fn a_clamped_gain_design_inside_the_ranges_is_the_fallible_design() {
    for (design, clamped) in gain_designs::<f64>() {
        for gain in GAINS {
            grid(|fc, q, rate| {
                let gain = Db::new(gain);
                assert_eq!(
                    clamped(fc, q, gain, rate),
                    design(fc, q, gain, rate).unwrap()
                );
            });
        }
    }
    for (design, clamped) in gain_designs::<f32>() {
        for gain in GAINS {
            grid(|fc, q, rate| {
                let gain = Db::new(gain);
                assert_eq!(
                    clamped(fc, q, gain, rate),
                    design(fc, q, gain, rate).unwrap()
                );
            });
        }
    }
}

/// A gain past MAX_GAIN, or not finite, is refused by the fallible design and moved to the edge by the
/// clamped one; a NaN gain reads as 0 dB, a cutoff and a Q move as for the other designs. At the edge
/// a shelf is the fallible design; a peaking filter's damping `1 / (Q A)` has left its range there,
/// so it is moved back (see `a_clamped_peaking_filter_keeps_its_damping_in_range`).
#[test]
fn a_clamped_gain_design_outside_the_ranges_is_the_design_at_the_nearest_edge() {
    let rate = SampleRate::HZ_48000;
    let high = *Svf::<f64>::cutoff_range(rate).end();
    for (design, clamped) in gain_designs::<f64>() {
        let designed = |gain: f64| design(Hz::new(1_000.0), Q::BUTTERWORTH, Db::new(gain), rate);
        let asked = |gain: f64| clamped(Hz::new(1_000.0), Q::BUTTERWORTH, Db::new(gain), rate);
        for (gain, edge) in [
            (201.0, MAX_GAIN.get()),
            (1e300, MAX_GAIN.get()),
            (f64::INFINITY, MAX_GAIN.get()),
            (-201.0, -MAX_GAIN.get()),
            (f64::NEG_INFINITY, -MAX_GAIN.get()),
            (f64::NAN, 0.0),
        ] {
            assert!(designed(gain).is_err(), "{gain}");
            assert_eq!(asked(gain), asked(edge), "{gain}");
        }
        assert_eq!(
            clamped(Hz::new(1e9), Q::BUTTERWORTH, Db::new(6.0), rate),
            design(high, Q::BUTTERWORTH, Db::new(6.0), rate).unwrap()
        );
        assert_eq!(
            clamped(Hz::new(1_000.0), Q::MAX, Db::new(6.0), rate),
            clamped(Hz::new(1_000.0), Svf::<f64>::MAX_Q, Db::new(6.0), rate)
        );
    }
}

/// At every corner of the cutoff, Q and gain ranges a clamped gain design is stable and finite in both
/// floats.
#[test]
fn a_clamped_gain_design_at_every_corner_is_stable_and_finite_in_both_floats() {
    fn corners<F: Real>() {
        for (_, clamped) in gain_designs::<F>() {
            for rate in extreme_rates() {
                let band = Svf::<F>::cutoff_range(rate);
                for cutoff in [*band.start(), *band.end(), Hz::new(f64::NAN)] {
                    for resonance in [Svf::<F>::MIN_Q, Q::BUTTERWORTH, Svf::<F>::MAX_Q] {
                        for gain in [-MAX_GAIN.get(), 0.0, MAX_GAIN.get(), f64::NAN] {
                            let svf = clamped(cutoff, resonance, Db::new(gain), rate);
                            assert!(
                                svf.spectral_radius() < 1.0,
                                "radius {} at {cutoff:?}, {resonance:?}, {gain}, {rate:?}",
                                svf.spectral_radius()
                            );
                            let set = SvfCoefficients::from(svf);
                            let mut state = SvfState::default();
                            for x in noise(7, 512) {
                                let y = set.tick(&mut state, F::from_design(x));
                                assert!(
                                    y.is_finite(),
                                    "{cutoff:?}, {resonance:?}, {gain}, {rate:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    corners::<f32>();
    corners::<f64>();
}

/// A deep boost with a high Q has a damping `1 / (Q A)` under `1 / MAX_Q`; the clamped design keeps it
/// at that bound, and a deep cut with a low Q has one over `1 / MIN_Q`, kept at that bound too.
#[test]
fn a_clamped_peaking_filter_keeps_its_damping_in_range() {
    let rate = SampleRate::HZ_48000;
    let peaking =
        |q: Q, gain: f64| Svf::<f64>::peaking_clamped(Hz::new(1_000.0), q, Db::new(gain), rate);
    let (low, high) = (1.0 / Svf::<f64>::MAX_Q.get(), 1.0 / Svf::<f64>::MIN_Q.get());
    assert_eq!(peaking(Q::BUTTERWORTH, MAX_GAIN.get()).k, low);
    assert_eq!(peaking(Svf::<f64>::MIN_Q, -MAX_GAIN.get()).k, high);
    // Where the damping needs no move the gain at the centre is `A^2`, here 100 dB.
    let centre = peaking(Q::BUTTERWORTH, 100.0)
        .response(Hz::new(1_000.0), rate)
        .modulus();
    assert!((centre / 1e5 - 1.0).abs() < 1e-6, "{centre}");
    let shelf = Svf::<f64>::low_shelf_clamped(Hz::new(1_000.0), Q::BUTTERWORTH, MAX_GAIN, rate);
    assert_eq!(
        shelf,
        Svf::<f64>::low_shelf(Hz::new(1_000.0), Q::BUTTERWORTH, MAX_GAIN, rate).unwrap()
    );
}

/// The tick before the end of a ring took the states to 0, as it was.
fn tick_before<F: Real>(c: &SvfCoefficients<F>, state: &mut SvfState<F>, x: F) -> F {
    let SvfState { ic1eq, ic2eq } = *state;
    let v3 = x - ic2eq;
    let v1 = ic1eq + (c.a2 * v3 - c.d * ic1eq);
    let v2 = ic2eq + (c.a2 * ic1eq + c.a3 * v3);
    *state = SvfState {
        ic1eq: v1 + v1 - ic1eq,
        ic2eq: v2 + v2 - ic2eq,
    };
    c.m0 * x + c.m1 * v1 + c.m2 * v2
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
        for fc in [20.0, 60.0, 440.0, 1_000.0, 9_000.0, 15_000.0] {
            for raw in [0.3, 0.8, 2.0, 12.0, 100.0] {
                let (fc, q) = (Hz::new(fc), q(raw));
                let designs = [
                    Svf::<F>::lowpass(fc, q, rate).unwrap(),
                    Svf::<F>::highpass(fc, q, rate).unwrap(),
                    Svf::<F>::bandpass(fc, q, rate).unwrap(),
                    Svf::<F>::notch(fc, q, rate).unwrap(),
                    Svf::<F>::allpass(fc, q, rate).unwrap(),
                    Svf::<F>::peaking(fc, q, gain, rate).unwrap(),
                    Svf::<F>::low_shelf(fc, q, -gain, rate).unwrap(),
                    Svf::<F>::high_shelf(fc, q, gain, rate).unwrap(),
                ];
                for design in designs {
                    let c = SvfCoefficients::from(design);
                    for signal in &signals {
                        let (mut new, mut old) = (SvfState::default(), SvfState::default());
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
    let c = SvfCoefficients::from(
        Svf::<f32>::lowpass(Hz::new(1_000.0), q(2.0), SampleRate::HZ_48000).unwrap(),
    );
    let level = negligible::<f32>();
    let (mut new, mut old) = (SvfState::default(), SvfState::default());
    c.tick(&mut new, 1.0);
    tick_before(&c, &mut old, 1.0);
    let mut ended = None;
    flush_denormals::with_no_denormals(|| {
        for n in 0..4_000 {
            c.tick(&mut new, 0.0);
            tick_before(&c, &mut old, 0.0);
            if old.get().iter().all(|v| v.abs() < level) {
                ended = Some(n);
                break;
            }
            assert_eq!(new, old);
        }
    });
    assert!(ended.is_some_and(|n| n > 100), "the ring reaches the level");
    assert_eq!(new.get(), [0.0; 2]);
}
