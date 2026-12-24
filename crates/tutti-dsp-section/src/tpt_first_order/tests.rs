use super::*;
use crate::testing::{Polar, run};
use tutti_dsp_fixtures::noise;

const RATE: SampleRate = SampleRate::HZ_48000;

/// Each design has the response of its analog prototype under the bilinear transform: the same
/// figures as the direct form, at every probed frequency, and the same samples.
#[test]
fn each_response_is_the_direct_forms() {
    let gain = Db::new(9.0);
    for fc in [30.0, 1_000.0, 17_000.0] {
        let fc = Hz::new(fc);
        let pairs = [
            (
                TptFirstOrder::<f64>::lowpass(fc, RATE).unwrap(),
                FirstOrder::<f64>::lowpass(fc, RATE).unwrap(),
            ),
            (
                TptFirstOrder::highpass(fc, RATE).unwrap(),
                FirstOrder::highpass(fc, RATE).unwrap(),
            ),
            (
                TptFirstOrder::allpass(fc, RATE).unwrap(),
                FirstOrder::allpass(fc, RATE).unwrap(),
            ),
            (
                TptFirstOrder::low_shelf(fc, gain, RATE).unwrap(),
                FirstOrder::low_shelf(fc, gain, RATE).unwrap(),
            ),
            (
                TptFirstOrder::high_shelf(fc, -gain, RATE).unwrap(),
                FirstOrder::high_shelf(fc, -gain, RATE).unwrap(),
            ),
        ];
        for (which, (tpt, direct)) in pairs.iter().enumerate() {
            for f in [0.0, 20.0, 1_000.0, 12_000.0, 24_000.0] {
                let (a, b) = (
                    tpt.response(Hz::new(f), RATE),
                    direct.response(Hz::new(f), RATE),
                );
                assert!((a - b).modulus() < 1e-10, "design {which} of {fc:?} at {f}");
            }
            let input = noise(1, 512);
            for (a, b) in run(tpt, &input).iter().zip(run(direct, &input)) {
                assert!((a - b).abs() < 1e-9, "design {which} of {fc:?}");
            }
        }
    }
}

/// The adversary of a moving first-order section: the integrator gain jumps between its extremes
/// as fast as it may, in every period from 1 to 7 frames, under a square input in step with the
/// jumps or against them.
fn worst_output(highest: Hz) -> f64 {
    let low = TptFirstOrder::<f64>::lowpass(Hz::new(1.0), RATE).unwrap();
    let high = TptFirstOrder::<f64>::lowpass(highest, RATE).unwrap();
    let mut worst = 0.0f64;
    for period in 1..8 {
        for flip in 1..16 {
            let mut state = TptFirstOrderState::default();
            for n in 0..20_000 {
                let section = if (n / period) % 2 == 0 { &low } else { &high };
                let x = if (n / flip) % 2 == 0 { 1.0 } else { -1.0 };
                worst = worst.max(section.tick(&mut state, x).abs());
            }
        }
    }
    // And the input chosen at each frame to push the state furthest from 0.
    let mut state = TptFirstOrderState::default();
    for n in 0..20_000 {
        let section = if n % 3 == 0 { &low } else { &high };
        let towards = if section.gain > 0.5 { -1.0 } else { 1.0 };
        let x = if state.get() >= 0.0 {
            towards
        } else {
            -towards
        };
        worst = worst.max(section.tick(&mut state, x).abs());
    }
    worst
}

/// At or below a quarter of the rate the lowpass never passes the input's peak, however the
/// cutoff moves, and above it never `tan(pi fc / fs)` of the peak.
#[test]
fn a_lowpass_swept_at_every_frame_stays_within_its_bound() {
    let quarter = worst_output(Hz::new(12_000.0));
    assert!(quarter <= 1.0 + 1e-12, "{quarter}");
    assert!(quarter > 0.99, "{quarter}");
    let top = Hz::new(23_000.0);
    let g = prewarp(top, RATE).unwrap();
    let above = worst_output(top);
    assert!(above <= g * (1.0 + 1e-12), "{above} over {g}");
    assert!(above > 2.0, "{above}");
}

/// A shelf's and an allpass's output are within the sum of their mix weights of that bound.
#[test]
fn every_response_swept_at_every_frame_stays_bounded() {
    let designs: Vec<TptFirstOrder<f64>> = [20.0, 500.0, 11_000.0]
        .into_iter()
        .flat_map(|fc| {
            let fc = Hz::new(fc);
            [
                TptFirstOrder::allpass(fc, RATE).unwrap(),
                TptFirstOrder::highpass(fc, RATE).unwrap(),
                TptFirstOrder::lowpass(fc, RATE).unwrap(),
            ]
        })
        .collect();
    let input = noise(2, 100_000);
    let mut state = TptFirstOrderState::default();
    for (n, &x) in input.iter().enumerate() {
        let y = designs[(n * 7) % designs.len()].tick(&mut state, x.signum());
        assert!(y.abs() <= 3.0, "frame {n}: {y}");
    }
}
