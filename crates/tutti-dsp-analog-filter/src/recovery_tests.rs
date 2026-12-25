//! A nonlinear filter driven hard comes back: after a second at the top of its controls with loud,
//! silent and tiny input, a second at ordinary controls leaves it as a filter that was never there.

use tutti_dsp_fixtures::noise;
use tutti_units::{Drive, Hz, Mix, Normalized, Real, Resonance, SampleRate};

use super::*;
use crate::testing::RATE;

const SECOND: usize = 48_000;

/// The input of the hard second: loud, then silence, then constants and noise about the smallest
/// normal `f32`.
fn abuse() -> Vec<f64> {
    let loud = noise(SECOND, 3);
    let tiny = f64::from(f32::MIN_POSITIVE);
    (0..SECOND)
        .map(|i| match (i * 5 / SECOND, (i / 512) % 4) {
            (0 | 1, _) => loud[i],
            (2, _) => 0.0,
            (_, 0) => tiny,
            (_, 1) => -2.0 * tiny,
            (_, 2) => 3.0 * tiny,
            _ => 3.0 * tiny * loud[i],
        })
        .collect()
}

/// Runs `tick` under the hard controls and input, then beside a fresh state under the ordinary
/// ones, and asks the two to agree over the last tenth of a second of the ordinary second.
fn comes_back<F: Real, C, S: Default>(
    name: &str,
    hard: &C,
    ordinary: &C,
    tick: impl Fn(&C, &mut S, F) -> F,
) {
    let mut driven = S::default();
    for &x in &abuse() {
        tick(hard, &mut driven, F::from_design(x));
    }
    let mut fresh = S::default();
    let signal = noise(SECOND, 17);
    for (i, &x) in signal.iter().enumerate() {
        let x = F::from_design(0.5 * x);
        let a: f64 = tick(ordinary, &mut driven, x).into();
        let b: f64 = tick(ordinary, &mut fresh, x).into();
        if i >= SECOND - SECOND / 10 {
            assert!((a - b).abs() < 1e-3, "{name} frame {i}: {a} against {b}");
        }
    }
}

/// The cutoffs, in Hz, of the hard second: two inside the range and one past its top.
const HARD_CUTOFFS: [f64; 3] = [12_000.0, 16_000.0, 1e9];

fn rate() -> SampleRate {
    RATE
}

fn every_filter<F: Real>() {
    for cutoff in HARD_CUTOFFS {
        for (hard_resonance, hard_drive) in [(0.5, 1_000.0), (1.0, 1_000.0), (0.5, 1.0)] {
            let res = |r: f64| Resonance::new(r).unwrap();
            let (hard_res, soft_res) = (res(hard_resonance), res(0.5));
            let at =
                |name: &str| format!("{name} {cutoff} Hz res {hard_resonance} drive {hard_drive}");

            for saturation in [LadderSaturation::Input, LadderSaturation::PerStage] {
                let of = |cutoff: f64, resonance, drive: f64| {
                    let controls = LadderControls {
                        ladder_type: LadderType::LP24,
                        cutoff: Hz::new(cutoff),
                        resonance,
                        drive: Drive::new(drive),
                        saturation,
                    };
                    LadderCoefficients::<F>::new_clamped(&controls, rate())
                };
                comes_back(
                    &at(&format!("ladder {saturation:?}")),
                    &of(cutoff, hard_res, hard_drive),
                    &of(800.0, soft_res, 1.0),
                    |c, s, x| c.tick(s, x),
                );
            }

            let diode = |cutoff: f64, resonance, drive: f64| {
                let controls = DiodeLadderControls {
                    cutoff: Hz::new(cutoff),
                    resonance,
                    drive: Drive::new(drive),
                    saturation: DiodeSaturation::Tanh,
                };
                DiodeLadderCoefficients::<F>::new_clamped(&controls, rate())
            };
            comes_back(
                &at("diode"),
                &diode(cutoff, hard_res, hard_drive),
                &diode(800.0, soft_res, 1.0),
                |c, s, x| c.tick(s, x),
            );

            let asinh = SallenKeySaturation::Asinh {
                linear_part: Normalized::new(0.5).unwrap(),
            };
            let sallen_key = |cutoff: f64, resonance, drive: f64| {
                let controls = SallenKeyControls {
                    mode: SallenKeyMode::LowPass,
                    cutoff: Hz::new(cutoff),
                    resonance,
                    drive: Drive::new(drive),
                    saturation: asinh,
                };
                SallenKeyCoefficients::<F>::new_clamped(&controls, rate())
            };
            comes_back(
                &at("sallen-key"),
                &sallen_key(cutoff, hard_res, hard_drive),
                &sallen_key(800.0, soft_res, 1.0),
                |c, s, x| c.tick(s, x),
            );

            let svf = |cutoff: f64, resonance, drive: f64| {
                let controls = SaturatedSvfControls {
                    output: SaturatedSvfOutput::Morph(Mix::MIN),
                    cutoff: Hz::new(cutoff),
                    resonance,
                    drive: Drive::new(drive),
                    saturation: SaturatedSvfDamping::Sinh,
                };
                SaturatedSvfCoefficients::<F>::new_clamped(&controls, rate())
            };
            comes_back(
                &at("saturated svf"),
                &svf(cutoff, hard_res, hard_drive),
                &svf(800.0, soft_res, 1.0),
                |c, s, x| c.tick(s, x),
            );
        }
    }
}

#[test]
fn every_nonlinear_filter_comes_back_from_the_top_of_its_controls_in_f32() {
    every_filter::<f32>();
}

#[test]
fn every_nonlinear_filter_comes_back_from_the_top_of_its_controls_in_f64() {
    every_filter::<f64>();
}
