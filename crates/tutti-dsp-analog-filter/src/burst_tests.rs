//! A saturating filter's ring after a loud burst, against the figure of its linear regime: the
//! ladder and the Sallen-Key at any cutoff, the diode ladder up to 5 kHz. The diode ladder higher
//! up and the saturated state-variable filter ring past that figure, as their docs say.

use alloc::vec::Vec;

use tutti_dsp_section::Section;
use tutti_units::{Db, Drive, Hz, Normalized, Resonance, SampleRate};

use crate::{
    DiodeLadderCoefficients, DiodeLadderControls, DiodeSaturation, LadderCoefficients,
    LadderControls, LadderSaturation, LadderType, SallenKeyCoefficients, SallenKeyControls,
    SallenKeyMode, SallenKeySaturation,
};

const RATE: SampleRate = SampleRate::HZ_48000;

/// Bursts of peak `peak`: a square wave near the cutoff, seeded noise, and a step.
fn bursts(cutoff: f64, peak: f64) -> [Vec<f64>; 3] {
    let square = (0..2_000)
        .map(|i| {
            if (f64::from(i) * cutoff / 42_000.0).fract() < 0.5 {
                peak
            } else {
                -peak
            }
        })
        .collect();
    let noise = tutti_dsp_fixtures::noise(2_000, 3)
        .iter()
        .map(|&v| v * peak)
        .collect();
    [square, noise, alloc::vec![peak; 2_000]]
}

/// Asserts that after each burst the filter is under `floor` of the burst's peak past its tail.
fn assert_covers<S: Section<Sample = f64>>(name: &str, section: S, cutoff: f64) {
    for floor in [-60.0, -120.0] {
        let floor = Db::new(floor);
        let Some(tail) = section.tail(floor).samples() else {
            continue;
        };
        for peak in [1.0, 10.0, 100.0] {
            for burst in bursts(cutoff, peak) {
                let mut state = S::State::default();
                for &x in &burst {
                    section.tick(&mut state, x);
                }
                let level = floor.to_amplitude().get() * peak;
                let rung = (0..tail.get() + 20_000).fold(0, |rung, n| {
                    if section.tick(&mut state, 0.0).abs() > level {
                        n + 1
                    } else {
                        rung
                    }
                });
                assert!(
                    rung <= tail.get(),
                    "{name} {cutoff} Hz, peak {peak}, {floor:?}: {rung} against {}",
                    tail.get()
                );
            }
        }
    }
}

#[test]
fn the_tail_covers_the_ring_of_a_saturating_filter_after_a_loud_burst() {
    for cutoff in [500.0, 5_000.0, 15_000.0] {
        for resonance in [0.0, 0.9] {
            let resonance = Resonance::new(resonance).unwrap();
            for drive in [Drive::UNITY, Drive::new(10.0)] {
                for saturation in [LadderSaturation::Input, LadderSaturation::PerStage] {
                    let controls = LadderControls {
                        ladder_type: LadderType::LP24,
                        cutoff: Hz::new(cutoff),
                        resonance,
                        drive,
                        saturation,
                    };
                    let section = LadderCoefficients::<f64>::new(&controls, RATE).unwrap();
                    assert_covers("ladder", section, cutoff);
                }
                let controls = SallenKeyControls {
                    mode: SallenKeyMode::LowPass,
                    cutoff: Hz::new(cutoff),
                    resonance,
                    drive,
                    saturation: SallenKeySaturation::Asinh {
                        linear_part: Normalized::new(0.0).unwrap(),
                    },
                };
                let section = SallenKeyCoefficients::<f64>::new(&controls, RATE).unwrap();
                assert_covers("sallen-key", section, cutoff);
                if cutoff <= 5_000.0 {
                    let controls = DiodeLadderControls {
                        cutoff: Hz::new(cutoff),
                        resonance,
                        drive,
                        saturation: DiodeSaturation::Tanh,
                    };
                    let section = DiodeLadderCoefficients::<f64>::new(&controls, RATE).unwrap();
                    assert_covers("diode", section, cutoff);
                }
            }
        }
    }
}
