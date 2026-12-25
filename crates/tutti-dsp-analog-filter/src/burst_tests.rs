//! A saturating filter's ring after a loud burst: the ladder and the Sallen-Key against the figure
//! of their linear regime, and the diode ladder and the saturated state-variable filter, which have
//! none.

use alloc::vec::Vec;

use tutti_buffers::ChannelCount;
use tutti_dsp_section::{Filter, Section, Series, cascade_tail};
use tutti_units::{Db, Drive, Hz, Normalized, Resonance, SampleRate, Samples, Tail};

use crate::{
    DiodeLadderCoefficients, DiodeLadderControls, DiodeSaturation, LadderCoefficients,
    LadderControls, LadderSaturation, LadderType, SallenKeyCoefficients, SallenKeyControls,
    SallenKeyMode, SallenKeySaturation, SaturatedSvfCoefficients, SaturatedSvfControls,
    SaturatedSvfDamping, SaturatedSvfOutput,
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
            }
        }
    }
}

/// Every way a section or a runner states a tail, after `section` took a burst: all `expected`
/// there is a figure for.
fn assert_tails<S: Section<Sample = f64>>(name: &str, section: S, bounded: bool) {
    let floor = Db::new(-60.0);
    let mut state = S::State::default();
    for _ in 0..100 {
        section.tick(&mut state, 1.0);
    }
    let mut series = Series::with_capacity(2);
    for _ in 0..2 {
        assert!(series.push(section).is_ok());
    }
    let mut filter = Filter::new(ChannelCount::MONO, section, Samples::new(1));
    filter.jump_to_target();
    let tails = [
        ("section", section.tail(floor)),
        ("states", section.state_tail(&state, 1e-3)),
        ("cascade", cascade_tail(&[section; 2], floor)),
        ("series", series.tail(floor)),
        ("filter", filter.tail(floor)),
    ];
    for (what, tail) in tails {
        if bounded {
            assert!(tail.samples().is_some(), "{name} {what}: {tail:?}");
        } else {
            assert_eq!(tail, Tail::Unknown, "{name} {what}");
        }
    }
}

#[test]
fn a_saturating_diode_ladder_or_state_variable_filter_states_no_tail() {
    for (saturated, bounded) in [(true, false), (false, true)] {
        let controls = DiodeLadderControls {
            cutoff: Hz::new(1_000.0),
            resonance: Resonance::MIN,
            drive: Drive::UNITY,
            saturation: if saturated {
                DiodeSaturation::Tanh
            } else {
                DiodeSaturation::Linear
            },
        };
        let diode = DiodeLadderCoefficients::<f64>::new(&controls, RATE).unwrap();
        assert_tails("diode", diode, bounded);
        let controls = SaturatedSvfControls {
            output: SaturatedSvfOutput::BandPass,
            cutoff: Hz::new(1_000.0),
            resonance: Resonance::MIN,
            drive: Drive::UNITY,
            saturation: if saturated {
                SaturatedSvfDamping::Sinh
            } else {
                SaturatedSvfDamping::Linear
            },
        };
        let svf = SaturatedSvfCoefficients::<f64>::new(&controls, RATE).unwrap();
        assert_tails("svf", svf, bounded);
    }
}
