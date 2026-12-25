//! A filter's tail after its design was made milder, while the states still ring.

use alloc::vec;
use alloc::vec::Vec;

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::{Filter, Section};
use tutti_units::{Db, Drive, Hz, Resonance, SampleRate, Samples, Tail};

use crate::{
    DiodeLadderCoefficients, DiodeLadderControls, DiodeSaturation, LadderCoefficients,
    LadderControls, LadderSaturation, LadderType, SallenKeyCoefficients, SallenKeyControls,
    SallenKeyMode, SallenKeySaturation, SaturatedSvfCoefficients, SaturatedSvfControls,
    SaturatedSvfDamping, SaturatedSvfOutput,
};

const RATE: SampleRate = SampleRate::HZ_48000;

fn run<S: Section<Sample = f64>>(filter: &mut Filter<S>, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    let mono = ChannelCount::MONO;
    let mut block = Block::new(
        Planes::new(x, mono).unwrap(),
        PlanesMut::new(&mut y, mono).unwrap(),
    )
    .unwrap();
    filter.process(&mut block).unwrap();
    y
}

fn frames(tail: Tail) -> usize {
    match tail {
        Tail::Finite(n) => n.get(),
        Tail::None => 0,
        other => panic!("{other:?}"),
    }
}

/// Asserts [`Section::state_tail`] of the states `from` made of a sine covers what `to` gives of
/// them on silence, and is within `loose` times it.
fn assert_states_covered<S: Section<Sample = f64>>(name: &str, [from, to]: [S; 2], f: f64) {
    let mut state = S::State::default();
    let mut peak = 0.0f64;
    for i in 0..96_000 {
        let x = 1e-3 * (core::f64::consts::TAU * f * f64::from(i) / 48_000.0).sin();
        from.tick(&mut state, x);
        peak = peak.max(x.abs());
    }
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let level = floor.to_amplitude().get() * peak;
        let stated = frames(to.state_tail(&state, level));
        let mut left = state;
        let rung = (0..200_000).fold(0, |rung, n| {
            if to.tick(&mut left, 0.0).abs() > level {
                n + 1
            } else {
                rung
            }
        });
        assert!(rung > 0, "{name} {floor:?}: nothing rings");
        assert!(rung <= stated, "{name} {floor:?}: {rung} against {stated}");
        assert!(stated <= 3 * rung, "{name} {floor:?}: {stated} for {rung}");
    }
}

/// Feeds `from` a small sine at its cutoff, where it stays linear, takes `to`, and asserts the
/// figure covers what rings on, past `to`'s own where `beyond`, and stays within `loose` times the
/// longer of the two.
fn assert_covers<S: Section<Sample = f64>>(
    name: &str,
    [from, to]: [S; 2],
    f: f64,
    beyond: bool,
    loose: f64,
) {
    const PEAK: f64 = 1e-3;
    let x: Vec<f64> = (0..96_000)
        .map(|i| PEAK * (core::f64::consts::TAU * f * i as f64 / 48_000.0).sin())
        .collect();
    for floor in [TAIL_FLOOR, Db::new(-120.0)] {
        let mut filter = Filter::new(ChannelCount::MONO, from, Samples::new(16));
        run(&mut filter, &x);
        filter.retarget(to);
        filter.jump_to_target();
        let stated = frames(filter.tail(floor));
        let level = floor.to_amplitude().get() * PEAK;
        let out = run(&mut filter, &vec![0.0; 200_000]);
        let rung = out
            .iter()
            .rposition(|y| y.abs() > level)
            .map_or(0, |last| last + 1);
        let design = frames(to.tail(floor));
        assert!(
            !beyond || rung > design,
            "{name} {floor:?}: {rung} is within {design}"
        );
        assert!(rung <= stated, "{name} {floor:?}: {rung} against {stated}");
        assert!(
            (stated as f64) <= loose * rung.max(design) as f64,
            "{name} {floor:?}: {stated} for {rung}"
        );
    }
}

#[test]
fn the_tail_counts_what_a_resonant_filter_left_in_the_states() {
    for f in [200.0, 2_000.0] {
        for mild in [0.0, 0.3] {
            let ladder = |resonance| {
                let controls = LadderControls {
                    ladder_type: LadderType::LP24,
                    cutoff: Hz::new(f),
                    resonance: Resonance::new(resonance).unwrap(),
                    drive: Drive::UNITY,
                    saturation: LadderSaturation::Linear,
                };
                LadderCoefficients::<f64>::new(&controls, RATE).unwrap()
            };
            let diode = |resonance| {
                let controls = DiodeLadderControls {
                    cutoff: Hz::new(f),
                    resonance: Resonance::new(resonance).unwrap(),
                    drive: Drive::UNITY,
                    saturation: DiodeSaturation::Linear,
                };
                DiodeLadderCoefficients::<f64>::new(&controls, RATE).unwrap()
            };
            let sallen = |resonance| {
                let controls = SallenKeyControls {
                    mode: SallenKeyMode::LowPass,
                    cutoff: Hz::new(f),
                    resonance: Resonance::new(resonance).unwrap(),
                    drive: Drive::UNITY,
                    saturation: SallenKeySaturation::Linear,
                };
                SallenKeyCoefficients::<f64>::new(&controls, RATE).unwrap()
            };
            let svf = |resonance| {
                let controls = SaturatedSvfControls {
                    output: SaturatedSvfOutput::Morph(tutti_units::Mix::DRY),
                    cutoff: Hz::new(f),
                    resonance: Resonance::new(resonance).unwrap(),
                    drive: Drive::UNITY,
                    saturation: SaturatedSvfDamping::Linear,
                };
                SaturatedSvfCoefficients::<f64>::new(&controls, RATE).unwrap()
            };
            assert_states_covered("ladder", [ladder(0.95), ladder(mild)], f);
            assert_states_covered("diode", [diode(0.95), diode(mild)], f);
            assert_states_covered("sallen-key", [sallen(0.95), sallen(mild)], f);
            assert_states_covered("svf", [svf(0.95), svf(mild)], f);
            assert_covers("ladder", [ladder(0.95), ladder(mild)], f, false, 3.0);
            assert_covers("diode", [diode(0.95), diode(mild)], f, false, 3.0);
            assert_covers(
                "sallen-key",
                [sallen(0.95), sallen(mild)],
                f,
                mild == 0.0,
                3.0,
            );
            assert_covers("svf", [svf(0.95), svf(mild)], f, mild == 0.0, 3.0);
        }
    }
}
