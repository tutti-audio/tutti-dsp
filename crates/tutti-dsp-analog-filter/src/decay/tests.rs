//! The tail of each model in its linear regime: the worst input of peak 1 (the response's signs
//! reversed) is under the floor from the stated frame on, and the figure is within a stated factor
//! of the measured ring-out. A saturating model is covered at a small amplitude, where its
//! saturators are the identity to the order of the amplitude squared.

use tutti_dsp_fixtures::assert_tail_covers_worst_input;
use tutti_dsp_section::Section;
use tutti_units::{Db, Drive, Hz, Mix, Normalized, Resonance, SampleRate, Tail};

use crate::{
    DiodeLadderCoefficients, DiodeLadderControls, DiodeSaturation, LadderCoefficients,
    LadderControls, LadderSaturation, LadderType, SallenKeyCoefficients, SallenKeyControls,
    SallenKeyMode, SallenKeySaturation, SaturatedSvfCoefficients, SaturatedSvfControls,
    SaturatedSvfDamping, SaturatedSvfOutput,
};

const RATE: SampleRate = SampleRate::HZ_48000;
const FLOORS: [f64; 2] = [-60.0, -120.0];
/// The longest tail a case simulates; a longer one is checked to be finite and no more.
const SIMULATED: usize = 400_000;
const CUTOFFS: [f64; 3] = [30.0, 1_000.0, 20_000.0];

fn run<S: Section<Sample = f64>>(section: &S, input: &[f64]) -> Vec<f64> {
    let mut state = S::State::default();
    input.iter().map(|&x| section.tick(&mut state, x)).collect()
}

/// The response, `frames` long.
fn impulse<S: Section<Sample = f64>>(section: &S, frames: usize) -> Vec<f64> {
    let mut input = vec![0.0; frames];
    input[0] = 1.0;
    run(section, &input)
}

/// The least `n` for which the response past frame `n` sums to at most `floor`.
fn measured(h: &[f64], floor: f64) -> usize {
    let mut sum = 0.0;
    for (k, v) in h.iter().enumerate().rev() {
        sum += v.abs();
        if sum > floor {
            return k;
        }
    }
    0
}

/// The figure of `section` at `floor` dB against the worst input scaled to `amplitude` (1 for a linear
/// model), and the ratio of it to the measured ring-out of `linear`, the same design with no
/// saturator, whose response the section's is at a small amplitude.
fn check<S: Section<Sample = f64>, L: Section<Sample = f64>>(
    name: &str,
    section: &S,
    linear: &L,
    floor: f64,
    amplitude: f64,
    within: f64,
) {
    let db = Db::new(floor);
    let stated = match section.tail(db) {
        Tail::Finite(frames) => frames.get(),
        Tail::None => 0,
        other => panic!("{name}: {other:?} at {floor} dB"),
    };
    assert_eq!(linear.tail(db), section.tail(db), "{name}");
    if stated > SIMULATED {
        return;
    }
    let length = stated.max(64);
    let h = impulse(linear, stated + length + 1);
    assert_tail_covers_worst_input(
        &std::format!("{name} at {floor} dB"),
        &[&h],
        stated,
        db,
        length,
        |x| {
            let small: Vec<f64> = x.iter().map(|v| v * amplitude).collect();
            vec![
                run(section, &small)
                    .into_iter()
                    .map(|y| y / amplitude)
                    .collect(),
            ]
        },
    );
    let measured = measured(&h, db.to_amplitude().get());
    eprintln!(
        "RATIO {} {:.2}",
        name,
        stated as f64 / measured.max(1) as f64
    );
    assert!(
        stated as f64 <= within * measured as f64 + 3.0,
        "{name} at {floor} dB: stated {stated}, measured {measured}"
    );
}

/// The weight bounds the weighted sum of the response of `section`, and is infinite past the radius.
fn check_weight<S: Section<Sample = f64>>(name: &str, section: &S) {
    let radius = section.radius();
    let h = impulse(section, 40_000);
    for fraction in [0.0, 0.5, 0.9, 0.99] {
        let s = 1.0 + fraction * (1.0 / radius - 1.0);
        let sum: f64 = h
            .iter()
            .enumerate()
            // A recursion that has reached its subnormal limit cycle is rounding, not response.
            .filter(|(_, v)| v.abs() > 1e-200)
            .map(|(n, v)| {
                <f64 as tutti_units::Real>::exp(
                    <f64 as tutti_units::Real>::ln(v.abs())
                        + n as f64 * <f64 as tutti_units::Real>::ln(s),
                )
            })
            .sum();
        let weight = section.weight(s);
        assert!(
            weight >= sum * (1.0 - 1e-9),
            "{name}, s {s}: {weight} under {sum}"
        );
    }
    assert!(section.weight(1.0001 / radius).is_infinite(), "{name}");
}

const SMALL: f64 = 1e-4;

fn ladder(
    ladder_type: LadderType,
    cutoff: f64,
    resonance: f64,
    saturation: LadderSaturation,
) -> LadderCoefficients<f64> {
    LadderCoefficients::new(
        &LadderControls {
            ladder_type,
            cutoff: Hz::new(cutoff),
            resonance: Resonance::new(resonance).unwrap(),
            drive: Drive::UNITY,
            saturation,
        },
        RATE,
    )
    .unwrap()
}

/// The Moog ladder: every tap, cutoffs from 30 Hz to near Nyquist, the resonance from 0 (a pole of
/// multiplicity 4) to 0.99, and the saturating models at a small amplitude.
#[test]
fn the_ladder_tail_covers_the_worst_input() {
    for ladder_type in [
        LadderType::LP12,
        LadderType::LP24,
        LadderType::HP12,
        LadderType::HP24,
    ] {
        for cutoff in CUTOFFS {
            for resonance in [0.0, 0.5, 0.9, 0.99] {
                let name = std::format!("{ladder_type:?} {cutoff} Hz, resonance {resonance}");
                let linear = ladder(ladder_type, cutoff, resonance, LadderSaturation::Linear);
                for floor in FLOORS {
                    check(&name, &linear, &linear, floor, 1.0, 1.6);
                }
                if cutoff == 1_000.0 {
                    check_weight(&name, &linear);
                }
                for saturation in [LadderSaturation::Input, LadderSaturation::PerStage] {
                    let saturating = ladder(ladder_type, cutoff, resonance, saturation);
                    check(&name, &saturating, &linear, -60.0, SMALL, 1.6);
                }
            }
        }
    }
}

/// The ladder at the edge of oscillation is unbounded, and just under it is long and finite.
#[test]
fn the_ladder_tail_is_unbounded_from_a_resonance_of_one() {
    let at_one = ladder(LadderType::LP24, 1_000.0, 1.0, LadderSaturation::Linear);
    assert_eq!(at_one.tail(Db::new(-60.0)), Tail::Unbounded);
    let under = ladder(LadderType::LP24, 1_000.0, 0.999, LadderSaturation::Linear);
    assert!(matches!(under.tail(Db::new(-60.0)), Tail::Finite(_)));
}

fn sallen_key(
    mode: SallenKeyMode,
    cutoff: f64,
    resonance: f64,
    saturation: SallenKeySaturation,
) -> SallenKeyCoefficients<f64> {
    SallenKeyCoefficients::new(
        &SallenKeyControls {
            mode,
            cutoff: Hz::new(cutoff),
            resonance: Resonance::new(resonance).unwrap(),
            drive: Drive::UNITY,
            saturation,
        },
        RATE,
    )
    .unwrap()
}

/// The Sallen-Key filter: every input, resonance from 0 (a repeated pole) to 0.99, the asinh
/// saturator at a small amplitude.
#[test]
fn the_sallen_key_tail_covers_the_worst_input_within_one_and_a_half() {
    let asinh = SallenKeySaturation::Asinh {
        linear_part: Normalized::new(0.3).unwrap(),
    };
    for mode in [
        SallenKeyMode::LowPass,
        SallenKeyMode::BandPass,
        SallenKeyMode::HighPass,
    ] {
        for cutoff in CUTOFFS {
            for resonance in [0.0, 0.5, 0.9, 0.99] {
                let name = std::format!("{mode:?} {cutoff} Hz, resonance {resonance}");
                let linear = sallen_key(mode, cutoff, resonance, SallenKeySaturation::Linear);
                for floor in FLOORS {
                    check(&name, &linear, &linear, floor, 1.0, 1.5);
                }
                if cutoff == 1_000.0 {
                    check_weight(&name, &linear);
                }
                let saturating = sallen_key(mode, cutoff, resonance, asinh);
                check(&name, &saturating, &linear, -60.0, SMALL, 1.5);
            }
        }
    }
    let at_one = sallen_key(
        SallenKeyMode::LowPass,
        1_000.0,
        1.0,
        SallenKeySaturation::Linear,
    );
    assert_eq!(at_one.tail(Db::new(-60.0)), Tail::Unbounded);
}

fn state_variable(
    output: SaturatedSvfOutput,
    cutoff: f64,
    resonance: f64,
    saturation: SaturatedSvfDamping,
) -> SaturatedSvfCoefficients<f64> {
    SaturatedSvfCoefficients::new(
        &SaturatedSvfControls {
            output,
            cutoff: Hz::new(cutoff),
            resonance: Resonance::new(resonance).unwrap(),
            drive: Drive::UNITY,
            saturation,
        },
        RATE,
    )
    .unwrap()
}

/// The saturated state-variable filter: low-pass, notch, high-pass and band-pass outputs, the damping
/// from 1 to 0.01, and the antisaturator at a small amplitude.
#[test]
fn the_saturated_state_variable_tail_covers_the_worst_input_within_one_and_a_half() {
    let outputs = [
        SaturatedSvfOutput::Morph(Mix::new(0.0).unwrap()),
        SaturatedSvfOutput::Morph(Mix::new(0.5).unwrap()),
        SaturatedSvfOutput::Morph(Mix::new(1.0).unwrap()),
        SaturatedSvfOutput::BandPass,
    ];
    for output in outputs {
        for cutoff in CUTOFFS {
            for resonance in [0.0, 0.5, 0.9, 0.99] {
                let name = std::format!("{output:?} {cutoff} Hz, resonance {resonance}");
                let linear = state_variable(output, cutoff, resonance, SaturatedSvfDamping::Linear);
                for floor in FLOORS {
                    check(&name, &linear, &linear, floor, 1.0, 1.5);
                }
                if cutoff == 1_000.0 {
                    check_weight(&name, &linear);
                }
                let saturating =
                    state_variable(output, cutoff, resonance, SaturatedSvfDamping::Sinh);
                check(&name, &saturating, &linear, -60.0, SMALL, 1.5);
            }
        }
    }
    let undamped = state_variable(
        SaturatedSvfOutput::BandPass,
        1_000.0,
        1.0,
        SaturatedSvfDamping::Linear,
    );
    assert_eq!(undamped.tail(Db::new(-60.0)), Tail::Unbounded);
}

fn diode(cutoff: f64, resonance: f64, saturation: DiodeSaturation) -> DiodeLadderCoefficients<f64> {
    DiodeLadderCoefficients::new(
        &DiodeLadderControls {
            cutoff: Hz::new(cutoff),
            resonance: Resonance::new(resonance).unwrap(),
            drive: Drive::UNITY,
            saturation,
        },
        RATE,
    )
    .unwrap()
}

/// The diode ladder: resonance from 0 to 0.99 and the `tanh` model at a small amplitude.
#[test]
fn the_diode_ladder_tail_covers_the_worst_input() {
    for cutoff in CUTOFFS {
        for resonance in [0.0, 0.25, 0.5, 0.9, 0.99] {
            let name = std::format!("diode {cutoff} Hz, resonance {resonance}");
            let linear = diode(cutoff, resonance, DiodeSaturation::Linear);
            for floor in FLOORS {
                check(&name, &linear, &linear, floor, 1.0, 1.6);
            }
            if cutoff == 1_000.0 {
                check_weight(&name, &linear);
            }
            let saturating = diode(cutoff, resonance, DiodeSaturation::Tanh);
            check(&name, &saturating, &linear, -60.0, SMALL, 1.6);
        }
    }
    assert_eq!(
        diode(1_000.0, 1.0, DiodeSaturation::Linear).tail(Db::new(-60.0)),
        Tail::Unbounded
    );
}

/// The drive scales the response, and so its sum: a design at drive 8 has a longer tail than at
/// drive 1 by the time the extra gain takes to ring down.
#[test]
fn the_drive_is_in_the_bound() {
    let sallen_key_decay = |drive: f64| {
        SallenKeyCoefficients::<f64>::new(
            &SallenKeyControls {
                mode: SallenKeyMode::LowPass,
                cutoff: Hz::new(500.0),
                resonance: Resonance::new(0.3).unwrap(),
                drive: Drive::new(drive),
                saturation: SallenKeySaturation::Linear,
            },
            RATE,
        )
        .unwrap()
    };
    let floor = Db::new(-60.0);
    let (unity, loud) = (sallen_key_decay(1.0), sallen_key_decay(8.0));
    assert!(loud.tail(floor).samples() > unity.tail(floor).samples());
    check("drive 8", &loud, &loud, -60.0, 1.0, 1.5);
}
