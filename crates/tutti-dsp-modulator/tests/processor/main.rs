//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_modulator::{
    AutoPan, AutoPanControls, AutoPanSignals, FrequencyShifter, FrequencyShifterControls,
    FrequencyShifterSignals, RingModulator, RingModulatorControls, RingModulatorSignals, Tremolo,
    TremoloControls, TremoloSignals,
};
use tutti_dsp_oscillator::LfoWave;
use tutti_dsp_processor::check_stateful_processor;
use tutti_units::{Bipolar, Db, Hz, SampleRate, Samples};

fn controls(rate: f64, depth: f64) -> TremoloControls {
    TremoloControls {
        rate: Hz::new(rate),
        depth: Bipolar::new(depth).unwrap(),
    }
}

#[test]
fn tremolo() {
    check_stateful_processor(
        || {
            Tremolo::new(
                ChannelCount::MONO,
                SampleRate::HZ_48000,
                LfoWave::Sine,
                &controls(5.0, 0.5),
                Samples::new(960),
            )
        },
        |tremolo, input, output| {
            let mut block =
                Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length");
            let zeros = [0.0f32; 64];
            let still = Modulation {
                law: Offset::Linear,
                frames: &zeros[..],
            };
            let signals = TremoloSignals {
                rate: still,
                depth: still,
            };
            tremolo.process::<f32>(signals, &mut block).expect("mono");
        },
    )
    .changes(|tremolo| tremolo.retarget(&controls(7.0, -1.0)))
    .floor(Db::new(-90.0))
    .run()
    .unwrap();
}

fn still(zeros: &[f32]) -> Modulation<'_, f32> {
    Modulation {
        law: Offset::Linear,
        frames: zeros,
    }
}

#[test]
fn auto_pan() {
    let controls = |rate: f64, depth: f64| AutoPanControls {
        rate: Hz::new(rate),
        depth: Bipolar::new(depth).unwrap(),
    };
    for side in [0, 1] {
        check_stateful_processor(
            || {
                AutoPan::new(
                    SampleRate::HZ_48000,
                    LfoWave::Sine,
                    &controls(5.0, 0.5),
                    Samples::new(960),
                )
            },
            |pan, input, output| {
                let zeros = [0.0f32; 64];
                let zeros = &zeros[..input.len()];
                let signals = AutoPanSignals {
                    rate: still(zeros),
                    depth: still(zeros),
                };
                let frames = input.len();
                let mut both = [0.0f32; 2 * 64];
                let mut stereo = [0.0f32; 2 * 64];
                stereo[..frames].copy_from_slice(input);
                stereo[frames..2 * frames].copy_from_slice(input);
                let mut block = Block::new(
                    Planes::new(&stereo[..2 * frames], ChannelCount::STEREO).expect("two planes"),
                    PlanesMut::new(&mut both[..2 * frames], ChannelCount::STEREO)
                        .expect("two planes"),
                )
                .expect("same length");
                pan.process::<f32>(signals, &mut block).expect("stereo");
                output.copy_from_slice(&both[side * frames..][..frames]);
            },
        )
        .changes(|pan| pan.retarget(&controls(7.0, -1.0)))
        .floor(Db::new(-90.0))
        .run()
        .unwrap();
    }
}

#[test]
fn ring_modulator() {
    let controls = |frequency: f64| RingModulatorControls {
        frequency: Hz::new(frequency),
    };
    check_stateful_processor(
        || RingModulator::new(ChannelCount::MONO, SampleRate::HZ_48000, &controls(100.0)),
        |ring, input, output| {
            let mut block =
                Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length");
            let zeros = [0.0f32; 64];
            let signals = RingModulatorSignals {
                frequency: still(&zeros[..input.len()]),
            };
            ring.process::<f32>(signals, &mut block).expect("mono");
        },
    )
    .changes(|ring| ring.retarget(&controls(440.0)))
    .floor(Db::new(-90.0))
    .run()
    .unwrap();
}

#[test]
fn frequency_shifter() {
    let controls = |shift: f64| FrequencyShifterControls {
        shift: Hz::new(shift),
    };
    check_stateful_processor(
        || FrequencyShifter::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000, &controls(100.0)),
        |shifter, input, output| {
            let mut block =
                Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length");
            let zeros = [0.0f32; 64];
            let signals = FrequencyShifterSignals {
                shift: still(&zeros[..input.len()]),
            };
            shifter.process(signals, &mut block).expect("mono");
        },
    )
    .changes(|shifter| shifter.retarget(&controls(-250.0)))
    .floor(Db::new(-90.0))
    .run()
    .unwrap();
}
