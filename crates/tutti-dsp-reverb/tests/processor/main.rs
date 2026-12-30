//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, ChannelIndex, Planes, PlanesMut};
use tutti_dsp_processor::check_stateful_processor;

use tutti_dsp_reverb::{
    Decorrelator, EarlyReflections, Freeverb, FreeverbControls, Tap, VelvetDensity, VelvetLength,
};
use tutti_units::{Db, Gain, Hz, Mix, SampleRate, SampleSpan, Samples, Seconds};

fn controls(room: f64, damp: f64) -> FreeverbControls {
    FreeverbControls {
        room: Mix::new(room).unwrap(),
        damp: Mix::new(damp).unwrap(),
    }
}

#[test]
fn freeverb() {
    for channel in 0..2 {
        check_stateful_processor(
            || {
                let mut reverb = Freeverb::<f32>::new(SampleRate::HZ_48000);
                reverb.retarget(&controls(0.5, 0.5));
                reverb.jump_to_target();
                reverb
            },
            |reverb, input, output| {
                let mut both = [0.0f32; 128];
                let both = &mut both[..2 * input.len()];
                let mut block = Block::new(
                    Planes::mono(input),
                    PlanesMut::new(both, ChannelCount::STEREO).expect("two channels"),
                )
                .expect("same length");
                reverb.process(&mut block).expect("mono to stereo");
                let start = channel * input.len();
                output.copy_from_slice(&both[start..start + input.len()]);
            },
        )
        .changes(|reverb| reverb.retarget(&controls(0.7, 0.2)))
        .longest(Samples::new(2_000))
        // over its longest comb and its all-passes
        .floor(Db::new(-60.0))
        .run()
        .unwrap();
    }
}

/// A level these reverbs' tails are claimed to.
const FLOOR: Db = Db::new(-60.0);
const RATE: SampleRate = SampleRate::HZ_48000;

fn mono<'a>(input: &'a [f32], output: &'a mut [f32]) -> Block<'a, f32> {
    Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length")
}

#[test]
fn decorrelator() {
    let density = VelvetDensity::new(Hz::new(2_000.0)).unwrap();
    let length = VelvetLength::new(Seconds::new(0.03)).unwrap();
    check_stateful_processor(
        || {
            Decorrelator::<f32>::new(ChannelCount::MONO, RATE, density, length, 7)
                .expect("sequences")
        },
        |decorrelator, input, output| {
            decorrelator
                .process(&mut mono(input, output))
                .expect("mono");
        },
    )
    .longest(Samples::new(1_500))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn early_reflections() {
    let tap = |delay: f64, gain: f64| Tap {
        delay: SampleSpan::new(delay).unwrap(),
        gain: Gain::new(gain),
        channel: ChannelIndex::new(0).unwrap(),
    };
    check_stateful_processor(
        || {
            EarlyReflections::<f32>::new(&[tap(10.0, 0.7), tap(331.5, 0.4), tap(900.0, -0.3)])
                .expect("taps")
        },
        |early, input, output| early.process(&mut mono(input, output)).expect("mono"),
    )
    .longest(Samples::new(901))
    .floor(FLOOR)
    .run()
    .unwrap();
}
