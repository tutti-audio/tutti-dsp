//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_processor::check_stateful_processor;
use tutti_dsp_reverb::{Freeverb, FreeverbControls};
use tutti_units::{Db, Mix, SampleRate, Samples};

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
        // Over its longest comb and its all-passes.
        .longest(Samples::new(2_000))
        .floor(Db::new(-60.0))
        .run()
        .unwrap();
    }
}
