//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_analog_filter::{Ladder, LadderControls, LadderSaturation, LadderType};
use tutti_dsp_processor::check_stateful_processor;
use tutti_units::{Db, Drive, Hz, Resonance, SampleRate, Samples};

#[test]
fn ladder() {
    let controls = |cutoff: f64| LadderControls {
        ladder_type: LadderType::LP24,
        cutoff: Hz::new(cutoff),
        resonance: Resonance::new(0.7).unwrap(),
        drive: Drive::UNITY,
        saturation: LadderSaturation::Linear,
    };
    check_stateful_processor(
        || {
            Ladder::<f32>::new(
                ChannelCount::MONO,
                SampleRate::HZ_48000,
                &controls(300.0),
                Samples::new(960),
            )
            .expect("in range")
        },
        |ladder, input, output| {
            let mut block =
                Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length");
            ladder.process(&mut block).expect("mono");
        },
    )
    .changes(|ladder| ladder.retarget(&controls(3_000.0)).expect("in range"))
    .floor(Db::new(-90.0))
    .run()
    .unwrap();
}
