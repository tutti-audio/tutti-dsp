//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_processor::check_stateful_processor;
use tutti_dsp_quantization::{BitCrusher, BitCrusherControls};
use tutti_units::{BitDepth, Db, HoldFactor};

#[test]
fn bit_crusher() {
    let controls = |hold: f64| BitCrusherControls {
        bits: BitDepth::new(8.0).unwrap(),
        hold: HoldFactor::new(hold).unwrap(),
    };
    check_stateful_processor(
        || BitCrusher::<f32>::new(ChannelCount::MONO, controls(7.0)),
        |crusher, input, output| {
            let mut block =
                Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length");
            crusher.process(&mut block).expect("mono");
        },
    )
    .changes(|crusher| crusher.retarget(&controls(13.0)))
    .floor(Db::new(-90.0))
    .run()
    .unwrap();
}
