//! The spring processes a block (a NaN in it among them), retargets and resets without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_reverb::{SpringControls, SpringLayout, SpringReverb};
use tutti_units::{Hz, Mix, SampleRate, Seconds};

const FRAMES: usize = 200;

#[test]
fn the_spring_processes_and_retargets_without_allocating() {
    let mut spring =
        SpringReverb::<f32>::new(&SpringLayout::DEFAULT, SampleRate::HZ_48000).unwrap();
    let mut input = [0.25f32; 2 * FRAMES];
    input[77] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            let decay = if round % 2 == 0 { 6.0 } else { 0.5 };
            let controls = SpringControls {
                decay: Some(Seconds::new(decay)),
                tone: Hz::new(3_000.0),
                dispersion: Mix::new(0.7).unwrap(),
            };
            let _ = spring.tail_at(&controls, TAIL_FLOOR);
            spring.retarget(&controls).unwrap();
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            spring.process(&mut block).unwrap();
            let _ = (
                spring.tail(TAIL_FLOOR),
                spring.tail_ceiling(TAIL_FLOOR),
                spring.latency(),
            );
        }
        spring.jump_to_target();
        spring.reset();
    });
}
