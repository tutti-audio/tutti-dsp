//! Freeverb processes a block (a NaN in it among them), retargets and resets without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_reverb::{Freeverb, FreeverbControls};
use tutti_units::{Mix, SampleRate};

const FRAMES: usize = 200;

#[test]
fn freeverb_processes_and_retargets_without_allocating() {
    let mut reverb = Freeverb::<f32>::new(SampleRate::HZ_48000);
    let mut input = [0.25f32; FRAMES];
    input[77] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            let room = if round % 2 == 0 { 0.9 } else { 0.1 };
            let controls = FreeverbControls {
                room: Mix::new(room).unwrap(),
                damp: Mix::new(0.5).unwrap(),
            };
            let _ = reverb.tail_at(&controls, TAIL_FLOOR);
            reverb.retarget(&controls);
            let _ = (controls.feedback(), controls.damping());
            let mut block = Block::new(
                Planes::mono(&input),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            reverb.process(&mut block).unwrap();
            let _ = (
                reverb.tail(TAIL_FLOOR),
                reverb.tail_ceiling(TAIL_FLOOR),
                reverb.latency(),
            );
        }
        reverb.jump_to_target();
        reverb.reset();
    });
}
