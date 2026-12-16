//! The plate processes a block (a NaN in it among them), retargets and resets without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_reverb::{MaxDecay, PlateControls, PlateReverb};
use tutti_units::{Hz, Mix, SampleRate, Seconds};

const FRAMES: usize = 200;

#[test]
fn the_plate_processes_and_retargets_without_allocating() {
    let mut plate = PlateReverb::<f32>::new(SampleRate::HZ_48000, MaxDecay::DEFAULT);
    let mut input = [0.25f32; FRAMES];
    input[77] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            let decay = if round % 2 == 0 { 6.0 } else { 0.5 };
            plate
                .retarget(&PlateControls {
                    decay: Seconds::new(decay),
                    damping: Mix::new(0.3).unwrap(),
                    bandwidth: Hz::new(8_000.0),
                })
                .unwrap();
            let mut block = Block::new(
                Planes::mono(&input),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            plate.process(&mut block).unwrap();
            let _ = (plate.tail(), plate.tail_ceiling(), plate.latency());
        }
        plate.jump_to_target();
        plate.reset();
    });
}
