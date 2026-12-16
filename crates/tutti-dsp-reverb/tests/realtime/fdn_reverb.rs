//! A feedback delay network processes a block (a NaN in it among them), retargets and resets without
//! allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_reverb::{FdnControls, FdnLayout, FdnReverb};
use tutti_units::{SampleRate, Seconds};

const FRAMES: usize = 200;

#[test]
fn a_network_processes_and_retargets_without_allocating() {
    let rate = SampleRate::HZ_48000;
    let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 8), rate).unwrap();
    let mut input = [0.25f32; FRAMES];
    input[77] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            let low = if round % 2 == 0 { 6.0 } else { 0.5 };
            reverb
                .retarget(&FdnControls {
                    low: Seconds::new(low),
                    high: Seconds::new(low / 2.0),
                })
                .unwrap();
            let mut block = Block::new(
                Planes::mono(&input),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            reverb.process(&mut block).unwrap();
            let _ = (reverb.tail(), reverb.tail_ceiling(), reverb.latency());
        }
        reverb.jump_to_target();
        reverb.reset();
    });
}
