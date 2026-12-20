//! The plate processes a block (a NaN in it among them), retargets, resets and answers its tails without allocating, with the lattices modulated,
//! the diffusion moving and the freeze switching on and off.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_reverb::{PlateControls, PlateLayout, PlateReverb};
use tutti_units::{Hz, Mix, SampleRate, Seconds};

const FRAMES: usize = 200;

#[test]
fn the_plate_processes_and_retargets_without_allocating() {
    let mut plate = PlateReverb::<f32>::new(&PlateLayout::DEFAULT, SampleRate::HZ_48000);
    let mut input = [0.25f32; FRAMES];
    input[77] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            let decay = if round % 2 == 0 { 6.0 } else { 0.5 };
            let controls = PlateControls {
                decay: Some(Seconds::new(decay)),
                damping: Mix::new(0.3).unwrap(),
                bandwidth: Hz::new(8_000.0),
                diffusion: Mix::clamped(f64::from(round % 3) / 2.0),
                depth: Mix::clamped(f64::from(round % 2)),
                rate: Hz::new(2.0),
            };
            plate.retarget(&controls).unwrap();
            plate.set_frozen(round % 5 == 4);
            let mut block = Block::new(
                Planes::mono(&input),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            plate.process(&mut block).unwrap();
            let _ = (
                plate.tail(TAIL_FLOOR),
                plate.tail_at(&controls, TAIL_FLOOR),
                plate.tail_ceiling(TAIL_FLOOR),
                plate.latency(),
                plate.is_frozen(),
            );
        }
        plate.jump_to_target();
        plate.reset();
    });
}
