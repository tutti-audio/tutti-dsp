//! The near-field compensator runs, and recovers from a NaN, without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{AmbisonicOrder, Block, Planes, PlanesMut};
use tutti_dsp_spatial::{NearFieldCompensator, NearFieldRadius};
use tutti_units::{SampleRate, Speed};

const FRAMES: usize = 64;

#[test]
fn the_near_field_compensator_runs_without_allocating() {
    let order = AmbisonicOrder::new(3).unwrap();
    let mut compensator = NearFieldCompensator::<f32>::new(
        order,
        NearFieldRadius::new(0.5).unwrap(),
        NearFieldRadius::new(2.0).unwrap(),
        Speed::SOUND_IN_AIR_20C,
        SampleRate::HZ_48000,
    );
    let mut input = [0.25f32; 16 * FRAMES];
    input[3 * FRAMES + 5] = f32::NAN;
    let mut output = [0.0f32; 16 * FRAMES];
    assert_no_alloc(|| {
        for _ in 0..100 {
            let mut block = Block::new(
                Planes::new(&input, order.channels()).unwrap(),
                PlanesMut::new(&mut output, order.channels()).unwrap(),
            )
            .unwrap();
            compensator.process(&mut block).unwrap();
        }
        compensator.reset();
    });
}
