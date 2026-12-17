//! A stretcher processes, retargets and resets without allocating, through a NaN.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_wsola::{GrainLength, Wsola, WsolaLayout};
use tutti_units::{Samples, StretchFactor};

#[test]
fn a_stretcher_runs_without_allocating() {
    let layout = WsolaLayout::new(GrainLength::new(512).unwrap(), Samples::new(128)).unwrap();
    let mut stretcher = Wsola::<f32>::new(ChannelCount::STEREO, &layout);
    let mut input = vec![0.25f32; 2 * 4_000];
    let mut output = vec![0.0f32; 2 * 700];
    assert_no_alloc(|| {
        for round in 0..60 {
            stretcher.retarget(StretchFactor::clamped(0.3 + 0.06 * f64::from(round)));
            if round == 30 {
                input[5] = f32::NAN;
            }
            let _ = stretcher
                .process(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
            if round == 30 {
                input[5] = 0.25;
            }
            let _ = (stretcher.latency(), stretcher.stretch(), stretcher.width());
        }
        stretcher.reset();
    });
}
