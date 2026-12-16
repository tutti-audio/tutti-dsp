//! A convolver processes blocks of any length and resets without allocating, a NaN in the input
//! included.

use std::sync::Arc;

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fir::{Convolver, FilterPartitions};
use tutti_units::Samples;

#[test]
fn a_convolver_processes_blocks_without_allocating() {
    let ir: Vec<f32> = (0..200).map(|n| 1.0 / (1.0 + n as f32)).collect();
    for zero_latency in [false, true] {
        let ir = Planes::mono(&ir);
        let spectra = Arc::new(if zero_latency {
            FilterPartitions::zero_latency(&ir, Samples::new(32)).unwrap()
        } else {
            FilterPartitions::new(&ir, Samples::new(32)).unwrap()
        });
        let mut convolver = Convolver::<f32>::new(ChannelCount::STEREO, &spectra);
        let mut input = [0.25f32; 2 * 100];
        input[100 + 3] = f32::NAN;
        let mut output = [0.0f32; 2 * 100];
        assert_no_alloc(|| {
            for _ in 0..40 {
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                convolver.process(&mut block).unwrap();
                let _ = (convolver.latency(), convolver.tail());
            }
            convolver.reset();
        });
        assert!(output[..100].iter().any(|y| y.is_finite()));
    }
}
