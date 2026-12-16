//! A convolver processes blocks of any length and resets without allocating, a NaN in the input
//! included.

use std::sync::Arc;

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fir::{Convolver, PartitionedResponse};
use tutti_units::Samples;

#[test]
fn a_convolver_processes_blocks_without_allocating() {
    let ir: Vec<f32> = (0..200).map(|n| 1.0 / (1.0 + n as f32)).collect();
    for zero_latency in [false, true] {
        let ir = Planes::mono(&ir);
        let spectra = Arc::new(if zero_latency {
            PartitionedResponse::zero_latency(&ir, Samples::new(32)).unwrap()
        } else {
            PartitionedResponse::new(&ir, Samples::new(32)).unwrap()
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

/// A swap of the response between blocks allocates nothing and frees nothing: the old response is
/// held by another handle, and a NaN in the history passes through the rebuild.
#[test]
fn a_swap_of_the_response_runs_without_allocating() {
    for zero_latency in [false, true] {
        let response = |scale: f32| {
            let ir: Vec<f32> = (0..200).map(|n| scale / (1.0 + n as f32)).collect();
            let ir = Planes::mono(&ir);
            Arc::new(if zero_latency {
                PartitionedResponse::zero_latency(&ir, Samples::new(32)).unwrap()
            } else {
                PartitionedResponse::new(&ir, Samples::new(32)).unwrap()
            })
        };
        let (a, b) = (response(1.0), response(-0.5));
        let mut convolver = Convolver::<f32>::new(ChannelCount::STEREO, &a);
        let mut input = [0.25f32; 2 * 100];
        input[100 + 3] = f32::NAN;
        let mut output = [0.0f32; 2 * 100];
        assert_no_alloc(|| {
            for round in 0..40 {
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                convolver.process(&mut block).unwrap();
                convolver
                    .swap_spectra(if round % 2 == 0 { &b } else { &a })
                    .unwrap();
            }
        });
    }
}
