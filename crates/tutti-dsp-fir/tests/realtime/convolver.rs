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
        let mut nan_seen = false;
        assert_no_alloc(|| {
            for _ in 0..40 {
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                convolver.process(&mut block).unwrap();
                let _ = (convolver.latency(), convolver.tail());
                // The NaN is in channel 1, so it reaches channel 1 of the output.
                nan_seen |= output[100..].iter().any(|y| y.is_nan());
            }
            // The input without the NaN: it has left the output once the response has gone by.
            input[100 + 3] = 0.25;
            for _ in 0..8 {
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                convolver.process(&mut block).unwrap();
            }
            // Mid-ring, then reset: both paths of `advance`.
            convolver.advance(Samples::new(1001));
            convolver.reset();
            convolver.advance(Samples::new(1001));
        });
        assert!(nan_seen, "the NaN reached channel 1 of the output");
        assert!(
            output.iter().all(|y| y.is_finite()),
            "the NaN is not latched"
        );
    }
}

/// A swap of the response between blocks allocates nothing and frees nothing: the old response is
/// shared with another handle, and a NaN in the history passes through the rebuild.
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
        // The convolver and `spare` hold the only handles: a swap that dropped the old response
        // would free it, and the allocation guard aborts on a free.
        drop(a);
        let mut spare = Some(b);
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
                let old = convolver.swap_response(spare.take().unwrap()).unwrap();
                spare = Some(old);
            }
        });
    }
}
