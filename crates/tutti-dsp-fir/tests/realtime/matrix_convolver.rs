//! A matrix of convolutions runs and resets without allocating.

use std::sync::Arc;

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fir::{MatrixConvolver, PartitionedResponse};
use tutti_units::Samples;

const FRAMES: usize = 100;

#[test]
fn a_matrix_runs_without_allocating() {
    let paths: Vec<Arc<PartitionedResponse<f32>>> = (0..6)
        .map(|k| {
            let ir: Vec<f32> = (0..40 + k)
                .map(|n| ((n * 3 + k) % 11) as f32 / 11.0)
                .collect();
            Arc::new(
                PartitionedResponse::zero_latency(&Planes::mono(&ir), Samples::new(16)).unwrap(),
            )
        })
        .collect();
    let mut matrix =
        MatrixConvolver::new(ChannelCount::from_count(3), ChannelCount::STEREO, &paths).unwrap();
    let mut input = [0.25f32; 3 * FRAMES];
    input[7] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for _ in 0..50 {
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::from_count(3)).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            matrix.process(&mut block).unwrap();
            let _ = (matrix.tail(), matrix.latency());
        }
        matrix.reset();
    });
}
