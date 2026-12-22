//! A matrix of convolutions runs and resets without allocating.

use std::sync::Arc;

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fir::{MatrixConvolver, MatrixResponse, PartitionedResponse};
use tutti_units::{Db, SampleRate, Samples};

const FRAMES: usize = 100;

#[test]
fn a_matrix_runs_without_allocating() {
    let paths: Vec<Arc<PartitionedResponse<f32>>> = (0..6)
        .map(|k| {
            let impulse_response: Vec<f32> = (0..40 + k)
                .map(|n| ((n * 3 + k) % 11) as f32 / 11.0)
                .collect();
            Arc::new(
                PartitionedResponse::zero_latency(
                    &Planes::mono(&impulse_response),
                    SampleRate::HZ_48000,
                    Samples::new(16),
                )
                .unwrap(),
            )
        })
        .collect();
    let matrix_of = |paths: &[_]| {
        MatrixResponse::new(ChannelCount::from_count(3), ChannelCount::STEREO, paths).unwrap()
    };
    let response = matrix_of(&paths);
    let reversed: Vec<_> = paths.iter().rev().cloned().collect();
    let other = matrix_of(&reversed);
    let mut matrix =
        MatrixConvolver::with_longest(SampleRate::HZ_48000, &response, other.len()).unwrap();
    let mut input = [0.25f32; 3 * FRAMES];
    input[7] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for at in 0..50 {
            if at == 20 {
                matrix.fade_to(&other, Samples::new(250)).unwrap();
                matrix
                    .advance((&response, &other), Samples::new(30))
                    .unwrap();
            }
            let on = if at < 20 { &response } else { &other };
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::from_count(3)).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            matrix.process((&response, on), &mut block).unwrap();
            let _ = (on.tail(Db::new(-120.0)), matrix.latency());
        }
        matrix.reset();
    });
}
