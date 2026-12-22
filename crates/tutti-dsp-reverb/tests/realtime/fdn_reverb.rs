//! A feedback delay network processes a block (a NaN in it among them), retargets, resets and answers its
//! tails without allocating, with the size moving, the lines modulated, the diffusion between its ends,
//! a closure in the feedback and the freeze switching on and off.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_reverb::{Circulant, Dense, FdnControls, FdnLayout, FdnReverb, Matrix, Reflection};
use tutti_units::{Hz, Mix, SampleRate, Samples, Seconds};

const FRAMES: usize = 200;

#[test]
fn a_network_processes_and_retargets_without_allocating() {
    let rate = SampleRate::HZ_48000;
    let mut seen = 0usize;
    // A cyclic shift of the eight lines, and a turn of each pair of lines by one radian.
    let mut shift = [0.0; 8];
    shift[1] = 1.0;
    let (s, c) = (1.0f64.sin(), 1.0f64.cos());
    let mut pairs = [0.0; 64];
    for pair in 0..4 {
        let pair_index = |i: usize, j: usize| (2 * pair + i) * 8 + 2 * pair + j;
        pairs[pair_index(0, 0)] = c;
        pairs[pair_index(0, 1)] = -s;
        pairs[pair_index(1, 0)] = s;
        pairs[pair_index(1, 1)] = c;
    }
    for matrix in [
        Matrix::Householder,
        Matrix::Hadamard,
        Matrix::Identity,
        Matrix::Reflection(Reflection::new(&[1.0, -2.0, 0.5, 3.0, 0.0, 1.0, -1.0, 2.0]).unwrap()),
        Matrix::Circulant(Circulant::new(&shift).unwrap()),
        Matrix::Dense(Dense::new(8, &pairs).unwrap()),
    ] {
        let layout = FdnLayout::tuned(rate, 8).with_matrix(matrix);
        let mut reverb = FdnReverb::<f32>::new(&layout, rate).unwrap();
        let mut input = [0.25f32; FRAMES];
        input[77] = f32::NAN;
        let mut output = [0.0f32; 2 * FRAMES];
        assert_no_alloc(|| {
            for round in 0..100 {
                let low = if round % 2 == 0 { 6.0 } else { 0.5 };
                let controls = FdnControls {
                    low: Some(Seconds::new(low)),
                    mid: Some(Seconds::new(low / 2.0)),
                    high: Some(Seconds::new(low / 4.0)),
                    size: Mix::clamped(f64::from(round % 3) / 2.0),
                    diffusion: Mix::clamped(f64::from(round % 4) / 3.0),
                    depth: Mix::clamped(f64::from(round % 2)),
                    rate: Hz::new(3.0),
                };
                reverb.retarget(&controls).unwrap();
                reverb.set_frozen(round % 5 == 4);
                let mut block = Block::new(
                    Planes::mono(&input),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                if round % 2 == 0 {
                    reverb.process(&mut block).unwrap();
                } else {
                    reverb
                        .process_with(&mut block, |into, f| {
                            seen += into + f.len();
                            for x in f {
                                *x *= 0.5;
                            }
                        })
                        .unwrap();
                }
                let _ = (
                    reverb.tail(TAIL_FLOOR),
                    reverb.tail_at(&controls, TAIL_FLOOR),
                    reverb.tail_ceiling(),
                    reverb.finite_tail_ceiling(TAIL_FLOOR),
                    reverb.latency(),
                    reverb.is_frozen(),
                );
            }
            reverb.set_loop_delay(Samples::new(512));
            reverb.jump_to_target();
            reverb.reset();
        });
    }
    assert!(seen > 0);
}
