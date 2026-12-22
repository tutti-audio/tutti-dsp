//! A convolver processes blocks of any length and resets without allocating, a NaN in the input
//! included.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_fir::{Convolver, PartitionedResponse};
use tutti_units::{Db, SampleRate, Samples};

#[test]
fn a_convolver_processes_blocks_without_allocating() {
    let impulse_response: Vec<f32> = (0..200).map(|n| 1.0 / (1.0 + n as f32)).collect();
    for zero_latency in [false, true] {
        let impulse_response = Planes::mono(&impulse_response);
        let response = if zero_latency {
            PartitionedResponse::zero_latency(
                &impulse_response,
                SampleRate::HZ_48000,
                Samples::new(32),
            )
            .unwrap()
        } else {
            PartitionedResponse::new(&impulse_response, SampleRate::HZ_48000, Samples::new(32))
                .unwrap()
        };
        let mut convolver =
            Convolver::<f32>::new(ChannelCount::STEREO, SampleRate::HZ_48000, &response).unwrap();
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
                convolver.process(&response, &mut block).unwrap();
                let _ = (convolver.latency(), response.tail(Db::new(-120.0)));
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
                convolver.process(&response, &mut block).unwrap();
            }
            // Mid-ring, then reset: both paths of `advance`.
            convolver.advance(&response, Samples::new(1001)).unwrap();
            convolver.reset();
            convolver.advance(&response, Samples::new(1001)).unwrap();
        });
        assert!(nan_seen, "the NaN reached channel 1 of the output");
        assert!(
            output.iter().all(|y| y.is_finite()),
            "the NaN is not latched"
        );
    }
}

/// Fading to another response, running the fade, advancing across it, a refused swap and a resume
/// after it allocate and free nothing, a NaN in the history included.
#[test]
fn a_fade_runs_without_allocating() {
    for zero_latency in [false, true] {
        let response = |len: usize, scale: f32| {
            let impulse_response: Vec<f32> = (0..len).map(|n| scale / (1.0 + n as f32)).collect();
            let impulse_response = Planes::mono(&impulse_response);
            if zero_latency {
                PartitionedResponse::zero_latency(
                    &impulse_response,
                    SampleRate::HZ_48000,
                    Samples::new(32),
                )
                .unwrap()
            } else {
                PartitionedResponse::new(&impulse_response, SampleRate::HZ_48000, Samples::new(32))
                    .unwrap()
            }
        };
        let (a, b, c) = (response(200, 1.0), response(300, -0.5), response(400, 1.0));
        let mut convolver = Convolver::<f32>::with_longest(
            ChannelCount::STEREO,
            SampleRate::HZ_48000,
            &a,
            Samples::new(300),
        )
        .unwrap();
        let mut input = [0.25f32; 2 * 100];
        input[100 + 3] = f32::NAN;
        let mut output = [0.0f32; 2 * 100];
        assert_no_alloc(|| {
            let run = |convolver: &mut Convolver<f32>, output: &mut [f32; 200], old, new| {
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                convolver.process((old, new), &mut block).unwrap();
            };
            run(&mut convolver, &mut output, &a, &a);
            assert!(convolver.fade_to(&c, Samples::new(9)).is_err());
            convolver.fade_to(&b, Samples::new(450)).unwrap();
            for _ in 0..3 {
                run(&mut convolver, &mut output, &a, &b);
            }
            assert!(convolver.fade_to(&a, Samples::new(9)).is_err());
            convolver.advance((&a, &b), Samples::new(40)).unwrap();
            run(&mut convolver, &mut output, &a, &b);
            convolver.advance((&a, &b), Samples::new(1001)).unwrap();
            assert!(!convolver.is_fading());
            run(&mut convolver, &mut output, &a, &b);
            convolver.fade_to(&a, Samples::ZERO).unwrap();
            run(&mut convolver, &mut output, &b, &a);
        });
    }
}
