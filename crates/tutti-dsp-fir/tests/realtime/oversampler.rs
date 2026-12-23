//! An oversampler up-samples, is written at the higher rate, down-samples and resets without
//! allocating, a NaN in the input included.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{ChannelCount, MaxBlock, Planes, PlanesMut};
use tutti_dsp_fir::{Oversampling, OversamplingFactor};
use tutti_units::{SampleRate, Samples};

const FRAMES: usize = 64;

#[test]
fn an_oversampler_runs_its_blocks_without_allocating() {
    for factor in [
        OversamplingFactor::X2,
        OversamplingFactor::X4,
        OversamplingFactor::X8,
    ] {
        let plan = Oversampling::new(factor)
            .plan(SampleRate::HZ_48000)
            .unwrap();
        let mut oversampler = plan.oversampler::<f32>(
            ChannelCount::STEREO,
            MaxBlock::new(Samples::new(FRAMES)).unwrap(),
        );
        let mut input = [0.25f32; 2 * FRAMES];
        input[FRAMES + 3] = f32::NAN;
        let mut output = [0.0f32; 2 * FRAMES];
        let mut nan_seen = false;
        assert_no_alloc(|| {
            for _ in 0..50 {
                oversampler
                    .upsample(&Planes::new(&input, ChannelCount::STEREO).unwrap())
                    .unwrap();
                let (high, mut processed) = oversampler.oversampled();
                for c in 0..2 {
                    processed.plane_mut(c).copy_from_slice(high.plane(c));
                }
                oversampler
                    .downsample(&mut PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap())
                    .unwrap();
                // The NaN is in channel 1, so it reaches channel 1 of the output.
                nan_seen |= output[FRAMES..].iter().any(|y| y.is_nan());
                // A refused block allocates nothing either.
                let long = [0.0f32; 2 * (FRAMES + 1)];
                assert!(
                    oversampler
                        .upsample(&Planes::new(&long, ChannelCount::STEREO).unwrap())
                        .is_err()
                );
            }
            // The input without the NaN: it has left the output once the filters' history has gone by.
            input[FRAMES + 3] = 0.25;
            for _ in 0..50 {
                oversampler
                    .upsample(&Planes::new(&input, ChannelCount::STEREO).unwrap())
                    .unwrap();
                let (high, mut processed) = oversampler.oversampled();
                for c in 0..2 {
                    processed.plane_mut(c).copy_from_slice(high.plane(c));
                }
                oversampler
                    .downsample(&mut PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap())
                    .unwrap();
            }
            oversampler.open(Samples::new(8)).unwrap();
            oversampler.reset();
        });
        assert!(nan_seen, "the NaN reached channel 1 of the output");
        assert!(
            output.iter().all(|y| y.is_finite()),
            "the NaN is not latched"
        );
    }
}
