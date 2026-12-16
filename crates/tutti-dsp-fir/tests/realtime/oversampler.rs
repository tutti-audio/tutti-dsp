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
        let mut os = plan.state::<f32>(
            ChannelCount::STEREO,
            MaxBlock::new(Samples::new(FRAMES)).unwrap(),
        );
        let mut input = [0.25f32; 2 * FRAMES];
        input[FRAMES + 3] = f32::NAN;
        let mut output = [0.0f32; 2 * FRAMES];
        assert_no_alloc(|| {
            for _ in 0..50 {
                os.upsample(&Planes::new(&input, ChannelCount::STEREO).unwrap())
                    .unwrap();
                let (high, mut processed) = os.oversampled();
                for c in 0..2 {
                    processed.plane_mut(c).copy_from_slice(high.plane(c));
                }
                os.downsample(&mut PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap())
                    .unwrap();
                // A refused block allocates nothing either.
                let long = [0.0f32; 2 * (FRAMES + 1)];
                assert!(
                    os.upsample(&Planes::new(&long, ChannelCount::STEREO).unwrap())
                        .is_err()
                );
            }
            os.open(Samples::new(8)).unwrap();
            os.reset();
        });
        assert!(output[..FRAMES].iter().any(|y| y.is_finite()));
    }
}
