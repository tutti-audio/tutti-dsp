//! An IIR oversampler runs, resets and recovers from a NaN without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{ChannelCount, MaxBlock, Planes, PlanesMut};
use tutti_dsp_recursive_design::{IirOversampling, IirOversamplingFactor};
use tutti_units::{SampleRate, Samples};

const FRAMES: usize = 64;

/// Every factor up-samples, takes a block through the higher rate and down-samples, with a NaN in
/// one block, a generator-style `open` and a `reset`, in `f32` and `f64`, without allocating.
#[test]
fn an_oversampler_runs_without_allocating() {
    for factor in [
        IirOversamplingFactor::X2,
        IirOversamplingFactor::X4,
        IirOversamplingFactor::X8,
    ] {
        let plan = IirOversampling::new(factor)
            .plan(SampleRate::HZ_48000)
            .unwrap();
        let max = MaxBlock::new(Samples::new(FRAMES)).unwrap();
        let mut os32 = plan.oversampler::<f32>(ChannelCount::STEREO, max);
        let mut os64 = plan.oversampler::<f64>(ChannelCount::STEREO, max);
        let mut input = [0.25f32; 2 * FRAMES];
        input[FRAMES + 3] = f32::NAN;
        let mut output = [0.0f32; 2 * FRAMES];
        assert_no_alloc(|| {
            for round in 0..20 {
                os32.upsample(&Planes::new(&input, ChannelCount::STEREO).unwrap())
                    .unwrap();
                let (up, mut processed) = os32.oversampled();
                processed.plane_mut(0).copy_from_slice(up.plane(0));
                processed.plane_mut(1).copy_from_slice(up.plane(1));
                os32.downsample(&mut PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap())
                    .unwrap();
                os64.open(Samples::new(FRAMES))
                    .unwrap()
                    .plane_mut(0)
                    .fill(0.5);
                os64.downsample(&mut PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap())
                    .unwrap();
                if round % 7 == 0 {
                    os32.reset();
                    os64.reset();
                }
            }
        });
    }
}
