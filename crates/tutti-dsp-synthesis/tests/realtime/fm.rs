//! An FM voice renders, retargets, is refused a block too long, recovers from a NaN and restarts
//! without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::MaxBlock;
use tutti_dsp_fir::{Oversampling, OversamplingFactor};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_synthesis::{
    Algorithm, FmControls, FmPatch, FmSignals, OperatorCount, OperatorFrequency, OperatorSpec,
};
use tutti_units::{Amplitude, FrequencyRatio, Hz, ModulationIndex, SampleRate, Samples};

#[test]
fn a_voice_runs_its_blocks_without_allocating() {
    let ratio = |r| OperatorFrequency::Ratio(FrequencyRatio::new(r).unwrap());
    let patch = FmPatch::new(Algorithm::chain(OperatorCount::new(3).unwrap())).with_operators(&[
        OperatorSpec::new(ratio(1.0)),
        OperatorSpec::new(ratio(2.0)),
        OperatorSpec::new(ratio(1.0)),
    ]);
    for factor in [
        OversamplingFactor::X2,
        OversamplingFactor::X4,
        OversamplingFactor::X8,
    ] {
        let mut voice = patch
            .voice::<f32>(
                Oversampling::new(factor),
                SampleRate::HZ_48000,
                MaxBlock::new(Samples::new(64)).unwrap(),
                Samples::new(480),
            )
            .unwrap();
        let mut block = [0.0f32; 64];
        let mut long = [0.0f32; 65];
        assert_no_alloc(|| {
            let moving: [f32; 64] = core::array::from_fn(|i| i as f32 * 0.01);
            let signal = Modulation {
                law: Offset::Octaves,
                frames: &moving,
            };
            voice
                .process_modulated(
                    FmSignals {
                        frequency: signal,
                        index: signal,
                    },
                    &mut block,
                )
                .unwrap();
            for k in 0..50 {
                voice.retarget(&FmControls {
                    frequency: Hz::new(200.0 + 37.0 * f64::from(k)),
                    level: Amplitude::new(1.0 / (1.0 + f64::from(k % 3))).unwrap(),
                    index: ModulationIndex::new(0.1 * f64::from(k)).unwrap(),
                    feedback: ModulationIndex::new(0.05 * f64::from(k)).unwrap(),
                });
                voice.process(&mut block).unwrap();
            }
            // A refused block allocates nothing either.
            assert!(voice.process(&mut long).is_err());
            // An index that overflows the float: the NaN is recovered from without allocating.
            voice.retarget(&FmControls {
                index: ModulationIndex::new(3e38).unwrap(),
                ..FmControls::DEFAULT
            });
            voice.process(&mut block).unwrap();
            voice.restart();
        });
    }
}
