//! A comb and an all-pass tick, process and retarget without allocating.

use core::num::NonZeroUsize;

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_delay_line::{
    AllPassForm, CombForm, DelayFilter, InterpolationMode, echo_train, loop_gain,
};
use tutti_dsp_section::OnePole;
use tutti_units::{AllPassCoefficient, Bipolar, ReadPosition, Samples, Seconds};

/// Every realization ticks and processes a block with a NaN in it, is retargeted (the coefficient and
/// the damping) and reset, without an allocation.
#[test]
fn every_realization_runs_without_allocating() {
    let delay = NonZeroUsize::new(37).unwrap();
    let g = Bipolar::new(0.6).unwrap();
    let a = AllPassCoefficient::new(0.5).unwrap();
    let mut filters = [
        DelayFilter::<f32>::comb(CombForm::Feedforward, delay, g),
        DelayFilter::comb(CombForm::Feedback, delay, g),
        DelayFilter::allpass(AllPassForm::Lattice, delay, a),
        DelayFilter::allpass(AllPassForm::Freeverb, delay, a),
    ];
    let mut block = [0.25f32; 64];
    block[9] = f32::NAN;
    let mut sum = 0.0f32;
    assert_no_alloc(|| {
        for round in 0..100 {
            for filter in &mut filters {
                let g = 0.1 + f64::from(round % 8) * 0.1;
                filter.retarget_comb(Bipolar::new(g).unwrap());
                filter.retarget_allpass(AllPassCoefficient::new(g).unwrap());
                filter.retarget_damping(OnePole::from_coefficient(0.3));
                sum += filter.tick(0.5);
                filter.process(&mut block);
                let _ = filter.tail();
                let at = ReadPosition::from_samples(Samples::new(5));
                sum += filter.tick_at(0.1, at, InterpolationMode::Linear);
                sum += filter.read(at, InterpolationMode::Nearest);
                let _ = (filter.delay(), filter.is_finite());
            }
            block = [0.25; 64];
            if round % 10 == 0 {
                block[9] = f32::INFINITY;
            }
        }
    });
    // The figures a node reads while it runs.
    let _ = loop_gain(Seconds::new(0.01), Seconds::new(2.0));
    let _ = echo_train(100, 0.5);
    assert!(sum.is_finite());
}
