//! A comb and an all-pass tick, process and retarget without allocating.

use core::num::NonZeroUsize;

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_delay_line::{AllPassForm, CombForm, DelayFilter};
use tutti_dsp_section::OnePole;
use tutti_units::{AllPassCoefficient, Bipolar};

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
                filter.retarget(Bipolar::new(0.1 + f64::from(round % 8) * 0.1).unwrap());
                filter.retarget_damping(OnePole::from_coefficient(0.3));
                sum += filter.tick(0.5);
                filter.process(&mut block);
                let _ = filter.tail();
            }
            block = [0.25; 64];
            if round % 10 == 0 {
                block[9] = f32::INFINITY;
            }
        }
    });
    assert!(sum.is_finite());
}
