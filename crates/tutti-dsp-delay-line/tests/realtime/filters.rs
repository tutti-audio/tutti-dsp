//! A comb and an all-pass tick, process and retarget without allocating.

use core::num::NonZeroUsize;

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_delay_line::{
    AllPassFilter, AllPassForm, CombFilter, CombForm, InterpolationMode, echo_train_to_input,
    echo_train_to_input_moving, loop_gain,
};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::OnePole;
use tutti_units::{AllPassCoefficient, Bipolar, ReadPosition, Samples, Seconds};

/// Every realization ticks and processes a block with a NaN in it, is retargeted (the coefficient and
/// the damping) and reset, without an allocation.
#[test]
fn every_realization_runs_without_allocating() {
    let delay = NonZeroUsize::new(37).unwrap();
    let g = Bipolar::new(0.6).unwrap();
    let a = AllPassCoefficient::new(0.5).unwrap();
    let mut combs = [
        CombFilter::<f32>::new(CombForm::Feedforward, delay, g),
        CombFilter::new(CombForm::Feedback, delay, g),
    ];
    let mut all_passes = [
        AllPassFilter::<f32>::new(AllPassForm::Lattice, delay, a),
        AllPassFilter::new(AllPassForm::Freeverb, delay, a),
    ];
    let mut block = [0.25f32; 64];
    block[9] = f32::NAN;
    let mut sum = 0.0f32;
    let at = ReadPosition::from_samples(Samples::new(5));
    assert_no_alloc(|| {
        for round in 0..100 {
            let g = 0.1 + f64::from(round % 8) * 0.1;
            for filter in &mut combs {
                filter.retarget(Bipolar::new(g).unwrap());
                filter.retarget_damping(OnePole::from_coefficient(0.3));
                sum += filter.tick(0.5);
                filter.process(&mut block);
                let _ = filter.tail(tutti_dsp_lti::TAIL_FLOOR);
                sum += filter.tick_at(0.1, at, InterpolationMode::Linear);
                sum += filter.read(at, InterpolationMode::Nearest);
                let _ = (filter.delay(), filter.is_finite());
                filter.reset();
            }
            for filter in &mut all_passes {
                filter.retarget(AllPassCoefficient::new(g).unwrap());
                sum += filter.tick(0.5);
                filter.process(&mut block);
                let _ = filter.tail(tutti_dsp_lti::TAIL_FLOOR);
                sum += filter.tick_at(0.1, at, InterpolationMode::Linear);
                sum += filter.read(at, InterpolationMode::Nearest);
                let _ = (filter.delay(), filter.is_finite());
                filter.reset();
            }
            block = [0.25; 64];
            if round % 10 == 0 {
                block[9] = f32::INFINITY;
            }
        }
    });
    // The figures a node reads while it runs.
    let _ = loop_gain(Seconds::new(0.01), Some(Seconds::new(2.0)));
    let _ = echo_train_to_input(100.0, 2, 4, 0.5, TAIL_FLOOR);
    let _ = echo_train_to_input_moving(100.0, 3, 4, 0.5, TAIL_FLOOR);
    assert!(sum.is_finite());
}

/// A Thiran all-pass ticks, processes a block with a NaN in it, is retargeted (the refusal too) and
/// reset, at the longest order, without an allocation.
#[test]
fn a_thiran_all_pass_runs_without_allocating() {
    use tutti_dsp_delay_line::{ThiranAllPass, ThiranOrder};
    use tutti_units::SampleSpan;

    let mut ap = ThiranAllPass::<f64>::new(
        ThiranOrder::new(16).unwrap(),
        SampleSpan::new(16.3).unwrap(),
    )
    .unwrap();
    let mut block = [0.25f64; 64];
    block[9] = f64::NAN;
    let mut sum = 0.0;
    assert_no_alloc(|| {
        ap.process(&mut block);
        sum += ap.tick(1.0);
        for d in [15.0, 16.0, 17.5] {
            let refused = ap.retarget(SampleSpan::new(d).unwrap()).is_err();
            sum += f64::from(u8::from(refused)) + ap.coefficients()[0];
        }
        ap.reset();
    });
    assert!(ap.is_finite() && sum.is_finite());
}
