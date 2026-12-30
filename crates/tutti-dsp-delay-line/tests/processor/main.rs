//! The answers of each `StatefulProcessor` here are true.

use tutti_dsp_delay_line::{
    AllPassFilter, AllPassForm, CombFilter, CombForm, ThiranAllPass, ThiranOrder,
};
use tutti_dsp_processor::check_stateful_processor;
use tutti_units::{AllPassCoefficient, Bipolar, Db, SampleSpan, Samples};

const FLOOR: Db = Db::new(-90.0);

/// Copies the input and runs `in_place` on the copy.
fn copy(input: &[f32], output: &mut [f32], in_place: impl FnOnce(&mut [f32])) {
    output.copy_from_slice(input);
    in_place(output);
}

#[test]
fn all_pass_filter() {
    for form in [AllPassForm::Lattice, AllPassForm::Freeverb] {
        check_stateful_processor(
            || {
                let delay = 37.try_into().expect("not zero");
                AllPassFilter::<f32>::new(form, delay, AllPassCoefficient::new(0.7).unwrap())
            },
            |filter, input, output| copy(input, output, |block| filter.process(block)),
        )
        .changes(|filter| filter.retarget(AllPassCoefficient::new(-0.5).unwrap()))
        .longest(Samples::new(37))
        .floor(FLOOR)
        .run()
        .unwrap();
    }
}

#[test]
fn comb_filter() {
    for form in [CombForm::Feedforward, CombForm::Feedback] {
        check_stateful_processor(
            || {
                let delay = 41.try_into().expect("not zero");
                CombFilter::<f32>::new(form, delay, Bipolar::new(0.8).unwrap())
            },
            |comb, input, output| copy(input, output, |block| comb.process(block)),
        )
        .changes(|comb| comb.retarget(Bipolar::new(-0.9).unwrap()))
        .longest(Samples::new(41))
        .floor(FLOOR)
        .run()
        .unwrap();
    }
}

#[test]
fn thiran_all_pass() {
    for (order, delay, to) in [(1, 0.6, 1.3), (3, 2.7, 3.4), (8, 8.0, 7.6)] {
        check_stateful_processor(
            || {
                let order = ThiranOrder::new(order).expect("in range");
                ThiranAllPass::<f32>::new(order, SampleSpan::new(delay).unwrap()).expect("stable")
            },
            |filter, input, output| copy(input, output, |block| filter.process(block)),
        )
        .changes(|filter| {
            filter
                .retarget(SampleSpan::new(to).unwrap())
                .expect("stable")
        })
        .longest(Samples::new(16))
        .floor(FLOOR)
        .run()
        .unwrap();
    }
}
