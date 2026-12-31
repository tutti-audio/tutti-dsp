//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_delay_line::{
    AllPassFilter, AllPassForm, Comb, CombFilter, CombForm, Delay, DelayControls, DelayLayout,
    DelaySignals, DelayTime, ThiranAllPass, ThiranOrder,
};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_processor::{StatefulProcessor, check_stateful_processor};
use tutti_units::{
    AllPassCoefficient, Bipolar, Db, Feedback, SampleRate, SampleSpan, Samples, Seconds,
};

const FLOOR: Db = Db::new(-90.0);

/// Copies the input and runs `in_place` on the copy.
fn copy(input: &[f32], output: &mut [f32], in_place: impl FnOnce(&mut [f32])) {
    output.copy_from_slice(input);
    in_place(output);
}

fn mono<'a>(input: &'a [f32], output: &'a mut [f32]) -> Block<'a, f32> {
    Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length")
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
        .changes_back(|filter| {
            filter
                .retarget(SampleSpan::new(delay).unwrap())
                .expect("stable")
        })
        .longest(Samples::new(16))
        .floor(FLOOR)
        .run()
        .unwrap();
    }
}

#[test]
fn comb() {
    check_stateful_processor(
        || {
            let delay = 29.try_into().expect("not zero");
            Comb::<f32>::new(
                ChannelCount::MONO,
                CombForm::Feedback,
                delay,
                Bipolar::new(0.5).unwrap(),
                Samples::new(960),
            )
        },
        |comb, input, output| comb.process(&mut mono(input, output)).expect("mono"),
    )
    .changes(|comb| comb.retarget(Bipolar::new(0.9).unwrap()))
    .longest(Samples::new(29))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn delay() {
    let layout = DelayLayout::new(ChannelCount::MONO, DelayTime::DEFAULT).unwrap();
    let controls = |seconds: f64, feedback: f64| DelayControls {
        time: Seconds::new(seconds),
        feedback: Feedback::new(feedback).unwrap(),
        ..DelayControls::DEFAULT
    };
    check_stateful_processor(
        || {
            let mut delay = Delay::<f32>::new(&layout, SampleRate::HZ_48000, Samples::new(960));
            delay.retarget(&controls(0.001, 0.9), None);
            delay.jump_to_target();
            delay
        },
        |delay, input, output| {
            let zeros = [0.0f32; 64];
            let still = Modulation {
                law: Offset::Linear,
                frames: &zeros[..input.len()],
            };
            let signals = DelaySignals {
                time: still,
                feedback: still,
            };
            delay
                .process(signals, &mut mono(input, output))
                .expect("mono");
        },
    )
    .changes(|delay| delay.retarget(&controls(0.05, 0.9), None))
    .changes_back(|delay| delay.retarget(&controls(0.001, 0.9), None))
    // The longest delay it is set to.
    .longest(Samples::new(2_400))
    .floor(FLOOR)
    .run()
    .unwrap();
}

/// What a delay heard before a skip never sounds again, also with a longer time set after it.
#[test]
fn nothing_heard_before_a_skip_sounds_again() {
    let layout = DelayLayout::new(ChannelCount::MONO, DelayTime::DEFAULT).unwrap();
    let controls = |seconds: f64| DelayControls {
        time: Seconds::new(seconds),
        feedback: Feedback::new(0.0).unwrap(),
        ..DelayControls::DEFAULT
    };
    let mut delay = Delay::<f32>::new(&layout, SampleRate::HZ_48000, Samples::new(960));
    delay.retarget(&controls(0.01), None);
    delay.jump_to_target();
    // Runs `frames` frames of `level` and returns the largest magnitude that comes out.
    let run = |delay: &mut Delay<f32>, level: f32, frames: usize| {
        let zeros = [0.0f32; 64];
        let mut peak = 0.0f32;
        for start in (0..frames).step_by(64) {
            let n = 64.min(frames - start);
            let still = Modulation {
                law: Offset::Linear,
                frames: &zeros[..n],
            };
            let signals = DelaySignals {
                time: still,
                feedback: still,
            };
            let (input, mut output) = ([level; 64], [0.0f32; 64]);
            delay
                .process(signals, &mut mono(&input[..n], &mut output[..n]))
                .expect("mono");
            peak = output[..n].iter().fold(peak, |p, y| p.max(y.abs()));
        }
        peak
    };
    run(&mut delay, 1.0, 48_000);
    let tail = delay.tail(FLOOR).samples().expect("a finite tail").get();
    run(&mut delay, 0.0, tail);
    delay.advance(Samples::new(48_000));
    assert!(delay.is_at_rest());
    delay.retarget(&controls(0.5), None);
    delay.jump_to_target();
    assert_eq!(run(&mut delay, 0.0, 48_000), 0.0);
    // What comes in after the skip is delayed as ever.
    assert_eq!(run(&mut delay, 1.0, 48_000), 1.0);
}

/// A node that skips calls `advance` alone, and the comb comes to rest by it.
#[test]
fn a_skipped_comb_bank_comes_to_rest() {
    let mut comb = Comb::<f32>::new(
        ChannelCount::MONO,
        CombForm::Feedback,
        100.try_into().expect("not zero"),
        Bipolar::new(0.7).unwrap(),
        Samples::new(16),
    );
    let run = |comb: &mut Comb<f32>, level: f32| {
        let (input, mut output) = ([level; 64], [0.0f32; 64]);
        comb.process(&mut mono(&input, &mut output)).expect("mono");
    };
    run(&mut comb, 0.5);
    let tail = comb
        .tail(Db::new(-120.0))
        .samples()
        .expect("a figure")
        .get();
    for _ in 0..tail.div_ceil(64) {
        run(&mut comb, 0.0);
    }
    StatefulProcessor::advance(&mut comb, Samples::new(64 * 4_000));
    assert!(comb.is_at_rest());
}
