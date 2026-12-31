//! The answers of each `StatefulProcessor` here are true.

use std::num::NonZeroUsize;

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_delay_line::DelayTime;
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_processor::check_stateful_processor;
use tutti_dsp_time_varying_delay::{
    ModulatedDelay, ModulatedDelayLayout, ModulatedDelaySignals, Phaser, PhaserControls,
    PhaserLayout, Sweep, SweepRange, Vibrato, VibratoSignals,
};
use tutti_units::{Cents, Db, Feedback, Hz, Normalized, SampleRate, Samples, Seconds};

const FLOOR: Db = Db::new(-90.0);
const RATE: SampleRate = SampleRate::HZ_48000;
/// The line of the delays below: 20 ms.
const LINE: Samples = Samples::new(960);

fn layout() -> ModulatedDelayLayout {
    let longest = DelayTime::new(Seconds::new(0.02)).unwrap();
    ModulatedDelayLayout::new(ChannelCount::MONO, RATE, longest, Samples::new(960))
}

fn mono<'a>(input: &'a [f32], output: &'a mut [f32]) -> Block<'a, f32> {
    Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length")
}

fn still(zeros: &[f32]) -> Modulation<'_, f32> {
    Modulation {
        law: Offset::Linear,
        frames: zeros,
    }
}

#[test]
fn modulated_delay() {
    let sweep = |centre: f64, feedback: f64| Sweep {
        centre: Seconds::new(centre),
        depth: Seconds::new(0.001),
        rate: Hz::new(0.7),
        feedback: Feedback::new(feedback).unwrap(),
    };
    check_stateful_processor(
        || ModulatedDelay::<f32>::new(&layout(), &sweep(0.004, 0.5)),
        |delay, input, output| {
            let zeros = [0.0f32; 64];
            let zeros = &zeros[..input.len()];
            let signals = ModulatedDelaySignals {
                centre: still(zeros),
                depth: still(zeros),
                rate: still(zeros),
                feedback: still(zeros),
            };
            delay
                .process(signals, &mut mono(input, output))
                .expect("mono");
        },
    )
    .changes(|delay| delay.retarget(&sweep(0.009, 0.8)))
    .changes_back(|delay| delay.retarget(&sweep(0.004, 0.5)))
    .longest(LINE)
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn vibrato() {
    check_stateful_processor(
        || {
            Vibrato::<f32>::new(
                &layout(),
                Seconds::new(0.004),
                Cents::new(30.0),
                Hz::new(5.0),
            )
        },
        |vibrato, input, output| {
            let zeros = [0.0f32; 64];
            let zeros = &zeros[..input.len()];
            let signals = VibratoSignals {
                centre: still(zeros),
                swing: still(zeros),
                rate: still(zeros),
            };
            vibrato
                .process(signals, &mut mono(input, output))
                .expect("mono");
        },
    )
    .changes(|vibrato| vibrato.retarget(Seconds::new(0.008), Cents::new(60.0), Hz::new(3.0)))
    .changes_back(|vibrato| vibrato.retarget(Seconds::new(0.004), Cents::new(30.0), Hz::new(5.0)))
    .longest(LINE)
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn phaser() {
    let controls = |depth: f64, feedback: f64| PhaserControls {
        rate: Hz::new(0.5),
        depth: Normalized::new(depth).unwrap(),
        feedback: Feedback::new(feedback).unwrap(),
    };
    let range = SweepRange::new(Hz::new(200.0), Hz::new(2_000.0)).expect("in order");
    let stages = NonZeroUsize::new(4).unwrap();
    let layout = PhaserLayout::new(ChannelCount::MONO, RATE, stages, range, Samples::new(960))
        .expect("under the ceiling");
    check_stateful_processor(
        || Phaser::<f32>::new(&layout, &controls(0.5, 0.3)),
        |phaser, input, output| phaser.process(&mut mono(input, output)).expect("mono"),
    )
    .changes(|phaser| phaser.retarget(&controls(1.0, 0.7)))
    .changes_back(|phaser| phaser.retarget(&controls(0.5, 0.3)))
    .floor(FLOOR)
    .run()
    .unwrap();
}
