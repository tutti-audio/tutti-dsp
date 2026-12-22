//! The General MIDI chorus send, built with the public API only: a centre of 2 ms, a depth of 1.9 ms,
//! a line of 5 ms, no feedback, the channels a quarter cycle apart. The sweep reaches within 0.1 ms of
//! the line, so its tail is the line's and a few frames, finite, and the output is silent past it.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_delay_line::DelayTime;
use tutti_dsp_fixtures::{assert_tail_covers, tail_stimuli};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_time_varying_delay::{
    ModulatedDelay, ModulatedDelayLayout, ModulatedDelaySignals, Sweep,
};
use tutti_units::{Db, Feedback, Hz, Phase, SampleRate, Samples, Seconds, Tail};

const RATE: SampleRate = SampleRate::HZ_48000;

fn chorus(mode: tutti_dsp_delay_line::InterpolationMode) -> ModulatedDelay<f32> {
    let sweep = Sweep {
        centre: Seconds::new(0.002),
        depth: Seconds::new(0.0019),
        rate: Hz::new(0.4),
        feedback: Feedback::NEUTRAL,
    };
    ModulatedDelay::new(
        &ModulatedDelayLayout::new(
            ChannelCount::STEREO,
            RATE,
            DelayTime::new(Seconds::new(0.005)).unwrap(),
            Samples::new(240),
        )
        .with_spread(Phase::new(0.25).unwrap())
        .with_interpolation(mode),
        &sweep,
    )
}

fn render(delay: &mut ModulatedDelay<f32>, input: &[f32], frames: usize) -> Vec<f32> {
    let mut planar = Vec::new();
    for _ in 0..2 {
        planar.extend_from_slice(input);
        planar.resize(planar.len() + frames - input.len(), 0.0);
    }
    let mut output = vec![0.0f32; planar.len()];
    let mut block = Block::new(
        Planes::new(&planar, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    let zeros = vec![0.0f32; frames];
    let none = Modulation {
        law: Offset::Linear,
        frames: &zeros,
    };
    let signals = ModulatedDelaySignals {
        centre: none,
        depth: none,
        rate: none,
        feedback: none,
    };
    delay.process(signals, &mut block).unwrap();
    output
}

/// The tail is finite and is the sweep's reach and three frames, and the ceiling for no feedback is the
/// line (240 frames) and three.
#[test]
fn the_tail_is_finite_and_within_the_line_and_three_frames() {
    for mode in [
        tutti_dsp_delay_line::InterpolationMode::Linear,
        tutti_dsp_delay_line::InterpolationMode::CubicHermite,
    ] {
        let delay = chorus(mode);
        let Tail::Finite(tail) = delay.tail(TAIL_FLOOR) else {
            panic!("a chorus with no feedback has a finite tail");
        };
        // Its own sweep reaches 2 ms + 1.9 ms = 187.2 frames, and a read spreads an echo over three more.
        assert_eq!(tail, Samples::new(191), "{mode:?}");
        // With no feedback there is no echo of an echo, so a deeper floor is the same tail.
        assert_eq!(delay.tail(Db::new(-120.0)), Tail::Finite(tail), "{mode:?}");
        assert_eq!(
            delay.tail_ceiling(Feedback::NEUTRAL, TAIL_FLOOR),
            Tail::Finite(Samples::new(243))
        );
    }
}

/// An impulse, a noise burst and a step have left the output by the tail, and the output past the
/// line and three frames is exactly silent: no feedback means no echo of an echo.
#[test]
fn the_output_is_silent_past_the_tail() {
    for mode in [
        tutti_dsp_delay_line::InterpolationMode::Linear,
        tutti_dsp_delay_line::InterpolationMode::CubicHermite,
    ] {
        for (name, input) in tail_stimuli(2_000) {
            let mut delay = chorus(mode);
            let Tail::Finite(tail) = delay.tail(TAIL_FLOOR) else {
                panic!("a finite tail")
            };
            let frames = input.len() + 243 + 2_000;
            let y = render(&mut delay, &input, frames);
            for c in 0..2 {
                let channel = &y[c * frames..(c + 1) * frames];
                assert_tail_covers(
                    &format!("{mode:?} {name}"),
                    &input,
                    tail.get(),
                    TAIL_FLOOR,
                    &[channel],
                );
                assert!(
                    channel[input.len() + 243..].iter().all(|&v| v == 0.0),
                    "{mode:?} {name}, channel {c}"
                );
            }
        }
    }
}
