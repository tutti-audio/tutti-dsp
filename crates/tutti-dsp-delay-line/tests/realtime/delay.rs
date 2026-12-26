//! A delay processes a block, retargets (in seconds and in notes), is driven by signals and resets
//! after a NaN without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_delay_line::{
    ChannelTimes, Delay, DelayControls, DelayLayout, DelaySignals, DelaySync, DelayTime,
    InterpolationMode,
};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{Bpm, Feedback, SampleRate, Samples, Seconds};

const FRAMES: usize = 64;

/// Each width and mode processes blocks with a NaN in them, a time and a feedback signal, a time in
/// flight and a switch between seconds and notes, without an allocation.
#[test]
fn a_delay_processes_and_retargets_without_allocating() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let max = DelayTime::new(Seconds::new(1.0)).unwrap();
    let layouts = [
        DelayLayout::new(ChannelCount::MONO, max)
            .unwrap()
            .with_interpolation(InterpolationMode::Nearest),
        DelayLayout::new(ChannelCount::STEREO, max)
            .unwrap()
            .with_interpolation(InterpolationMode::CubicHermite),
        DelayLayout::new(ChannelCount::STEREO, max)
            .unwrap()
            .with_times(ChannelTimes::try_from(&[Seconds::new(0.3)][..]).unwrap())
            .unwrap(),
    ];
    let time = [0.02f32; FRAMES];
    let feedback = [0.4f32; FRAMES];
    let zeros = [0.0f32; FRAMES];
    let linear = |frames| Modulation {
        law: Offset::Linear,
        frames,
    };
    for layout in layouts {
        let width = layout.width();
        let mut delay = Delay::<f32>::new(&layout, rate, Samples::new(240));
        let mut input = vec![0.25f32; width.count() * FRAMES];
        input[3] = f32::NAN;
        let mut output = vec![0.0f32; width.count() * FRAMES];
        assert_no_alloc(|| {
            for round in 0..200 {
                let sync = if round % 20 < 10 {
                    DelaySync::Free
                } else {
                    DelaySync::Synced
                };
                let controls = DelayControls {
                    sync,
                    time: Seconds::new(0.05 + f64::from(round % 7) * 0.01),
                    feedback: Feedback::new(0.5).unwrap(),
                    cross_feedback: Feedback::new(0.3).unwrap(),
                };
                let _ = delay.tail_at(&controls, TAIL_FLOOR);
                delay.retarget(&controls, Some(Bpm::new(120.0).unwrap()));
                if round % 50 == 0 {
                    delay.jump_to_target();
                }
                let signals = if round % 3 == 0 {
                    DelaySignals {
                        time: linear(&time),
                        feedback: linear(&feedback),
                    }
                } else {
                    DelaySignals {
                        time: linear(&zeros),
                        feedback: linear(&zeros),
                    }
                };
                let mut block = Block::new(
                    Planes::new(&input, width).unwrap(),
                    PlanesMut::new(&mut output, width).unwrap(),
                )
                .unwrap();
                delay.process(signals, &mut block).unwrap();
                let _ = delay.tail(TAIL_FLOOR);
                let _ = (delay.latency(), delay.width(), delay.sample_rate());
            }
            delay.reset();
        });
        // The reset left silence: silence in is silence out.
        input.fill(0.0);
        let mut block = Block::new(
            Planes::new(&input, width).unwrap(),
            PlanesMut::new(&mut output, width).unwrap(),
        )
        .unwrap();
        let silent = DelaySignals {
            time: linear(&zeros),
            feedback: linear(&zeros),
        };
        delay.process(silent, &mut block).unwrap();
        assert!(output.iter().all(|&y| y == 0.0));
    }
}
