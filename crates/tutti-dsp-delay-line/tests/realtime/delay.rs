//! A delay processes a block, retargets (in seconds and in notes), is driven by signals and resets
//! after a NaN without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_delay_line::{
    ChannelTimes, Delay, DelayControls, DelayLayout, DelaySignals, DelaySync, DelayTime,
    InterpolationMode,
};
use tutti_units::{Bpm, Feedback, SampleRate, Samples, Seconds};

const FRAMES: usize = 64;

/// Each width and mode processes blocks with a NaN in them, a time and a feedback signal, a time in
/// flight and a switch between seconds and notes, without an allocation.
#[test]
fn a_delay_processes_and_retargets_without_allocating() {
    let rate = SampleRate::new(48_000.0).unwrap();
    let max = DelayTime::new(Seconds::new(1.0)).unwrap();
    let layouts = [
        DelayLayout::new(ChannelCount::MONO, max).with_interpolation(InterpolationMode::Nearest),
        DelayLayout::new(ChannelCount::STEREO, max)
            .with_interpolation(InterpolationMode::CubicHermite),
        DelayLayout::new(ChannelCount::STEREO, max)
            .with_times(ChannelTimes::try_from(&[Seconds::new(0.3)][..]).unwrap())
            .unwrap(),
    ];
    let time = [0.02f32; FRAMES];
    let feedback = [0.4f32; FRAMES];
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
                delay.retarget(
                    &DelayControls {
                        sync,
                        time: Seconds::new(0.05 + f64::from(round % 7) * 0.01),
                        feedback: Feedback::new(0.5).unwrap(),
                        cross_feedback: Feedback::new(0.3).unwrap(),
                    },
                    Some(Bpm::new(120.0).unwrap()),
                );
                let signals = if round % 3 == 0 {
                    DelaySignals {
                        time: Some(&time),
                        feedback: Some(&feedback),
                    }
                } else {
                    DelaySignals::default()
                };
                let mut block = Block::new(
                    Planes::new(&input, width).unwrap(),
                    PlanesMut::new(&mut output, width).unwrap(),
                )
                .unwrap();
                delay.process(signals, &mut block).unwrap();
                let _ = delay.tail();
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
        delay.process(DelaySignals::default(), &mut block).unwrap();
        assert!(output.iter().all(|&y| y == 0.0));
    }
}
