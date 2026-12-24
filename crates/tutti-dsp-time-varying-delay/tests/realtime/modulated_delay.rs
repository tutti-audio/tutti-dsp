//! A modulated delay processes, retargets, reports its tail and resets after a NaN without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_delay_line::{DelayTime, InterpolationMode};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_time_varying_delay::{
    ModulatedDelay, ModulatedDelayLayout, ModulatedDelaySignals, Sweep, Vibrato, VibratoSignals,
};
use tutti_units::{Cents, Feedback, Hz, Phase, SampleRate, Samples, Seconds};

const FRAMES: usize = 64;

#[test]
fn a_modulated_delay_runs_in_every_read_mode_without_allocating() {
    for mode in [
        InterpolationMode::Nearest,
        InterpolationMode::Linear,
        InterpolationMode::CubicHermite,
    ] {
        let mut delay = ModulatedDelay::<f32>::new(
            &ModulatedDelayLayout::new(
                ChannelCount::STEREO,
                SampleRate::HZ_48000,
                DelayTime::new(Seconds::new(0.05)).unwrap(),
                Samples::new(32),
            )
            .with_spread(Phase::new(0.25).unwrap())
            .with_interpolation(mode),
            &Sweep::CHORUS,
        );
        let mut input = [0.25f32; 2 * FRAMES];
        input[FRAMES + 3] = f32::NAN;
        let mut output = [0.0f32; 2 * FRAMES];
        let zeros = [0.0f32; FRAMES];
        let moved = [0.001f32; FRAMES];
        assert_no_alloc(|| {
            for round in 0..200 {
                let sweep = Sweep {
                    depth: Seconds::new(if round % 2 == 0 { 0.004 } else { 0.001 }),
                    rate: Hz::new(0.5 + f64::from(round % 7)),
                    feedback: Feedback::new(0.1 + f64::from(round % 8) * 0.1).unwrap(),
                    ..Sweep::CHORUS
                };
                let _ = delay.tail_at(&sweep, TAIL_FLOOR);
                delay.retarget(&sweep);
                delay.locate(f64::from(round) * 0.3);
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                // Every other pair of rounds drives the four controls.
                let frames: &[f32] = if round % 4 < 2 { &zeros } else { &moved };
                let offset = Modulation {
                    law: Offset::Linear,
                    frames,
                };
                let signals = ModulatedDelaySignals {
                    centre: offset,
                    depth: offset,
                    rate: offset,
                    feedback: offset,
                };
                delay.process(signals, &mut block).unwrap();
                let _ = (
                    delay.tail(TAIL_FLOOR),
                    delay.tail_ceiling(Feedback::MAX_STABLE, TAIL_FLOOR),
                );
                let _ = (delay.latency(), delay.width(), delay.capacity());
            }
            delay.jump_to_target();
            delay.reset();
        });
    }
}

#[test]
fn a_vibrato_runs_driven_and_not_without_allocating() {
    let mut vibrato = Vibrato::<f32>::new(
        &ModulatedDelayLayout::new(
            ChannelCount::STEREO,
            SampleRate::HZ_48000,
            DelayTime::new(Seconds::new(0.05)).unwrap(),
            Samples::new(32),
        ),
        Seconds::new(0.005),
        Cents::new(40.0),
        Hz::new(5.0),
    );
    let input = [0.25f32; 2 * FRAMES];
    let mut output = [0.0f32; 2 * FRAMES];
    let zeros = [0.0f32; FRAMES];
    let moved = [0.5f32; FRAMES];
    assert_no_alloc(|| {
        for round in 0..200 {
            let swing = Cents::new(f64::from(round % 5) * 20.0);
            vibrato.retarget(Seconds::new(0.005), swing, Hz::new(5.0));
            let frames: &[f32] = if round % 4 < 2 { &zeros } else { &moved };
            let offset = Modulation {
                law: Offset::Linear,
                frames,
            };
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            let signals = VibratoSignals {
                centre: offset,
                swing: offset,
                rate: offset,
            };
            vibrato.process(signals, &mut block).unwrap();
            let _ = (vibrato.tail(TAIL_FLOOR), vibrato.is_at_rest());
        }
    });
}
