//! A phaser processes, retargets, reports its tail and resets after a NaN without allocating.

use core::num::NonZeroUsize;

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_time_varying_delay::{Phaser, PhaserControls, PhaserLayout, SweepRange};
use tutti_units::{Feedback, Hz, Normalized, Phase, SampleRate, Samples};

const FRAMES: usize = 64;

#[test]
fn a_phaser_runs_without_allocating() {
    let mut phaser = Phaser::<f32>::new(
        &PhaserLayout::new(
            ChannelCount::STEREO,
            SampleRate::HZ_48000,
            NonZeroUsize::new(6).unwrap(),
            SweepRange::DEFAULT,
            Samples::new(32),
        )
        .unwrap()
        .with_spread(Phase::new(0.25).unwrap()),
        &PhaserControls::DEFAULT,
    );
    let mut input = [0.25f32; 2 * FRAMES];
    input[FRAMES + 3] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..200 {
            let controls = PhaserControls {
                rate: Hz::new(0.5 + f64::from(round % 7)),
                depth: Normalized::new(f64::from(round % 5) * 0.25).unwrap(),
                feedback: Feedback::new(0.1 + f64::from(round % 8) * 0.1).unwrap(),
            };
            let _ = phaser.tail_at(&controls, TAIL_FLOOR);
            phaser.retarget(&controls);
            phaser.locate(f64::from(round) * 0.3);
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
            )
            .unwrap();
            phaser.process(&mut block).unwrap();
            let _ = (
                phaser.tail(TAIL_FLOOR),
                phaser.tail_ceiling(Feedback::MAX_STABLE, TAIL_FLOOR),
            );
            let _ = (phaser.latency(), phaser.width(), phaser.stages());
        }
        phaser.jump_to_target();
        phaser.reset();
    });
}
