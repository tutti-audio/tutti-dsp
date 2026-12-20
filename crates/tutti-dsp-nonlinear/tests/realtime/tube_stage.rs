//! A tube stage processes, retargets, answers its tail and resets after a NaN without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::ChannelCount;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_nonlinear::{TubeDrive, TubeStage, TubeStageControls};
use tutti_units::{Db, SampleRate, Samples};

use crate::stereo;

const FRAMES: usize = 64;

#[test]
fn a_tube_stage_processes_and_retargets_without_allocating() {
    let mut stage = TubeStage::<f32>::new(
        ChannelCount::STEREO,
        SampleRate::new(192_000.0).unwrap(),
        Samples::new(64),
    );
    let mut input = [0.3f32; 2 * FRAMES];
    input[FRAMES + 3] = f32::INFINITY;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            stage.retarget(&TubeStageControls {
                drive: TubeDrive::new(Db::new(if round % 2 == 0 { 24.0 } else { -12.0 })).unwrap(),
            });
            stage.process(&mut stereo(&input, &mut output)).unwrap();
            let _ = (stage.width(), stage.tail(TAIL_FLOOR), stage.latency());
        }
        stage.jump_to_target();
        stage.reset();
    });
    assert!(output[..FRAMES].iter().all(|y| y.is_finite()));
}
