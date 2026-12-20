//! A hysteresis stage processes, retargets and resets after a NaN without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::ChannelCount;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_nonlinear::{Hysteresis, HysteresisControls, HysteresisDrive, HysteresisMaterial};
use tutti_units::{Db, Samples};

use crate::stereo;

const FRAMES: usize = 64;

#[test]
fn a_hysteresis_stage_processes_and_retargets_without_allocating() {
    let mut stage = Hysteresis::<f32>::new(
        ChannelCount::STEREO,
        HysteresisMaterial::default(),
        Samples::new(64),
    );
    let mut input: Vec<f32> = (0..2 * FRAMES).map(|i| (i as f32 * 0.21).sin()).collect();
    input[FRAMES + 3] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..50 {
            stage.retarget(&HysteresisControls {
                drive: HysteresisDrive::new(Db::new(if round % 2 == 0 { 18.0 } else { -6.0 }))
                    .unwrap(),
            });
            stage.process(&mut stereo(&input, &mut output)).unwrap();
            let _ = (stage.width(), stage.tail(TAIL_FLOOR), stage.latency());
        }
        stage.jump_to_target();
        stage.reset();
    });
    assert!(output[..FRAMES].iter().all(|y| y.is_finite()));
}
