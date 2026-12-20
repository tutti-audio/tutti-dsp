//! A diode clipper processes, retargets, answers its tail and resets after a NaN without
//! allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::ChannelCount;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_nonlinear::{ClipperDrive, DiodeClipper, DiodeClipperControls};
use tutti_units::{Db, Hz, SampleRate, Samples};

use crate::stereo;

const FRAMES: usize = 64;

#[test]
fn a_diode_clipper_processes_and_retargets_without_allocating() {
    let mut clipper = DiodeClipper::<f32>::new(
        ChannelCount::STEREO,
        SampleRate::new(192_000.0).unwrap(),
        Samples::new(64),
    );
    let mut input = [0.6f32; 2 * FRAMES];
    input[FRAMES + 3] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    let loud = DiodeClipperControls {
        cutoff: Hz::new(9_000.0),
        drive: ClipperDrive::new(Db::new(40.0)).unwrap(),
    };
    assert_no_alloc(|| {
        for round in 0..100 {
            clipper
                .retarget(&if round % 2 == 0 {
                    loud
                } else {
                    DiodeClipperControls::DEFAULT
                })
                .unwrap();
            clipper.retarget_clamped(&DiodeClipperControls {
                cutoff: Hz::new(f64::NAN),
                drive: ClipperDrive::MAX,
            });
            clipper.process(&mut stereo(&input, &mut output)).unwrap();
            let _ = (
                clipper.width(),
                clipper.tail(TAIL_FLOOR),
                clipper.tail_at(&loud, TAIL_FLOOR),
                clipper.latency(),
            );
        }
        clipper.jump_to_target();
        clipper.reset();
    });
    assert!(output[..FRAMES].iter().all(|y| y.is_finite()));
}
