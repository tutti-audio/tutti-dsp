//! A comb processes a block, retargets and resets after a NaN without allocating.

use core::num::NonZeroUsize;

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_delay_line::{Comb, CombForm};
use tutti_dsp_section::OnePole;
use tutti_units::{Bipolar, Samples};

const FRAMES: usize = 64;

#[test]
fn a_comb_processes_and_retargets_without_allocating() {
    for form in [CombForm::Feedforward, CombForm::Feedback] {
        let mut comb = Comb::<f32>::new(
            ChannelCount::STEREO,
            form,
            NonZeroUsize::new(37).unwrap(),
            Bipolar::new(0.3).unwrap(),
            Samples::new(16),
        );
        let mut input = [0.25f32; 2 * FRAMES];
        input[FRAMES + 3] = f32::NAN;
        let mut output = [0.0f32; 2 * FRAMES];
        assert_no_alloc(|| {
            for round in 0..200 {
                comb.retarget(Bipolar::new(if round % 2 == 0 { 0.8 } else { 0.1 }).unwrap());
                comb.retarget_damping(OnePole::from_coefficient(0.4));
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                comb.process(&mut block).unwrap();
                let _ = comb.tail(tutti_dsp_lti::TAIL_FLOOR);
                let _ = (comb.latency(), comb.width(), comb.delay());
                if round % 50 == 0 {
                    comb.jump_to_target();
                }
            }
            comb.reset();
        });
        assert!(output[..FRAMES].iter().all(|y| y.is_finite()));
    }
}
