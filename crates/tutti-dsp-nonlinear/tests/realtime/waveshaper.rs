//! A waveshaper processes every curve and order, retargets and resets, with a drive signal and a
//! NaN, without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::ChannelCount;
use tutti_dsp_nonlinear::{Curve, SecondOrderCurve, Waveshape, Waveshaper, WaveshaperControls};
use tutti_units::{Drive, Samples};

use crate::stereo;

const FRAMES: usize = 64;

#[test]
fn a_waveshaper_processes_retargets_and_resets_without_allocating() {
    let shapes = [
        Waveshape::new(Curve::Tanh),
        Waveshape::new(Curve::SoftCrush).first_order(),
        Waveshape::new(Curve::TriangleFold).first_order(),
        Waveshape::second_order(SecondOrderCurve::HardClip),
        Waveshape::second_order(SecondOrderCurve::Softsign),
    ];
    for shape in shapes {
        let mut shaper = Waveshaper::<f32>::new(ChannelCount::STEREO, shape, Samples::new(32));
        let mut input = [0.4f32; 2 * FRAMES];
        input[FRAMES + 5] = f32::NAN;
        let drive = [2.5f32; FRAMES];
        let mut output = [0.0f32; 2 * FRAMES];
        assert_no_alloc(|| {
            for round in 0..100 {
                shaper.retarget(&WaveshaperControls {
                    drive: Drive::new(if round % 2 == 0 { 4.0 } else { 0.5 }),
                });
                let signal = (round % 3 == 0).then_some(&drive[..]);
                shaper
                    .process(signal, &mut stereo(&input, &mut output))
                    .unwrap();
                let _ = (shaper.latency(), shaper.tail());
            }
            shaper.jump_to_target();
            shaper.reset();
        });
        assert!(output[..FRAMES].iter().all(|y| y.is_finite()));
    }
}
