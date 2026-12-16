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
    // Every curve with no antialiasing and at the first order, and both second-order curves.
    let curves = [
        Curve::Tanh,
        Curve::Atan,
        Curve::Softsign,
        Curve::HardClip,
        Curve::TriangleFold,
        Curve::Crush,
        Curve::SoftCrush,
    ];
    let mut shapes: Vec<Waveshape> = curves
        .iter()
        .flat_map(|&curve| [Waveshape::new(curve), Waveshape::new(curve).first_order()])
        .collect();
    shapes.push(Waveshape::second_order(SecondOrderCurve::HardClip));
    shapes.push(Waveshape::second_order(SecondOrderCurve::Softsign));
    for shape in shapes {
        let mut shaper = Waveshaper::<f32>::new(ChannelCount::STEREO, shape, Samples::new(32));
        let mut input = [0.4f32; 2 * FRAMES];
        input[FRAMES + 5] = f32::NAN;
        let mut drive = [2.5f32; FRAMES];
        drive[7] = f32::NAN;
        let mut output = [0.0f32; 2 * FRAMES];
        assert_no_alloc(|| {
            for round in 0..100 {
                shaper
                    .retarget(&WaveshaperControls {
                        drive: Drive::new(if round % 2 == 0 { 4.0 } else { 0.5 }),
                    })
                    .unwrap();
                // A refused drive is a named error and allocates nothing either.
                assert!(
                    shaper
                        .retarget(&WaveshaperControls {
                            drive: Drive::new(f64::NAN),
                        })
                        .is_err()
                );
                let signal = (round % 3 == 0).then_some(&drive[..]);
                shaper
                    .process(signal, &mut stereo(&input, &mut output))
                    .unwrap();
                let _ = (
                    shaper.width(),
                    shaper.shape(),
                    shaper.latency(),
                    shaper.tail(),
                );
            }
            shaper.jump_to_target();
            shaper.reset();
        });
        assert!(output[..FRAMES].iter().all(|y| y.is_finite()));
    }
}
