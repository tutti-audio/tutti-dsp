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
        Curve::TanhClip,
    ];
    let mut shapes: Vec<Waveshape> = curves
        .iter()
        .flat_map(|&curve| {
            [
                Waveshape::new(curve),
                Waveshape::new(curve).with_first_order_antialiasing(),
            ]
        })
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
                    shaper.tail(tutti_units::Db::new(-60.0)),
                );
            }
            shaper.jump_to_target();
            shaper.reset();
        });
        assert!(output[..FRAMES].iter().all(|y| y.is_finite()));
    }
}

#[test]
fn a_wavefolder_and_a_chebyshev_shaper_run_without_allocating() {
    use tutti_dsp_nonlinear::{
        ChebyshevCurve, ChebyshevShaper, FoldLoad, LockhartFold, Wavefolder,
    };
    use tutti_units::Gain;
    let fold = LockhartFold::new(FoldLoad::new(20_000.0).unwrap());
    let weights = [Gain::UNITY, Gain::new(0.5), Gain::new(-0.25)];
    let curve = ChebyshevCurve::try_from(&weights[..]).unwrap();
    let mut folders = [
        Wavefolder::<f32>::new(ChannelCount::STEREO, fold, Samples::new(32)),
        Wavefolder::<f32>::new(ChannelCount::STEREO, fold, Samples::new(32))
            .with_first_order_antialiasing(),
    ];
    let mut shapers = [
        ChebyshevShaper::<f32>::new(ChannelCount::STEREO, curve, Samples::new(32)),
        ChebyshevShaper::<f32>::new(ChannelCount::STEREO, curve, Samples::new(32))
            .with_first_order_antialiasing(),
    ];
    let mut input = [0.4f32; 2 * FRAMES];
    input[FRAMES + 5] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..50 {
            let controls = WaveshaperControls {
                drive: Drive::new(if round % 2 == 0 { 3.0 } else { 0.5 }),
            };
            for f in &mut folders {
                f.retarget(&controls).unwrap();
                f.process(None, &mut stereo(&input, &mut output)).unwrap();
                let _ = (
                    f.width(),
                    f.latency(),
                    f.tail(tutti_units::Db::new(-60.0)),
                    f.fold(),
                    f.antialiasing(),
                );
            }
            for s in &mut shapers {
                s.retarget(&controls).unwrap();
                s.process(None, &mut stereo(&input, &mut output)).unwrap();
                let _ = (
                    s.width(),
                    s.latency(),
                    s.tail(tutti_units::Db::new(-60.0)),
                    s.curve(),
                    s.antialiasing(),
                );
            }
        }
        folders[1].reset();
        shapers[1].reset();
    });
}
