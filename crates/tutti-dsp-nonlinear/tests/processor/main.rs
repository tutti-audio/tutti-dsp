//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_nonlinear::{
    ChebyshevCurve, ChebyshevShaper, ClipperDrive, Curve, DiodeClipper, DiodeClipperControls,
    FoldLoad, Hysteresis, HysteresisControls, HysteresisDrive, HysteresisMaterial, LockhartFold,
    TubeDrive, TubeStage, TubeStageControls, Wavefolder, Waveshape, Waveshaper, WaveshaperControls,
};
use tutti_dsp_processor::{ResetsTo, check_stateful_processor};
use tutti_units::{Db, Drive, Gain, Hz, SampleRate, Samples};

const FLOOR: Db = Db::new(-90.0);
const RATE: SampleRate = SampleRate::HZ_48000;
const STEPS: Samples = Samples::new(960);

fn mono<'a>(input: &'a [f32], output: &'a mut [f32]) -> Block<'a, f32> {
    Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length")
}

fn drive(drive: f64) -> WaveshaperControls {
    WaveshaperControls {
        drive: Drive::new(drive),
    }
}

#[test]
fn waveshaper() {
    let plain = Waveshape::new(Curve::Tanh);
    for shape in [plain, plain.with_first_order_antialiasing()] {
        check_stateful_processor(
            || Waveshaper::<f32>::new(ChannelCount::MONO, shape, STEPS),
            |shaper, input, output| {
                shaper
                    .process(None, &mut mono(input, output))
                    .expect("mono")
            },
        )
        .changes(|shaper| shaper.retarget(&drive(4.0)).expect("finite"))
        .longest(Samples::new(1))
        // the antialiased one looks one frame back
        .floor(FLOOR)
        .run()
        .unwrap();
    }
}

#[test]
fn chebyshev_shaper() {
    let curve =
        ChebyshevCurve::try_from(&[0.5, 0.3, 0.2].map(Gain::new)[..]).expect("finite weights");
    check_stateful_processor(
        || ChebyshevShaper::<f32>::new(ChannelCount::MONO, curve, STEPS),
        |shaper, input, output| {
            shaper
                .process(None, &mut mono(input, output))
                .expect("mono")
        },
    )
    .changes(|shaper| shaper.retarget(&drive(0.3)).expect("finite"))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn wavefolder() {
    let fold = LockhartFold::new(FoldLoad::new(10_000.0).unwrap());
    check_stateful_processor(
        || Wavefolder::<f32>::new(ChannelCount::MONO, fold, STEPS),
        |folder, input, output| {
            folder
                .process(None, &mut mono(input, output))
                .expect("mono")
        },
    )
    .changes(|folder| folder.retarget(&drive(4.0)).expect("finite"))
    .floor(FLOOR)
    .run()
    .unwrap();
}

#[test]
fn diode_clipper() {
    let controls = |cutoff: f64, gain: f64| DiodeClipperControls {
        cutoff: Hz::new(cutoff),
        drive: ClipperDrive::new(Db::new(gain)).unwrap(),
    };
    // Up with more drive over a ramp, and at once down a long way, where the states take far
    // longer to die.
    for ((from, drive), (to, drive_to), steps) in [
        ((1_000.0, 0.0), (5_000.0, 18.0), STEPS),
        ((300.0, 20.0), (30.0, 20.0), Samples::new(1)),
    ] {
        check_stateful_processor(
            || {
                let mut clipper = DiodeClipper::<f32>::new(ChannelCount::MONO, RATE, steps);
                clipper.retarget(&controls(from, drive)).expect("finite");
                clipper.jump_to_target();
                clipper
            },
            |clipper, input, output| clipper.process(&mut mono(input, output)).expect("mono"),
        )
        .changes(|clipper| clipper.retarget(&controls(to, drive_to)).expect("finite"))
        .changes_back(|clipper| clipper.retarget(&controls(from, drive)).expect("finite"))
        .floor(FLOOR)
        .run()
        .unwrap();
    }
}

/// Silence does not demagnetize it, so `reset` gives what a new one gives.
#[test]
fn hysteresis() {
    check_stateful_processor(
        || Hysteresis::<f32>::new(ChannelCount::MONO, HysteresisMaterial::default(), STEPS),
        |stage, input, output| stage.process(&mut mono(input, output)).expect("mono"),
    )
    .changes(|stage| {
        stage.retarget(&HysteresisControls {
            drive: HysteresisDrive::new(Db::new(3.0)).unwrap(),
        });
    })
    .floor(FLOOR)
    .resets_to(ResetsTo::New)
    .run()
    .unwrap();
}

#[test]
fn tube_stage() {
    check_stateful_processor(
        || TubeStage::<f32>::new(ChannelCount::MONO, RATE, STEPS),
        |stage, input, output| stage.process(&mut mono(input, output)).expect("mono"),
    )
    .changes(|stage| {
        stage.retarget(&TubeStageControls {
            drive: TubeDrive::new(Db::new(12.0)).unwrap(),
        });
    })
    .floor(FLOOR)
    .run()
    .unwrap();
}
