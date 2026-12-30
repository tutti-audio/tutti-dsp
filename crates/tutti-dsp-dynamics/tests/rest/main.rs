//! A processor that is new or reset starts where silence leaves it: it treats the sound that comes
//! first as one that has heard only silence does.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_dynamics::{
    CompressorCurve, Dynamics, DynamicsControls, DynamicsSignals, GAIN_RAMP, GainCurve,
    UpwardCompressorCurve, UpwardExpanderCurve,
};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_units::{Ballistics, CompressionRatio, Db, SampleRate, Seconds};

const RATE: SampleRate = SampleRate::HZ_48000;
/// The frames of a block.
const FRAMES: usize = 64;
/// The blocks of silence that leave every processor here at rest: 4 s.
const SILENT_BLOCKS: usize = 3000;

fn still(zeros: &[f32]) -> Modulation<'_, f32> {
    Modulation {
        law: Offset::Linear,
        frames: zeros,
    }
}

fn times() -> Ballistics {
    Ballistics::new(Seconds::new(0.01), Seconds::new(0.1)).unwrap()
}

fn ratio(ratio: f64) -> CompressionRatio {
    CompressionRatio::new(ratio).unwrap()
}

/// What `process` makes of a block of `level`.
fn output(level: f32, mut process: impl FnMut(&mut Block<'_, f32>)) -> Vec<f32> {
    let input = [level; FRAMES];
    let mut output = vec![0.0; FRAMES];
    let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    process(&mut block);
    output
}

fn assert_alike(started: &[f32], silent: &[f32]) {
    for (frame, (a, b)) in started.iter().zip(silent).enumerate() {
        assert!(
            (a - b).abs() <= 1e-4 * b.abs(),
            "frame {frame}: {a}, after silence {b}"
        );
    }
}

fn run<C: GainCurve>(processor: &mut Dynamics<f32, C>, level: f32) -> Vec<f32> {
    let zeros = [0.0; FRAMES];
    let signals = DynamicsSignals {
        threshold: still(&zeros),
        makeup: still(&zeros),
        attack: still(&zeros),
        release: still(&zeros),
    };
    output(level, |block| {
        processor.process(signals, block.input(), block).unwrap();
    })
}

/// Checks a `Dynamics` of `curve` that is new, and one that is reset after its times are set.
fn check_dynamics<C: GainCurve + Copy>(curve: C) {
    let new = || {
        Dynamics::<f32, C>::new(
            ChannelCount::MONO,
            RATE,
            GAIN_RAMP.to_samples_ceil(RATE),
            curve,
        )
    };
    let mut silent = new();
    let controls = DynamicsControls {
        times: times(),
        ..DynamicsControls::new(curve)
    };
    silent.retarget(&controls).unwrap();
    for _ in 0..SILENT_BLOCKS {
        run(&mut silent, 0.0);
    }
    assert!(silent.is_at_rest());
    let heard = run(&mut silent, 0.001);

    // Before `retarget`, a new one already rests.
    assert!(new().is_at_rest());
    let mut started = new();
    started.retarget(&controls).unwrap();
    assert_alike(&run(&mut started, 0.001), &heard);

    let mut reset = new();
    reset.retarget(&controls).unwrap();
    run(&mut reset, 0.5);
    reset.reset();
    assert!(reset.is_at_rest());
    assert_alike(&run(&mut reset, 0.001), &heard);
}

#[test]
fn an_upward_compressor_starts_at_its_lift() {
    let curve = UpwardCompressorCurve::new(
        Db::new(-40.0),
        Some(ratio(2.0)),
        Db::new(0.0),
        Db::new(12.0),
    );
    check_dynamics(curve.unwrap());
}

#[test]
fn an_upward_expander_that_lifts_silence_starts_at_its_lift() {
    let curve = UpwardExpanderCurve::new(Db::new(-200.0), ratio(2.0), Db::new(0.0), Db::new(12.0));
    check_dynamics(curve.unwrap());
}

#[test]
fn a_compressor_that_cuts_silence_starts_at_its_cut() {
    let curve = CompressorCurve::new(Db::new(-200.0), Some(ratio(4.0)), Db::new(0.0));
    check_dynamics(curve.unwrap());
}
