//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_dynamics::{
    CompressorCurve, Dynamics, DynamicsControls, DynamicsSignals, GainCurve, KeyFilter,
    UpwardCompressorCurve,
};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_processor::{Input, Ran, ResetsTo, SilenceSkipper, check_stateful_processor};
use tutti_units::{Ballistics, CompressionRatio, Db, Hz, SampleRate, Samples, Seconds};

/// A processor with times of 1 and 20 ms and a key filter, checked with its makeup changed.
fn check<C: GainCurve + Copy + Send>(curve: C, resets_to: ResetsTo) {
    let controls = |makeup: f64| {
        let mut controls = DynamicsControls::new(curve);
        controls.times = Ballistics::new(Seconds::new(0.001), Seconds::new(0.02)).unwrap();
        controls.makeup = Db::new(makeup);
        controls.key_filter = KeyFilter::high_pass(Hz::new(200.0));
        controls
    };
    check_stateful_processor(
        || {
            let mut dynamics = Dynamics::<f32, C>::new(
                ChannelCount::MONO,
                SampleRate::HZ_48000,
                Samples::new(960),
                curve,
            );
            dynamics.retarget(&controls(0.0)).expect("in range");
            dynamics.jump_to_target();
            dynamics
        },
        |dynamics, input, output| {
            let zeros = [0.0f32; 64];
            let still = Modulation {
                law: Offset::Linear,
                frames: &zeros[..],
            };
            let signals = DynamicsSignals {
                threshold: still,
                makeup: still,
                attack: still,
                release: still,
            };
            let mut block =
                Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length");
            dynamics
                .process(signals, Planes::mono(input), &mut block)
                .expect("mono");
        },
    )
    .changes(|dynamics| dynamics.retarget(&controls(6.0)).expect("in range"))
    .floor(Db::new(-90.0))
    .resets_to(resets_to)
    .run()
    .unwrap();
}

#[test]
fn compressor() {
    let ratio = Some(CompressionRatio::new(4.0).unwrap());
    check(
        CompressorCurve::new(Db::new(-30.0), ratio, Db::new(6.0)).unwrap(),
        ResetsTo::Silence,
    );
}

/// Its gain rests at a lift of 12 dB, which `new` and `reset` leave out.
#[test]
fn upward_compressor() {
    let ratio = Some(CompressionRatio::new(2.0).unwrap());
    check(
        UpwardCompressorCurve::new(Db::new(-30.0), ratio, Db::new(0.0), Db::new(12.0)).unwrap(),
        ResetsTo::New,
    );
}

/// An upward compressor whose range is turned down during a long silence: the gain it keeps moves,
/// which a skipper must run and not skip. The next quiet sound is as through one never skipped.
#[test]
fn a_skipper_runs_what_a_change_moves() {
    let ratio = Some(CompressionRatio::new(4.0).unwrap());
    let curve = |range: f64| {
        UpwardCompressorCurve::new(Db::new(-20.0), ratio, Db::new(0.0), Db::new(range)).unwrap()
    };
    let controls = |range: f64| {
        let mut controls = DynamicsControls::new(curve(range));
        controls.times = Ballistics::new(Seconds::new(0.005), Seconds::new(0.1)).unwrap();
        controls
    };
    let build = || {
        let mut dynamics = Dynamics::<f32, UpwardCompressorCurve>::new(
            ChannelCount::MONO,
            SampleRate::HZ_48000,
            Samples::new(960),
            curve(12.0),
        );
        dynamics.retarget(&controls(12.0)).expect("in range");
        dynamics
    };
    let process =
        |dynamics: &mut Dynamics<f32, UpwardCompressorCurve>, input: &[f32], output: &mut [f32]| {
            let zeros = [0.0f32; 64];
            let still = Modulation {
                law: Offset::Linear,
                frames: &zeros[..],
            };
            let signals = DynamicsSignals {
                threshold: still,
                makeup: still,
                attack: still,
                release: still,
            };
            let mut block =
                Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length");
            dynamics
                .process(signals, Planes::mono(input), &mut block)
                .expect("mono");
        };

    let mut never = build();
    let mut skipper = SilenceSkipper::new(build(), Db::new(-120.0));
    let mut skipped = 0;
    let mut difference = 0.0f32;
    // Ten seconds of silence, the range turned to 3 dB at five, then a quiet sound.
    for block in 0..8_000 {
        if block == 3_750 {
            never.retarget(&controls(3.0)).expect("in range");
            skipper.change(|dynamics| dynamics.retarget(&controls(3.0)).expect("in range"));
        }
        let (level, silent) = if block < 7_500 {
            (0.0, Input::Silent)
        } else {
            (0.01, Input::Sound)
        };
        let input = [level; 64];
        let (mut a, mut b) = ([0.0; 64], [0.0; 64]);
        process(&mut never, &input, &mut a);
        if skipper.run(Samples::new(64), silent, |d| process(d, &input, &mut b)) == Ran::Skipped {
            skipped += 1;
        }
        for (a, b) in a.iter().zip(&b) {
            difference = difference.max((a - b).abs());
        }
    }
    assert!(skipped > 5_000, "{skipped} blocks skipped");
    assert!(difference < 1e-6, "{difference}");
}
