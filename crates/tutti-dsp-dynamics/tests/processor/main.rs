//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_dynamics::{
    CompressorCurve, Dynamics, DynamicsControls, DynamicsSignals, GainCurve, KeyFilter,
    UpwardCompressorCurve,
};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_processor::{ResetsTo, check_stateful_processor};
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
        |dynamics| dynamics.retarget(&controls(6.0)).expect("in range"),
        Db::new(-90.0),
        resets_to,
    );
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
