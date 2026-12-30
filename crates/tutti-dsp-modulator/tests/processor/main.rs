//! The answers of each `StatefulProcessor` here are true.

use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_modulator::{Tremolo, TremoloControls, TremoloSignals};
use tutti_dsp_oscillator::LfoWave;
use tutti_dsp_processor::{ResetsTo, check_stateful_processor};
use tutti_units::{Bipolar, Db, Hz, SampleRate, Samples};

fn controls(rate: f64, depth: f64) -> TremoloControls {
    TremoloControls {
        rate: Hz::new(rate),
        depth: Bipolar::new(depth).unwrap(),
    }
}

#[test]
fn tremolo() {
    check_stateful_processor(
        || {
            Tremolo::new(
                ChannelCount::MONO,
                SampleRate::HZ_48000,
                LfoWave::Sine,
                &controls(5.0, 0.5),
                Samples::new(960),
            )
        },
        |tremolo, input, output| {
            let mut block =
                Block::new(Planes::mono(input), PlanesMut::mono(output)).expect("same length");
            let zeros = [0.0f32; 64];
            let still = Modulation {
                law: Offset::Linear,
                frames: &zeros[..],
            };
            let signals = TremoloSignals {
                rate: still,
                depth: still,
            };
            tremolo.process::<f32>(signals, &mut block).expect("mono");
        },
        |tremolo| tremolo.retarget(&controls(7.0, -1.0)),
        Samples::ZERO,
        Db::new(-90.0),
        ResetsTo::Silence,
    );
}
