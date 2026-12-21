//! Each modulator processes, retargets, resets and reports its tail without allocating, and the
//! frequency shifter does so through a NaN too.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_modulator::{
    AutoPan, AutoPanControls, FrequencyShifter, FrequencyShifterControls, RingModulator,
    RingModulatorControls, Tremolo, TremoloControls,
};
use tutti_dsp_oscillator::LfoWave;
use tutti_units::{Bipolar, Hz, SampleRate, Samples};

const FRAMES: usize = 64;
const RATE: SampleRate = SampleRate::HZ_48000;

fn block<'a>(input: &'a [f32], output: &'a mut [f32]) -> Block<'a, f32> {
    Block::new(
        Planes::new(input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap()
}

#[test]
fn a_tremolo_runs_without_allocating() {
    let mut tremolo = Tremolo::new(
        ChannelCount::STEREO,
        RATE,
        LfoWave::Triangle,
        &TremoloControls::DEFAULT,
        Samples::new(32),
    );
    let input = [0.25f32; 2 * FRAMES];
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            tremolo.retarget(&TremoloControls {
                rate: Hz::new(0.5 + f64::from(round % 7)),
                depth: Bipolar::new(f64::from(round % 5) * 0.25).unwrap(),
            });
            tremolo.process(&mut block(&input, &mut output)).unwrap();
            let _ = (tremolo.tail(TAIL_FLOOR), tremolo.latency());
        }
        tremolo.jump_to_target();
        tremolo.reset();
    });
}

#[test]
fn an_auto_pan_runs_without_allocating() {
    let mut pan = AutoPan::new(
        RATE,
        LfoWave::Sine,
        &AutoPanControls::DEFAULT,
        Samples::new(32),
    );
    let input = [0.25f32; 2 * FRAMES];
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            pan.retarget(&AutoPanControls {
                rate: Hz::new(0.5 + f64::from(round % 7)),
                depth: Bipolar::new(f64::from(round % 5) * 0.25).unwrap(),
            });
            pan.process(&mut block(&input, &mut output)).unwrap();
            let _ = (pan.tail(TAIL_FLOOR), pan.latency());
        }
        pan.jump_to_target();
        pan.reset();
    });
}

#[test]
fn a_ring_modulator_runs_without_allocating() {
    let mut ring = RingModulator::new(ChannelCount::STEREO, RATE, &RingModulatorControls::DEFAULT);
    let input = [0.25f32; 2 * FRAMES];
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            ring.retarget(&RingModulatorControls {
                frequency: Hz::new(100.0 + f64::from(round) * 37.0),
            });
            ring.process(&mut block(&input, &mut output)).unwrap();
            let _ = (ring.tail(TAIL_FLOOR), ring.latency());
        }
        ring.reset();
    });
}

#[test]
fn a_frequency_shifter_runs_without_allocating() {
    let mut shifter = FrequencyShifter::<f32>::new(
        ChannelCount::STEREO,
        RATE,
        &FrequencyShifterControls::DEFAULT,
    );
    let mut input = [0.25f32; 2 * FRAMES];
    input[FRAMES + 3] = f32::NAN;
    let mut output = [0.0f32; 2 * FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            shifter.retarget(&FrequencyShifterControls {
                shift: Hz::new(f64::from(round - 50) * 41.0),
            });
            shifter.process(&mut block(&input, &mut output)).unwrap();
            let _ = (shifter.tail(TAIL_FLOOR), shifter.latency());
        }
        shifter.reset();
    });
}
