//! Each modulator processes, retargets, restarts, resets and reports its tail without allocating, and the
//! frequency shifter does so through a NaN too.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_modulator::{
    AutoPan, AutoPanControls, AutoPanSignals, FrequencyShifter, FrequencyShifterControls,
    FrequencyShifterSignals, RingModulator, RingModulatorControls, RingModulatorSignals, Tremolo,
    TremoloControls, TremoloSignals,
};
use tutti_dsp_oscillator::LfoWave;
use tutti_units::{Bipolar, Hz, SampleRate, Samples};

const FRAMES: usize = 64;
const RATE: SampleRate = SampleRate::HZ_48000;
const ZEROS: [f32; FRAMES] = [0.0; FRAMES];
/// An offset that moves, so the per-frame path runs.
const MOVING: [f32; FRAMES] = {
    let mut x = [0.0; FRAMES];
    let mut i = 0;
    while i < FRAMES {
        x[i] = (i % 7) as f32 * 0.125;
        i += 1;
    }
    x
};

/// Zeros on the even rounds and a moving offset on the odd ones.
fn offsets(round: i32, law: Offset) -> Modulation<'static, f32> {
    Modulation {
        law,
        frames: if round % 2 == 0 { &ZEROS } else { &MOVING },
    }
}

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
            let rate = offsets(round, Offset::Octaves);
            let depth = offsets(round, Offset::Linear);
            tremolo.locate(f64::from(round) * 0.3);
            tremolo
                .process(
                    TremoloSignals { rate, depth },
                    &mut block(&input, &mut output),
                )
                .unwrap();
            let _ = (tremolo.tail(TAIL_FLOOR), tremolo.latency());
        }
        tremolo.jump_to_target();
        tremolo.restart();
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
            let rate = offsets(round, Offset::Octaves);
            let depth = offsets(round, Offset::Linear);
            pan.locate(f64::from(round) * 0.3);
            pan.process(
                AutoPanSignals { rate, depth },
                &mut block(&input, &mut output),
            )
            .unwrap();
            let _ = (pan.tail(TAIL_FLOOR), pan.latency());
        }
        pan.jump_to_target();
        pan.restart();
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
            let frequency = offsets(round, Offset::Octaves);
            ring.process(
                RingModulatorSignals { frequency },
                &mut block(&input, &mut output),
            )
            .unwrap();
            let _ = (ring.tail(TAIL_FLOOR), ring.latency());
        }
        ring.restart();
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
            let shift = offsets(round, Offset::Linear);
            shifter
                .process(
                    FrequencyShifterSignals { shift },
                    &mut block(&input, &mut output),
                )
                .unwrap();
            let _ = (shifter.tail(TAIL_FLOOR), shifter.latency());
        }
        shifter.reset();
        shifter.restart();
    });
}
