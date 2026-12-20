//! The Sallen-Key and saturated state-variable filters process, retarget, reset and report their tails without allocating, through a
//! NaN too; a voice's `tick` and its design allocate nothing.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_analog_filter::{
    SallenKeyCoefficients, SallenKeyControls, SallenKeyMode, SallenKeySaturation, SallenKeyState,
    SaturatedSvfCoefficients, SaturatedSvfControls, SaturatedSvfDamping, SaturatedSvfOutput,
    SaturatedSvfState,
};
use tutti_dsp_section::Filter;
use tutti_units::{Db, Drive, Hz, Mix, Normalized, Resonance, SampleRate, Samples};

const FRAMES: usize = 64;
const RATE: SampleRate = SampleRate::HZ_48000;

#[test]
fn a_sallen_key_filter_runs_without_allocating() {
    for saturation in [
        SallenKeySaturation::Linear,
        SallenKeySaturation::Asinh {
            linear_part: Normalized::new(0.2).unwrap(),
        },
    ] {
        let design = |cutoff: f64| {
            SallenKeyCoefficients::<f32>::new(
                &SallenKeyControls {
                    mode: SallenKeyMode::BandPass,
                    cutoff: Hz::new(cutoff),
                    resonance: Resonance::new(0.8).unwrap(),
                    drive: Drive::new(2.0),
                    saturation,
                },
                RATE,
            )
            .unwrap()
        };
        let mut filter = Filter::new(ChannelCount::STEREO, design(500.0), Samples::new(32));
        let mut input = [0.25f32; 2 * FRAMES];
        let mut output = [0.0f32; 2 * FRAMES];
        let mut state = SallenKeyState::default();
        assert_no_alloc(|| {
            for round in 0..100 {
                filter.retarget(design(200.0 + 90.0 * f64::from(round)));
                if round == 50 {
                    input[3] = f32::NAN;
                }
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                filter.process(&mut block).unwrap();
                if round == 50 {
                    input[3] = 0.25;
                }
                let _ = design(1_000.0).tick(&mut state, 0.5);
                let _ = filter.tail(Db::new(-60.0));
            }
            filter.reset();
        });
    }
}

#[test]
fn a_sem_filter_runs_without_allocating() {
    for saturation in [SaturatedSvfDamping::Linear, SaturatedSvfDamping::Sinh] {
        let design = |cutoff: f64| {
            SaturatedSvfCoefficients::<f32>::new(
                &SaturatedSvfControls {
                    output: SaturatedSvfOutput::Morph(Mix::new(0.3).unwrap()),
                    cutoff: Hz::new(cutoff),
                    resonance: Resonance::new(0.8).unwrap(),
                    drive: Drive::new(2.0),
                    saturation,
                },
                RATE,
            )
            .unwrap()
        };
        let mut filter = Filter::new(ChannelCount::STEREO, design(500.0), Samples::new(32));
        let mut input = [0.25f32; 2 * FRAMES];
        let mut output = [0.0f32; 2 * FRAMES];
        let mut state = SaturatedSvfState::default();
        assert_no_alloc(|| {
            for round in 0..100 {
                filter.retarget(design(200.0 + 90.0 * f64::from(round)));
                if round == 50 {
                    input[3] = f32::NAN;
                }
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                filter.process(&mut block).unwrap();
                if round == 50 {
                    input[3] = 0.25;
                }
                let _ = design(1_000.0).tick(&mut state, 0.5);
                let _ = filter.tail(Db::new(-60.0));
            }
            filter.reset();
        });
    }
}
