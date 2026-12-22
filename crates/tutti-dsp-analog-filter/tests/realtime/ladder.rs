//! A ladder processes, retargets, resets and reports its tail without allocating, through a NaN
//! too; a voice's `tick` and its design allocate nothing.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_analog_filter::{
    Ladder, LadderCoefficients, LadderControls, LadderSaturation, LadderState, LadderType,
};
use tutti_units::{Db, Drive, Hz, Resonance, SampleRate, Samples};

const FRAMES: usize = 64;
const RATE: SampleRate = SampleRate::HZ_48000;

fn controls(saturation: LadderSaturation, cutoff: f64) -> LadderControls {
    LadderControls {
        ladder_type: LadderType::LP24,
        cutoff: Hz::new(cutoff),
        resonance: Resonance::new(0.8).unwrap(),
        drive: Drive::new(2.0),
        saturation,
    }
}

#[test]
fn a_ladder_runs_without_allocating() {
    for saturation in [
        LadderSaturation::Linear,
        LadderSaturation::Input,
        LadderSaturation::PerStage,
    ] {
        let mut ladder = Ladder::<f32>::new(
            ChannelCount::STEREO,
            RATE,
            &controls(saturation, 500.0),
            Samples::new(32),
        )
        .unwrap();
        let mut input = [0.25f32; 2 * FRAMES];
        let mut output = [0.0f32; 2 * FRAMES];
        assert_no_alloc(|| {
            for round in 0..100 {
                ladder
                    .retarget(&controls(saturation, 200.0 + 90.0 * f64::from(round)))
                    .unwrap();
                if round == 50 {
                    input[3] = f32::NAN;
                }
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                ladder.process(&mut block).unwrap();
                if round == 50 {
                    input[3] = 0.25;
                }
                let _ = ladder.tail(Db::new(-60.0));
                let _ = ladder.tail_at(&controls(saturation, 3_000.0), Db::new(-120.0));
            }
            ladder.reset();
            ladder.jump_to_target();
        });
    }
}

#[test]
fn a_voice_ticks_and_redesigns_without_allocating() {
    let mut state = LadderState::<f32>::default();
    assert_no_alloc(|| {
        for saturation in [
            LadderSaturation::Linear,
            LadderSaturation::Input,
            LadderSaturation::PerStage,
        ] {
            for n in 0..1_000 {
                let set = LadderCoefficients::<f32>::new(
                    &controls(saturation, 100.0 + f64::from(n)),
                    RATE,
                )
                .unwrap();
                let y = set.tick(&mut state, if n % 2 == 0 { 0.5 } else { -0.5 });
                assert!(y.is_finite());
            }
        }
    });
}

/// The reads of a set and the three fixed-model ticks, the blend and the width and latency of a
/// ladder, allocate nothing.
#[test]
fn the_remaining_methods_run_without_allocating() {
    use tutti_dsp_interpolation::Lerp;
    use tutti_dsp_section::Section;

    let ladder = Ladder::<f32>::new(
        ChannelCount::STEREO,
        RATE,
        &controls(LadderSaturation::Linear, 500.0),
        Samples::new(32),
    )
    .unwrap();
    let mut state = LadderState::<f32>::default();
    let mut checksum = 0.0f64;
    assert_no_alloc(|| {
        for n in 0..200 {
            let f = 100.0 + 50.0 * f64::from(n);
            let a = LadderCoefficients::<f32>::new(&controls(LadderSaturation::PerStage, f), RATE)
                .unwrap();
            let b = LadderCoefficients::<f32>::IDENTITY;
            checksum += f64::from(a.tick_linear(&mut state, 0.5));
            checksum += f64::from(a.tick_input(&mut state, 0.5));
            checksum += f64::from(a.tick_per_stage(&mut state, 0.5));
            checksum += a.response(Hz::new(f), RATE).re + a.poles()[0].re + a.spectral_radius();
            checksum += a.lerp(&b, 1, 4).distance(&a);
            let _ = a.tail(Db::new(-60.0));
            let _ = (ladder.width(), ladder.latency());
            // A refusal is a value, not an allocation.
            assert!(
                LadderCoefficients::<f32>::new(&controls(LadderSaturation::Linear, 0.0), RATE)
                    .is_err()
            );
        }
    });
    assert!(checksum.is_finite());
}

#[test]
fn a_diode_ladder_runs_without_allocating() {
    use tutti_dsp_analog_filter::{
        DiodeLadderCoefficients, DiodeLadderControls, DiodeLadderState, DiodeSaturation,
    };
    use tutti_dsp_section::Filter;

    for saturation in [DiodeSaturation::Linear, DiodeSaturation::Tanh] {
        let controls = |cutoff: f64| DiodeLadderControls {
            cutoff: Hz::new(cutoff),
            resonance: Resonance::new(0.8).unwrap(),
            drive: Drive::new(2.0),
            saturation,
        };
        let design =
            |cutoff: f64| DiodeLadderCoefficients::<f32>::new(&controls(cutoff), RATE).unwrap();
        let mut filter = Filter::new(ChannelCount::STEREO, design(500.0), Samples::new(32));
        let mut input = [0.25f32; 2 * FRAMES];
        let mut output = [0.0f32; 2 * FRAMES];
        let mut state = DiodeLadderState::default();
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
