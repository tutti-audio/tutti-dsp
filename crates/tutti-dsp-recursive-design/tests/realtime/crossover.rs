//! A crossover and a phase splitter run without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_recursive_design::{
    Crossover, CrossoverDesign, CrossoverSignals, MAX_SPLITS, PhaseSplitter,
};
use tutti_dsp_section::Filter;
use tutti_units::{Hz, SampleRate, Samples};

const FRAMES: usize = 64;
const RATE: SampleRate = SampleRate::HZ_48000;

/// A crossover retargeted and driven every block, with a NaN in its input and in a split's offsets,
/// processes, skips and reports its tail without allocating.
#[test]
fn a_crossover_runs_and_retargets_without_allocating() {
    let design = |a: f64, b: f64| CrossoverDesign::new(&[Hz::new(a), Hz::new(b)], RATE).unwrap();
    let mut crossover = Crossover::<f32>::new(
        ChannelCount::STEREO,
        design(300.0, 3_000.0),
        Samples::new(16),
        Samples::new(16),
    )
    .unwrap();
    let mut input = [0.25f32; 2 * FRAMES];
    input[FRAMES + 3] = f32::NAN;
    let mut output = [0.0f32; 6 * FRAMES];
    let mut octaves = [0.5f32; FRAMES];
    octaves[9] = f32::NAN;
    let zeros = [0.0f32; FRAMES];
    assert_no_alloc(|| {
        for round in 0..200 {
            let split = 300.0 + f64::from(round % 7) * 100.0;
            crossover.retarget(design(split, 3_000.0 + split)).unwrap();
            let mut block = Block::new(
                Planes::new(&input, ChannelCount::STEREO).unwrap(),
                PlanesMut::new(&mut output, ChannelCount::from_count(6)).unwrap(),
            )
            .unwrap();
            let signal = Modulation {
                law: Offset::Octaves,
                frames: if round % 3 == 0 { &zeros } else { &octaves },
            };
            let splits = [signal; MAX_SPLITS];
            crossover
                .process(CrossoverSignals { splits }, &mut block)
                .unwrap();
            crossover.advance(Samples::new(round as usize % 13));
            let _ = crossover.tail(TAIL_FLOOR);
        }
    });
    assert!(output[..FRAMES].iter().all(|y| y.is_finite()));
}

/// The two chains of a phase splitter run as filters without allocating.
#[test]
fn a_phase_splitter_runs_without_allocating() {
    let splitter = PhaseSplitter::<f32>::new();
    let mut in_phase = Filter::new(ChannelCount::MONO, splitter.in_phase(), Samples::new(1));
    let mut quadrature = Filter::new(ChannelCount::MONO, splitter.quadrature(), Samples::new(1));
    let input = [0.5f32; FRAMES];
    let (mut a, mut b) = ([0.0f32; FRAMES], [0.0f32; FRAMES]);
    assert_no_alloc(|| {
        for _ in 0..100 {
            let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut a)).unwrap();
            in_phase.process(&mut block).unwrap();
            let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut b)).unwrap();
            quadrature.process(&mut block).unwrap();
        }
    });
    assert!(a.iter().chain(&b).all(|y| y.is_finite()));
}
