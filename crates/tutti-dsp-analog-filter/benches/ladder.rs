//! The per-sample cost of the ladder: one block of 512 frames of stereo at `f32`, in each model of
//! the loop, and one voice's `tick`.

use std::hint::black_box;

use criterion::{Criterion, criterion_group};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_analog_filter::{
    Ladder, LadderCoefficients, LadderControls, LadderSaturation, LadderState, LadderType,
};
use tutti_units::{Drive, Hz, Resonance, SampleRate, Samples};

const FRAMES: usize = 512;
const RATE: SampleRate = SampleRate::HZ_48000;

fn controls(saturation: LadderSaturation) -> LadderControls {
    LadderControls {
        ladder_type: LadderType::LP24,
        cutoff: Hz::new(1_200.0),
        resonance: Resonance::new(0.8).unwrap(),
        drive: Drive::new(2.0),
        saturation,
    }
}

fn ladder(c: &mut Criterion) {
    let mut group = c.benchmark_group("process_512_frames_stereo");
    let input: Vec<f32> = (0..2 * FRAMES).map(|i| (i % 64) as f32 * 0.015).collect();
    let mut output = vec![0.0f32; 2 * FRAMES];
    for (name, saturation) in [
        ("linear", LadderSaturation::Linear),
        ("input", LadderSaturation::Input),
        ("per_stage", LadderSaturation::PerStage),
    ] {
        let mut ladder = Ladder::<f32>::new(
            ChannelCount::STEREO,
            RATE,
            &controls(saturation),
            Samples::new(64),
        )
        .unwrap();
        group.bench_function(name, |b| {
            b.iter(|| {
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::STEREO).unwrap(),
                    PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
                )
                .unwrap();
                black_box(ladder.process(&mut block)).unwrap();
            });
        });
    }
    group.finish();

    let mut group = c.benchmark_group("tick_512_frames_one_voice");
    for (name, saturation) in [
        ("input", LadderSaturation::Input),
        ("per_stage", LadderSaturation::PerStage),
    ] {
        let set = LadderCoefficients::<f32>::new(&controls(saturation), RATE).unwrap();
        let mut state = LadderState::default();
        group.bench_function(name, |b| {
            b.iter(|| {
                for &x in &input[..FRAMES] {
                    black_box(set.tick(&mut state, black_box(x)));
                }
            });
        });
    }
    group.finish();
}

criterion_group!(benches, ladder);

/// The benches run as a graph runs its nodes, with denormals flushed to zero: a filter fed a
/// constant otherwise ends in subnormal states, and the figure is the processor's cost of those.
fn main() {
    flush_denormals::with_no_denormals(|| {
        benches();
        Criterion::default().configure_from_args().final_summary();
    });
}
