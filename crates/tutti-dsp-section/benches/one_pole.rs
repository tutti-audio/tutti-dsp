//! The per-sample cost of the smoother: one block of `step`, at `f32` and `f64`,
//! with a time constant that needs the remainder (a coefficient under one half) and one that does
//! not (a decay).

use std::hint::black_box;

use criterion::{Criterion, criterion_group};
use tutti_dsp_section::{OnePole, OnePoleState};
use tutti_units::{SampleRate, Seconds};

const FRAMES: usize = 512;

fn steps(c: &mut Criterion) {
    let rate = SampleRate::HZ_48000;
    let mut group = c.benchmark_group("step_512_frames");
    for (name, tau) in [("coefficient", 0.01), ("decay", 0.000_01)] {
        let pole32 = OnePole::<f32>::from_time_constant(Some(Seconds::new(tau)), rate);
        let pole64 = OnePole::<f64>::from_time_constant(Some(Seconds::new(tau)), rate);
        group.bench_function(format!("pole_{name}_f32"), |b| {
            let mut state = OnePoleState::ZERO;
            b.iter(|| {
                (0..FRAMES)
                    .map(|i| pole32.step(&mut state, black_box((i % 64) as f32 * 0.015)))
                    .sum::<f32>()
            });
        });
        group.bench_function(format!("pole_{name}_f64"), |b| {
            let mut state = OnePoleState::ZERO;
            b.iter(|| {
                (0..FRAMES)
                    .map(|i| pole64.step(&mut state, black_box((i % 64) as f64 * 0.015)))
                    .sum::<f64>()
            });
        });
    }
    group.finish();
}

criterion_group!(benches, steps);

/// The benches run as a graph runs its nodes, with denormals flushed to zero: a filter fed a
/// constant otherwise ends in subnormal states, and the figure is the processor's cost of those.
fn main() {
    flush_denormals::with_no_denormals(|| {
        benches();
        Criterion::default().configure_from_args().final_summary();
    });
}
