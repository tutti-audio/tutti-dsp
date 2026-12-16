//! The per-sample cost of each colour: one block of `tick`, at `f32` and `f64`.

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_dsp_noise::{Noise, NoiseColour};

const FRAMES: usize = 512;

fn ticks(c: &mut Criterion) {
    let mut group = c.benchmark_group("tick_512_frames");
    for (name, colour) in [
        ("white", NoiseColour::White),
        ("pink", NoiseColour::Pink),
        ("brown", NoiseColour::Brown),
    ] {
        group.bench_function(format!("{name}_f32"), |b| {
            let mut noise = Noise::<f32>::new(colour, 1);
            b.iter(|| (0..FRAMES).map(|_| noise.tick()).sum::<f32>());
        });
        group.bench_function(format!("{name}_f64"), |b| {
            let mut noise = Noise::<f64>::new(colour, 1);
            b.iter(|| (0..FRAMES).map(|_| noise.tick()).sum::<f64>());
        });
    }
    group.finish();
}

criterion_group!(benches, ticks);
criterion_main!(benches);
