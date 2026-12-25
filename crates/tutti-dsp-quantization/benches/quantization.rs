//! The cost of a block of 512 frames of stereo: the quantizer to `i16` with and without dither and
//! noise shaping, the dither, and the bit crusher.

use criterion::{Criterion, criterion_group};
use tutti_buffers::{Block, ChannelCount, Interleaved, InterleavedMut, Planes, PlanesMut};
use tutti_dsp_quantization::{
    BitCrusher, BitCrusherControls, DitherNoise, DitherShape, NoiseShaping, Quantizer,
};
use tutti_units::{Amplitude, BitDepth, HoldFactor, SampleRate};

const FRAMES: usize = 512;

fn blocks(c: &mut Criterion) {
    let mut group = c.benchmark_group("block_512_frames_stereo");
    let input: Vec<f32> = (0..2 * FRAMES)
        .map(|i| 0.5 * (i as f32 * 0.013).sin())
        .collect();
    let shaping = NoiseShaping::psychoacoustic(SampleRate::HZ_44100);
    let stereo = ChannelCount::STEREO;

    for (name, dither, shaped) in [
        ("quantizer_plain", None, false),
        ("quantizer_tpdf", Some(DitherShape::Triangular), false),
        ("quantizer_tpdf_shaped", Some(DitherShape::Triangular), true),
    ] {
        group.bench_function(name, |b| {
            let mut quantizer = Quantizer::<f32>::new(stereo, dither, 1);
            if shaped {
                quantizer = quantizer.with_noise_shaping(&shaping);
            }
            let mut out = vec![0i16; 2 * FRAMES];
            b.iter(|| {
                quantizer
                    .process(
                        Interleaved::new(&input, stereo).unwrap(),
                        InterleavedMut::new(&mut out, stereo).unwrap(),
                    )
                    .unwrap()
            });
        });
    }

    group.bench_function("dither_tpdf", |b| {
        let mut noise = DitherNoise::<f32>::new(1);
        let mut block = input.clone();
        let step = Amplitude::new(1e-4).unwrap();
        b.iter(|| noise.process(DitherShape::Triangular, step, &mut block));
    });

    group.bench_function("bit_crusher", |b| {
        let mut crusher = BitCrusher::<f32>::new(
            stereo,
            BitCrusherControls {
                bits: BitDepth::new(6.0).unwrap(),
                hold: HoldFactor::new(4.0).unwrap(),
            },
        );
        let mut out = vec![0.0f32; 2 * FRAMES];
        b.iter(|| {
            let mut block = Block::new(
                Planes::new(&input, stereo).unwrap(),
                PlanesMut::new(&mut out, stereo).unwrap(),
            )
            .unwrap();
            crusher.process(&mut block).unwrap();
        });
    });
    group.finish();
}

criterion_group!(benches, blocks);

/// The benches run as a graph runs its nodes, with denormals flushed to zero: a filter fed a
/// constant otherwise ends in subnormal states, and the figure is the processor's cost of those.
fn main() {
    flush_denormals::with_no_denormals(|| {
        benches();
        Criterion::default().configure_from_args().final_summary();
    });
}
