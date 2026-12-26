//! The per-sample cost of the reverbs: one block of 480 frames at `f32` for Freeverb, a feedback
//! delay network of 8 lines through each matrix, the plate and the spring (stereo), early
//! reflections of a first-order room and the decorrelator.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_reverb::{
    Circulant, Decorrelator, Dense, EarlyReflections, FdnLayout, FdnReverb, Freeverb, Matrix,
    PlateLayout, PlateReverb, Position, Reflection, ShoeboxRoom, SpringLayout, SpringReverb,
    VelvetDensity, VelvetLength,
};
use tutti_units::{Metres, Normalized, SampleRate};

const FRAMES: usize = 480;
const RATE: SampleRate = SampleRate::HZ_48000;

fn input() -> Vec<f32> {
    (0..2 * FRAMES)
        .map(|i| ((i * 7919) % 200) as f32 / 100.0 - 1.0)
        .collect()
}

fn reverbs(c: &mut Criterion) {
    let x = input();
    let mut group = c.benchmark_group("reverb_480_frames");
    macro_rules! bench {
        ($name:expr, $reverb:expr, $in:expr, $out:expr) => {{
            let mut reverb = $reverb;
            let mut y = vec![0.0f32; $out.count() * FRAMES];
            group.bench_function($name, |b| {
                b.iter(|| {
                    let mut block = Block::new(
                        Planes::new(&x[..$in.count() * FRAMES], $in).unwrap(),
                        PlanesMut::new(&mut y, $out).unwrap(),
                    )
                    .unwrap();
                    reverb.process(&mut block).unwrap();
                    black_box(y[FRAMES - 1])
                })
            });
        }};
    }
    bench!(
        "freeverb",
        Freeverb::<f32>::new(RATE),
        ChannelCount::MONO,
        ChannelCount::STEREO
    );
    let mut shift = [0.0; 8];
    shift[1] = 1.0;
    let identity: Vec<f64> = (0..64)
        .map(|k| f64::from(u8::from(k / 8 == k % 8)))
        .collect();
    for (name, matrix) in [
        ("fdn_8_householder", Matrix::Householder),
        ("fdn_8_hadamard", Matrix::Hadamard),
        ("fdn_8_identity", Matrix::Identity),
        (
            "fdn_8_reflection",
            Matrix::Reflection(
                Reflection::new(&[1.0, -2.0, 0.5, 3.0, 0.0, 1.0, -1.0, 2.0]).unwrap(),
            ),
        ),
        (
            "fdn_8_circulant",
            Matrix::Circulant(Circulant::new(&shift).unwrap()),
        ),
        (
            "fdn_8_dense",
            Matrix::Dense(Dense::new(8, &identity).unwrap()),
        ),
    ] {
        let layout = FdnLayout::tuned(RATE, 8).with_matrix(matrix);
        bench!(
            name,
            FdnReverb::<f32>::new(&layout, RATE).unwrap(),
            ChannelCount::MONO,
            ChannelCount::STEREO
        );
    }
    bench!(
        "plate",
        PlateReverb::<f32>::new(&PlateLayout::DEFAULT, RATE),
        ChannelCount::MONO,
        ChannelCount::STEREO
    );
    bench!(
        "spring_40_stages_stereo",
        SpringReverb::<f32>::new(&SpringLayout::DEFAULT, RATE).unwrap(),
        ChannelCount::STEREO,
        ChannelCount::STEREO
    );
    let metres = |v| Metres::new(v).unwrap();
    let room = ShoeboxRoom::new(
        [metres(10.0), metres(8.0), metres(6.0)],
        Position::new(metres(3.0), metres(4.0), metres(2.0)),
        Position::new(metres(6.0), metres(3.0), metres(1.5)),
        Normalized::new(0.3).unwrap(),
    )
    .unwrap();
    bench!(
        "early_reflections_6_taps",
        EarlyReflections::<f32>::new(&room.taps(RATE)).unwrap(),
        ChannelCount::MONO,
        ChannelCount::MONO
    );
    bench!(
        "decorrelator_stereo_50_ms",
        Decorrelator::<f32>::new(
            ChannelCount::STEREO,
            RATE,
            VelvetDensity::DEFAULT,
            VelvetLength::DEFAULT,
            1
        )
        .unwrap(),
        ChannelCount::STEREO,
        ChannelCount::STEREO
    );
    group.finish();
}

criterion_group!(benches, reverbs);
criterion_main!(benches);
