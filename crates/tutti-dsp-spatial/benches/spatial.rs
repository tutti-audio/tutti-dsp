//! The per-sample cost of the processors: one block of 512 frames at `f32` for the mid/side coder,
//! the widening, a stereo distance with and without air, the third-order ambisonic encoder, rotator
//! and decoders, and the binaural renderer (with the `fft` feature); and the cost of a VBAP
//! direction.

use std::hint::black_box;

use criterion::{Criterion, criterion_group};
use tutti_buffers::{
    AmbisonicFormat, AmbisonicOrder, Block, ChannelCount, Planes, PlanesMut, SoundSystem,
};
use tutti_dsp_spatial::{
    AmbisonicDecoder, AmbisonicEncoder, AmbisonicRotator, Distance, DistanceDesign, MidSide,
    Rotation, SpeakerLayout, StereoWidening,
};
use tutti_units::{
    ArcDegrees, Azimuth, Direction, Elevation, Hz, Metres, SampleRate, Samples, StereoWidth,
};

const FRAMES: usize = 512;
const RATE: SampleRate = SampleRate::HZ_48000;

fn direction(azimuth: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::new(15.0).unwrap())
}

fn signal(channels: usize) -> Vec<f32> {
    (0..channels * FRAMES)
        .map(|i| (i % 64) as f32 * 0.015)
        .collect()
}

fn run(
    mut process: impl FnMut(&mut Block<'_, f32>),
    input: &[f32],
    inputs: ChannelCount,
    output: &mut [f32],
    outputs: ChannelCount,
) {
    let mut block = Block::new(
        Planes::new(input, inputs).unwrap(),
        PlanesMut::new(&mut *output, outputs).unwrap(),
    )
    .unwrap();
    process(&mut block);
    black_box(&*output);
}

fn stereo(c: &mut Criterion) {
    let mut group = c.benchmark_group("process_512_frames");
    let (input, mut output) = (signal(2), vec![0.0f32; 2 * FRAMES]);
    let stereo = ChannelCount::STEREO;
    group.bench_function("mid_side_encode", |b| {
        b.iter(|| {
            run(
                |block| MidSide::Encode.process(block).unwrap(),
                &input,
                stereo,
                &mut output,
                stereo,
            )
        });
    });
    let mut widening = StereoWidening::<f32>::new(Samples::new(240));
    widening.retarget(StereoWidth::new(1.5).unwrap());
    group.bench_function("stereo_widening_moving", |b| {
        b.iter(|| {
            widening.retarget(StereoWidth::new(1.5).unwrap());
            run(
                |block| widening.process(block).unwrap(),
                &input,
                stereo,
                &mut output,
                stereo,
            );
        });
    });
    for (name, air_cutoff) in [
        ("distance", None),
        ("distance_with_air", Some(Hz::new(8_000.0))),
    ] {
        let design = DistanceDesign {
            air_cutoff,
            ..DistanceDesign::new(Metres::new(100.0).unwrap())
        };
        let mut distance = Distance::<f32>::new(stereo, RATE, &design).unwrap();
        let mut far = true;
        group.bench_function(name, |b| {
            b.iter(|| {
                far = !far;
                distance.retarget(Metres::new(if far { 30.0 } else { 3.0 }).unwrap());
                run(
                    |block| distance.process(block).unwrap(),
                    &input,
                    stereo,
                    &mut output,
                    stereo,
                );
            });
        });
    }
    group.finish();
}

fn ambisonic(c: &mut Criterion) {
    let mut group = c.benchmark_group("process_512_frames_third_order");
    let order = AmbisonicOrder::new(3).unwrap();
    let (format, field) = (AmbisonicFormat::ambix(order), order.channels());
    let (mono, wide) = (signal(1), signal(16));
    let mut out = vec![0.0f32; 16 * FRAMES];
    let mut encoder = AmbisonicEncoder::new(format, direction(0.0), Samples::new(240)).unwrap();
    let mut k = 0.0;
    group.bench_function("encoder_moving", |b| {
        b.iter(|| {
            k += 7.0;
            encoder.retarget(direction(k));
            run(
                |block| encoder.process(block).unwrap(),
                &mono,
                ChannelCount::MONO,
                &mut out,
                field,
            );
        });
    });
    let mut rotator = AmbisonicRotator::new(
        Rotation::new(order, direction(0.0), ArcDegrees::new(0.0)),
        Samples::new(240),
    );
    let mut turn = 0.0;
    group.bench_function("rotator_moving", |b| {
        b.iter(|| {
            turn += 5.0;
            rotator.retarget(direction(turn), ArcDegrees::new(0.0));
            run(
                |block| rotator.process(block).unwrap(),
                &wide,
                field,
                &mut out,
                field,
            );
        });
    });
    let layout = SpeakerLayout::try_from(SoundSystem::Surround714).unwrap();
    let speakers = ChannelCount::clamped(layout.len());
    let decoder = AmbisonicDecoder::sampling(format, &layout).unwrap();
    group.bench_function("decoder_to_7_1_4", |b| {
        b.iter(|| {
            run(
                |block| decoder.process(block).unwrap(),
                &wide,
                field,
                &mut out,
                speakers,
            )
        });
    });
    group.finish();
    c.bench_function("vbap_gains_of_one_direction_7_1_4", |b| {
        let mut azimuth = 0.0;
        b.iter(|| {
            azimuth += 3.0;
            black_box(layout.gains(direction(azimuth)))
        });
    });
}

#[cfg(feature = "fft")]
fn binaural(c: &mut Criterion) {
    use std::sync::Arc;
    use tutti_dsp_spatial::{HrtfBinaural, HrtfMeasurement, HrtfSet};

    let irs: Vec<Vec<f32>> = (0..12)
        .map(|k| {
            (0..256)
                .map(|n| ((n * 7 + k * 13) % 17) as f32 / 17.0 - 0.5)
                .collect()
        })
        .collect();
    let measurements: Vec<HrtfMeasurement<'_, f32>> = (0..12)
        .map(|k| HrtfMeasurement {
            direction: Direction::new(Azimuth::new(k as f64 * 30.0), Elevation::new(0.0).unwrap()),
            left: &irs[k],
            right: &irs[(k + 1) % 12],
        })
        .collect();
    let set = Arc::new(HrtfSet::<f32>::new(&measurements, RATE, RATE, Samples::new(64)).unwrap());
    let mut renderer =
        HrtfBinaural::new(Arc::clone(&set), RATE, direction(10.0), Samples::new(240)).unwrap();
    let (input, mut output) = (signal(1), vec![0.0f32; 2 * FRAMES]);
    let mut azimuth = 0.0;
    c.bench_function("hrtf_binaural_512_frames_256_taps_moving", |b| {
        b.iter(|| {
            azimuth += 11.0;
            renderer.retarget(direction(azimuth));
            run(
                |block| renderer.process(block).unwrap(),
                &input,
                ChannelCount::MONO,
                &mut output,
                ChannelCount::STEREO,
            );
        });
    });
}

#[cfg(feature = "fft")]
criterion_group!(benches, stereo, ambisonic, binaural);
#[cfg(not(feature = "fft"))]
criterion_group!(benches, stereo, ambisonic);

/// The benches run as a graph runs its nodes, with denormals flushed to zero: a filter fed a
/// constant otherwise ends in subnormal states, and the figure is the processor's cost of those.
fn main() {
    flush_denormals::with_no_denormals(|| {
        benches();
        Criterion::default().configure_from_args().final_summary();
    });
}
