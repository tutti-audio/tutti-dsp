//! The cost of a block of 512 frames of stereo `f32` through each nonlinear stage: the waveshaper
//! of each curve and order, the diode clipper, the tube stage and the hysteresis.

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_nonlinear::{
    Curve, DiodeClipper, Hysteresis, SecondOrderCurve, TubeStage, Waveshape, Waveshaper,
    WaveshaperControls, wright_omega,
};
use tutti_units::{Drive, Normalized, SampleRate, Samples};

const FRAMES: usize = 512;

fn signal() -> Vec<f32> {
    (0..2 * FRAMES)
        .map(|i| 0.9 * (i as f32 * 0.037).sin())
        .collect()
}

fn waveshapers(c: &mut Criterion) {
    let mut group = c.benchmark_group("waveshaper_512_frames_stereo");
    let input = signal();
    let stereo = ChannelCount::STEREO;
    for (name, shape) in [
        ("tanh", Waveshape::new(Curve::Tanh)),
        (
            "tanh_first_order",
            Waveshape::new(Curve::Tanh).first_order(),
        ),
        ("hard_clip", Waveshape::new(Curve::HardClip)),
        (
            "hard_clip_second_order",
            Waveshape::second_order(SecondOrderCurve::HardClip),
        ),
        (
            "softsign_second_order",
            Waveshape::second_order(SecondOrderCurve::Softsign),
        ),
        ("triangle_fold", Waveshape::new(Curve::TriangleFold)),
    ] {
        group.bench_function(name, |b| {
            let mut shaper = Waveshaper::<f32>::new(stereo, shape, Samples::new(240));
            shaper.retarget(&WaveshaperControls {
                drive: Drive::new(3.0),
            });
            shaper.jump_to_target();
            let mut out = vec![0.0f32; 2 * FRAMES];
            b.iter(|| {
                let mut block = Block::new(
                    Planes::new(&input, stereo).unwrap(),
                    PlanesMut::new(&mut out, stereo).unwrap(),
                )
                .unwrap();
                shaper.process(None, &mut block).unwrap();
            });
        });
    }
    group.finish();
}

/// `process` of a stereo block through `stage`, the shape every runner shares.
fn block<S>(
    c: &mut Criterion,
    group: &str,
    name: &str,
    mut stage: S,
    process: impl Fn(&mut S, &mut Block<'_, f32>),
) {
    let input = signal();
    let stereo = ChannelCount::STEREO;
    let mut out = vec![0.0f32; 2 * FRAMES];
    c.benchmark_group(group).bench_function(name, |b| {
        b.iter(|| {
            let mut block = Block::new(
                Planes::new(&input, stereo).unwrap(),
                PlanesMut::new(&mut out, stereo).unwrap(),
            )
            .unwrap();
            process(&mut stage, &mut block);
        });
    });
}

fn circuits(c: &mut Criterion) {
    let rate = SampleRate::new(192_000.0).unwrap();
    let steps = Samples::new(960);
    let stereo = ChannelCount::STEREO;
    block(
        c,
        "circuit_512_frames_stereo",
        "diode_clipper",
        DiodeClipper::<f32>::new(stereo, rate, steps),
        |s, b| s.process(b).unwrap(),
    );
    block(
        c,
        "circuit_512_frames_stereo",
        "tube_stage",
        TubeStage::<f32>::new(stereo, rate, steps),
        |s, b| s.process(b).unwrap(),
    );
    block(
        c,
        "circuit_512_frames_stereo",
        "hysteresis",
        Hysteresis::<f32>::new(
            stereo,
            Normalized::new(0.2).unwrap(),
            Normalized::new(0.5).unwrap(),
            steps,
        ),
        |s, b| s.process(b).unwrap(),
    );
}

fn omega(c: &mut Criterion) {
    let xs: Vec<f64> = (0..FRAMES).map(|i| -8.0 + 0.04 * i as f64).collect();
    c.bench_function("wright_omega_512_values_f64", |b| {
        b.iter(|| xs.iter().map(|&x| wright_omega(x)).sum::<f64>());
    });
}

criterion_group!(benches, waveshapers, circuits, omega);
criterion_main!(benches);
