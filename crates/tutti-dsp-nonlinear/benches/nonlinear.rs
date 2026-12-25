//! The cost of a block of 512 frames of stereo `f32` through each nonlinear stage: the waveshaper
//! of each curve and order, the diode clipper, the tube stage and the hysteresis.

use criterion::{Criterion, criterion_group, criterion_main};
use flush_denormals::with_no_denormals;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_nonlinear::{
    Curve, DiodeClipper, Hysteresis, HysteresisControls, HysteresisDrive, HysteresisMaterial,
    SecondOrderCurve, TubeStage, Waveshape, Waveshaper, WaveshaperControls, wright_omega,
};
use tutti_units::{Drive, SampleRate, Samples};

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
            Waveshape::new(Curve::Tanh).with_first_order_antialiasing(),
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
        ("tanh_clip", Waveshape::new(Curve::TanhClip)),
        (
            "tanh_clip_first_order",
            Waveshape::new(Curve::TanhClip).with_first_order_antialiasing(),
        ),
    ] {
        group.bench_function(name, |b| {
            let mut shaper = Waveshaper::<f32>::new(stereo, shape, Samples::new(240));
            shaper
                .retarget(&WaveshaperControls {
                    drive: Drive::new(3.0),
                })
                .unwrap();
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
    stage: S,
    process: impl Fn(&mut S, &mut Block<'_, f32>),
) {
    block_of(c, group, name, stage, &signal(), process);
}

/// `block` over a given stereo `input` of `FRAMES` frames a channel.
fn block_of<S>(
    c: &mut Criterion,
    group: &str,
    name: &str,
    mut stage: S,
    input: &[f32],
    process: impl Fn(&mut S, &mut Block<'_, f32>),
) {
    let stereo = ChannelCount::STEREO;
    let mut out = vec![0.0f32; 2 * FRAMES];
    c.benchmark_group(group).bench_function(name, |b| {
        b.iter(|| {
            let mut block = Block::new(
                Planes::new(input, stereo).unwrap(),
                PlanesMut::new(&mut out, stereo).unwrap(),
            )
            .unwrap();
            with_no_denormals(|| process(&mut stage, &mut block));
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
        Hysteresis::<f32>::new(stereo, HysteresisMaterial::default(), steps),
        |s, b| s.process(b).unwrap(),
    );

    // The material's cost follows the input: the field's move per sample. A 440 Hz sine moves it
    // a little a sample, a 7 kHz one and noise more, and a full-scale alternation at the highest
    // drive across the whole of its range. The node's budget is the last.
    let tone = |hz: f32| -> Vec<f32> {
        (0..2 * FRAMES)
            .map(|i| (core::f32::consts::TAU * hz * (i % FRAMES) as f32 / 48_000.0).sin())
            .collect()
    };
    let noise: Vec<f32> = tutti_dsp_fixtures::noise(2 * FRAMES, 11)
        .iter()
        .map(|&x| x as f32)
        .collect();
    let quiet: Vec<f32> = noise.iter().map(|&x| 0.25 * x).collect();
    for (name, input) in [
        ("sine_440_hz_default_drive", tone(440.0)),
        ("sine_7_khz_default_drive", tone(7_000.0)),
        ("noise_quarter_default_drive", quiet),
        ("uniform_noise_default_drive", noise),
    ] {
        block_of(
            c,
            "hysteresis_512_frames_stereo",
            name,
            Hysteresis::<f32>::new(stereo, HysteresisMaterial::default(), steps),
            &input,
            |s, b| s.process(b).unwrap(),
        );
    }
    let alternating: Vec<f32> = (0..2 * FRAMES)
        .map(|i| if i % 2 == 0 { 2.0 } else { -2.0 })
        .collect();
    let mut worst = Hysteresis::<f32>::new(stereo, HysteresisMaterial::default(), steps);
    worst.retarget(&HysteresisControls {
        drive: HysteresisDrive::MAX,
    });
    worst.jump_to_target();
    block_of(
        c,
        "hysteresis_512_frames_stereo",
        "alternating_2_highest_drive",
        worst,
        &alternating,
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
