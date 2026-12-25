//! The per-sample cost of each synthesizer: one block of 512 frames of a bank of 64 partials, a modal
//! bank of 8 and of 64 modes, an
//! FM voice of three operators at each oversampling factor, a wavetable oscillator (with the `fft`
//! feature), a cloud of 32 grains, the envelope's per-block advance, and 512 frames of a bank's per-frame
//! stage step for each kind of motion.

use std::hint::black_box;
use std::sync::Arc;

use criterion::{Criterion, criterion_group};
use tutti_buffers::{Block, ChannelCount, MaxBlock, Planes, PlanesBuf, PlanesMut};
use tutti_dsp_fir::{Oversampling, OversamplingFactor};
use tutti_dsp_interpolation::{Curvature, Exponent, Law};
use tutti_dsp_synthesis::{
    AdditiveBank, AdditiveControls, Algorithm, Envelope, EnvelopeCurve, EnvelopeDesign,
    EnvelopeStage, EnvelopeStages, EnvelopeStep, FmControls, FmPatch, GrainSettings, GrainSource,
    Granular, MaxGrains, ModalBank, Mode, Modes, OperatorCount, Partial, Partials,
};
use tutti_units::{
    Amplitude, FrequencyRatio, Gain, Hz, ModulationIndex, Normalized, SampleRate, Samples, Seconds,
};

const FRAMES: usize = 512;
const RATE: SampleRate = SampleRate::HZ_48000;

fn additive(c: &mut Criterion) {
    let partials: Vec<Partial> = (1..=64)
        .map(|h| {
            Partial::new(
                FrequencyRatio::new(f64::from(h)).unwrap(),
                Amplitude::new(1.0 / f64::from(h)).unwrap(),
            )
        })
        .collect();
    let partials = Partials::try_from(&partials[..]).unwrap();
    let mut group = c.benchmark_group("additive_64_partials_512_frames");
    let mut bank32 = AdditiveBank::<f32>::new(partials.clone(), RATE, Samples::new(480));
    bank32.retarget(&AdditiveControls {
        frequency: Hz::new(200.0),
        ..AdditiveControls::DEFAULT
    });
    group.bench_function("f32", |b| {
        let mut out = [0.0f32; FRAMES];
        b.iter(|| bank32.process(black_box(&mut out)));
    });
    let mut bank64 = AdditiveBank::<f64>::new(partials, RATE, Samples::new(480));
    bank64.retarget(&AdditiveControls {
        frequency: Hz::new(200.0),
        ..AdditiveControls::DEFAULT
    });
    group.bench_function("f64", |b| {
        let mut out = [0.0f64; FRAMES];
        b.iter(|| bank64.process(black_box(&mut out)));
    });
    group.finish();
}

fn bench_fm(c: &mut Criterion) {
    let mut group = c.benchmark_group("fm_three_operators_512_frames");
    for (name, factor) in [
        ("x2", OversamplingFactor::X2),
        ("x4", OversamplingFactor::X4),
        ("x8", OversamplingFactor::X8),
    ] {
        let patch = FmPatch::new(Algorithm::chain(OperatorCount::new(3).unwrap()));
        let mut voice = patch
            .voice::<f32>(
                Oversampling::new(factor),
                RATE,
                MaxBlock::new(Samples::new(FRAMES)).unwrap(),
                Samples::new(480),
            )
            .unwrap();
        voice.retarget(&FmControls {
            index: ModulationIndex::new(2.0).unwrap(),
            ..FmControls::DEFAULT
        });
        group.bench_function(name, |b| {
            let mut out = [0.0f32; FRAMES];
            b.iter(|| voice.process(black_box(&mut out)).unwrap());
        });
    }
    group.finish();
}

#[cfg(feature = "fft")]
fn wavetable(c: &mut Criterion) {
    use tutti_dsp_synthesis::{Wavetable, WavetableOscillator, WavetableStep};
    let saw: Vec<f32> = (0..2_048).map(|i| 2.0 * i as f32 / 2_048.0 - 1.0).collect();
    let table = std::sync::Arc::new(Wavetable::new(&[&saw]).unwrap());
    let step = WavetableStep::new(&table, Hz::new(1_234.5), RATE, Normalized::MIN);
    let mut oscillator = WavetableOscillator::new(table);
    c.bench_function("wavetable_512_frames_f32", |b| {
        let mut out = [0.0f32; FRAMES];
        b.iter(|| oscillator.process(black_box(step), &mut out));
    });
}

#[cfg(not(feature = "fft"))]
fn wavetable(_: &mut Criterion) {}

fn granular(c: &mut Criterion) {
    let audio: Vec<f32> = (0..96_000).map(|i| ((i % 100) as f32) * 0.01).collect();
    let mut cloud = Granular::new(
        GrainSource::new(Arc::new(PlanesBuf::from_mono(&audio)), RATE),
        RATE,
        MaxGrains::new(64).unwrap(),
        1,
    );
    // 32 grains of 20 ms a second apart on average 0.6 ms: about 32 sounding at once.
    let settings = GrainSettings {
        timing_jitter: Normalized::new(0.2).unwrap(),
        ..GrainSettings::new(Hz::new(1_600.0), Seconds::new(0.02))
    };
    c.bench_function("granular_32_grains_512_frames", |b| {
        let mut out = [0.0f32; 2 * FRAMES];
        b.iter(|| {
            cloud.process(
                &settings,
                &mut PlanesMut::new(black_box(&mut out), ChannelCount::STEREO).unwrap(),
            );
        });
    });
}

fn envelope(c: &mut Criterion) {
    let stages = EnvelopeStages::new(
        Seconds::new(0.01),
        Seconds::new(0.1),
        Normalized::new(0.5).unwrap(),
        Seconds::new(0.2),
    );
    let design = EnvelopeDesign::new(&stages, RATE);
    let mut envelope = Envelope::new(design);
    envelope.start(design);
    c.bench_function("envelope_advance_and_read", |b| {
        b.iter(|| {
            envelope.advance(Samples::new(black_box(64)));
            if envelope.is_idle() {
                envelope.start(design);
            }
            envelope.level()
        });
    });
}

/// A bank's per-frame step of one stage in `f32`, 512 frames: an add for a line, a multiply for a dB
/// line, and a law read at a progress for a curve.
fn envelope_step(c: &mut Criterion) {
    let power = |p| Exponent::new(p).unwrap();
    let curves: [(&str, EnvelopeCurve); 6] = [
        ("line", EnvelopeCurve::LINEAR),
        (
            "db_line",
            EnvelopeCurve::db_linear(tutti_units::Db::new(60.0)).unwrap(),
        ),
        (
            "power_in_2",
            EnvelopeCurve::shaped(Law::PowerIn(power(2.0))),
        ),
        (
            "power_out_3",
            EnvelopeCurve::shaped(Law::PowerOut(power(3.0))),
        ),
        (
            "power_in_out_2_5",
            EnvelopeCurve::shaped(Law::PowerInOut(power(2.5))),
        ),
        (
            "exp_4",
            EnvelopeCurve::shaped(Law::Exp(Curvature::new(4.0).unwrap())),
        ),
    ];
    let mut group = c.benchmark_group("envelope_step_512_frames");
    for (name, curve) in curves {
        let stages = EnvelopeStages::new(
            Seconds::new(0.01),
            Seconds::new(1.0),
            Normalized::new(0.1).unwrap(),
            Seconds::new(0.2),
        )
        .with_decay_curve(curve);
        let design = EnvelopeDesign::new(&stages, RATE);
        let leg = design.enter(EnvelopeStage::Decay, Amplitude::UNITY);
        let step = leg.step::<f32>();
        group.bench_function(name, |b| {
            b.iter(|| {
                let mut level = 1.0_f32;
                let mut progress = match step {
                    EnvelopeStep::Curve { progress, .. } => progress,
                    _ => 0.0,
                };
                let mut sum = 0.0_f32;
                for _ in 0..FRAMES {
                    level = match black_box(step) {
                        EnvelopeStep::Constant => level,
                        EnvelopeStep::Add(a) => level + a,
                        EnvelopeStep::Mul(m) => level * m,
                        EnvelopeStep::Curve {
                            law,
                            start,
                            end,
                            per_frame,
                            ..
                        } => {
                            progress += per_frame;
                            start + (end - start) * law.eval_in(progress)
                        }
                    };
                    sum += level;
                }
                sum
            });
        });
    }
    group.finish();
}

fn modal(c: &mut Criterion) {
    let mut group = c.benchmark_group("modal_512_frames");
    for count in [8usize, 64] {
        let modes: Vec<Mode> = (1..=count)
            .map(|k| Mode::new(Hz::new(110.0 * k as f64), Seconds::new(0.5), Gain::UNITY))
            .collect();
        let mut bank = ModalBank::<f32>::new(
            &Modes::try_from(&modes[..]).unwrap(),
            ChannelCount::MONO,
            RATE,
        );
        let input = [0.0f32; FRAMES];
        let mut output = [0.0f32; FRAMES];
        group.bench_function(format!("{count}_modes_f32"), |b| {
            b.iter(|| {
                let mut block = Block::new(
                    Planes::new(&input, ChannelCount::MONO).unwrap(),
                    PlanesMut::new(black_box(&mut output), ChannelCount::MONO).unwrap(),
                )
                .unwrap();
                bank.process(&mut block).unwrap();
            });
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    additive,
    modal,
    bench_fm,
    wavetable,
    granular,
    envelope,
    envelope_step
);

/// The benches run as a graph runs its nodes, with denormals flushed to zero: a filter fed a
/// constant otherwise ends in subnormal states, and the figure is the processor's cost of those.
fn main() {
    flush_denormals::with_no_denormals(|| {
        benches();
        Criterion::default().configure_from_args().final_summary();
    });
}
