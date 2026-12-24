//! The per-sample cost of the strings and the clarinet: one block of 512 frames at `f32` and `f64`, a
//! Karplus-Strong string and a waveguide string at 220 Hz and 48 kHz, ringing on a noise burst, a
//! bowed string at a steady bow and a brass at a steady blow (each at the sample rate and oversampled
//! 2, 4 and 8 times), a clarinet at a steady blow, and a struck note of three strings ringing and
//! struck once a block; one `tail_now` of each instrument after a note; and the control-side calls of a
//! struck note, `retarget` and `tail_at`.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_buffers::Float;
use tutti_dsp_fir::OversamplingFactor;
use tutti_dsp_waveguide::{
    BowedControls, BowedString, Brass, BrassControls, Clarinet, ClarinetControls, DoubleReed,
    Flute, HammerControls, HighestPitch, KarplusStrong, KarplusStrongControls, LowestPitch,
    StrikeSpeed, StringCount, StruckControls, StruckString, WaveguideControls, WaveguideString,
};
use tutti_units::{Db, Hz, Normalized, SampleRate};

const FRAMES: usize = 512;

fn bench_strings<F: Float>(c: &mut Criterion, name: &str) {
    let rate = SampleRate::HZ_48000;
    let mut group = c.benchmark_group(format!("string_512_frames_{name}"));
    let mut karplus = KarplusStrong::<F>::new(LowestPitch::DEFAULT, rate);
    karplus.retarget(&KarplusStrongControls::DEFAULT);
    group.bench_function("karplus_strong", |b| {
        b.iter(|| {
            let mut sum = F::ZERO;
            for i in 0..FRAMES {
                let x = F::from_design(f64::from((i % 64) as u32) * 0.015 - 0.5);
                sum += karplus.tick(black_box(x));
            }
            sum
        });
    });
    let mut waveguide = WaveguideString::<F>::new(LowestPitch::DEFAULT, rate);
    waveguide.retarget(&WaveguideControls::DEFAULT);
    group.bench_function("waveguide_string", |b| {
        b.iter(|| {
            let mut sum = F::ZERO;
            for i in 0..FRAMES {
                let x = F::from_design(f64::from((i % 64) as u32) * 0.015 - 0.5);
                sum += waveguide.tick(black_box(x));
            }
            sum
        });
    });
    let highest = HighestPitch::new(Hz::new(6_000.0)).unwrap();
    let force = Normalized::new(0.9).unwrap();
    for (label, factor) in [
        ("bowed_string", None),
        ("bowed_string_2x", Some(OversamplingFactor::X2)),
        ("bowed_string_4x", Some(OversamplingFactor::X4)),
        ("bowed_string_8x", Some(OversamplingFactor::X8)),
    ] {
        let mut bowed =
            BowedString::<F>::with_oversampling(LowestPitch::DEFAULT, highest, rate, factor);
        bowed.retarget(&BowedControls::DEFAULT);
        group.bench_function(label, |b| {
            b.iter(|| {
                let mut sum = F::ZERO;
                for _ in 0..FRAMES {
                    sum += bowed.tick(black_box(F::from_design(0.2)), force);
                }
                sum
            });
        });
    }
    let mut clarinet = Clarinet::<F>::new(LowestPitch::DEFAULT, rate);
    clarinet.retarget(&ClarinetControls::DEFAULT);
    group.bench_function("clarinet", |b| {
        b.iter(|| {
            let mut sum = F::ZERO;
            for _ in 0..FRAMES {
                sum += clarinet.tick(black_box(F::from_design(0.7)));
            }
            sum
        });
    });
    for (label, factor) in [
        ("brass", None),
        ("brass_2x", Some(OversamplingFactor::X2)),
        ("brass_4x", Some(OversamplingFactor::X4)),
        ("brass_8x", Some(OversamplingFactor::X8)),
    ] {
        let mut brass = Brass::<F>::with_oversampling(LowestPitch::DEFAULT, highest, rate, factor);
        brass.retarget(&BrassControls::DEFAULT);
        group.bench_function(label, |b| {
            b.iter(|| {
                let mut sum = F::ZERO;
                for _ in 0..FRAMES {
                    sum += brass.tick(black_box(F::from_design(0.5)));
                }
                sum
            });
        });
    }
    let top = HighestPitch::new(Hz::new(500.0)).unwrap();
    let mut struck = StruckString::<F>::new(LowestPitch::DEFAULT, top, StringCount::Three, rate);
    let mut block = [F::ZERO; FRAMES];
    struck.strike(&HammerControls::DEFAULT, StrikeSpeed::NEUTRAL);
    struck.process(&mut block);
    group.bench_function("struck_string_ringing", |b| {
        b.iter(|| {
            struck.process(black_box(&mut block));
            block[FRAMES - 1]
        });
    });
    group.bench_function("struck_string_struck", |b| {
        b.iter(|| {
            struck.strike(&HammerControls::DEFAULT, black_box(StrikeSpeed::NEUTRAL));
            struck.process(black_box(&mut block));
            block[FRAMES - 1]
        });
    });
    group.finish();
}

/// One reading of the tail from the state, of each instrument ringing after a note, at the longest
/// loop its controls here give: the cost a graph pays once a block.
fn bench_tail_now(c: &mut Criterion) {
    let rate = SampleRate::HZ_48000;
    let lowest = LowestPitch::DEFAULT;
    let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
    let level = Db::new(-60.0).to_amplitude();
    let mut group = c.benchmark_group("tail_now_f64");

    macro_rules! reading {
        ($name:literal, $instrument:ident, $play:expr, $silence:expr) => {{
            for _ in 0..4_800 {
                $play;
            }
            $silence;
            group.bench_function($name, |b| {
                b.iter(|| black_box(&$instrument).tail_now(black_box(level)));
            });
        }};
    }

    let mut karplus = KarplusStrong::<f64>::new(lowest, rate);
    reading!(
        "karplus_strong",
        karplus,
        karplus.tick(0.5),
        karplus.tick(0.0)
    );
    let mut string = WaveguideString::<f64>::new(lowest, rate);
    reading!(
        "waveguide_string",
        string,
        string.tick(0.01),
        string.tick(0.0)
    );
    let mut bowed = BowedString::<f64>::new(lowest, highest, rate);
    let force = Normalized::new(0.9).unwrap();
    reading!(
        "bowed_string",
        bowed,
        bowed.tick(0.2, force),
        bowed.tick(0.0, force)
    );
    let mut clarinet = Clarinet::<f64>::new(lowest, rate);
    reading!("clarinet", clarinet, clarinet.tick(0.6), clarinet.tick(0.0));
    let mut flute = Flute::<f64>::new(lowest, rate);
    reading!("flute", flute, flute.tick(0.6), flute.tick(0.0));
    let mut brass = Brass::<f64>::new(lowest, highest, rate);
    reading!("brass", brass, brass.tick(0.6), brass.tick(0.0));
    let mut reed = DoubleReed::<f64>::new(lowest, highest, rate);
    reading!("double_reed", reed, reed.tick(0.6), reed.tick(0.0));
    let mut struck = StruckString::<f64>::new(lowest, highest, StringCount::Three, rate);
    struck.strike(&HammerControls::DEFAULT, StrikeSpeed::new(2.0).unwrap());
    reading!("struck_string_three", struck, struck.tick(), struck.tick());
    group.finish();
}

/// The control-side calls of a note of three strings: the design of its loops, and the ceiling of
/// its ring at other controls.
fn bench_struck_controls(c: &mut Criterion) {
    let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
    let mut note = StruckString::<f64>::new(
        LowestPitch::DEFAULT,
        highest,
        StringCount::Three,
        SampleRate::HZ_48000,
    );
    let controls = StruckControls::DEFAULT;
    let mut group = c.benchmark_group("struck_controls_f64");
    group.bench_function("retarget", |b| {
        b.iter(|| note.retarget(black_box(&controls)));
    });
    group.bench_function("tail_at", |b| {
        b.iter(|| note.tail_at(black_box(&controls), Db::new(-60.0)));
    });
    group.finish();
}

fn benches(c: &mut Criterion) {
    bench_strings::<f32>(c, "f32");
    bench_strings::<f64>(c, "f64");
    bench_tail_now(c);
    bench_struck_controls(c);
}

criterion_group!(group, benches);
criterion_main!(group);
