//! The cost of a design and of the cascade it makes: one block of 512 frames at `f32`, one channel.

use std::hint::black_box;

use criterion::{Criterion, criterion_group};
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset};
use tutti_dsp_recursive_design::{
    Butterworth, Crossover, CrossoverDesign, CrossoverSignals, Elliptic, EllipticTolerances,
    FilterType, MAX_SPLITS, Order, PassbandRipple, StopbandAttenuation,
};
use tutti_dsp_section::SeriesFilter;
use tutti_units::{Db, Hz, SampleRate, Samples};

const FRAMES: usize = 512;
const RATE: SampleRate = SampleRate::HZ_48000;

fn designs(c: &mut Criterion) {
    let mut group = c.benchmark_group("design");
    let butterworth = Butterworth::new(FilterType::LowPass, Order::new(8).unwrap());
    group.bench_function("butterworth_8", |b| {
        b.iter(|| {
            butterworth
                .design(black_box(Hz::new(1_000.0)), RATE)
                .unwrap()
        });
    });
    let tolerances = EllipticTolerances::new(
        PassbandRipple::new(Db::new(1.0)).unwrap(),
        StopbandAttenuation::new(Db::new(60.0)).unwrap(),
    )
    .unwrap();
    let elliptic = Elliptic::new(FilterType::LowPass, Order::new(8).unwrap(), tolerances).unwrap();
    group.bench_function("elliptic_8", |b| {
        b.iter(|| elliptic.design(black_box(Hz::new(1_000.0)), RATE).unwrap());
    });
    group.finish();
}

fn cascades(c: &mut Criterion) {
    let mut group = c.benchmark_group("cascade_512_frames");
    let sos = Butterworth::new(FilterType::LowPass, Order::new(8).unwrap())
        .design(Hz::new(1_000.0), RATE)
        .unwrap();
    let input = [0.25f32; FRAMES];
    let mut output = [0.0f32; FRAMES];
    group.bench_function("svf_8_f32", |b| {
        let mut filter =
            SeriesFilter::new(ChannelCount::MONO, &sos.to_svf::<f32>(), Samples::new(16));
        b.iter(|| {
            let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
            filter.process(black_box(&mut block)).unwrap();
        });
    });
    group.bench_function("direct_8_f32", |b| {
        let mut filter = SeriesFilter::new(
            ChannelCount::MONO,
            &sos.to_second_order::<f32>(),
            Samples::new(16),
        );
        b.iter(|| {
            let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
            filter.process(black_box(&mut block)).unwrap();
        });
    });
    group.finish();
}

/// A block of two channels in and three bands of them out.
fn planes<'a>(input: &'a [f32], output: &'a mut [f32]) -> Block<'a, f32> {
    Block::new(
        Planes::new(input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(output, ChannelCount::from_count(6)).unwrap(),
    )
    .unwrap()
}

/// A stereo three-band crossover over 512 frames: at rest, and with both splits moving across the
/// whole block (every block retargets to the other design, so the ramp never finishes early).
fn crossovers(c: &mut Criterion) {
    let mut group = c.benchmark_group("crossover_512_frames");
    let design = |a: f64, b: f64| CrossoverDesign::new(&[Hz::new(a), Hz::new(b)], RATE).unwrap();
    let input = [0.25f32; 2 * FRAMES];
    let mut output = [0.0f32; 3 * 2 * FRAMES];
    let zeros = [0.0f32; FRAMES];
    let still = CrossoverSignals {
        splits: [Modulation {
            law: Offset::Octaves,
            frames: &zeros,
        }; MAX_SPLITS],
    };
    group.bench_function("stereo_three_bands_at_rest", |b| {
        let mut crossover = Crossover::<f32>::new(
            ChannelCount::STEREO,
            design(300.0, 3_000.0),
            Samples::new(16),
            Samples::new(16),
        )
        .unwrap();
        b.iter(|| {
            crossover
                .process(still, black_box(&mut planes(&input, &mut output)))
                .unwrap()
        });
    });
    group.bench_function("stereo_three_bands_moving", |b| {
        let mut crossover = Crossover::<f32>::new(
            ChannelCount::STEREO,
            design(300.0, 3_000.0),
            Samples::new(FRAMES),
            Samples::new(16),
        )
        .unwrap();
        let mut flip = false;
        b.iter(|| {
            flip = !flip;
            let to = if flip {
                design(600.0, 4_000.0)
            } else {
                design(300.0, 3_000.0)
            };
            crossover.retarget(to).unwrap();
            crossover
                .process(still, black_box(&mut planes(&input, &mut output)))
                .unwrap();
        });
    });
    group.finish();
}

criterion_group!(benches, designs, cascades, crossovers);

/// The benches run as a graph runs its nodes, with denormals flushed to zero: a filter fed a
/// constant otherwise ends in subnormal states, and the figure is the processor's cost of those.
fn main() {
    flush_denormals::with_no_denormals(|| {
        benches();
        Criterion::default().configure_from_args().final_summary();
    });
}
