//! The cost of one stereo block of 256 frames at `f32`: `read_along` over a sample that is all in memory
//! (`Planes`) and over one in pages, beside `read`, and the sinc for each half-width at
//! steps of 1 and 2 frames.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset, WindowedSinc};
use tutti_dsp_sample::{
    BandLimit, FrameAccess, Interpolation, PlaybackPosition, ReadRate, SampleLayout, SampleReader,
};
use tutti_dsp_window::CosineWindow;
use tutti_units::{ReadPosition, Samples};

const BLOCK: usize = 256;
const FRAMES: usize = 1 << 17;
const PAGE: usize = 8_192;
/// Where the blocks start: half a block before a page's end, so a read crosses it.
const FROM: f64 = (8 * PAGE - BLOCK / 2) as f64 + 0.3;

/// A stereo sample in pages: a table from the page of a frame to the slot that holds its frames,
/// planar, or to none.
struct Paged {
    table: Vec<Option<u16>>,
    slots: Vec<Box<[f32]>>,
}

impl Paged {
    fn new(sample: &[f32]) -> Self {
        let (left, right) = sample.split_at(FRAMES);
        let slots: Vec<Box<[f32]>> = left
            .chunks(PAGE)
            .zip(right.chunks(PAGE))
            .map(|(l, r)| l.iter().chain(r).copied().collect())
            .collect();
        let table = (0..slots.len()).map(|slot| Some(slot as u16)).collect();
        Self { table, slots }
    }
}

impl FrameAccess for Paged {
    type Sample = f32;

    fn frames(&self) -> Samples {
        Samples::new(FRAMES)
    }

    fn channels(&self) -> ChannelCount {
        ChannelCount::STEREO
    }

    #[inline]
    fn get(&self, channel: usize, frame: usize) -> Option<f32> {
        let slot = self.table[frame / PAGE]?;
        Some(self.slots[usize::from(slot)][channel * PAGE + frame % PAGE])
    }
}

fn positions(step: f64) -> Vec<PlaybackPosition> {
    (0..=BLOCK)
        .map(|n| {
            let frames = FROM + step * n as f64;
            PlaybackPosition::new((frames * ReadPosition::COUNTS_PER_FRAME) as i128)
        })
        .collect()
}

fn sinc(half_width: f64) -> BandLimit<f32> {
    let kernel = WindowedSinc::new(1.0, half_width, CosineWindow::BLACKMAN_HARRIS).unwrap();
    BandLimit::new(&kernel, ReadRate::new(4.0).unwrap()).unwrap()
}

fn along<A: FrameAccess<Sample = f32>>(
    reader: &SampleReader,
    sample: &A,
    interpolation: Interpolation<'_, f32>,
    positions: &[PlaybackPosition],
    out: &mut [f32],
) {
    let mut missing = [false; BLOCK];
    let mut view = PlanesMut::new(out, ChannelCount::STEREO).unwrap();
    let read = reader
        .read_along(
            sample,
            interpolation,
            black_box(positions),
            &mut view,
            &mut missing,
        )
        .unwrap();
    black_box(read);
    black_box(out);
}

fn read(c: &mut Criterion) {
    let sample: Vec<f32> = (0..2 * FRAMES).map(|i| (i % 64) as f32 * 0.015).collect();
    let planes = Planes::new(&sample, ChannelCount::STEREO).unwrap();
    let paged = Paged::new(&sample);
    let reader = SampleReader::new(SampleLayout::new(Samples::new(FRAMES)).unwrap());
    let mut out = vec![0.0f32; 2 * BLOCK];
    let step = 1.03;
    let at = positions(step);
    let band = sinc(8.0);

    let mut group = c.benchmark_group("block_256_stereo");
    for (name, interpolation) in [
        ("linear", Interpolation::Linear),
        ("cubic", Interpolation::CubicHermite),
        ("sinc8", Interpolation::Sinc(&band)),
    ] {
        let still = [0.0f32; BLOCK];
        let mut moving = reader.clone();
        moving.locate(ReadPosition::from_span(tutti_units::SampleSpan::clamped(
            FROM,
        )));
        group.bench_function(format!("{name}/read"), |b| {
            b.iter(|| {
                let mut reader = moving.clone();
                let mut view = PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap();
                let modulation = Modulation {
                    law: Offset::Octaves,
                    frames: &still,
                };
                let rate = ReadRate::new(black_box(step)).unwrap();
                black_box(
                    reader
                        .read(planes, interpolation, rate, modulation, &mut view)
                        .unwrap(),
                );
                black_box(&mut out);
            });
        });
        group.bench_function(format!("{name}/along_slice"), |b| {
            b.iter(|| along(&reader, &planes, interpolation, &at, &mut out));
        });
        group.bench_function(format!("{name}/along_paged"), |b| {
            b.iter(|| along(&reader, &paged, interpolation, &at, &mut out));
        });
    }
    group.finish();

    let mut group = c.benchmark_group("sinc_256_stereo");
    for half_width in [8.0, 16.0, 32.0] {
        let band = sinc(half_width);
        for step in [1.0, 2.0] {
            let at = positions(step);
            group.bench_function(format!("half_{half_width}/step_{step}"), |b| {
                b.iter(|| {
                    along(&reader, &planes, Interpolation::Sinc(&band), &at, &mut out);
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, read);
criterion_main!(benches);
