//! The cost of a block of 80 stereo `i16` voices over 92 MB of samples, each at its own place:
//! `read` from planes, `read_from` from planes, and `read_from` through a window of pages with
//! nothing resident, both with every voice's frames there and with every voice past them.

use std::hint::black_box;

use criterion::{Criterion, criterion_group};
use tutti_buffers::{ChannelCount, Planes, PlanesMut, SampleFormat};
use tutti_dsp_interpolation::{Modulation, Offset, WindowedSinc};
use tutti_dsp_paging::{AnyPage, PagedSample, SampleId, Window, WindowPlanner, WindowStep};
use tutti_dsp_sample::{
    BandLimit, FrameAccess, Interpolation, ReadRate, SampleLayout, SampleReader,
};
use tutti_dsp_window::CosineWindow;
use tutti_units::{ReadPosition, SampleSpan, Samples};

const VOICES: usize = 80;
const BLOCK: usize = 64;
/// Frames of one sample: 80 stereo `i16` samples of it are 92 MB.
const FRAMES: usize = 288_000;

/// A sample of which nothing is in memory beside its window.
struct Nothing;

impl FrameAccess for Nothing {
    type Sample = i16;

    fn frames(&self) -> Samples {
        Samples::new(FRAMES)
    }

    fn channels(&self) -> ChannelCount {
        ChannelCount::STEREO
    }

    fn get(&self, _: usize, _: usize) -> Option<i16> {
        None
    }
}

struct Voice {
    reader: SampleReader,
    id: SampleId,
    window: Window,
}

/// Each voice at its own place in its own sample, with the pages from there on in its window.
fn voices(samples: &[Vec<i16>]) -> Vec<Voice> {
    let layout = SampleLayout::new(Samples::new(FRAMES)).unwrap();
    let shape = AnyPage::shape(
        SampleFormat::I16,
        Samples::new(FRAMES),
        ChannelCount::STEREO,
    )
    .unwrap();
    samples
        .iter()
        .enumerate()
        .map(|(v, sample)| {
            let id = SampleId {
                instrument: 0,
                sample: v as u32,
            };
            let mut reader = SampleReader::new(layout);
            // Some voices are within a block of a page's end.
            let from = (v * 16_384 + 16_384 - 40 + v * 3) % (FRAMES - 40_000);
            reader.locate(ReadPosition::from_span(SampleSpan::clamped(
                from as f64 + 0.3,
            )));
            let mut planner = WindowPlanner::new();
            let mut window = Window::new();
            let paged = PagedSample {
                sample: id,
                shape,
                resident: &[],
            };
            loop {
                let mut plan = planner.plan();
                // From a little behind the position: a sinc reaches there.
                let ahead = Samples::new(from.saturating_sub(64))..Samples::new(from + 20_000);
                plan.want(&paged, &[ahead]).unwrap();
                let WindowStep::Load(loading) = plan.step() else {
                    break;
                };
                let frames = loading.frames();
                let page = AnyPage::new(SampleFormat::I16).unwrap();
                let mut filling = loading.fill(page).unwrap();
                for c in 0..2 {
                    let plane =
                        &sample[c * FRAMES + frames.start.get()..c * FRAMES + frames.end.get()];
                    filling.plane_mut::<i16>(c).unwrap().copy_from_slice(plane);
                }
                let answer = window.install(filling.send());
                assert!(planner.answered(answer).is_ok());
            }
            Voice { reader, id, window }
        })
        .collect()
}

fn bench(c: &mut Criterion) {
    let samples: Vec<Vec<i16>> = (0..VOICES)
        .map(|v| {
            (0..2 * FRAMES)
                .map(|i| ((i * 7 + v * 131) % 4_096) as i16 - 2_048)
                .collect()
        })
        .collect();
    let mut voices = voices(&samples);
    let kernel = WindowedSinc::new(1.0, 8.0, CosineWindow::BLACKMAN_HARRIS).unwrap();
    let band = BandLimit::<f32>::new(&kernel, ReadRate::new(4.0).unwrap()).unwrap();
    let still = [0.0f32; BLOCK];
    let mut group = c.benchmark_group("80_voices_64_frames");
    for (case, interpolation, step) in [
        ("cubic_1", Interpolation::CubicHermite, 1.0),
        ("cubic_1.498", Interpolation::CubicHermite, 1.498),
        ("sinc8_1.498", Interpolation::Sinc(&band), 1.498),
    ] {
        let rate = ReadRate::new(step).unwrap();
        let block = |reader: &mut SampleReader, read: &mut dyn FnMut(&mut SampleReader)| {
            let start = reader.clone();
            read(reader);
            *reader = start;
        };
        let modulation = || Modulation {
            law: Offset::Octaves,
            frames: &still,
        };
        group.bench_function(format!("{case}/read_planes"), |b| {
            b.iter(|| {
                let mut out = [0.0f32; 2 * BLOCK];
                for (voice, sample) in voices.iter_mut().zip(&samples) {
                    let planes = Planes::new(sample, ChannelCount::STEREO).unwrap();
                    block(&mut voice.reader, &mut |reader| {
                        let mut view = PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap();
                        reader
                            .read(planes, interpolation, rate, modulation(), &mut view)
                            .unwrap();
                    });
                    black_box(&mut out);
                }
            });
        });
        group.bench_function(format!("{case}/read_from_planes"), |b| {
            b.iter(|| {
                let mut out = [0.0f32; 2 * BLOCK];
                let mut missing = [false; BLOCK];
                for (voice, sample) in voices.iter_mut().zip(&samples) {
                    let planes = Planes::new(sample, ChannelCount::STEREO).unwrap();
                    block(&mut voice.reader, &mut |reader| {
                        let mut view = PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap();
                        reader
                            .read_from(
                                &planes,
                                interpolation,
                                rate,
                                modulation(),
                                &mut view,
                                &mut missing,
                            )
                            .unwrap();
                    });
                    black_box((&mut out, &mut missing));
                }
            });
        });
        group.bench_function(format!("{case}/read_from_window"), |b| {
            b.iter(|| {
                let mut out = [0.0f32; 2 * BLOCK];
                let mut missing = [false; BLOCK];
                for voice in &mut voices {
                    let view = voice.window.view(voice.id, &Nothing);
                    block(&mut voice.reader, &mut |reader| {
                        let mut to = PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap();
                        reader
                            .read_from(
                                &view,
                                interpolation,
                                rate,
                                modulation(),
                                &mut to,
                                &mut missing,
                            )
                            .unwrap();
                    });
                    assert!(!missing[0]);
                    black_box((&mut out, &mut missing));
                }
            });
        });
        // Each voice where its window has pages of its sample, none of them of these frames.
        group.bench_function(format!("{case}/read_from_window_late"), |b| {
            b.iter(|| {
                let mut out = [0.0f32; 2 * BLOCK];
                let mut missing = [false; BLOCK];
                for voice in &mut voices {
                    let view = voice.window.view(voice.id, &Nothing);
                    let mut reader = voice.reader.clone();
                    reader.locate(ReadPosition::from_span(SampleSpan::clamped(
                        (FRAMES - 8_000) as f64 + 0.3,
                    )));
                    let mut to = PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap();
                    reader
                        .read_from(
                            &view,
                            interpolation,
                            rate,
                            modulation(),
                            &mut to,
                            &mut missing,
                        )
                        .unwrap();
                    assert!(missing[0]);
                    black_box((&mut out, &mut missing));
                }
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench);

/// The benches run as a graph runs its nodes, with denormals flushed to zero.
fn main() {
    flush_denormals::with_no_denormals(|| {
        benches();
        Criterion::default().configure_from_args().final_summary();
    });
}
