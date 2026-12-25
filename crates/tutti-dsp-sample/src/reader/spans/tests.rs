use core::cell::RefCell;
use core::num::{NonZeroU32, NonZeroUsize};
use std::collections::BTreeSet;

use tutti_buffers::{ChannelCount, PlanesMut};
use tutti_dsp_interpolation::{FadeLaw, WindowedSinc};
use tutti_dsp_window::CosineWindow;

use super::*;
use crate::{BandLimit, Crossfade, Direction, FrameAccess, Loop, LoopMode, ReadRate, SampleLayout};

fn counts(frames: i64) -> i128 {
    i128::from(frames) * i128::from(FRAME)
}

fn sinc(max_rate: f64) -> BandLimit<f64> {
    let kernel = WindowedSinc::new(1.0, 4.0, CosineWindow::BLACKMAN_HARRIS).unwrap();
    BandLimit::new(&kernel, ReadRate::new(max_rate).unwrap()).unwrap()
}

/// A sample that records the frames asked of it.
struct Recording {
    frames: usize,
    asked: RefCell<BTreeSet<usize>>,
}

impl FrameAccess for Recording {
    type Sample = f64;

    fn frames(&self) -> Samples {
        Samples::new(self.frames)
    }

    fn channels(&self) -> ChannelCount {
        ChannelCount::MONO
    }

    fn get(&self, _: usize, frame: usize) -> Option<f64> {
        self.asked.borrow_mut().insert(frame);
        Some(1.0)
    }
}

/// The stored frames `reader` asks for reading each of `positions`, at a step of `rate`.
fn asked(
    reader: &SampleReader,
    interpolation: Interpolation<'_, f64>,
    positions: impl IntoIterator<Item = i128>,
    rate: f64,
) -> BTreeSet<usize> {
    let sample = Recording {
        frames: reader.layout().frames().get(),
        asked: RefCell::default(),
    };
    let step = (rate * FRAME as f64) as i128;
    for at in positions {
        let positions = [PlaybackPosition::new(at), PlaybackPosition::new(at + step)];
        reader
            .read_along(
                &sample,
                interpolation,
                &positions,
                &mut PlanesMut::mono(&mut [0.0]),
                &mut [false],
            )
            .unwrap();
    }
    sample.asked.into_inner()
}

/// Positions that visit the whole of `from..=to`: both ends, and each whole frame between with
/// the counts beside it and the half after it.
fn visit(from: i128, to: i128) -> impl Iterator<Item = i128> {
    let whole = |at: i128| (at >> ReadPosition::FRACTION_BITS) as i64;
    let around = (whole(from)..=whole(to) + 1).flat_map(|frame| {
        let at = counts(frame);
        [at - 1, at, at + 1, at + counts(1) / 2]
    });
    [from, to]
        .into_iter()
        .chain(around.filter(move |&at| at >= from && at <= to))
}

/// The frames the spans hold, checking that they are in order, apart and not empty.
fn frames_of(spans: &TouchedSpans) -> BTreeSet<usize> {
    let mut end = None;
    let mut frames = BTreeSet::new();
    for span in spans.as_slice() {
        assert!(span.start < span.end, "{spans:?}");
        assert!(end.is_none_or(|end| span.start > end), "{spans:?}");
        end = Some(span.end);
        frames.extend(span.start.get()..span.end.get());
    }
    frames
}

fn touched(
    reader: &SampleReader,
    from: i128,
    to: i128,
    interpolation: Interpolation<'_, f64>,
    rate: f64,
) -> Vec<(usize, usize)> {
    let spans = reader.touched(
        PlaybackPosition::new(from)..=PlaybackPosition::new(to),
        interpolation,
        ReadRate::new(rate).unwrap(),
    );
    spans
        .as_slice()
        .iter()
        .map(|span| (span.start.get(), span.end.get()))
        .collect()
}

fn layout(frames: usize) -> SampleLayout {
    SampleLayout::new(Samples::new(frames)).unwrap()
}

fn span(start: usize, end: usize) -> core::ops::Range<Samples> {
    Samples::new(start)..Samples::new(end)
}

/// With no loop, the interval's frames and the interpolation's reach, within the sample and its
/// region.
#[test]
fn a_plain_read_touches_its_interval_and_the_reach() {
    let reader = SampleReader::new(layout(100));
    let band = sinc(4.0);
    for (interpolation, rate, want) in [
        (Interpolation::Linear, 1.0, (10, 21)),
        (Interpolation::CubicHermite, 1.0, (9, 22)),
        // Half-width 4: frames within 4 of a position from 10 to 19.5. At the whole position 10
        // the read is frame 10 alone, so the lowest is 7, from the positions just past it.
        (Interpolation::Sinc(&band), 1.0, (7, 24)),
        // At rate 2 the kernel is twice as wide.
        (Interpolation::Sinc(&band), 2.0, (2, 28)),
        // Past the band's maximum rate it grows no further.
        (Interpolation::Sinc(&band), 16.0, (0, 36)),
    ] {
        let got = touched(
            &reader,
            counts(10),
            counts(20) - counts(1) / 2,
            interpolation,
            rate,
        );
        assert_eq!(got, [want], "{interpolation:?} at {rate}");
    }
    let line = Interpolation::<f64>::Linear;
    // Whole frames ask for themselves; before the start and past the region there is nothing.
    assert_eq!(
        touched(&reader, counts(10), counts(10), line, 1.0),
        [(10, 11)]
    );
    assert_eq!(touched(&reader, counts(-30), counts(-1), line, 1.0), []);
    assert_eq!(
        touched(&reader, counts(-30), counts(2), line, 1.0),
        [(0, 3)]
    );
    assert_eq!(touched(&reader, counts(100), counts(200), line, 1.0), []);
    assert_eq!(
        touched(&reader, counts(95), i128::MAX, line, 1.0),
        [(95, 100)]
    );
    assert_eq!(
        touched(&reader, i128::MIN, i128::MAX, line, 1.0),
        [(0, 100)]
    );
    assert_eq!(touched(&reader, counts(20), counts(10), line, 1.0), []);
    let region = layout(100).with_region(span(30, 60)).unwrap();
    let reader = SampleReader::new(region);
    assert_eq!(touched(&reader, counts(60), counts(90), line, 1.0), []);
}

/// A reversed layout's spans are counted from the sample's end.
#[test]
fn a_reversed_read_touches_the_mirrored_frames() {
    let reversed = layout(100).with_direction(Direction::Reverse).unwrap();
    let reader = SampleReader::new(reversed);
    let cubic = Interpolation::<f64>::CubicHermite;
    let half = counts(1) / 2;
    // Path frames 9..=21 are stored frames 78..=90.
    assert_eq!(
        touched(&reader, counts(10), counts(20) - half, cubic, 1.0),
        [(78, 91)]
    );
}

/// A loop folds the positions onto itself, a counted one goes on into the sample, and a released
/// key reads straight through.
#[test]
fn a_looped_read_touches_the_frames_the_loop_plays() {
    let line = Interpolation::<f64>::Linear;
    let looped = Loop::new(span(10, 50)).unwrap();
    let forward = layout(100).with_loop(LoopMode::Continuous(looped)).unwrap();
    let reader = SampleReader::new(forward);
    // Frames 45 to 49 of the first pass, then 10 to 14 of the next.
    assert_eq!(
        touched(&reader, counts(45), counts(54), line, 1.0),
        [(10, 15), (45, 50)]
    );
    // A thousand passes on, the same.
    assert_eq!(
        touched(&reader, counts(40_045), counts(40_054), line, 1.0),
        [(10, 15), (45, 50)]
    );
    assert_eq!(
        touched(&reader, counts(20), i128::MAX, line, 1.0),
        [(10, 50)]
    );

    // Twice round, then on: path 90 is the loop's end again, frame 50.
    let counted = layout(100)
        .with_loop(LoopMode::Continuous(
            looped.with_repeats(NonZeroU32::new(1).unwrap()),
        ))
        .unwrap();
    let reader = SampleReader::new(counted);
    assert_eq!(
        touched(&reader, counts(88), counts(92), line, 1.0),
        [(48, 53)]
    );
    assert_eq!(touched(&reader, counts(140), counts(150), line, 1.0), []);

    let until_release = layout(100)
        .with_loop(LoopMode::UntilRelease(looped))
        .unwrap();
    let mut reader = SampleReader::new(until_release);
    assert_eq!(
        touched(&reader, counts(60), counts(69), line, 1.0),
        [(20, 30)]
    );
    reader.release();
    assert_eq!(
        touched(&reader, counts(60), counts(69), line, 1.0),
        [(60, 70)]
    );
}

/// Inside a crossfade both sides are touched: the pass's last frames and the lead-in.
#[test]
fn a_crossfaded_read_touches_the_lead_in() {
    let fade = Crossfade {
        frames: NonZeroUsize::new(8).unwrap(),
        law: FadeLaw::EqualPower,
    };
    let looped = Loop::new(span(20, 50))
        .unwrap()
        .with_crossfade(fade)
        .unwrap();
    let layout = layout(100).with_loop(LoopMode::Continuous(looped)).unwrap();
    let reader = SampleReader::new(layout);
    let line = Interpolation::<f64>::Linear;
    assert_eq!(
        touched(&reader, counts(30), counts(40), line, 1.0),
        [(30, 41)]
    );
    // Frames 40 to 45, and past frame 41 the blend with the frames a pass before.
    assert_eq!(
        touched(&reader, counts(40), counts(45), line, 1.0),
        [(11, 16), (40, 46)]
    );
}

/// More spans than are kept: the two nearest are joined, so no frame is lost.
#[test]
fn a_ninth_span_joins_the_two_nearest() {
    let mut spans = TouchedSpans::new();
    for start in [80, 0, 160, 40, 120, 200, 240, 280] {
        spans.add(start, start + 10);
    }
    assert_eq!(spans.as_slice().len(), 8);
    spans.add(138, 148);
    assert_eq!(
        spans.as_slice(),
        [
            span(0, 10),
            span(40, 50),
            span(80, 90),
            span(120, 148),
            span(160, 170),
            span(200, 210),
            span(240, 250),
            span(280, 290),
        ]
    );
}

/// A small fixed-seed generator.
struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }

    fn between(&mut self, low: i64, high: i64) -> i64 {
        low + self.below((high - low + 1) as u64) as i64
    }
}

/// A layout of a short sample: any region, direction, loop, repeats and crossfade it takes.
fn random_layout(random: &mut Random) -> SampleLayout {
    let frames = random.between(1, 90);
    let mut layout = layout(frames as usize);
    if random.below(2) == 0 {
        layout = layout.with_direction(Direction::Reverse).unwrap();
    }
    if random.below(3) == 0 {
        let start = random.between(0, frames - 1);
        let end = random.between(start + 1, frames);
        layout = layout
            .with_region(span(start as usize, end as usize))
            .unwrap_or(layout);
    }
    if random.below(5) == 0 {
        return layout;
    }
    let start = random.between(0, frames - 1);
    let end = random.between(start + 1, frames);
    let Ok(mut looped) = Loop::new(span(start as usize, end as usize)) else {
        return layout;
    };
    let loop_type =
        [LoopType::Forward, LoopType::Alternating, LoopType::Backward][random.below(3) as usize];
    looped = looped.with_type(loop_type).unwrap_or(looped);
    if random.below(2) == 0 {
        looped = looped.with_repeats(NonZeroU32::new(random.between(1, 4) as u32).unwrap());
    }
    if random.below(2) == 0 {
        // An alternating loop takes none.
        let fade = Crossfade {
            frames: NonZeroUsize::new(random.between(1, 12) as usize).unwrap(),
            law: FadeLaw::EqualAmplitude,
        };
        looped = looped.with_crossfade(fade).unwrap_or(looped);
    }
    let mode = if random.below(2) == 0 {
        LoopMode::Continuous(looped)
    } else {
        LoopMode::UntilRelease(looped)
    };
    layout.with_loop(mode).unwrap_or(layout)
}

/// Over random layouts, key states, interpolations and intervals, a read that visits an interval
/// asks for exactly the frames of its spans.
#[test]
fn a_read_of_an_interval_asks_for_the_frames_of_its_spans() {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let bands = [sinc(1.0), sinc(4.0)];
    let mut most = 0;
    for case in 0..4_000 {
        let mut reader = SampleReader::new(random_layout(&mut random));
        // A release anywhere, a crossfade's last pass included.
        if random.below(3) == 0 {
            reader.locate(ReadPosition::new(counts(random.between(0, 120)) as u64));
            reader.release();
        }
        let interpolation = match random.below(3) {
            0 => Interpolation::Linear,
            1 => Interpolation::CubicHermite,
            _ => Interpolation::Sinc(&bands[random.below(2) as usize]),
        };
        let rate = [0.5, 1.0, 1.7, 3.0, 9.0][random.below(5) as usize];
        let mut at = |low, high| {
            let fraction = [0, 1, FRAME / 3, FRAME - 1][random.below(4) as usize];
            counts(random.between(low, high)) + i128::from(fraction)
        };
        let from = at(-20, 250);
        let to = from + at(0, if case % 3 == 0 { 2 } else { 150 });
        let spans = reader.touched(
            PlaybackPosition::new(from)..=PlaybackPosition::new(to),
            interpolation,
            ReadRate::new(rate).unwrap(),
        );
        most = most.max(spans.as_slice().len());
        assert_eq!(
            frames_of(&spans),
            asked(&reader, interpolation, visit(from, to), rate),
            "case {case}: {:?}, {interpolation:?} at {rate}, {from}..={to}",
            reader.layout()
        );
    }
    // Far fewer than are kept, so none were joined.
    assert!((2..CAPACITY).contains(&most), "{most}");
}
