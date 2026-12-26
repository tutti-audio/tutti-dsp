use core::cell::RefCell;
use core::num::NonZeroU32;
use std::collections::BTreeSet;

use bytemuck::Zeroable;
use rand_xoshiro::SplitMix64;
use rand_xoshiro::rand_core::{Rng, SeedableRng};
use tutti_buffers::{ChannelCount, Planes, PlanesMut};
use tutti_dsp_interpolation::{Modulation, Offset, WindowedSinc};
use tutti_dsp_window::CosineWindow;
use tutti_units::{ReadPosition, SampleSpan, Samples};

use super::super::tests::{FRAMES, layouts};
use super::*;
use crate::{BandLimit, FrameAccess, Interpolation, ReadRate};

fn sinc() -> BandLimit<f64> {
    let kernel = WindowedSinc::new(1.0, 4.0, CosineWindow::BLACKMAN_HARRIS).unwrap();
    BandLimit::new(&kernel, ReadRate::new(4.0).unwrap()).unwrap()
}

fn read<A: FrameAccess<Sample = f64>>(
    reader: &mut SampleReader,
    sample: &A,
    interpolation: Interpolation<'_, f64>,
    rate: f64,
    frames: usize,
) -> Vec<u64> {
    let mut out = vec![f64::NAN; frames];
    let mut missing = vec![false; frames];
    let still = vec![0.0; frames];
    reader
        .read_from(
            sample,
            interpolation,
            ReadRate::new(rate).unwrap(),
            Modulation {
                law: Offset::Octaves,
                frames: &still,
            },
            &mut PlanesMut::mono(&mut out),
            &mut missing,
        )
        .unwrap();
    out.into_iter().map(f64::to_bits).collect()
}

/// A reader some way into `layout`: it has read, and may have been released, turned or moved.
fn somewhere(
    layout: SampleLayout,
    random: &mut SplitMix64,
    sample: &[f64],
    interpolation: Interpolation<'_, f64>,
) -> SampleReader {
    let mut reader = SampleReader::new(layout);
    let planes = Planes::mono(sample);
    for _ in 0..random.next_u64() % 4 {
        match random.next_u64() % 8 {
            0 => reader.release(),
            // A loop with no lead-in the other way refuses the turn.
            1 => drop(reader.reverse()),
            2 => reader.locate(ReadPosition::from_span(SampleSpan::clamped(
                (random.next_u64() % 4_000) as f64 / 17.0,
            ))),
            _ => {
                let rate = 0.3 + (random.next_u64() % 100) as f64 / 33.0;
                let frames = 1 + (random.next_u64() % 40) as usize;
                read(&mut reader, &planes, interpolation, rate, frames);
            }
        }
    }
    reader
}

fn ramp() -> Vec<f64> {
    (0..FRAMES).map(|n| (n as f64 * 0.7).sin()).collect()
}

/// A reader from a state reads, releases and turns as the one that gave it.
#[test]
fn a_state_and_back_is_the_same_reader() {
    let sample = ramp();
    let planes = Planes::mono(&sample);
    let mut random = SplitMix64::seed_from_u64(1);
    for layout in layouts() {
        for _ in 0..12 {
            let cubic = Interpolation::CubicHermite;
            let mut reader = somewhere(layout, &mut random, &sample, cubic);
            let state = reader.state();
            let mut back = SampleReader::from_state(state).expect("a state a reader gave");
            assert_eq!(back.state(), state);
            assert_eq!(back.layout(), reader.layout());
            for step in 0..4 {
                if step == 2 {
                    reader.release();
                    back.release();
                }
                assert_eq!(
                    read(&mut reader, &planes, cubic, 1.37, 25),
                    read(&mut back, &planes, cubic, 1.37, 25),
                    "{layout:?}"
                );
            }
        }
    }
}

#[test]
fn a_value_no_reader_gave_is_refused() {
    assert!(SampleReader::from_state(ReaderState::zeroed()).is_none());
    let state = SampleReader::new(layouts()[5]).state();
    let loose = [
        ReaderState {
            flags: state.flags | 1 << BITS,
            ..state
        },
        ReaderState {
            flags: state.flags | 3 << KEY,
            ..state
        },
        ReaderState {
            end: state.frames + 1,
            ..state
        },
    ];
    for state in loose {
        assert!(SampleReader::from_state(state).is_none(), "{state:?}");
    }
}

/// A sample that records the frames asked of it.
struct Recording(RefCell<BTreeSet<usize>>);

impl FrameAccess for Recording {
    type Sample = f64;

    fn frames(&self) -> Samples {
        Samples::new(FRAMES)
    }

    fn channels(&self) -> ChannelCount {
        ChannelCount::MONO
    }

    fn get(&self, _: usize, frame: usize) -> Option<f64> {
        self.0.borrow_mut().insert(frame);
        Some(1.0)
    }
}

/// Panics unless every frame `reader` asks for, reading until its position is `ahead` further, is
/// in what `upcoming` says.
fn covers(reader: &SampleReader, ahead: usize, interpolation: Interpolation<'_, f64>, rate: f64) {
    let spans = reader.upcoming(
        Samples::new(ahead),
        interpolation,
        ReadRate::new(rate).unwrap(),
    );
    let step = ReadPosition::from_span(SampleSpan::clamped(rate)).get();
    let frames = (ReadPosition::from_samples(Samples::new(ahead)).get() / step) as usize + 1;
    let recording = Recording(RefCell::default());
    read(&mut reader.clone(), &recording, interpolation, rate, frames);
    let covered: BTreeSet<usize> = spans
        .as_slice()
        .iter()
        .flat_map(|span| span.start.get()..span.end.get())
        .collect();
    let asked = recording.0.into_inner();
    assert!(
        asked.is_subset(&covered),
        "{reader:?} ahead {ahead} rate {rate}: {:?} not in {spans:?}",
        asked.difference(&covered).collect::<Vec<_>>()
    );
}

/// From wherever the reader is, round a loop, part way through a count, released or turned.
#[test]
fn upcoming_covers_what_is_read_next() {
    let sample = ramp();
    let band = sinc();
    let mut random = SplitMix64::seed_from_u64(2);
    for layout in layouts() {
        for case in 0..24 {
            let interpolation = if case % 2 == 0 {
                Interpolation::CubicHermite
            } else {
                Interpolation::Sinc(&band)
            };
            let reader = somewhere(layout, &mut random, &sample, interpolation);
            let ahead = (random.next_u64() % 70) as usize;
            let rate = 0.3 + (random.next_u64() % 100) as f64 / 33.0;
            covers(&reader, ahead, interpolation, rate);
        }
    }
}

/// The same a few frames ahead, at every step of a voice's life through its loop and out of it:
/// so near a seam that the whole loop does not come in anyway.
#[test]
fn upcoming_covers_each_seam() {
    let sample = ramp();
    let planes = Planes::mono(&sample);
    let band = sinc();
    for layout in layouts() {
        for release_at in [usize::MAX, 20, 61, 75] {
            let mut reader = SampleReader::new(layout);
            for step in 0..110 {
                if step == release_at {
                    reader.release();
                }
                for ahead in [0, 2] {
                    covers(&reader, ahead, Interpolation::Sinc(&band), 0.75);
                }
                read(&mut reader, &planes, Interpolation::Linear, 0.75, 1);
            }
        }
    }
}

/// What is asked for is near what is read, not the whole sample: a counted loop's last pass and a
/// released loop ask for the tail and not for the loop behind them.
#[test]
fn upcoming_leaves_what_is_behind() {
    let layout = SampleLayout::new(Samples::new(1_000))
        .unwrap()
        .with_loop(LoopMode::Continuous(
            Loop::new(Samples::new(100)..Samples::new(200))
                .unwrap()
                .with_repeats(NonZeroU32::new(2).unwrap()),
        ))
        .unwrap();
    let mut reader = SampleReader::new(layout);
    let one = vec![0.0f64; 1_000];
    // Past both repeats: 100 frames of lead-in and three passes of 100.
    read(
        &mut reader,
        &Planes::mono(&one),
        Interpolation::Linear,
        1.0,
        450,
    );
    let spans = reader.upcoming::<f64>(
        Samples::new(20),
        Interpolation::Linear,
        ReadRate::new(1.0).unwrap(),
    );
    assert_eq!(spans.as_slice(), [Samples::new(250)..Samples::new(271)]);
}
