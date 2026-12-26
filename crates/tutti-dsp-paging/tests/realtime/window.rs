use core::num::NonZeroUsize;
use std::collections::VecDeque;

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{ChannelCount, Planes, PlanesMut, SampleFormat};
use tutti_dsp_interpolation::{Modulation, Offset, WindowedSinc};
use tutti_dsp_paging::{
    AnyPage, PageShape, PagedSample, SampleId, Window, WindowPlanner, WindowStep, WindowSwap,
};
use tutti_dsp_sample::{
    BandLimit, Direction, FrameAccess, Interpolation, Loop, LoopMode, LoopType, ReadRate,
    SampleLayout, SampleReader,
};
use tutti_dsp_window::CosineWindow;
use tutti_units::Samples;

const FRAMES: usize = 4_000;
const HEAD: usize = 300;
const BLOCK: usize = 64;

/// The first `HEAD` frames of a stereo sample, as a bank keeps them.
struct Head<'a>(Planes<'a, i16>);

impl FrameAccess for Head<'_> {
    type Sample = i16;

    fn frames(&self) -> Samples {
        self.0.frames()
    }

    fn channels(&self) -> ChannelCount {
        self.0.channels()
    }

    fn get(&self, channel: usize, frame: usize) -> Option<i16> {
        (frame < HEAD).then(|| self.0.plane(channel)[frame])
    }

    fn frames_from(&self, channel: usize, frame: usize) -> Option<&[i16]> {
        (frame < HEAD).then(|| &self.0.plane(channel)[frame..HEAD])
    }
}

/// A voice that reads through a window, with what is ahead of it planned from its reader's state
/// before each block, reads its sample as if it were all in memory: round loops, both ways, by
/// every interpolation. Installing the pages and reading allocate nothing.
#[test]
fn a_voice_through_a_window_reads_the_whole_sample() {
    let sample: Vec<i16> = (0..2 * FRAMES)
        .map(|i| (i * 7_919 % 30_011) as i16)
        .collect();
    let whole = Planes::new(&sample, ChannelCount::STEREO).unwrap();
    let head = Head(whole);
    let kernel = WindowedSinc::new(1.0, 8.0, CosineWindow::BLACKMAN_HARRIS).unwrap();
    let band = BandLimit::<f32>::new(&kernel, ReadRate::new(4.0).unwrap()).unwrap();
    // Pages of 128 frames, so that a voice crosses one every other block.
    let shape = PageShape::new(
        Samples::new(FRAMES),
        ChannelCount::STEREO,
        NonZeroUsize::new(128).unwrap(),
    )
    .unwrap();
    let id = SampleId {
        instrument: 1,
        sample: 2,
    };
    let resident = [Samples::ZERO..Samples::new(HEAD)];
    let paged = PagedSample {
        sample: id,
        shape,
        resident: &resident,
    };
    let looped = Loop::new(Samples::new(600)..Samples::new(1_900)).unwrap();
    let layouts = [
        LoopMode::NoLoop,
        LoopMode::Continuous(looped),
        LoopMode::Continuous(looped.with_type(LoopType::Alternating).unwrap()),
        LoopMode::Continuous(looped.with_type(LoopType::Backward).unwrap()),
    ];
    let still = [0.0f32; BLOCK];
    let rate = ReadRate::new(1.7).unwrap();
    for loop_mode in layouts {
        for direction in [Direction::Forward, Direction::Reverse] {
            for interpolation in [
                Interpolation::Linear,
                Interpolation::CubicHermite,
                Interpolation::Sinc(&band),
            ] {
                let layout = SampleLayout::new(Samples::new(FRAMES))
                    .unwrap()
                    .with_direction(direction)
                    .unwrap()
                    .with_loop(loop_mode)
                    .unwrap();
                let mut voice = SampleReader::new(layout);
                let mut in_memory = voice.clone();
                let mut planner = WindowPlanner::new();
                let mut window = Window::new();
                let mut spare: Vec<Box<AnyPage>> = (0..Window::SLOTS + 1)
                    .map(|_| AnyPage::new(SampleFormat::I16).unwrap())
                    .collect();
                let mut queue: VecDeque<WindowSwap> = VecDeque::with_capacity(Window::SLOTS);
                for block in 0..60 {
                    // The loading side: two blocks ahead, from where the voice is.
                    let ahead = voice.upcoming(Samples::new(300), interpolation, rate);
                    loop {
                        let mut plan = planner.plan();
                        plan.want(&paged, ahead.as_slice()).unwrap();
                        match plan.step() {
                            WindowStep::Load(loading) => {
                                let frames = loading.frames();
                                let page = spare.pop().expect("a page for each slot");
                                let mut filling = loading.fill(page).expect("a page that fits");
                                for c in 0..2 {
                                    let plane = filling.plane_mut::<i16>(c).unwrap();
                                    let from = frames.start.get();
                                    plane.copy_from_slice(&whole.plane(c)[from..frames.end.get()]);
                                }
                                queue.push_back(filling.send());
                            }
                            WindowStep::Empty(emptying) => queue.push_back(emptying.send()),
                            WindowStep::Waiting | WindowStep::Sent => break,
                        }
                    }
                    let mut out = [0.0f32; 2 * BLOCK];
                    let mut missing = [false; BLOCK];
                    let answers = assert_no_alloc(|| {
                        let mut answers: [Option<WindowSwap>; Window::SLOTS] =
                            [const { None }; Window::SLOTS];
                        for (answer, swap) in answers.iter_mut().zip(queue.drain(..)) {
                            *answer = Some(window.install(swap));
                        }
                        let modulation = Modulation {
                            law: Offset::Octaves,
                            frames: &still,
                        };
                        let mut view = PlanesMut::new(&mut out, ChannelCount::STEREO).unwrap();
                        voice
                            .read_from(
                                &window.view(id, &head),
                                interpolation,
                                rate,
                                modulation,
                                &mut view,
                                &mut missing,
                            )
                            .unwrap();
                        answers
                    });
                    for answer in answers.into_iter().flatten() {
                        spare.extend(planner.answered(answer).expect("an answer"));
                    }
                    let mut want = [0.0f32; 2 * BLOCK];
                    let modulation = Modulation {
                        law: Offset::Octaves,
                        frames: &still,
                    };
                    let mut view = PlanesMut::new(&mut want, ChannelCount::STEREO).unwrap();
                    in_memory
                        .read(whole, interpolation, rate, modulation, &mut view)
                        .unwrap();
                    let case = (layout, block);
                    assert_eq!(missing, [false; BLOCK], "{case:?}");
                    assert_eq!(out.map(f32::to_bits), want.map(f32::to_bits), "{case:?}");
                }
            }
        }
    }
}

/// Frame `frame` of channel 0 of the sample numbered `sample`, told from its neighbours and from
/// the same frame of another sample.
fn value(sample: u32, frame: usize) -> i16 {
    (frame * 7 + sample as usize * 10_007) as i16
}

/// A sample of which nothing is in memory beside its window.
struct Nothing;

impl FrameAccess for Nothing {
    type Sample = i16;

    fn frames(&self) -> Samples {
        Samples::new(FRAMES)
    }

    fn channels(&self) -> ChannelCount {
        ChannelCount::MONO
    }

    fn get(&self, _: usize, _: usize) -> Option<i16> {
        None
    }
}

/// A window with pages of 128 frames of two samples, those of `wanted`, each a sample and a page
/// number, in slots in that order.
fn window_of(wanted: &[(u32, usize)]) -> Window {
    let shape = PageShape::new(
        Samples::new(FRAMES),
        ChannelCount::MONO,
        NonZeroUsize::new(128).unwrap(),
    )
    .unwrap();
    let mut planner = WindowPlanner::new();
    let mut window = Window::new();
    loop {
        let mut plan = planner.plan();
        for &(sample, page) in wanted {
            let paged = PagedSample {
                sample: SampleId {
                    instrument: 1,
                    sample,
                },
                shape,
                resident: &[],
            };
            let span = Samples::new(page * 128)..Samples::new(page * 128 + 128);
            plan.want(&paged, &[span]).unwrap();
        }
        let WindowStep::Load(loading) = plan.step() else {
            return window;
        };
        let frames = loading.frames();
        let sample = loading.sample().sample;
        let page = AnyPage::new(SampleFormat::I16).unwrap();
        let mut filling = loading.fill(page).unwrap();
        for (into, frame) in filling
            .plane_mut::<i16>(0)
            .unwrap()
            .iter_mut()
            .zip(frames.start.get()..)
        {
            *into = value(sample, frame);
        }
        let answer = window.install(filling.send());
        assert!(planner.answered(answer).is_ok());
    }
}

/// One view gives each frame a slot has, and no other, in whatever order they are asked: a frame
/// no slot has, then one in a page of another slot, above it or below, and pages of another
/// sample round and between them.
#[test]
fn a_view_finds_what_each_slot_has_after_what_none_has() {
    // Out of order, side by side and apart.
    let wanted = [(2, 9), (2, 2), (3, 4), (2, 3), (3, 2), (2, 20), (2, 6)];
    let window = window_of(&wanted);
    let has = |sample: u32, frame: usize| wanted.contains(&(sample, frame / 128));
    for sample in [2, 3, 4] {
        let id = SampleId {
            instrument: 1,
            sample,
        };
        let view = window.view(id, &Nothing);
        let check = |frame: usize| {
            let want = has(sample, frame).then(|| value(sample, frame));
            assert_eq!(view.get(0, frame), want, "sample {sample} frame {frame}");
            let room = view.frames_from(0, frame).map(<[i16]>::len);
            assert_eq!(room, want.map(|_| 128 - frame % 128), "frame {frame}");
        };
        // An absent frame, then a present one in another slot, above and below it.
        for frame in [
            0, 1_200, 700, 300, 3_999, 2_600, 1_000, 800, 1_279, 383, 530, 511,
        ] {
            check(frame);
        }
        // Every boundary from both sides, and a fixed sequence of jumps.
        for page in 0..31 {
            for frame in [page * 128, page * 128 + 127, page * 128 + 128] {
                check(frame);
            }
        }
        let mut at = 1_usize;
        for _ in 0..4_000 {
            at = (at * 1_103 + 12_289) % FRAMES;
            check(at);
            check(at.saturating_sub(128));
        }
    }
}
