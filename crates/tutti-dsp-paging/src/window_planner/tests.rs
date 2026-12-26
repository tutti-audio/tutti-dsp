use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::num::NonZeroUsize;

use rand_xoshiro::SplitMix64;
use rand_xoshiro::rand_core::{Rng, SeedableRng};
use tutti_buffers::{ChannelCount, SampleFormat};
use tutti_dsp_sample::FrameAccess;

use super::*;
use crate::ShapeError;

const PAGE: usize = 16;

/// The value of a frame of a sample: the samples, frames and channels do not read alike.
fn value(sample: SampleId, channel: usize, frame: usize) -> i16 {
    (sample.instrument as usize * 9_001 + sample.sample as usize * 2_003 + frame * 2 + channel)
        as i16
}

fn span(start: usize, end: usize) -> Range<Samples> {
    Samples::new(start)..Samples::new(end)
}

/// The part of a sample that stays in memory: it answers for the frames of its spans.
struct Head {
    sample: SampleId,
    frames: usize,
    channels: ChannelCount,
    spans: Vec<Range<Samples>>,
}

impl Head {
    fn new(sample: u32, frames: usize, channels: usize, spans: Vec<Range<Samples>>) -> Self {
        Self {
            sample: SampleId {
                instrument: 7,
                sample,
            },
            frames,
            channels: ChannelCount::from_count(channels as u16),
            spans,
        }
    }

    fn shape(&self) -> PageShape {
        PageShape::new(
            Samples::new(self.frames),
            self.channels,
            NonZeroUsize::new(PAGE).unwrap(),
        )
        .unwrap()
    }

    fn paged(&self) -> PagedSample<'_> {
        PagedSample {
            sample: self.sample,
            shape: self.shape(),
            resident: &self.spans,
        }
    }
}

impl FrameAccess for Head {
    type Sample = i16;

    fn frames(&self) -> Samples {
        Samples::new(self.frames)
    }

    fn channels(&self) -> ChannelCount {
        self.channels
    }

    fn get(&self, channel: usize, frame: usize) -> Option<i16> {
        self.spans
            .iter()
            .any(|s| s.start.get() <= frame && frame < s.end.get())
            .then(|| value(self.sample, channel, frame))
    }
}

/// Both ends and the queue between them.
struct Rig {
    planner: WindowPlanner,
    window: Window,
    spare: VecDeque<Box<AnyPage>>,
    queue: VecDeque<WindowSwap>,
    /// The pages made.
    made: usize,
}

impl Rig {
    fn new() -> Self {
        Self {
            planner: WindowPlanner::new(),
            window: Window::new(),
            spare: VecDeque::new(),
            queue: VecDeque::new(),
            made: 0,
        }
    }

    fn page(&mut self) -> Box<AnyPage> {
        self.spare.pop_back().unwrap_or_else(|| {
            self.made += 1;
            AnyPage::new(SampleFormat::I16).unwrap()
        })
    }

    /// Takes one step of a plan of `wants` and queues its swap. `Some(frames)` for a load.
    fn step(&mut self, wants: &[(&Head, Range<Samples>)]) -> Option<Option<Range<Samples>>> {
        let mut page = Some(self.page());
        let mut plan = self.planner.plan();
        for (head, want) in wants {
            // A refusal leaves the pages before it wanted.
            let _ = plan.want(&head.paged(), core::slice::from_ref(want));
        }
        let done = match plan.step() {
            WindowStep::Load(loading) => {
                let (sample, frames) = (loading.sample(), loading.frames());
                let channels = wants
                    .iter()
                    .find(|(head, _)| head.sample == sample)
                    .map(|(head, _)| head.channels.count())
                    .unwrap();
                let mut filling = loading
                    .fill(page.take().unwrap())
                    .expect("a page that fits");
                for c in 0..channels {
                    let plane = filling.plane_mut::<i16>(c).unwrap();
                    for (i, out) in plane.iter_mut().enumerate() {
                        *out = value(sample, c, frames.start.get() + i);
                    }
                }
                self.queue.push_back(filling.send());
                Some(Some(frames))
            }
            WindowStep::Empty(emptying) => {
                self.queue.push_back(emptying.send());
                Some(None)
            }
            WindowStep::Waiting | WindowStep::Sent => None,
        };
        self.spare.extend(page);
        done
    }

    /// The reading side installs the oldest swap, and its answer goes back.
    fn answer(&mut self) -> bool {
        let Some(swap) = self.queue.pop_front() else {
            return false;
        };
        let answer = self.window.install(swap);
        let page = self.planner.answered(answer).expect("an answer");
        self.spare.extend(page);
        true
    }

    /// The pages in the window or on their way to or from it.
    fn out(&self) -> usize {
        self.made - self.spare.len()
    }

    /// Steps and answers until there is nothing left to do.
    fn until_done(&mut self, wants: &[(&Head, Range<Samples>)]) {
        for _ in 0..1_000 {
            if self.step(wants).is_none() && !self.answer() {
                return;
            }
        }
        panic!("the planner does not come to rest");
    }

    fn get(&self, head: &Head, channel: usize, frame: usize) -> Option<i16> {
        self.window.view(head.sample, head).get(channel, frame)
    }
}

/// Random wants of three samples, stepped and answered at random: a slot never has two
/// unanswered swaps, a view never gives a frame of another sample or another place, and once
/// the queue is drained every wanted frame is there.
#[test]
fn random_requests_end_with_the_wanted_frames() {
    let heads = [
        Head::new(0, 2_000, 2, [span(0, 100)].into()),
        Head::new(1, 333, 1, [span(0, 40), span(200, 260)].into()),
        Head::new(2, 900, 2, Vec::new()),
    ];
    let mut random = SplitMix64::seed_from_u64(3);
    let mut below = |n: usize| (random.next_u64() % n as u64) as usize;
    let mut rig = Rig::new();
    let mut wants: Vec<(usize, Range<Samples>)> = Vec::new();
    for round in 0..2_000 {
        if below(4) == 0 {
            wants = (0..below(3))
                .map(|_| {
                    let sample = below(3);
                    let from = below(heads[sample].frames);
                    (sample, span(from, from + below(200)))
                })
                .collect();
        }
        let asked: Vec<(&Head, Range<Samples>)> = wants
            .iter()
            .map(|(sample, want)| (&heads[*sample], want.clone()))
            .collect();
        let slot_free = |rig: &Rig| {
            let mut unanswered = [false; SLOTS];
            for swap in &rig.queue {
                assert!(!unanswered[swap.slot()], "two swaps unanswered for a slot");
                unanswered[swap.slot()] = true;
            }
        };
        for _ in 0..below(4) {
            rig.step(&asked);
            slot_free(&rig);
        }
        for _ in 0..below(4) {
            rig.answer();
        }
        let head = &heads[below(3)];
        let frame = below(head.frames);
        for c in 0..head.channels.count() {
            if let Some(got) = rig.get(head, c, frame) {
                assert_eq!(got, value(head.sample, c, frame), "round {round}");
            }
        }
        assert!(rig.made <= 2 * SLOTS + 1, "{} pages", rig.made);
        if round % 17 == 0 {
            rig.until_done(&asked);
            for (head, want) in &asked {
                for frame in want.start.get()..want.end.get().min(head.frames) {
                    for c in 0..head.channels.count() {
                        assert_eq!(
                            rig.get(head, c, frame),
                            Some(value(head.sample, c, frame)),
                            "round {round}, frame {frame} of {:?}",
                            head.sample
                        );
                    }
                }
            }
        }
    }
}

/// A voice that takes a new note while pages of the last are on their way loads the new one at
/// once, in other slots, and takes the old pages back once they are answered.
#[test]
fn a_page_of_the_last_note_blocks_nothing() {
    let old = Head::new(0, 4_000, 1, Vec::new());
    let new = Head::new(1, 4_000, 1, Vec::new());
    let mut rig = Rig::new();
    while rig.step(&[(&old, span(0, 8 * PAGE))]).is_some() {}
    assert_eq!(rig.queue.len(), 8);
    // Nothing of the old note is answered, and the new one is loaded all the same.
    for page in 0..8 {
        assert_eq!(
            rig.step(&[(&new, span(0, 8 * PAGE))]),
            Some(Some(span(page * PAGE, (page + 1) * PAGE)))
        );
    }
    assert_eq!(rig.step(&[(&new, span(0, 8 * PAGE))]), None);
    while rig.answer() {}
    // Each old page is installed, matches nothing asked of the new note, and is emptied.
    let mut emptied = 0;
    while rig.step(&[(&new, span(0, 8 * PAGE))]) == Some(None) {
        emptied += 1;
    }
    assert_eq!(emptied, 8);
    while rig.answer() {}
    assert_eq!(rig.out(), 8);
    assert_eq!(rig.get(&old, 0, 0), None);
    assert_eq!(rig.get(&new, 0, 0), Some(value(new.sample, 0, 0)));
}

#[test]
fn nothing_wanted_takes_every_page_back() {
    let head = Head::new(0, 4_000, 2, Vec::new());
    let mut rig = Rig::new();
    rig.until_done(&[(&head, span(0, 5 * PAGE))]);
    assert_eq!(rig.out(), 5);
    rig.until_done(&[]);
    assert_eq!(rig.out(), 0);
}

/// A page that lies in a resident span is not loaded, and one that is partly resident is loaded
/// whole, needed from its first frame that is not.
#[test]
fn resident_pages_are_not_loaded() {
    let head = Head::new(0, 4_000, 1, [span(0, 5 * PAGE + 3), span(640, 704)].into());
    let mut planner = WindowPlanner::new();
    let mut plan = planner.plan();
    plan.want(&head.paged(), &[span(0, 7 * PAGE)]).unwrap();
    let WindowStep::Load(loading) = plan.step() else {
        unreachable!("a page is wanted")
    };
    assert_eq!(loading.frames(), span(5 * PAGE, 6 * PAGE));
    assert_eq!(loading.needed(), Samples::new(5 * PAGE + 3));
    let mut rig = Rig::new();
    rig.until_done(&[(&head, span(0, 7 * PAGE)), (&head, span(640, 720))]);
    // Pages 5 and 6, and the one after the second span.
    assert_eq!(rig.out(), 3);
}

#[test]
fn the_thirty_third_page_is_refused() {
    let head = Head::new(0, 4_000, 1, Vec::new());
    let mut planner = WindowPlanner::new();
    let mut plan = planner.plan();
    plan.want(&head.paged(), &[span(0, SLOTS * PAGE)]).unwrap();
    // A page wanted already takes no slot.
    plan.want(&head.paged(), &[span(3, 40)]).unwrap();
    assert_eq!(
        plan.want(&head.paged(), &[span(33 * PAGE + 2, 4_000)]),
        Err(Refused {
            frame: Samples::new(33 * PAGE + 2)
        })
    );
}

/// A page sent with fewer frames than it has is loaded again, into the slot it is in.
#[test]
fn a_short_page_is_loaded_again_in_its_slot() {
    let head = Head::new(0, 4_000, 1, Vec::new());
    let mut planner = WindowPlanner::new();
    let mut window = Window::new();
    let mut slots = Vec::new();
    let mut page = AnyPage::new(SampleFormat::I16).unwrap();
    for frames in [5, PAGE] {
        let mut plan = planner.plan();
        plan.want(&head.paged(), &[span(0, PAGE)]).unwrap();
        let WindowStep::Load(loading) = plan.step() else {
            unreachable!("the page is wanted")
        };
        let mut filling = loading.fill(page).unwrap();
        filling.truncate(Samples::new(frames));
        let swap = filling.send();
        slots.push(swap.slot());
        let answer = window.install(swap);
        let old = planner.answered(answer).unwrap();
        let view = window.view(head.sample, &head);
        assert_eq!(view.get(0, 4), Some(0));
        assert_eq!(view.get(0, 5).is_some(), frames == PAGE);
        page = old.unwrap_or_else(|| AnyPage::new(SampleFormat::I16).unwrap());
    }
    assert_eq!(slots[0], slots[1]);
    let mut plan = planner.plan();
    plan.want(&head.paged(), &[span(0, PAGE)]).unwrap();
    assert!(matches!(plan.step(), WindowStep::Sent));
}

/// A page holds the largest power of two of frames that fits 64 KiB, and one too small for a
/// shape is given back.
#[test]
fn pages_are_cut_by_format_and_width() {
    let frames = Samples::new(1 << 20);
    let shape = |format, channels| AnyPage::shape(format, frames, channels);
    let page = |format, channels| shape(format, channels).unwrap().page_frames().get();
    assert_eq!(page(SampleFormat::I16, ChannelCount::MONO), 32_768);
    assert_eq!(page(SampleFormat::I16, ChannelCount::STEREO), 16_384);
    assert_eq!(page(SampleFormat::I24, ChannelCount::STEREO), 8_192);
    assert_eq!(page(SampleFormat::I32, ChannelCount::STEREO), 8_192);
    assert_eq!(page(SampleFormat::F32, ChannelCount::MONO), 16_384);
    assert_eq!(
        shape(SampleFormat::F64, ChannelCount::MONO),
        Err(ShapeError::TooLarge)
    );
    assert!(AnyPage::new(SampleFormat::F64).is_none());

    let head = Head::new(0, 1 << 20, 2, Vec::new());
    let wide = PagedSample {
        shape: PageShape::new(frames, head.channels, NonZeroUsize::new(32_768).unwrap()).unwrap(),
        ..head.paged()
    };
    let mut planner = WindowPlanner::new();
    let mut plan = planner.plan();
    plan.want(&wide, &[span(0, 1)]).unwrap();
    let WindowStep::Load(loading) = plan.step() else {
        unreachable!("a page is wanted")
    };
    assert!(
        loading
            .fill(AnyPage::new(SampleFormat::I16).unwrap())
            .is_err()
    );
}
