use std::collections::VecDeque;

use tutti_buffers::ChannelCount;
use tutti_dsp_sample::FrameAccess;

use super::*;
use crate::{Slots, paging};
use core::num::NonZeroUsize;

const PAGE: usize = 16;

/// The value of frame `n` of `channel`: no two frames or channels read alike.
fn value(channel: usize, frame: usize) -> f32 {
    (frame * 4 + channel + 1) as f32
}

fn shape(frames: usize) -> PageShape {
    PageShape::new(
        Samples::new(frames),
        ChannelCount::STEREO,
        NonZeroUsize::new(PAGE).unwrap(),
    )
    .unwrap()
}

fn span(start: usize, end: usize) -> Range<Samples> {
    Samples::new(start)..Samples::new(end)
}

/// The page numbers from `start`, `count` of them, as a span.
fn pages(start: usize, count: usize) -> Range<Samples> {
    span(start * PAGE, (start + count) * PAGE)
}

/// Both ends and the queue between them, with the pages a caller keeps.
struct Rig {
    shape: PageShape,
    planner: Planner<f32>,
    slots: Slots<f32>,
    spare: VecDeque<Box<Page<f32>>>,
    sent: VecDeque<Swap<f32>>,
}

impl Rig {
    /// With as many pages as there are slots, and one more.
    fn new(frames: usize, ahead: usize, pinned: usize) -> Self {
        let shape = shape(frames);
        let (planner, slots) = paging(shape, NonZeroUsize::new(ahead).unwrap(), pinned);
        let spare = (0..planner.slots() + 1).map(|_| Page::new(shape)).collect();
        Self {
            shape,
            planner,
            slots,
            spare,
            sent: VecDeque::new(),
        }
    }

    /// Sends every step the wants allow with the pages there are, and returns the first frame of
    /// each page loaded, in order. The last value says whether the plan was left waiting.
    fn send(
        &mut self,
        ahead: &[Range<Samples>],
        targets: &[&[Range<Samples>]],
    ) -> (Vec<usize>, bool) {
        let mut plan = self.planner.plan();
        let _ = plan.ahead(ahead);
        for target in targets {
            let _ = plan.target(target);
        }
        let mut loaded = Vec::new();
        let waiting = loop {
            match plan.step() {
                Step::Load(loading) => {
                    let Some(page) = self.spare.pop_back() else {
                        break true;
                    };
                    let frames = loading.frames();
                    let mut filling = loading.fill(page).unwrap();
                    for channel in 0..2 {
                        let plane = filling.plane_mut(channel).unwrap();
                        assert_eq!(plane.len(), frames.end.get() - frames.start.get());
                        for (i, sample) in plane.iter_mut().enumerate() {
                            *sample = value(channel, frames.start.get() + i);
                        }
                    }
                    loaded.push(frames.start.get());
                    self.sent.push_back(filling.send());
                }
                Step::Empty(emptying) => self.sent.push_back(emptying.send()),
                Step::Waiting => break true,
                Step::Sent => break false,
            }
            assert_one_unanswered_a_slot(&self.sent);
        };
        (loaded, waiting)
    }

    /// Installs and answers the oldest `count` swaps.
    fn answer(&mut self, count: usize) {
        for _ in 0..count {
            let Some(swap) = self.sent.pop_front() else {
                return;
            };
            let answer = self.slots.install(swap);
            if let Some(page) = self.planner.answered(answer).unwrap() {
                self.spare.push_back(page);
            }
        }
    }

    /// Plans and answers until nothing is left to send or answer.
    fn finish(&mut self, ahead: &[Range<Samples>], targets: &[&[Range<Samples>]]) {
        for _ in 0..1_000 {
            let (_, waiting) = self.send(ahead, targets);
            if !waiting && self.sent.is_empty() {
                return;
            }
            self.answer(self.sent.len());
        }
        panic!("the wants are never loaded");
    }

    /// The pages that are in the slots, checking every frame of each.
    fn resident(&self) -> Vec<usize> {
        (0..self.shape.pages() as usize)
            .filter(|&page| {
                let span = self.shape.span(page as u32);
                let there = self.slots.get(0, span.start).is_some();
                for frame in span {
                    for channel in 0..2 {
                        let want = there.then(|| value(channel, frame));
                        assert_eq!(self.slots.get(channel, frame), want, "frame {frame}");
                    }
                }
                there
            })
            .collect()
    }
}

fn assert_one_unanswered_a_slot(sent: &VecDeque<Swap<f32>>) {
    let mut slots: Vec<usize> = sent.iter().map(Swap::slot).collect();
    slots.sort_unstable();
    slots.dedup();
    assert_eq!(slots.len(), sent.len(), "two unanswered swaps on a slot");
}

/// Two seeks before any swap is answered send nothing for a slot that has one on its way; the
/// pages of the last seek are loaded once the answers are in.
#[test]
fn two_seeks_before_any_answer_keep_one_swap_a_slot() {
    let mut rig = Rig::new(64 * PAGE, 3, 0);
    assert_eq!(rig.send(&[pages(0, 3)], &[]), (vec![0, 16, 32], false));
    assert_eq!(rig.send(&[pages(10, 3)], &[]), (vec![], true));
    assert_eq!(rig.send(&[pages(20, 3)], &[]), (vec![], true));
    assert_eq!(rig.planner.unanswered(), 3);
    // One answer frees one slot.
    rig.answer(1);
    assert_eq!(rig.send(&[pages(20, 3)], &[]), (vec![20 * PAGE], true));
    assert_eq!(rig.planner.unanswered(), 3);
    rig.finish(&[pages(20, 3)], &[]);
    assert_eq!(rig.resident(), [20, 21, 22]);
}

/// A seek back to a page whose slot has already been sent another loads it into another slot.
#[test]
fn a_page_replaced_and_wanted_again_is_sent_again() {
    let mut rig = Rig::new(64 * PAGE, 2, 0);
    // One page more than the rig has, so that the reload needs no answer to come back first.
    rig.spare.push_back(Page::new(rig.shape));
    rig.finish(&[pages(0, 1)], &[]);
    // Page 1 takes the empty slot and page 2 replaces page 0; page 0 is wanted again at once.
    assert_eq!(rig.send(&[pages(1, 2)], &[]), (vec![PAGE, 2 * PAGE], false));
    assert_eq!(rig.send(&[pages(0, 1)], &[]), (vec![], true));
    rig.answer(1);
    assert_eq!(rig.send(&[pages(0, 1)], &[]).0, [0]);
    rig.finish(&[pages(0, 1)], &[]);
    assert_eq!(rig.resident(), [0]);
}

/// Pages are loaded in the order wanted: what is ahead, then each target. A target that does not
/// fit is refused whole, a smaller one after it still fits, and what is ahead never takes a
/// target's slot nor a target one of its.
#[test]
fn targets_are_taken_in_priority_order_or_refused_whole() {
    let mut rig = Rig::new(64 * PAGE, 3, 3);
    let mut plan = rig.planner.plan();
    // Scattered spans, out of the order of the sample.
    assert_eq!(plan.ahead(&[pages(40, 1), pages(5, 1)]), Ok(()));
    let loop_start = [pages(30, 1), pages(8, 1)];
    let cue = [pages(50, 2)];
    let second_cue = [pages(5, 1), pages(20, 1)];
    assert_eq!(plan.target(&loop_start), Ok(()));
    assert_eq!(
        plan.target(&cue),
        Err(Refused {
            frame: Samples::new(51 * PAGE)
        })
    );
    // Page 5 is wanted already, so this costs one slot.
    assert_eq!(plan.target(&second_cue), Ok(()));
    // One slot of the share for what is ahead is left, and only that one.
    assert_eq!(
        plan.ahead(&[span(41 * PAGE + 3, 44 * PAGE)]),
        Err(Refused {
            frame: Samples::new(42 * PAGE)
        })
    );

    let targets: [&[_]; 3] = [&loop_start, &cue, &second_cue];
    let (loaded, waiting) = rig.send(&[pages(40, 1), pages(5, 1), pages(41, 3)], &targets);
    let order: Vec<usize> = loaded.iter().map(|frame| frame / PAGE).collect();
    assert_eq!((order, waiting), (vec![40, 5, 41, 30, 8, 20], false));
    rig.answer(6);

    // With what is ahead moved on, the targets stay. Page 5 now costs the second cue a slot of
    // its own, so it no longer fits.
    rig.finish(&[pages(60, 3)], &targets);
    assert_eq!(rig.resident(), [8, 30, 60, 61, 62]);
}

/// A sample with no more pages than slots is loaded whole as soon as any of it is wanted, the
/// asked-for pages first, and no share refuses any of it.
#[test]
fn a_short_sample_is_loaded_whole() {
    let frames = 4 * PAGE + 5;
    let mut rig = Rig::new(frames, 4, 8);
    assert_eq!(rig.planner.slots(), 5);
    assert_eq!(rig.slots.slots(), 5);
    let mut plan = rig.planner.plan();
    assert_eq!(plan.target(&[span(3 * PAGE, frames + 100)]), Ok(()));
    assert_eq!(plan.ahead(&[span(2 * PAGE, frames)]), Ok(()));
    let (loaded, _) = rig.send(&[span(2 * PAGE, 3 * PAGE)], &[]);
    assert_eq!(loaded, [2 * PAGE, 0, PAGE, 3 * PAGE, 4 * PAGE]);
    rig.answer(5);
    assert_eq!(rig.resident(), [0, 1, 2, 3, 4]);
    // The last page ends with the sample.
    assert_eq!(rig.slots.get(1, frames - 1), Some(value(1, frames - 1)));
    assert_eq!(rig.slots.get(0, frames), None);
    assert_eq!(rig.slots.get(2, 0), None);
}

/// A slot whose page nothing wants is emptied once the wanted pages are sent, and the page comes
/// back; with nothing wanted every slot is emptied.
#[test]
fn a_slot_nothing_wants_is_emptied_and_its_page_returned() {
    let mut rig = Rig::new(64 * PAGE, 4, 0);
    rig.finish(&[pages(0, 4)], &[]);
    assert_eq!(rig.spare.len(), 1);
    rig.finish(&[pages(2, 1)], &[]);
    assert_eq!(rig.resident(), [2]);
    assert_eq!(rig.spare.len(), 4);
    rig.finish(&[], &[]);
    assert_eq!(rig.resident(), []);
    assert_eq!(rig.spare.len(), 5);
    assert_eq!(
        rig.send(&[span(5, 5), span(64 * PAGE, 65 * PAGE)], &[]),
        (vec![], false)
    );
}

/// A page sent short has the frames written and no more, and is loaded again into the same slot
/// when it is next planned.
#[test]
fn a_page_sent_short_is_loaded_again() {
    let mut rig = Rig::new(64 * PAGE, 2, 0);
    let wants = [pages(3, 1)];
    let mut plan = rig.planner.plan();
    plan.ahead(&wants).unwrap();
    let Step::Load(loading) = plan.step() else {
        panic!("a page is wanted");
    };
    let mut used = loading.fill(rig.spare.pop_back().unwrap()).unwrap();
    used.plane_mut(1).unwrap().fill(9.0);
    let page = used.cancel();
    let Step::Load(loading) = plan.step() else {
        panic!("still wanted");
    };
    // What the page had before is gone.
    let mut filling = loading.fill(page).unwrap();
    filling.plane_mut(0).unwrap().fill(7.0);
    assert!(filling.plane_mut(2).is_none());
    filling.truncate(Samples::new(5));
    // A longer length than it has changes nothing.
    filling.truncate(Samples::new(PAGE));
    let swap = filling.send();
    assert_eq!(swap.page().unwrap().frames(), span(3 * PAGE, 3 * PAGE + 5));
    let slot = swap.slot();
    rig.sent.push_back(swap);
    // Unanswered, its slot takes nothing more, and no other slot takes the page.
    assert_eq!(rig.send(&wants, &[]), (vec![], true));
    rig.answer(1);
    assert_eq!(rig.slots.get(0, 3 * PAGE + 4), Some(7.0));
    assert_eq!(rig.slots.get(0, 3 * PAGE + 5), None);
    // Silent where nothing was written.
    assert_eq!(rig.slots.get(1, 3 * PAGE), Some(0.0));
    assert_eq!(rig.send(&wants, &[]).0, [3 * PAGE]);
    assert_eq!(rig.sent[0].slot(), slot);
    rig.answer(1);
    assert_eq!(rig.resident(), [3]);
}

/// A step that is dropped or cancelled sends nothing, and a page or an answer of another shape
/// or planner is given back.
#[test]
fn nothing_is_recorded_for_a_swap_not_sent() {
    let mut rig = Rig::new(64 * PAGE, 2, 0);
    let mut plan = rig.planner.plan();
    plan.ahead(&[pages(3, 1)]).unwrap();
    assert!(matches!(plan.step(), Step::Load(_)));
    let Step::Load(loading) = plan.step() else {
        panic!("still wanted");
    };
    let other = Page::new(shape(32 * PAGE));
    assert!(loading.fill(other).is_err());
    let Step::Load(loading) = plan.step() else {
        panic!("still wanted");
    };
    let page = loading
        .fill(rig.spare.pop_back().unwrap())
        .unwrap()
        .cancel();
    rig.spare.push_back(page);
    assert_eq!(rig.planner.unanswered(), 0);

    let (mut planner, _) = paging::<f32>(rig.shape, NonZeroUsize::new(2).unwrap(), 0);
    rig.send(&[pages(3, 1)], &[]);
    let answer = rig.slots.install(rig.sent.pop_front().unwrap());
    let answer = planner.answered(answer).unwrap_err();
    assert!(rig.planner.answered(answer).is_ok());
}

/// A span is sent once every page it has a frame of has been, installed or not.
#[test]
fn a_span_is_sent_once_all_its_pages_are() {
    let mut rig = Rig::new(64 * PAGE, 4, 0);
    assert!(!rig.planner.sent(span(0, 1)));
    rig.send(&[pages(1, 2)], &[]);
    // Nothing is installed yet.
    assert!(rig.planner.sent(pages(1, 2)));
    assert!(rig.planner.sent(span(2 * PAGE + 1, 2 * PAGE + 2)));
    assert!(!rig.planner.sent(span(PAGE - 1, 2 * PAGE)));
    assert!(!rig.planner.sent(span(2 * PAGE, 3 * PAGE + 1)));
}

/// An empty span is sent, whether or not its place is.
#[test]
fn an_empty_span_is_sent() {
    let rig = Rig::new(64 * PAGE, 2, 0);
    assert!(rig.planner.sent(span(5, 5)));
    assert!(rig.planner.sent(span(70 * PAGE, 70 * PAGE)));
}

/// The frames past the sample's end do not count.
#[test]
fn a_span_is_cut_at_the_samples_end() {
    let frames = 63 * PAGE + 5;
    let mut rig = Rig::new(frames, 2, 0);
    assert!(rig.planner.sent(span(frames, 80 * PAGE)));
    assert!(!rig.planner.sent(span(63 * PAGE, 80 * PAGE)));
    rig.send(&[pages(63, 1)], &[]);
    assert!(rig.planner.sent(span(63 * PAGE, 80 * PAGE)));
    assert!(!rig.planner.sent(span(62 * PAGE, 80 * PAGE)));
}

/// A page is not sent once a swap that takes it out of its slot has been, while the slots still
/// have it: an emptying one, and one with another page.
#[test]
fn a_page_whose_swap_out_is_sent_is_not_sent() {
    let mut rig = Rig::new(64 * PAGE, 1, 0);
    rig.finish(&[pages(3, 1)], &[]);
    rig.send(&[], &[]);
    assert!(!rig.planner.sent(pages(3, 1)));
    assert_eq!(rig.resident(), [3]);
    rig.answer(1);
    rig.finish(&[pages(3, 1)], &[]);
    rig.send(&[pages(7, 1)], &[]);
    assert!(!rig.planner.sent(pages(3, 1)));
    assert!(rig.planner.sent(pages(7, 1)));
    assert_eq!(rig.resident(), [3]);
}

/// A page sent with fewer frames than it has is not sent, until it has been sent whole.
#[test]
fn a_page_sent_short_is_not_sent() {
    let mut rig = Rig::new(64 * PAGE, 2, 0);
    let mut plan = rig.planner.plan();
    plan.ahead(&[pages(3, 1)]).unwrap();
    let Step::Load(loading) = plan.step() else {
        panic!("a page is wanted");
    };
    let mut filling = loading.fill(rig.spare.pop_back().unwrap()).unwrap();
    filling.truncate(Samples::new(5));
    rig.sent.push_back(filling.send());
    assert!(!rig.planner.sent(span(3 * PAGE, 3 * PAGE + 1)));
    rig.answer(1);
    rig.send(&[pages(3, 1)], &[]);
    assert!(rig.planner.sent(pages(3, 1)));
}

/// A small fixed-seed generator.
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// Over random wants, changed with swaps unanswered, a slot never has two swaps on its way, one
/// page beyond the slots is enough to go on, and whenever the wants rest they come to be loaded
/// with nothing else.
#[test]
fn random_wants_are_loaded_in_the_end() {
    let mut random = Random(0x2545_f491_4f6c_dd1d);
    for case in 0..300 {
        let frames = 1 + random.below(40 * PAGE);
        let (ahead, pinned) = (1 + random.below(5), random.below(4));
        let mut rig = Rig::new(frames, ahead, pinned);
        let want = |random: &mut Random| {
            let start = random.below(frames);
            span(start, start + 1 + random.below(3 * PAGE))
        };
        for round in 0..30 {
            let coming = [want(&mut random), want(&mut random)];
            let target = [want(&mut random)];
            rig.send(&coming, &[&target]);
            let count = random.below(rig.sent.len() + 1);
            rig.answer(count);
            if round % 7 != 6 {
                continue;
            }
            rig.finish(&coming, &[&target]);
            // What a fresh plan marks is what is resident.
            let mut plan = rig.planner.plan();
            let _ = plan.ahead(&coming);
            let _ = plan.target(&target);
            assert!(matches!(plan.step(), Step::Sent), "case {case}");
            let mut wanted: Vec<usize> = rig.planner.wanted.iter().map(|&p| p as usize).collect();
            wanted.sort_unstable();
            assert_eq!(rig.resident(), wanted, "case {case}, round {round}");
        }
    }
}
