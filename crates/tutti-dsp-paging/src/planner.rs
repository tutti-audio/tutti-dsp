use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::ops::Range;

use tutti_buffers::Sample;
use tutti_units::Samples;

use crate::page::NONE;
use crate::{Page, PageShape, Swap};

/// What the planner knows of a slot.
#[derive(Clone, Copy, Debug)]
struct Slot {
    /// The page the slot has once every swap sent for it is installed.
    page: u32,
    /// Whether a swap for it has no answer yet.
    unanswered: bool,
    /// Whether that page was sent with fewer frames than it has.
    short: bool,
}

/// Frames that did not fit: there was no slot left of their share for the page of `frame`.
///
/// See [`Plan::ahead`] for an example.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("no slot is left for the page of frame {frame:?}")]
pub struct Refused {
    /// The first frame, in the order given, that was left out.
    pub frame: Samples,
}

/// The loading side for one sample: says which page to load into which slot.
///
/// Each time what you want may have changed, take a [`Plan`] from [`plan`](Self::plan), tell it the
/// spans (runs of frames) you want, and take [`Step`]s from it. Give every answer to a swap to
/// [`answered`](Self::answered). See the [crate page](crate#examples) for the whole cycle.
///
/// # Rules it follows
///
/// - A slot has at most one swap without an answer. So at most [`slots`](Self::slots) swaps are on
///   their way, and as many answers.
/// - A wanted page goes into an empty slot, or else replaces one that is not wanted.
/// - Slots are emptied once every wanted page has been sent. With nothing wanted, all of them are.
/// - A sample of no more pages than there are slots is loaded whole as soon as any of it is wanted.
///
/// # Pages you need
///
/// One page for each slot and one more is enough to keep going, since a page comes back with the
/// answer that takes it out of its slot. More let more swaps be on their way at once.
///
/// # Cost
///
/// Telling a plan a span takes time in the span's pages, up to the number of slots, and a step
/// takes time in the number of slots. Nothing allocates after [`paging`](crate::paging).
#[derive(Debug)]
pub struct Planner<S> {
    shape: PageShape,
    slots: Box<[Slot]>,
    /// The slot each page is in once every swap sent is installed.
    at: Box<[u32]>,
    /// The wanted pages in priority order, at most one for each slot.
    wanted: Vec<u32>,
    /// Whether each page is in `wanted`.
    marked: Box<[bool]>,
    ahead: Share,
    pinned: Share,
    format: PhantomData<fn() -> S>,
}

/// How many of the slots one kind of want has taken.
#[derive(Clone, Copy, Debug)]
struct Share {
    most: usize,
    taken: usize,
}

impl<S: Sample> Planner<S> {
    pub(crate) fn new(shape: PageShape, ahead: usize, pinned: usize) -> Self {
        let pages = shape.pages() as usize;
        let slots = ahead.saturating_add(pinned).min(pages);
        // A sample that fits whole has no shares to keep apart.
        let whole = slots == pages;
        let share = |most: usize| Share {
            most: if whole { pages } else { most },
            taken: 0,
        };
        let empty = Slot {
            page: NONE,
            unanswered: false,
            short: false,
        };
        Self {
            shape,
            slots: vec![empty; slots].into_boxed_slice(),
            at: vec![NONE; pages].into_boxed_slice(),
            wanted: Vec::with_capacity(slots),
            marked: vec![false; pages].into_boxed_slice(),
            ahead: share(ahead),
            pinned: share(pinned),
            format: PhantomData,
        }
    }

    /// Returns the number of slots.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    /// Returns how many swaps have been sent and not yet answered.
    #[must_use]
    pub fn unanswered(&self) -> usize {
        self.slots.iter().filter(|slot| slot.unanswered).count()
    }

    /// Returns `true` if every page with a frame of `frames` has been sent, whole.
    ///
    /// "Sent" means the last swap sent for some slot carries it. The reading side has it once that
    /// swap is installed, which an answer says; it may still be on its way.
    ///
    /// - An empty range is sent: it has no frame to miss.
    /// - `frames` is cut at the sample's end, so frames past it do not count, and a range wholly
    ///   past it is sent.
    /// - A page whose swap out has been sent (one that empties its slot or gives it another page)
    ///   is not sent from then on, though the slots have it until that swap is installed.
    /// - A page sent [short](Filling::truncate) is not sent, whichever of its frames you ask about.
    ///
    /// It takes time in the pages of `frames`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::num::NonZeroUsize;
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_paging::{Page, PageShape, Step, paging};
    /// # use tutti_units::Samples;
    /// # let shape = PageShape::new(Samples::new(100), ChannelCount::MONO, NonZeroUsize::new(16).unwrap())?;
    /// # let (mut planner, _slots) = paging::<f32>(shape, NonZeroUsize::new(2).unwrap(), 0);
    /// let mut plan = planner.plan();
    /// plan.ahead(&[Samples::new(0)..Samples::new(1)])?;
    /// let Step::Load(loading) = plan.step() else { unreachable!() };
    /// let _swap = loading.fill(Page::new(shape)).unwrap().send();
    /// assert!(planner.sent(Samples::new(0)..Samples::new(16)));
    /// assert!(!planner.sent(Samples::new(10)..Samples::new(20)));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn sent(&self, frames: Range<Samples>) -> bool {
        let start = frames.start.get();
        let end = frames.end.get().min(self.shape.frames().get());
        start >= end
            || (self.shape.place(start).0..=self.shape.place(end - 1).0).all(|page| {
                // `NONE`, for a page in no slot, is past every slot.
                self.slots
                    .get(self.at[page] as usize)
                    .is_some_and(|slot| !slot.short)
            })
    }

    /// Starts over with nothing wanted.
    pub fn plan(&mut self) -> Plan<'_, S> {
        for &page in &self.wanted {
            self.marked[page as usize] = false;
        }
        self.wanted.clear();
        self.ahead.taken = 0;
        self.pinned.taken = 0;
        Plan { planner: self }
    }

    /// Takes the answer to a swap, and returns the page the slot had, which is yours again.
    ///
    /// # Errors
    ///
    /// Returns the swap itself when its slot has no swap waiting for an answer: it is not an answer
    /// to one of this planner's.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::num::NonZeroUsize;
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_paging::{Page, PageShape, Step, paging};
    /// # use tutti_units::Samples;
    /// # let shape = PageShape::new(Samples::new(100), ChannelCount::MONO, NonZeroUsize::new(16).unwrap())?;
    /// # let (mut planner, mut slots) = paging::<f32>(shape, NonZeroUsize::new(2).unwrap(), 0);
    /// let mut plan = planner.plan();
    /// plan.ahead(&[Samples::new(0)..Samples::new(1)])?;
    /// let Step::Load(loading) = plan.step() else { unreachable!() };
    /// let answer = slots.install(loading.fill(Page::new(shape)).unwrap().send());
    /// assert_eq!(planner.unanswered(), 1);
    /// assert!(planner.answered(answer).unwrap().is_none());
    /// assert_eq!(planner.unanswered(), 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn answered(&mut self, answer: Swap<S>) -> Result<Option<Box<Page<S>>>, Swap<S>> {
        match self.slots.get_mut(answer.slot as usize) {
            Some(slot) if slot.unanswered => {
                slot.unanswered = false;
                Ok(answer.page)
            }
            _ => Err(answer),
        }
    }

    /// Adds the pages of `spans` to the wanted ones, out of `share`, and says the first frame left
    /// out.
    fn want(&mut self, spans: &[Range<Samples>], pinned: bool) -> Result<(), Refused> {
        let mut share = if pinned { self.pinned } else { self.ahead };
        let mut left = Ok(());
        'spans: for span in spans {
            let (start, end) = (
                span.start.get(),
                span.end.get().min(self.shape.frames().get()),
            );
            if start >= end {
                continue;
            }
            for page in self.shape.place(start).0..=self.shape.place(end - 1).0 {
                if self.marked[page] {
                    continue;
                }
                if share.taken >= share.most || self.wanted.len() >= self.slots.len() {
                    let first = self.shape.span(page as u32).start.max(start);
                    left = Err(Refused {
                        frame: Samples::new(first),
                    });
                    break 'spans;
                }
                share.taken += 1;
                self.marked[page] = true;
                self.wanted.push(page as u32);
            }
        }
        if pinned {
            self.pinned = share;
        } else {
            self.ahead = share;
        }
        left
    }

    /// Adds every page of a sample that fits its slots, after the ones asked for.
    fn want_whole(&mut self) {
        let pages = self.at.len();
        if self.wanted.is_empty() || pages > self.slots.len() {
            return;
        }
        for page in 0..pages {
            if !self.marked[page] {
                self.marked[page] = true;
                self.wanted.push(page as u32);
            }
        }
    }

    fn step(&mut self) -> Step<'_, S> {
        self.want_whole();
        let marked = &self.marked;
        let unwanted = |slot: &Slot| slot.page == NONE || !marked[slot.page as usize];
        // An empty slot first, then one whose page is not wanted.
        let free = self
            .slots
            .iter()
            .position(|slot| !slot.unanswered && slot.page == NONE)
            .or_else(|| {
                self.slots
                    .iter()
                    .position(|slot| !slot.unanswered && unwanted(slot))
            });
        let mut waiting = false;
        let mut load = None;
        for &page in &self.wanted {
            let at = self.at[page as usize];
            let into = match self.slots.get(at as usize) {
                // Loaded, or on its way.
                Some(slot) if !slot.short => continue,
                // Sent short: it is loaded again where it is, so a page is in one slot.
                Some(slot) => (!slot.unanswered).then_some(at as usize),
                None => free,
            };
            match into {
                Some(slot) => {
                    load = Some((slot as u32, page));
                    break;
                }
                None => waiting = true,
            }
        }
        if let Some((slot, page)) = load {
            return Step::Load(Loading {
                planner: self,
                slot,
                page,
            });
        }
        if waiting {
            return Step::Waiting;
        }
        let empty = self
            .slots
            .iter()
            .position(|slot| !slot.unanswered && slot.page != NONE && unwanted(slot));
        match empty {
            Some(slot) => Step::Empty(Emptying {
                planner: self,
                slot: slot as u32,
            }),
            None => Step::Sent,
        }
    }

    /// Records a swap for `slot` that leaves it with `page`.
    fn send(&mut self, slot: u32, page: u32, short: bool) {
        let place = &mut self.slots[slot as usize];
        if let Some(at) = self
            .at
            .get_mut(place.page as usize)
            .filter(|at| **at == slot)
        {
            *at = NONE;
        }
        if let Some(at) = self.at.get_mut(page as usize) {
            *at = slot;
        }
        *place = Slot {
            page,
            unanswered: true,
            short,
        };
    }
}

/// What is wanted of a sample right now, from [`Planner::plan`].
///
/// The spans are of the sample's stored frames, such as
/// [`TouchedSpans`](tutti_dsp_sample::TouchedSpans) gives, and what lies past its end is left out.
/// Give them in order of priority: the first span's pages are loaded first.
#[derive(Debug)]
pub struct Plan<'p, S> {
    planner: &'p mut Planner<S>,
}

impl<S: Sample> Plan<'_, S> {
    /// Wants the frames about to sound, in the order they are needed. They use the `ahead` slots.
    ///
    /// # Errors
    ///
    /// Returns [`Refused`] when the slots run out. The pages before the refused one stay wanted.
    ///
    /// # Examples
    ///
    /// Three pages do not fit two slots:
    ///
    /// ```
    /// # use core::num::NonZeroUsize;
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_paging::{PageShape, Refused, paging};
    /// # use tutti_units::Samples;
    /// # let shape = PageShape::new(Samples::new(100), ChannelCount::MONO, NonZeroUsize::new(16).unwrap())?;
    /// # let (mut planner, _slots) = paging::<f32>(shape, NonZeroUsize::new(2).unwrap(), 0);
    /// let mut plan = planner.plan();
    /// let refused = plan.ahead(&[Samples::new(0)..Samples::new(48)]);
    /// assert_eq!(refused, Err(Refused { frame: Samples::new(32) }));
    /// # Ok::<(), tutti_dsp_paging::ShapeError>(())
    /// ```
    pub fn ahead(&mut self, spans: &[Range<Samples>]) -> Result<(), Refused> {
        self.planner.want(spans, false)
    }

    /// Wants a place's frames to stay loaded, all of them or none. They use the `pinned` slots.
    ///
    /// A *target* is a place playback can jump to, such as a loop's start. A page already wanted
    /// costs nothing.
    ///
    /// # Errors
    ///
    /// Returns [`Refused`] when they do not all fit. None of the target's pages is wanted by it
    /// then, and a later target may still fit.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::num::NonZeroUsize;
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_paging::{PageShape, paging};
    /// # use tutti_units::Samples;
    /// # let shape = PageShape::new(Samples::new(100), ChannelCount::MONO, NonZeroUsize::new(16).unwrap())?;
    /// # let (mut planner, _slots) = paging::<f32>(shape, NonZeroUsize::new(2).unwrap(), 1);
    /// let mut plan = planner.plan();
    /// // The one pinned slot takes the loop's first page.
    /// assert!(plan.target(&[Samples::new(0)..Samples::new(16)]).is_ok());
    /// // Another page does not fit.
    /// assert!(plan.target(&[Samples::new(64)..Samples::new(80)]).is_err());
    /// # Ok::<(), tutti_dsp_paging::ShapeError>(())
    /// ```
    pub fn target(&mut self, spans: &[Range<Samples>]) -> Result<(), Refused> {
        let planner = &mut *self.planner;
        let (wanted, taken) = (planner.wanted.len(), planner.pinned.taken);
        let left = planner.want(spans, true);
        if left.is_err() {
            for &page in &planner.wanted[wanted..] {
                planner.marked[page as usize] = false;
            }
            planner.wanted.truncate(wanted);
            planner.pinned.taken = taken;
        }
        left
    }

    /// Returns the next thing to do to get the wanted pages loaded.
    ///
    /// See the [crate page](crate#examples) for an example.
    pub fn step(&mut self) -> Step<'_, S> {
        self.planner.step()
    }
}

/// What [`Plan::step`] asks you to do.
#[derive(Debug)]
pub enum Step<'p, S> {
    /// Read a page of the sample and send it. Dropping this changes nothing.
    Load(Loading<'p, S>),
    /// Send a swap that empties a slot, whose page comes back with the answer. Dropping this
    /// changes nothing.
    Empty(Emptying<'p, S>),
    /// A wanted page has no slot until a swap is answered.
    Waiting,
    /// Every wanted page has been sent. Swaps may still be [unanswered](Planner::unanswered).
    Sent,
}

/// A page to load, and the slot it goes to.
#[derive(Debug)]
pub struct Loading<'p, S> {
    planner: &'p mut Planner<S>,
    slot: u32,
    page: u32,
}

impl<'p, S: Sample> Loading<'p, S> {
    /// Returns the frames of the sample to read.
    #[must_use]
    pub fn frames(&self) -> Range<Samples> {
        let span = self.planner.shape.span(self.page);
        Samples::new(span.start)..Samples::new(span.end)
    }

    /// Takes `page` to fill with those frames. They are silent until written.
    ///
    /// # Errors
    ///
    /// Returns the page itself when it is of another [`PageShape`].
    ///
    /// See the [crate page](crate#examples) for an example.
    pub fn fill(self, mut page: Box<Page<S>>) -> Result<Filling<'p, S>, Box<Page<S>>> {
        if page.shape() != self.planner.shape {
            return Err(page);
        }
        page.start(self.page);
        Ok(Filling {
            planner: self.planner,
            slot: self.slot,
            page,
        })
    }
}

/// A page being written. Finish it with [`send`](Self::send) or [`cancel`](Self::cancel).
#[derive(Debug)]
#[must_use = "a page that is neither sent nor cancelled is freed, and nothing is loaded"]
pub struct Filling<'p, S> {
    planner: &'p mut Planner<S>,
    slot: u32,
    page: Box<Page<S>>,
}

impl<S: Sample> Filling<'_, S> {
    /// Returns the frames of one channel to write, or `None` past the sample's channels.
    ///
    /// See the [crate page](crate#examples) for an example.
    pub fn plane_mut(&mut self, channel: usize) -> Option<&mut [S]> {
        self.page.plane_mut(channel)
    }

    /// Keeps only the first `frames` frames, for when reading the file failed part of the way
    /// through.
    ///
    /// The rest are absent, and the planner loads the page again when it is next wanted.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::num::NonZeroUsize;
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_paging::{Page, PageShape, Step, paging};
    /// # use tutti_dsp_sample::FrameAccess;
    /// # use tutti_units::Samples;
    /// # let shape = PageShape::new(Samples::new(100), ChannelCount::MONO, NonZeroUsize::new(16).unwrap())?;
    /// # let (mut planner, mut slots) = paging::<f32>(shape, NonZeroUsize::new(2).unwrap(), 0);
    /// let mut plan = planner.plan();
    /// plan.ahead(&[Samples::new(0)..Samples::new(1)])?;
    /// let Step::Load(loading) = plan.step() else { unreachable!() };
    /// let mut filling = loading.fill(Page::new(shape)).unwrap();
    /// filling.truncate(Samples::new(8)); // Only 8 frames could be read.
    /// slots.install(filling.send());
    /// assert_eq!((slots.get(0, 7), slots.get(0, 8)), (Some(0.0), None));
    /// assert!(!planner.sent(Samples::new(0)..Samples::new(8)));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn truncate(&mut self, frames: Samples) {
        self.page.truncate(frames.get());
    }

    /// Returns the swap that installs the page. The slot waits for an answer from here.
    ///
    /// See the [crate page](crate#examples) for an example.
    #[must_use = "the swap carries the page to the slots"]
    pub fn send(self) -> Swap<S> {
        let short = self.page.len() < self.planner.shape.span(self.page.number()).len();
        self.planner.send(self.slot, self.page.number(), short);
        Swap {
            slot: self.slot,
            page: Some(self.page),
        }
    }

    /// Gives up on the page and returns it, unsent.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::num::NonZeroUsize;
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_paging::{Page, PageShape, Step, paging};
    /// # use tutti_units::Samples;
    /// # let shape = PageShape::new(Samples::new(100), ChannelCount::MONO, NonZeroUsize::new(16).unwrap())?;
    /// # let (mut planner, _slots) = paging::<f32>(shape, NonZeroUsize::new(2).unwrap(), 0);
    /// let mut plan = planner.plan();
    /// plan.ahead(&[Samples::new(0)..Samples::new(1)])?;
    /// let Step::Load(loading) = plan.step() else { unreachable!() };
    /// let page = loading.fill(Page::new(shape)).unwrap().cancel();
    /// // Nothing was sent, so the same page is asked for again.
    /// assert!(matches!(plan.step(), Step::Load(_)));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn cancel(self) -> Box<Page<S>> {
        self.page
    }
}

/// A slot whose page is not wanted.
#[derive(Debug)]
pub struct Emptying<'p, S> {
    planner: &'p mut Planner<S>,
    slot: u32,
}

impl<S: Sample> Emptying<'_, S> {
    /// Returns the swap that empties the slot. The slot waits for an answer from here.
    ///
    /// # Examples
    ///
    /// Once nothing is wanted, the planner takes its pages back:
    ///
    /// ```
    /// # use core::num::NonZeroUsize;
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_paging::{Page, PageShape, Step, paging};
    /// # use tutti_units::Samples;
    /// # let shape = PageShape::new(Samples::new(100), ChannelCount::MONO, NonZeroUsize::new(16).unwrap())?;
    /// # let (mut planner, mut slots) = paging::<f32>(shape, NonZeroUsize::new(2).unwrap(), 0);
    /// let mut plan = planner.plan();
    /// plan.ahead(&[Samples::new(0)..Samples::new(1)])?;
    /// let Step::Load(loading) = plan.step() else { unreachable!() };
    /// let answer = slots.install(loading.fill(Page::new(shape)).unwrap().send());
    /// planner.answered(answer).unwrap();
    ///
    /// let mut plan = planner.plan(); // Nothing wanted now.
    /// let Step::Empty(emptying) = plan.step() else { unreachable!() };
    /// let answer = slots.install(emptying.send());
    /// let page = planner.answered(answer).unwrap();
    /// assert!(page.is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use = "the swap empties the slot"]
    pub fn send(self) -> Swap<S> {
        self.planner.send(self.slot, NONE, false);
        Swap {
            slot: self.slot,
            page: None,
        }
    }
}

#[cfg(test)]
mod tests;
