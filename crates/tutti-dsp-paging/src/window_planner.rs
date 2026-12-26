//! [`WindowPlanner`]: what to load into a [`Window`], slot by slot.

use alloc::boxed::Box;
use core::ops::Range;

use tutti_units::Samples;

use crate::{AnyPage, PageSample, PageShape, Refused, SampleId, Window, WindowSwap};

const SLOTS: usize = Window::SLOTS;

/// A sample as a [`WindowPlanner`] is told of it.
#[derive(Clone, Copy, Debug)]
pub struct PagedSample<'a> {
    /// Which sample.
    pub sample: SampleId,
    /// Its pages: [`AnyPage::shape`] of its format, length and width.
    pub shape: PageShape,
    /// The spans of it that stay in memory beside the window, apart and not touching one
    /// another. A page that lies in one is not loaded.
    pub resident: &'a [Range<Samples>],
}

/// A page's place: a sample and the frames of one page of it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Place {
    sample: SampleId,
    start: u32,
    len: u32,
}

/// What the planner knows of a slot.
#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    /// The page the slot has once every swap sent for it is installed.
    place: Option<Place>,
    /// Whether a swap for it has no answer yet.
    unanswered: bool,
    /// Whether that page was sent with fewer frames than it has.
    short: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct Want {
    place: Place,
    shape: Option<PageShape>,
    /// The first frame of the page that was asked for and is not resident.
    needed: u32,
}

/// Says which page to load into which slot of one [`Window`], and which slot to empty, so that
/// the wanted frames of the samples a voice plays come to be in it.
///
/// Each time what is wanted may have changed, a caller takes a [`WindowPlan`] from
/// [`plan`](Self::plan), tells it the wanted spans, and takes [`WindowStep`]s from it. Every
/// answer to a swap goes to [`answered`](Self::answered).
///
/// - A slot has at most one unanswered swap, so at most [`Window::SLOTS`] swaps are on their way,
///   and as many answers.
/// - A wanted page is loaded into an empty slot, or else replaces one that is not wanted. A slot
///   whose page is of a sample no longer played is one that is not wanted: once its swap is
///   answered it is taken back.
/// - Slots are emptied when every wanted page has been sent. With nothing wanted, all of them
///   are.
///
/// The caller has the pages, and gets each back with the answer that takes it out of its slot.
///
/// It is one voice's, and of a size fixed by the slots: no sample's length comes into it, and
/// nothing is allocated, here or by [`plan`](Self::plan).
#[derive(Debug, Default)]
pub struct WindowPlanner {
    slots: [Slot; SLOTS],
    wanted: [Want; SLOTS],
    /// How many of `wanted` are.
    wants: usize,
}

impl WindowPlanner {
    /// A planner of an empty window.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts over with nothing wanted.
    pub fn plan(&mut self) -> WindowPlan<'_> {
        self.wants = 0;
        WindowPlan { planner: self }
    }

    /// The swaps sent that have no answer yet.
    #[must_use]
    pub fn unanswered(&self) -> usize {
        self.slots.iter().filter(|slot| slot.unanswered).count()
    }

    /// Takes the answer to a swap, and returns the page the slot had, which is the caller's again.
    ///
    /// # Errors
    ///
    /// The swap itself, when its slot has no unanswered swap: it is not an answer to one of this
    /// planner's.
    pub fn answered(&mut self, answer: WindowSwap) -> Result<Option<Box<AnyPage>>, WindowSwap> {
        match self.slots.get_mut(answer.slot()) {
            Some(slot) if slot.unanswered => {
                slot.unanswered = false;
                Ok(answer.page)
            }
            _ => Err(answer),
        }
    }

    fn wanted(&self) -> &[Want] {
        &self.wanted[..self.wants]
    }

    fn step(&mut self) -> WindowStep<'_> {
        let wanted = self.wanted();
        let unwanted = |slot: &Slot| {
            slot.place
                .is_none_or(|place| wanted.iter().all(|want| want.place != place))
        };
        // An empty slot first, then one whose page is not wanted.
        let free = self
            .slots
            .iter()
            .position(|slot| !slot.unanswered && slot.place.is_none())
            .or_else(|| {
                self.slots
                    .iter()
                    .position(|slot| !slot.unanswered && unwanted(slot))
            });
        let mut waiting = false;
        let mut load = None;
        for want in wanted {
            let has = self
                .slots
                .iter()
                .position(|slot| slot.place == Some(want.place));
            let into = match has {
                // Loaded, or on its way.
                Some(at) if !self.slots[at].short => continue,
                // Sent short: it is loaded again where it is, so a page is in one slot.
                Some(at) => (!self.slots[at].unanswered).then_some(at),
                None => free,
            };
            match into {
                Some(slot) => {
                    load = Some((slot, *want));
                    break;
                }
                None => waiting = true,
            }
        }
        let empty = self
            .slots
            .iter()
            .position(|slot| !slot.unanswered && slot.place.is_some() && unwanted(slot));
        if let Some((slot, want)) = load {
            return WindowStep::Load(WindowLoading {
                planner: self,
                slot,
                want,
            });
        }
        if waiting {
            return WindowStep::Waiting;
        }
        match empty {
            Some(slot) => WindowStep::Empty(WindowEmptying {
                planner: self,
                slot,
            }),
            None => WindowStep::Sent,
        }
    }

    /// Records a swap for `slot` that leaves it with `place`.
    fn send(&mut self, slot: usize, place: Option<Place>, short: bool) {
        self.slots[slot] = Slot {
            place,
            unanswered: true,
            short,
        };
    }
}

/// What is wanted in a window, from [`WindowPlanner::plan`].
#[derive(Debug)]
pub struct WindowPlan<'p> {
    planner: &'p mut WindowPlanner,
}

impl WindowPlan<'_> {
    /// Wants the pages of `spans` of `of`, after what is already wanted: span by span as given,
    /// and each from its start, which is the order they are loaded in. What lies past the
    /// sample's end or in its resident spans is left out. It takes time in the slots and in the
    /// spans given, whatever their length.
    ///
    /// # Errors
    ///
    /// [`Refused`] when the slots run out, with the first frame left out. The pages before it
    /// stay wanted.
    pub fn want(&mut self, of: &PagedSample<'_>, spans: &[Range<Samples>]) -> Result<(), Refused> {
        let planner = &mut *self.planner;
        // A read position counts fewer than 2^32 frames.
        let narrow = |frames: usize| u32::try_from(frames).unwrap_or(u32::MAX);
        let frames = of.shape.frames().get();
        let page = of.shape.page_frames().get();
        for span in spans {
            let end = span.end.get().min(frames);
            let mut at = span.start.get();
            while at < end {
                if let Some(resident) = of
                    .resident
                    .iter()
                    .find(|r| r.start.get() <= at && at < r.end.get())
                {
                    at = resident.end.get();
                    continue;
                }
                let start = at - at % page;
                let next = start + page;
                let place = Place {
                    sample: of.sample,
                    start: narrow(start),
                    len: narrow(next.min(frames) - start),
                };
                if planner.wanted().iter().all(|want| want.place != place) {
                    let Some(want) = planner.wanted.get_mut(planner.wants) else {
                        return Err(Refused {
                            frame: Samples::new(at),
                        });
                    };
                    *want = Want {
                        place,
                        shape: Some(of.shape),
                        needed: narrow(at),
                    };
                    planner.wants += 1;
                }
                at = next;
            }
        }
        Ok(())
    }

    /// The next thing to do towards having the wanted pages loaded.
    pub fn step(&mut self) -> WindowStep<'_> {
        self.planner.step()
    }
}

/// What [`WindowPlan::step`] asks for.
#[derive(Debug)]
pub enum WindowStep<'p> {
    /// Read a page of a sample and send it. Dropping this changes nothing.
    Load(WindowLoading<'p>),
    /// Send a swap that empties a slot, whose page comes back with the answer. Dropping this
    /// changes nothing.
    Empty(WindowEmptying<'p>),
    /// A wanted page has no slot until a swap is answered.
    Waiting,
    /// Every wanted page has been sent. Swaps may still be
    /// [unanswered](WindowPlanner::unanswered).
    Sent,
}

/// A page to load, and the slot it goes to.
#[derive(Debug)]
pub struct WindowLoading<'p> {
    planner: &'p mut WindowPlanner,
    slot: usize,
    want: Want,
}

impl<'p> WindowLoading<'p> {
    /// The sample to read.
    #[must_use]
    pub fn sample(&self) -> SampleId {
        self.want.place.sample
    }

    /// The frames of it to read.
    #[must_use]
    pub fn frames(&self) -> Range<Samples> {
        let Place { start, len, .. } = self.want.place;
        Samples::new(start as usize)..Samples::new(start as usize + len as usize)
    }

    /// The first of those frames that was asked for and is not resident: how soon this page is
    /// short of.
    #[must_use]
    pub fn needed(&self) -> Samples {
        Samples::new(self.want.needed as usize)
    }

    /// Takes `page` to fill with those frames, which are silent until written.
    ///
    /// # Errors
    ///
    /// The page itself, when it has no room for a page of the sample's shape.
    pub fn fill(self, mut page: Box<AnyPage>) -> Result<WindowFilling<'p>, Box<AnyPage>> {
        let Place { sample, start, len } = self.want.place;
        let Some(shape) = self.want.shape.filter(|&shape| page.fits(shape)) else {
            return Err(page);
        };
        page.begin(sample, shape, start..start + len);
        Ok(WindowFilling {
            planner: self.planner,
            slot: self.slot,
            place: self.want.place,
            page,
        })
    }
}

/// A page being written. It is [sent](Self::send) or [cancelled](Self::cancel).
#[derive(Debug)]
#[must_use = "a page that is neither sent nor cancelled is freed, and nothing is loaded"]
pub struct WindowFilling<'p> {
    planner: &'p mut WindowPlanner,
    slot: usize,
    place: Place,
    page: Box<AnyPage>,
}

impl WindowFilling<'_> {
    /// The frames of one channel, to write, or `None` past the sample's channels or for another
    /// format than the page's.
    pub fn plane_mut<S: PageSample>(&mut self, channel: usize) -> Option<&mut [S]> {
        self.page.plane_mut(channel)
    }

    /// Keeps only the first `frames` frames, for a source that failed part of the way through. The
    /// rest are absent, and the planner loads the page again when it is next wanted.
    pub fn truncate(&mut self, frames: Samples) {
        self.page.truncate(frames.get());
    }

    /// The swap that installs the page. The slot is unanswered from here.
    #[must_use = "the swap carries the page to the window"]
    pub fn send(self) -> WindowSwap {
        let short = self.page.len() < self.place.len;
        self.planner.send(self.slot, Some(self.place), short);
        WindowSwap {
            // A slot is below `Window::SLOTS`.
            slot: self.slot as u8,
            page: Some(self.page),
        }
    }

    /// Gives the page up unsent.
    #[must_use]
    pub fn cancel(self) -> Box<AnyPage> {
        self.page
    }
}

/// A slot whose page is not wanted.
#[derive(Debug)]
pub struct WindowEmptying<'p> {
    planner: &'p mut WindowPlanner,
    slot: usize,
}

impl WindowEmptying<'_> {
    /// The swap that empties the slot. The slot is unanswered from here.
    #[must_use = "the swap empties the slot"]
    pub fn send(self) -> WindowSwap {
        self.planner.send(self.slot, None, false);
        WindowSwap {
            // A slot is below `Window::SLOTS`.
            slot: self.slot as u8,
            page: None,
        }
    }
}

#[cfg(test)]
mod tests;
