//! [`WindowPlanner`]: what to load into a [`Window`], slot by slot.

use alloc::boxed::Box;
use core::ops::Range;

use tutti_units::Samples;

use crate::{AnyPage, PageSample, PageShape, Refused, SampleId, Window, WindowSwap};

const SLOTS: usize = Window::SLOTS;

/// What you tell a [`WindowPlanner`] about a sample.
#[derive(Clone, Copy, Debug)]
pub struct PagedSample<'a> {
    /// Which sample.
    pub sample: SampleId,
    /// Its pages: [`AnyPage::shape`] of its format, length and channels.
    pub shape: PageShape,
    /// The spans of it that stay in memory beside the window, apart and not touching one another. A
    /// page that lies in one is not loaded.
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

/// The loading side for one voice: says which page to load into which slot of its [`Window`].
///
/// Each time what you want may have changed, take a [`WindowPlan`] from [`plan`](Self::plan), tell
/// it the frames you want, and take [`WindowStep`]s from it. Give every answer to a swap to
/// [`answered`](Self::answered). Its size is fixed by the slots, and nothing is allocated.
///
/// # Examples
///
/// A voice playing a sample whose first page stays in memory. The comments say which thread does
/// what:
///
/// ```
/// use tutti_buffers::{ChannelCount, SampleFormat};
/// use tutti_dsp_paging::{AnyPage, PagedSample, SampleId, Window, WindowPlanner, WindowStep};
/// use tutti_dsp_sample::FrameAccess;
/// use tutti_units::Samples;
///
/// // The first 16384 frames of a 100000-frame sample, always in memory.
/// struct Head(Vec<f32>);
///
/// impl FrameAccess for Head {
///     type Sample = f32;
///
///     fn frames(&self) -> Samples {
///         Samples::new(100_000)
///     }
///
///     fn channels(&self) -> ChannelCount {
///         ChannelCount::MONO
///     }
///
///     fn get(&self, _channel: usize, frame: usize) -> Option<f32> {
///         self.0.get(frame).copied()
///     }
/// }
///
/// let head = Head(vec![0.25; 16_384]);
/// let id = SampleId { instrument: 1, sample: 0 };
/// let resident = [Samples::ZERO..Samples::new(16_384)];
/// let of = PagedSample {
///     sample: id,
///     shape: AnyPage::shape(SampleFormat::F32, head.frames(), head.channels())?,
///     resident: &resident,
/// };
/// let mut planner = WindowPlanner::new();
/// let mut window = Window::new();
///
/// // Loading side: the voice is about to play past the head.
/// let mut plan = planner.plan();
/// plan.want(&of, &[Samples::ZERO..Samples::new(20_000)])?;
/// let WindowStep::Load(loading) = plan.step() else { unreachable!("a page is wanted") };
/// assert_eq!(loading.sample(), id);
/// assert_eq!(loading.frames(), Samples::new(16_384)..Samples::new(32_768));
/// let page = AnyPage::new(SampleFormat::F32).unwrap();
/// let mut filling = loading.fill(page).expect("room for the sample");
/// filling.plane_mut::<f32>(0).expect("a channel").fill(0.5); // Read the file here.
/// let swap = filling.send();
///
/// // Audio thread: install the page, answer, and read through the window.
/// let answer = window.install(swap);
/// let view = window.view(id, &head);
/// assert_eq!(view.get(0, 100), Some(0.25)); // From the head.
/// assert_eq!(view.get(0, 20_000), Some(0.5)); // From the page.
/// assert_eq!(view.get(0, 40_000), None); // Not loaded.
///
/// // Loading side: take the answer.
/// assert!(planner.answered(answer).unwrap().is_none());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Rules it follows
///
/// - A slot has at most one swap without an answer. So at most [`Window::SLOTS`] swaps are on their
///   way, and as many answers.
/// - A wanted page goes into an empty slot, or else replaces one that is not wanted. A slot whose
///   page is of a sample no longer played is not wanted: once its swap is answered it is taken
///   back.
/// - Slots are emptied once every wanted page has been sent. With nothing wanted, all of them are.
/// - You have the pages, and get each back with the answer that takes it out of its slot.
#[derive(Debug, Default)]
pub struct WindowPlanner {
    slots: [Slot; SLOTS],
    wanted: [Want; SLOTS],
    /// How many of `wanted` are.
    wants: usize,
}

impl WindowPlanner {
    /// Creates a planner of an empty window.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts over with nothing wanted.
    pub fn plan(&mut self) -> WindowPlan<'_> {
        self.wants = 0;
        WindowPlan { planner: self }
    }

    /// Returns how many swaps have been sent and not yet answered.
    #[must_use]
    pub fn unanswered(&self) -> usize {
        self.slots.iter().filter(|slot| slot.unanswered).count()
    }

    /// Takes the answer to a swap, and returns the page the slot had, which is yours again.
    ///
    /// # Errors
    ///
    /// Returns the swap itself when its slot has no swap waiting for an answer: it is not an answer
    /// to one of this planner's.
    ///
    /// See [`WindowPlanner`] for an example.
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

/// What is wanted in a window right now, from [`WindowPlanner::plan`].
#[derive(Debug)]
pub struct WindowPlan<'p> {
    planner: &'p mut WindowPlanner,
}

impl WindowPlan<'_> {
    /// Wants the pages of `spans` of the sample `of`, after what is already wanted.
    ///
    /// Pages load in the order given: span by span, and each span from its start. What lies past
    /// the sample's end or in its resident spans is left out. It takes time in the slots and in the
    /// spans given, whatever their length.
    ///
    /// # Errors
    ///
    /// Returns [`Refused`] with the first frame left out, when the slots run out. The pages before
    /// it stay wanted.
    ///
    /// See [`WindowPlanner`] for an example.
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

    /// Returns the next thing to do to get the wanted pages loaded.
    pub fn step(&mut self) -> WindowStep<'_> {
        self.planner.step()
    }
}

/// What [`WindowPlan::step`] asks you to do.
#[derive(Debug)]
pub enum WindowStep<'p> {
    /// Read a page of a sample and send it. Dropping this changes nothing.
    Load(WindowLoading<'p>),
    /// Send a swap that empties a slot, whose page comes back with the answer. Dropping this
    /// changes nothing.
    Empty(WindowEmptying<'p>),
    /// A wanted page has no slot until a swap is answered.
    Waiting,
    /// Every wanted page has been sent. Swaps may still be [unanswered](WindowPlanner::unanswered).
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
    /// Returns the sample to read.
    #[must_use]
    pub fn sample(&self) -> SampleId {
        self.want.place.sample
    }

    /// Returns the frames of it to read.
    #[must_use]
    pub fn frames(&self) -> Range<Samples> {
        let Place { start, len, .. } = self.want.place;
        Samples::new(start as usize)..Samples::new(start as usize + len as usize)
    }

    /// Returns the first of those frames that was asked for and is not resident.
    ///
    /// It says how soon the page is needed, so you can load the most urgent first across voices.
    #[must_use]
    pub fn needed(&self) -> Samples {
        Samples::new(self.want.needed as usize)
    }

    /// Takes `page` to fill with those frames. They are silent until written.
    ///
    /// # Errors
    ///
    /// Returns the page itself when it has no room for a page of the sample's shape.
    ///
    /// See [`WindowPlanner`] for an example.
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

/// A page being written. Finish it with [`send`](Self::send) or [`cancel`](Self::cancel).
#[derive(Debug)]
#[must_use = "a page that is neither sent nor cancelled is freed, and nothing is loaded"]
pub struct WindowFilling<'p> {
    planner: &'p mut WindowPlanner,
    slot: usize,
    place: Place,
    page: Box<AnyPage>,
}

impl WindowFilling<'_> {
    /// Returns the frames of one channel to write.
    ///
    /// Returns `None` past the sample's channels, or for another format than the page's.
    ///
    /// See [`WindowPlanner`] for an example.
    pub fn plane_mut<S: PageSample>(&mut self, channel: usize) -> Option<&mut [S]> {
        self.page.plane_mut(channel)
    }

    /// Keeps only the first `frames` frames, for when reading the file failed part of the way
    /// through.
    ///
    /// The rest are absent, and the planner loads the page again when it is next wanted.
    ///
    /// See [`Filling::truncate`](crate::Filling::truncate) for an example of the same rule.
    pub fn truncate(&mut self, frames: Samples) {
        self.page.truncate(frames.get());
    }

    /// Returns the swap that installs the page. The slot waits for an answer from here.
    ///
    /// See [`WindowPlanner`] for an example.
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

    /// Gives up on the page and returns it, unsent.
    ///
    /// See [`Filling::cancel`](crate::Filling::cancel) for an example of the same rule.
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
    /// Returns the swap that empties the slot. The slot waits for an answer from here.
    ///
    /// See [`Emptying::send`](crate::Emptying::send) for an example of the same rule.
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
