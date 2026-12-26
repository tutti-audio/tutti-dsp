//! [`Window`]: the slots one voice reads pages of its samples from.

use alloc::boxed::Box;
use core::cell::Cell;

use tutti_buffers::ChannelCount;
use tutti_dsp_sample::FrameAccess;
use tutti_units::Samples;

use crate::{AnyPage, PageSample};

/// Which sample a page is of: an instrument, told from every other the voice may play by a number
/// its owner gives it, and a sample of it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SampleId {
    /// The instrument.
    pub instrument: u64,
    /// The sample of the instrument.
    pub sample: u32,
}

/// A change to one slot of a [`Window`], or the answer to it.
///
/// A [`WindowPlanner`](crate::WindowPlanner) makes a swap with the page to put in the slot, or
/// with none to empty it. [`Window::install`] answers with the same slot and the page the slot had
/// before, or none.
#[derive(Debug)]
pub struct WindowSwap {
    pub(crate) slot: u8,
    pub(crate) page: Option<Box<AnyPage>>,
}

impl WindowSwap {
    /// The slot, below [`Window::SLOTS`].
    #[must_use]
    pub fn slot(&self) -> usize {
        usize::from(self.slot)
    }

    /// The page it carries.
    #[must_use]
    pub fn page(&self) -> Option<&AnyPage> {
        self.page.as_deref()
    }
}

/// What a lookup compares: whose frames a slot has, and which. A `len` of 0 is no frames.
#[derive(Clone, Copy, Debug, Default)]
struct Tag {
    sample: SampleId,
    start: u32,
    len: u32,
}

/// The pages one voice has, in [`SLOTS`](Self::SLOTS) slots, of whatever samples: the side that
/// reads of a [`WindowPlanner`](crate::WindowPlanner).
///
/// It is made once and plays any sample: nothing in it is sized from one, and each page says
/// which sample and which frames it has. [`view`](Self::view) reads one sample through it.
///
/// Nothing here allocates, frees, locks or waits.
#[derive(Debug, Default)]
pub struct Window {
    tags: [Tag; Window::SLOTS],
    pages: [Option<Box<AnyPage>>; Window::SLOTS],
}

impl Window {
    /// The slots of a window.
    pub const SLOTS: usize = 32;

    /// A window with nothing in it.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Puts `swap`'s page into its slot, or empties the slot, and returns the answer: the slot
    /// and what it had.
    #[must_use = "the answer goes back to the planner, with the page"]
    pub fn install(&mut self, swap: WindowSwap) -> WindowSwap {
        let WindowSwap { slot, page } = swap;
        let at = usize::from(slot) % Self::SLOTS;
        self.tags[at] = page.as_ref().map_or_else(Tag::default, |page| Tag {
            sample: page.sample(),
            start: page.start(),
            len: page.len(),
        });
        let old = core::mem::replace(&mut self.pages[at], page);
        WindowSwap { slot, page: old }
    }

    /// The sample `sample` as a [`FrameAccess`]: each frame from `resident`, the part of it that
    /// stays in memory, or else from the pages here.
    ///
    /// `resident` gives the sample's length and width and answers `None` for the frames it does
    /// not have. A page of another format than `resident`'s is not read.
    #[must_use]
    pub fn view<'a, R: FrameAccess + ?Sized>(
        &'a self,
        sample: SampleId,
        resident: &'a R,
    ) -> WindowView<'a, R> {
        WindowView {
            window: self,
            sample,
            resident,
            last: Cell::new(0),
        }
    }
}

/// One sample read through a [`Window`], from [`Window::view`].
///
/// Finding a frame outside `resident` takes one comparison while it is in the page the last one
/// was in, and one for each slot otherwise.
#[derive(Debug)]
pub struct WindowView<'a, R: ?Sized> {
    window: &'a Window,
    sample: SampleId,
    resident: &'a R,
    /// The slot the last frame was found in.
    last: Cell<usize>,
}

impl<R: FrameAccess + ?Sized> WindowView<'_, R>
where
    R::Sample: PageSample,
{
    /// The frames of `channel` from `frame` to the end of the page that has it.
    #[inline]
    fn paged(&self, channel: usize, frame: usize) -> Option<&[R::Sample]> {
        let frame = u32::try_from(frame).ok()?;
        let has = |tag: &Tag| frame.wrapping_sub(tag.start) < tag.len && tag.sample == self.sample;
        let mut slot = self.last.get();
        if !has(&self.window.tags[slot]) {
            slot = self.window.tags.iter().position(has)?;
            self.last.set(slot);
        }
        let page = self.window.pages[slot].as_ref()?;
        page.frames_from(channel, frame - page.start())
    }
}

impl<R: FrameAccess + ?Sized> FrameAccess for WindowView<'_, R>
where
    R::Sample: PageSample,
{
    type Sample = R::Sample;

    #[inline]
    fn frames(&self) -> Samples {
        self.resident.frames()
    }

    #[inline]
    fn channels(&self) -> ChannelCount {
        self.resident.channels()
    }

    #[inline]
    fn get(&self, channel: usize, frame: usize) -> Option<R::Sample> {
        match self.resident.get(channel, frame) {
            Some(value) => Some(value),
            None => self.paged(channel, frame)?.first().copied(),
        }
    }

    #[inline]
    fn frames_from(&self, channel: usize, frame: usize) -> Option<&[R::Sample]> {
        match self.resident.frames_from(channel, frame) {
            Some(frames) => Some(frames),
            None => self.paged(channel, frame),
        }
    }
}
