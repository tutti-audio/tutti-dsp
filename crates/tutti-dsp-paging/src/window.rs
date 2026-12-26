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
            here: Cell::new(Stretch::default()),
        }
    }
}

/// A stretch of one sample as a window has it: the frames of the page in `slot`, or, with `slot`
/// past the last, frames none of which any slot has. The default has no frames.
#[derive(Clone, Copy, Debug, Default)]
struct Stretch {
    start: u32,
    len: u32,
    slot: u32,
}

/// One sample read through a [`Window`], from [`Window::view`].
///
/// Finding a frame outside `resident` takes one comparison while it is in the same stretch of the
/// sample as the last one: a page, or all that lies between two pages the window has of it. Going
/// to another stretch takes a look at every slot, two where no slot has the frame.
#[derive(Debug)]
pub struct WindowView<'a, R: ?Sized> {
    window: &'a Window,
    sample: SampleId,
    resident: &'a R,
    /// The stretch the last frame looked for is in. It stays true while the view lives, since the
    /// view borrows the window.
    here: Cell<Stretch>,
}

impl<R: FrameAccess + ?Sized> WindowView<'_, R>
where
    R::Sample: PageSample,
{
    /// The frames of `channel` from `frame` to the end of the page that has it.
    #[inline]
    fn paged(&self, channel: usize, frame: usize) -> Option<&[R::Sample]> {
        let frame = u32::try_from(frame).ok()?;
        let Stretch {
            mut start,
            len,
            mut slot,
        } = self.here.get();
        if frame.wrapping_sub(start) >= len {
            (start, slot) = self.seek(frame);
        }
        let page = self.window.pages.get(slot as usize)?.as_ref()?;
        page.frames_from(channel, frame - start)
    }

    /// Finds the stretch `frame` is in, keeps it, and gives its start and slot: the page of the first slot that has it, or
    /// else as far round it as no slot has a frame of this sample. Out of line, so that reading on
    /// within a stretch stays as small as it can be.
    #[inline(never)]
    fn seek(&self, frame: u32) -> (u32, u32) {
        let has = |tag: &Tag| frame.wrapping_sub(tag.start) < tag.len && tag.sample == self.sample;
        let found = self.window.tags.iter().position(has);
        let stretch = match found {
            Some(slot) => Stretch {
                start: self.window.tags[slot].start,
                len: self.window.tags[slot].len,
                slot: slot as u32,
            },
            None => self.gap_round(frame),
        };
        self.here.set(stretch);
        (stretch.start, stretch.slot)
    }

    /// The widest stretch round `frame`, which no slot has, that no slot has a frame of.
    fn gap_round(&self, frame: u32) -> Stretch {
        let (mut from, mut to) = (0, u32::MAX);
        let ours = |tag: &&Tag| tag.len > 0 && tag.sample == self.sample;
        for tag in self.window.tags.iter().filter(ours) {
            // A page that starts no later than `frame` and has not got it ends before it.
            if tag.start > frame {
                to = to.min(tag.start);
            } else {
                from = from.max(tag.start + tag.len);
            }
        }
        Stretch {
            start: from,
            len: to - from,
            slot: Window::SLOTS as u32,
        }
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
