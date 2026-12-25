use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use tutti_buffers::{ChannelCount, Sample};
use tutti_dsp_sample::FrameAccess;
use tutti_units::Samples;

use crate::page::NONE;
use crate::{Page, PageShape};

/// A change to one slot, or the answer to it.
///
/// A [`Planner`](crate::Planner) makes a swap with the page to put in the slot, or with none to
/// empty it. [`Slots::install`] answers with the same slot and the page the slot had before, or
/// none.
#[derive(Debug)]
pub struct Swap<S> {
    pub(crate) slot: u32,
    pub(crate) page: Option<Box<Page<S>>>,
}

impl<S> Swap<S> {
    /// The slot, below the number of slots.
    #[must_use]
    pub fn slot(&self) -> usize {
        self.slot as usize
    }

    /// The page it carries.
    #[must_use]
    pub fn page(&self) -> Option<&Page<S>> {
        self.page.as_deref()
    }
}

/// The slots of one sample's pages, read through [`FrameAccess`].
///
/// A frame is there when a page with it is in a slot; finding it takes one look in a table of the
/// sample's pages, whatever the number of slots.
#[derive(Debug)]
pub struct Slots<S> {
    shape: PageShape,
    slots: Box<[Option<Box<Page<S>>>]>,
    /// The slot each page of the sample is in.
    table: Box<[u32]>,
}

impl<S: Sample> Slots<S> {
    pub(crate) fn new(shape: PageShape, slots: usize) -> Self {
        Self {
            shape,
            slots: (0..slots)
                .map(|_| None)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            table: vec![NONE; shape.pages() as usize].into_boxed_slice(),
        }
    }

    /// The number of slots.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    /// Puts `swap`'s page into its slot, or empties the slot, and returns the answer: the slot and
    /// what it had. Allocates and frees nothing.
    ///
    /// A swap that is not of these slots, its slot out of range or its page of another shape,
    /// changes nothing and is returned as it came.
    #[must_use = "the answer goes back to the planner, with the page"]
    pub fn install(&mut self, swap: Swap<S>) -> Swap<S> {
        let Swap { slot, page } = swap;
        let fits = page.as_ref().is_none_or(|page| page.shape() == self.shape);
        let Some(place) = self.slots.get_mut(slot as usize).filter(|_| fits) else {
            return Swap { slot, page };
        };
        let old = core::mem::replace(place, page);
        // The page that left may be in another slot by now.
        if let Some(entry) = old
            .as_ref()
            .and_then(|old| self.table.get_mut(old.number() as usize))
            .filter(|entry| **entry == slot)
        {
            *entry = NONE;
        }
        if let Some(entry) = place
            .as_ref()
            .and_then(|new| self.table.get_mut(new.number() as usize))
        {
            *entry = slot;
        }
        Swap { slot, page: old }
    }
}

impl<S: Sample> FrameAccess for Slots<S> {
    type Sample = S;

    fn frames(&self) -> Samples {
        self.shape.frames()
    }

    fn channels(&self) -> ChannelCount {
        self.shape.channels()
    }

    #[inline]
    fn get(&self, channel: usize, frame: usize) -> Option<S> {
        let (page, into) = self.shape.place(frame);
        let slot = *self.table.get(page)?;
        self.slots.get(slot as usize)?.as_ref()?.get(channel, into)
    }

    /// The rest of the frame's page.
    #[inline]
    fn frames_from(&self, channel: usize, frame: usize) -> Option<&[S]> {
        let (page, into) = self.shape.place(frame);
        let slot = *self.table.get(page)?;
        self.slots
            .get(slot as usize)?
            .as_ref()?
            .frames_from(channel, into)
    }
}

#[cfg(test)]
mod tests;
