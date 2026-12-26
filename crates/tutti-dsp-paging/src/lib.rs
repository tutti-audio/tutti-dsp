//! Playing samples too long to keep in memory: pages of their frames kept in a fixed number of
//! slots, and a planner that says which page to load into which slot.
//!
//! A *frame* is one sample of every channel. A page is a run of frames of a sample, as stored, in
//! planes. There are two shapes of it: one long sample read by many readers, and a voice that
//! plays one sample after another.
//!
//! # One sample
//!
//! [`paging`] makes the two ends for one sample, with pages of its format ([`Page`]):
//!
//! - [`Slots`], for the side that reads: it takes a [`Swap`], which puts a page into a slot or
//!   empties it, answers with what the slot had, and is a [`FrameAccess`](tutti_dsp_sample::FrameAccess)
//!   over the pages in it, so [`SampleReader::read_along`](tutti_dsp_sample::SampleReader::read_along)
//!   reads it as it reads a sample in memory. A frame in no slot is absent.
//! - [`Planner`], for the side that loads: it is told the spans of frames wanted, in priority
//!   order, and gives one [`Step`] at a time: a page to fill and send, or a slot to empty. It has
//!   at most one swap unanswered for a slot.
//!
//! # One voice
//!
//! - [`Window`], for the side that reads: [`Window::SLOTS`] slots made once, which take pages of
//!   any sample. [`Window::view`] reads one sample through them, over the part of it that stays in
//!   memory, as a [`FrameAccess`](tutti_dsp_sample::FrameAccess) that
//!   [`SampleReader::read_from`](tutti_dsp_sample::SampleReader::read_from) reads.
//! - [`WindowPlanner`], for the side that loads: told the wanted spans of the samples the voice
//!   plays now, it gives one [`WindowStep`] at a time, and takes back the pages of the samples it
//!   no longer plays.
//! - [`AnyPage`]: a page of up to [`AnyPage::BYTES`] in one of the stored formats a
//!   [`PageSample`] is, so that pages of one format serve every sample of it.
//!
//! # What an instrument says of it
//!
//! [`StreamSettings`] is how much of each sample an instrument keeps in memory and how many files
//! stay open, and [`LateFade`] what a voice gives for a frame that is not there yet: the same for
//! every kind of instrument.
//!
//! # Both
//!
//! **Nothing here is shared between threads.** The two ends are plain values: a swap and its answer
//! are moved from one to the other by the caller, in the order they were made, by any queue that
//! keeps that order. A queue of as many entries as there are slots, each way, is never full.
//!
//! It does no I/O, starts no thread, and knows no transport or time. It does not allocate pages
//! or free them: a caller makes each page and gets it back.
//!
//! [`paging`], [`Page::new`] and [`AnyPage::new`] allocate. No other call allocates, frees, locks or waits. The
//! crate is `no_std` (with `alloc`), has no `unsafe`, and depends on `tutti-dsp-sample`,
//! `tutti-units` and `tutti-buffers`.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of [`Lead`] and [`StreamSettings`].
//!   It enables no `std`.
//!
//! # Examples
//!
//! ```
//! use core::num::NonZeroUsize;
//! use tutti_buffers::ChannelCount;
//! use tutti_dsp_paging::{Page, PageShape, Step, paging};
//! use tutti_dsp_sample::FrameAccess;
//! use tutti_units::Samples;
//!
//! // A mono sample of 100 frames, in pages of 16: two slots for what is about to sound.
//! let shape = PageShape::new(Samples::new(100), ChannelCount::MONO, NonZeroUsize::new(16).unwrap())?;
//! let (mut planner, mut slots) = paging::<f32>(shape, NonZeroUsize::new(2).unwrap(), 0);
//!
//! let mut plan = planner.plan();
//! plan.ahead(&[Samples::new(40)..Samples::new(50)])?;
//! let Step::Load(loading) = plan.step() else { unreachable!("a page is wanted") };
//! assert_eq!(loading.frames(), Samples::new(32)..Samples::new(48));
//! let mut filling = loading.fill(Page::new(shape)).expect("a page of this shape");
//! filling.plane_mut(0).expect("a channel").fill(0.5);
//! let swap = filling.send();
//!
//! // The reading side installs it and answers.
//! let answer = slots.install(swap);
//! assert_eq!(slots.get(0, 40), Some(0.5));
//! assert_eq!(slots.get(0, 48), None);
//! planner.answered(answer).expect("the answer to a swap of this planner");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod any_page;
mod late;
mod page;
mod planner;
mod slots;
mod stream_settings;
mod window;
mod window_planner;

pub use any_page::{AnyPage, PageSample};
pub use late::LateFade;
pub use page::{Page, PageShape, ShapeError};
pub use planner::{Emptying, Filling, Loading, Plan, Planner, Refused, Step};
pub use slots::{Slots, Swap};
pub use stream_settings::{Lead, LeadError, StreamSettings};
pub use window::{SampleId, Window, WindowSwap, WindowView};
pub use window_planner::{
    PagedSample, WindowEmptying, WindowFilling, WindowLoading, WindowPlan, WindowPlanner,
    WindowStep,
};

use core::num::NonZeroUsize;

use tutti_buffers::Sample;

/// The two ends of paging a sample of `shape`: a [`Planner`] and its [`Slots`].
///
/// There are `ahead` slots for what is about to sound and `pinned` for targets that are to stay
/// loaded, such as a loop's start; neither takes the other's. A sample of no more pages than the
/// two together gets one slot a page, any of which either may take.
#[must_use]
pub fn paging<S: Sample>(
    shape: PageShape,
    ahead: NonZeroUsize,
    pinned: usize,
) -> (Planner<S>, Slots<S>) {
    let planner = Planner::new(shape, ahead.get(), pinned);
    let slots = Slots::new(shape, planner.slots());
    (planner, slots)
}

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
