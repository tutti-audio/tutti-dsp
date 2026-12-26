//! Play recordings too long to keep in memory, loading them a piece at a time.
//!
//! A long recording stays on disk, and only the part about to be heard is in memory. That part is
//! kept in *pages*, runs of a few thousand frames (a *frame* is one time step of audio, one value
//! for each channel). A fixed number of *slots* holds them. A *planner* says which page to load
//! next into which slot.
//!
//! # Which side runs where
//!
//! The crate has two sides, and you run them on two threads:
//!
//! - The **reading side**, [`Slots`] or a [`Window`], belongs to the audio thread. It installs
//!   pages and reads them, and never allocates, frees, locks or waits.
//! - The **loading side**, [`Planner`] or [`WindowPlanner`], belongs to a thread that may read
//!   files. It makes the pages, fills them and takes them back.
//!
//! Nothing is shared between the two. You move a [`Swap`] from the loading side to the reading
//! side, and its answer back, in any queue that keeps the order. A queue with as many places as
//! there are slots, each way, is never full.
//!
//! The crate does no file I/O, starts no thread, and knows no clock or transport.
//!
//! # Examples
//!
//! One sample, in one thread, with comments saying which side does what:
//!
//! ```
//! use core::num::NonZeroUsize;
//! use tutti_dsp_paging::tutti_buffers::ChannelCount;
//! use tutti_dsp_paging::tutti_dsp_sample::FrameAccess;
//! use tutti_dsp_paging::tutti_units::Samples;
//! use tutti_dsp_paging::{Page, PageShape, Step, paging};
//!
//! // A mono sample of 100 frames in pages of 16, with two slots.
//! let shape = PageShape::new(Samples::new(100), ChannelCount::MONO, NonZeroUsize::new(16).unwrap())?;
//! let (mut planner, mut slots) = paging::<f32>(shape, NonZeroUsize::new(2).unwrap(), 0);
//!
//! // Loading side: say which frames are about to sound, and load the page asked for.
//! let mut plan = planner.plan();
//! plan.ahead(&[Samples::new(40)..Samples::new(50)])?;
//! let Step::Load(loading) = plan.step() else { unreachable!("a page is wanted") };
//! assert_eq!(loading.frames(), Samples::new(32)..Samples::new(48));
//! let mut filling = loading.fill(Page::new(shape)).expect("a page of this shape");
//! filling.plane_mut(0).expect("a channel").fill(0.5); // Read the file here.
//! let swap = filling.send();
//!
//! // Reading side: install the page and answer.
//! let answer = slots.install(swap);
//! assert_eq!(slots.get(0, 40), Some(0.5));
//! assert_eq!(slots.get(0, 48), None); // Not loaded yet.
//!
//! // Loading side: take the answer.
//! planner.answered(answer).expect("the answer to a swap of this planner");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Which should you use?
//!
//! For **one long sample** read by many voices:
//!
//! - [`paging`]: makes the pair for one sample, with pages of its format ([`Page`]).
//! - [`Slots`] is a [`FrameAccess`](tutti_dsp_sample::FrameAccess), so
//!   [`SampleReader::read_along`](tutti_dsp_sample::SampleReader::read_along) reads it as it reads
//!   a sample in memory.
//! - [`Planner`] is told the frames wanted and gives one [`Step`] at a time.
//!
//! For **one voice that plays one sample after another**:
//!
//! - [`Window`]: [`Window::SLOTS`] slots made once, which take pages of any sample.
//! - [`Window::view`]: one sample as a [`FrameAccess`](tutti_dsp_sample::FrameAccess), over the
//!   part of it that always stays in memory, for
//!   [`SampleReader::read_from`](tutti_dsp_sample::SampleReader::read_from).
//! - [`WindowPlanner`]: plans the loading for the samples the voice plays now, and takes back the
//!   pages of those it no longer plays.
//! - [`AnyPage`]: a page that any sample of its format can use.
//!
//! For an **instrument**, such as a sampled piano:
//!
//! - [`StreamSettings`]: how much of each sample stays in memory, and how many files stay open.
//! - [`LateFade`]: what a voice plays when a page is late, so that it does not click.
//!
//! # Allocation
//!
//! [`paging`], [`Page::new`] and [`AnyPage::new`] allocate, and so does cloning a [`Page`]. The
//! other calls do not allocate, free, lock or wait. The crate makes no pages of its own: you make
//! each one and get it back.
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of [`Lead`] and [`StreamSettings`].
//!   It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std` (with `alloc`) and has no `unsafe` code.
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

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The sample reading traits and types pages are read with, re-exported.
pub use tutti_dsp_sample;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

use core::num::NonZeroUsize;

use tutti_buffers::Sample;

/// Creates the loading side and the reading side for a sample of `shape`: a [`Planner`] and its
/// [`Slots`].
///
/// There are `ahead` slots for what is about to sound, and `pinned` slots for places that must stay
/// loaded, such as the start of a loop. Neither kind takes the other's. A sample of no more pages
/// than the two together gets one slot a page, which either kind may take.
///
/// This allocates.
///
/// # Examples
///
/// A sample of 100 frames in pages of 16 is 7 pages, so 2 + 1 slots are 3:
///
/// ```
/// # use core::num::NonZeroUsize;
/// # use tutti_buffers::ChannelCount;
/// # use tutti_dsp_paging::{PageShape, paging};
/// # use tutti_units::Samples;
/// # let shape = PageShape::new(Samples::new(100), ChannelCount::MONO, NonZeroUsize::new(16).unwrap())?;
/// let (planner, slots) = paging::<f32>(shape, NonZeroUsize::new(2).unwrap(), 1);
/// assert_eq!((planner.slots(), slots.slots()), (3, 3));
/// # Ok::<(), tutti_dsp_paging::ShapeError>(())
/// ```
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
