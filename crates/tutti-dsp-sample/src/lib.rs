//! Reading a stored sample at a fractional position that moves by a rate, and looping it: the
//! read of a sampler or a wavetable voice.
//!
//! After Julius O. Smith, *Digital Audio Resampling Home Page*,
//! <https://ccrma.stanford.edu/~jos/resample/>, and, for the loop points and sample modes, the
//! SoundFont 2.04 specification (sections 6.3, 7.10, 8.1.2 and 9.1.2). A *frame* is one sample of
//! every channel.
//!
//! - A [`SampleLayout`] says which part of a sample plays and how: a region, a [`LoopMode`] (none,
//!   continuous, or until the release) and a [`Direction`]. A [`Loop`] has a [`LoopType`]
//!   (forward, alternating or backward), a count of repeats or none, and a [`Crossfade`] or none.
//!   A layout that does not fit its sample is refused when it is built.
//! - A [`SampleReader`] is a position on a layout. [`read`](SampleReader::read) fills a block from
//!   a view of the sample, at a [`ReadRate`] and a per-frame
//!   [`Modulation`](tutti_dsp_interpolation::Modulation), by an [`Interpolation`].
//!   [`read_along`](SampleReader::read_along) reads at a list of [`PlaybackPosition`]s instead,
//!   from a [`FrameAccess`], a sample that may not have all its frames in memory.
//!   [`read_from`](SampleReader::read_from) reads as `read` does, from a [`FrameAccess`], and
//!   says which output frames reached an absent frame.
//!   [`touched`](SampleReader::touched) says which stored frames a read of an interval of
//!   positions asks for, as [`TouchedSpans`]: what to have in memory before reading.
//!   [`upcoming`](SampleReader::upcoming) says the same of what this reader reads next.
//! - A [`ReaderState`] is a reader as plain data, to hand to another thread.
//! - A [`BandLimit`] is the tabulated windowed sinc of [`Interpolation::Sinc`].
//!
//! It does not do voices, envelopes, gain, channel mapping, transport or streaming.
//!
//! **Aliasing.** Linear and cubic interpolation do not band-limit: read at a rate of 2.0137, a
//! component at 0.3 cycles per frame of the sample folds, having lost only 2.7 dB (linear) or
//! 1.1 dB (cubic). A [`BandLimit`] removes it up to the rate it is built for, and aliases above that.
//!
//! Only [`BandLimit::new`] allocates. A read allocates, locks and waits for nothing, and the work
//! of each frame has a bound fixed when its interpolation is built. The crate is `no_std` (with
//! `alloc`), has no `unsafe`, and depends on `tutti-units`, `tutti-buffers`,
//! `tutti-dsp-interpolation` and `bytemuck`.
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the [`SampleLayout`] with its
//!   [`Loop`], [`LoopMode`], [`LoopType`], [`Crossfade`] and [`Direction`], and of [`ReadRate`]. It
//!   enables no `std`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod access;
mod band_limit;
mod layout;
mod rate;
mod reader;

pub use access::FrameAccess;
pub use band_limit::{BandLimit, BandLimitError};
pub use layout::{
    Crossfade, Direction, LayoutError, Loop, LoopError, LoopMode, LoopType, SampleLayout,
};
pub use rate::ReadRate;
pub use reader::{
    Interpolation, PlaybackPosition, Read, ReadAlong, ReadError, ReaderState, SamplePoint,
    SampleReader, TouchedSpans,
};

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
