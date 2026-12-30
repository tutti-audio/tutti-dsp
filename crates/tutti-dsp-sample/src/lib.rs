//! Play a recording at another speed or pitch, forward or backward, and loop part of it.
//!
//! A recording kept in memory is called a *sample*. A [`SampleReader`] plays one: it keeps a
//! position in the recording and moves it by a *rate* for each frame it gives out. A *frame* is one
//! time step of audio, one value for each channel. Rate 1 plays it as recorded and rate 2 an octave
//! up, twice as fast.
//!
//! # Examples
//!
//! A four-frame sample, looped and played at twice its speed:
//!
//! ```
//! use tutti_dsp_sample::tutti_buffers::{Planes, PlanesMut};
//! use tutti_dsp_sample::tutti_dsp_interpolation::{Modulation, Offset};
//! use tutti_dsp_sample::tutti_units::Samples;
//! use tutti_dsp_sample::{Interpolation, Loop, LoopMode, ReadRate, SampleLayout, SampleReader};
//!
//! let sample = [0.0f32, 0.25, 0.5, 0.75];
//! // Play all of it, going round and round.
//! let looped = Loop::new(Samples::ZERO..Samples::new(4))?;
//! let layout = SampleLayout::new(Samples::new(4))?.with_loop(LoopMode::Continuous(looped))?;
//! let mut reader = SampleReader::new(layout);
//!
//! // No extra pitch bend: four frames of zeros.
//! let still = [0.0f32; 4];
//! let mut out = [0.0f32; 4];
//! reader.read(
//!     Planes::mono(&sample),
//!     Interpolation::Linear,
//!     ReadRate::new(2.0).unwrap(),
//!     Modulation { law: Offset::Octaves, frames: &still },
//!     &mut PlanesMut::mono(&mut out),
//! )?;
//! assert_eq!(out, [0.0, 0.5, 0.0, 0.5]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The same sample played backward:
//!
//! ```
//! # use tutti_buffers::{Planes, PlanesMut};
//! # use tutti_dsp_interpolation::{Modulation, Offset};
//! # use tutti_dsp_sample::{Direction, Interpolation, ReadRate, SampleLayout, SampleReader};
//! # use tutti_units::Samples;
//! let sample = [0.0f32, 0.25, 0.5, 0.75];
//! let layout = SampleLayout::new(Samples::new(4))?.with_direction(Direction::Reverse)?;
//! let mut reader = SampleReader::new(layout);
//! # let still = [0.0f32; 4];
//! # let mut out = [0.0f32; 4];
//! reader.read(
//!     Planes::mono(&sample),
//!     Interpolation::Linear,
//!     ReadRate::new(1.0).unwrap(),
//!     Modulation { law: Offset::Octaves, frames: &still },
//!     &mut PlanesMut::mono(&mut out),
//! )?;
//! assert_eq!(out, [0.75, 0.5, 0.25, 0.0]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What should you use?
//!
//! To say which part plays, and how:
//!
//! - [`SampleLayout`]: the region to play, forward or [`Direction::Reverse`].
//! - [`Loop`] and [`LoopMode`]: a *loop* is a stretch that repeats, such as the middle of a long
//!   note.
//! - [`Crossfade`]: blends the end of a loop into its start, so the seam does not click.
//!
//! To play it:
//!
//! - [`SampleReader::read`]: fill a block at a rate.
//! - [`Interpolation`]: how to work out the values between two stored samples.
//! - [`BandLimit`]: the high-quality choice, for playing faster than recorded.
//!
//! For a recording too large to keep in memory (see [`tutti_audio_paging`] for the loading):
//!
//! - [`FrameAccess`]: a sample that may not have all its frames.
//! - [`SampleReader::read_from`]: play from one, marking the frames that were not there.
//! - [`SampleReader::upcoming`] and [`SampleReader::touched`]: which frames to have ready.
//! - [`SampleReader::read_along`]: read at a list of positions of your own.
//! - [`ReaderState`]: a reader as plain data, to send to another thread.
//!
//! It plays one sample. Voices, envelopes, volume, channel mapping, transport and streaming from
//! disk are not here. In an audio graph, `tutti-nodes-clip` has ready-made nodes.
//!
//! # Interpolation and aliasing
//!
//! Playing at another rate means working out values between the stored ones (*interpolation*).
//! Linear and cubic do it cheaply but do not filter out what becomes too high to hold: at a rate of
//! 2.0137, a tone at 0.3 cycles per frame of the sample comes back as a false tone (*aliasing*),
//! only 2.7 dB (linear) or 1.1 dB (cubic) quieter. A [`BandLimit`] removes it up to the rate it is
//! built for, and aliases above that.
//!
//! # Real-time use
//!
//! Only [`BandLimit::new`] allocates. A read allocates, locks and waits for nothing, and the work
//! of each frame has a limit set when its interpolation is built.
//!
//! # Background
//!
//! Julius O. Smith, *Digital Audio Resampling Home Page*,
//! <https://ccrma.stanford.edu/~jos/resample/>, and for loop points and sample modes the SoundFont
//! 2.04 specification (sections 6.3, 7.10, 8.1.2 and 9.1.2).
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of [`SampleLayout`], [`Loop`],
//!   [`LoopMode`], [`LoopType`], [`Crossfade`], [`Direction`] and [`ReadRate`]. It does not turn on
//!   `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std` (with `alloc`) and has no `unsafe` code.
//!
//! [`tutti_audio_paging`]: https://github.com/tutti-audio/tutti-stream/tree/main/crates/tutti-audio-paging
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

/// bytemuck, whose [`Pod`](bytemuck::Pod) a reader's saved state implements, re-exported.
pub use bytemuck;

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// The fade shapes and interpolators a reader takes, re-exported.
pub use tutti_dsp_interpolation;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

#[cfg(all(test, feature = "serde"))]
mod serde_tests;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
