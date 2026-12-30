//! Echoes and the effects built from them: delay lines, comb filters, all-pass filters and a
//! multi-channel feedback delay.
//!
//! A *delay line* remembers the last samples of a signal, so that you can play them back a moment
//! later. Add some of that back to the input and you have an echo.
//!
//! With very short delays you get a comb filter, the metallic coloring behind flangers and
//! reverbs. This crate has the raw buffer and the finished effects, for `f32` and `f64` audio.
//!
//! Throughout, a *frame* is one time step of audio: one sample for each channel.
//!
//! # Quick start
//!
//! One click in, and an echo every 4 samples, each half as loud as the last:
//!
//! ```
//! use core::num::NonZeroUsize;
//! use tutti_dsp_delay_line::tutti_units::Bipolar;
//! use tutti_dsp_delay_line::{CombFilter, CombForm};
//!
//! let mut echo = CombFilter::<f32>::new(
//!     CombForm::Feedback,
//!     NonZeroUsize::new(4).unwrap(),
//!     Bipolar::new(0.5).unwrap(),
//! );
//! let mut audio = [0.0f32; 13];
//! audio[0] = 1.0;
//! echo.process(&mut audio);
//! assert_eq!((audio[4], audio[8], audio[12]), (1.0, 0.5, 0.25));
//! ```
//!
//! For echoes timed in seconds or in notes, on several channels, use [`Delay`]; its page starts
//! with a [stereo ping-pong](Delay#examples).
//!
//! # Which type should you use?
//!
//! For a finished effect:
//!
//! - [`Delay`]: an echo on one or many channels, set in seconds or in notes at a tempo. It can
//!   ping-pong (bounce echoes between left and right).
//! - [`Comb`] and [`CombFilter`]: the very short delay that colors a sound, for a block of
//!   channels or for one.
//! - [`AllPassFilter`]: smears a sound in time without coloring it.
//!
//! To build your own:
//!
//! - [`DelayLine`]: store a signal and read it back later.
//! - [`FeedbackLine`]: a feedback loop whose delay is swept, which cannot run away.
//! - [`ThiranAllPass`]: a fixed delay of a fraction of a sample, without dulling the sound.
//!
//! For the numbers a loop needs:
//!
//! - [`loop_gain`]: the feedback that makes a loop die away in a chosen time.
//! - [`stable_pair`]: two feedback paths scaled so that together they cannot run away.
//! - [`echo_train_to_input`]: how long a loop keeps sounding. It has variants for a
//!   [moving](echo_train_to_input_moving) and a [limited](echo_train_to_input_limited) loop.
//!
//! # What the types share
//!
//! - **Changing settings.** `retarget` sets a new value. [`Delay`] and [`Comb`] glide to it; see
//!   [changing settings](Delay#changing-settings-while-playing). The other filters apply it at
//!   once.
//! - **Tails.** The *tail* is how long an effect keeps sounding after its input stops. A
//!   [`Tail`](tutti_units::Tail) is `Finite` (a number of frames), `Unbounded`, `Unknown` (no
//!   length is proven) or `None`. See [`Delay::tail`].
//! - **Silence.** `is_at_rest` returns `true` when silent input would give silent output, so you
//!   can skip the work. See [`Delay::advance`] and [`Comb::advance`].
//! - **Bad input.** A NaN or an infinity stays in a feedback loop. `process` resets the loop after
//!   such a block; after `tick`, [check it yourself](DelayLine::is_finite).
//! - **Real-time use.** Only constructors and cloning allocate, so processing is safe in an audio
//!   callback.
//! - **Tiny numbers.** Run audio code with *flush-to-zero* on, which turns them into 0. See
//!   [`ThiranAllPass`](ThiranAllPass#tiny-numbers).
//!
//! # Background
//!
//! The crate follows Julius O. Smith, *Physical Audio Signal Processing* ("Delay Lines", "Comb
//! Filters", "Allpass Filters", "Delay-Line Interpolation"), at
//! <https://ccrma.stanford.edu/~jos/pasp/>.
//!
//! # Crate features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` for [`DelayControls`],
//!   [`DelayLayout`] with its routing and times, and the crate's enums and range-checked values.
//!   It does not turn on `std`.
//!
//! The other crates whose types appear here are re-exported, such as [`tutti_units`], so your
//! `Cargo.toml` does not have to list them.
//!
//! The crate is `no_std` and needs `alloc`. It has no `unsafe` code and builds for
//! `wasm32-unknown-unknown`.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod all_pass_filter;
#[cfg(test)]
mod at_rest_tests;
mod comb;
mod comb_filter;
mod delay;
mod delay_time;
mod feedback_line;
mod feedback_pair;
mod lagrange_order;
mod layout;
mod line;
mod loop_line;
mod notes;
mod ring_out;
mod routing;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
mod sync;
#[cfg(test)]
mod testing;
mod thiran;
mod times;
mod trip_gain;

pub use all_pass_filter::{AllPassFilter, AllPassForm};
pub use comb::Comb;
pub use comb_filter::{CombFilter, CombForm};
pub use delay::{Delay, DelaySignals};
pub use delay_time::DelayTime;
pub use feedback_line::FeedbackLine;
pub use feedback_pair::stable_pair;
pub use lagrange_order::LagrangeOrder;
pub use layout::{DELAY_SLEW, DelayControls, DelayLayout, DelayLayoutError};
pub use line::{DelayLine, InterpolationMode, MAX_CAPACITY};
pub use notes::{NoteTimes, NoteTimesError};
pub use ring_out::{echo_train_to_input, echo_train_to_input_limited, echo_train_to_input_moving};
pub use routing::{FeedbackRouting, FeedbackRoutingError};
pub use sync::DelaySync;
pub use thiran::{ThiranAllPass, ThiranError, ThiranOrder};
pub use times::{ChannelTimes, ChannelTimesError};
pub use trip_gain::loop_gain;

/// [`StatefulProcessor`](tutti_dsp_processor::StatefulProcessor), how a runner skips the silence of
/// a processor, re-exported.
pub use tutti_dsp_processor;

/// The channel counts and sample views this crate takes, re-exported.
pub use tutti_buffers;

/// [`Modulation`](tutti_dsp_interpolation::Modulation), how a signal moves a setting of this crate,
/// re-exported.
pub use tutti_dsp_interpolation;

/// The one-pole filter of a delay's feedback path, re-exported.
pub use tutti_dsp_section;

/// The note lengths a delay time is synced to, re-exported.
pub use tutti_music;

/// The units this crate's methods take and return, re-exported.
pub use tutti_units;

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
