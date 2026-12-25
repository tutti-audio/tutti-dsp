//! Delay lines and the effects built from them: an interpolating delay line, comb and all-pass
//! filters, and a multi-channel feedback delay.
//!
//! After Julius O. Smith, *Physical Audio Signal Processing* ("Delay Lines", "Comb Filters",
//! "Allpass Filters", "Delay-Line Interpolation"), cited as *PASP* and found at
//! <https://ccrma.stanford.edu/~jos/pasp/>. A *frame* is one sample of every channel.
//! [`Tail`](tutti_units::Tail) is how long a processor keeps producing output after its input has
//! gone silent: `Tail::Finite(n)` is `n` frames, `Tail::Unbounded` is forever (it never fades),
//! `Tail::Unknown` is a ring that fades with no length proven and `Tail::None` is none. Every
//! `Tail::Finite` here may be longer than the true ring-out but never shorter. Every runner with a
//! delay line or a feedback state has `is_at_rest`: true when every state the next frame reads is
//! exactly 0, so that silent input gives exactly 0 for ever. A line writes a word under
//! [`negligible`](tutti_dsp_section::negligible) as 0, so a loop that fades reaches it. A recursive
//! processor's `tail(floor)` takes the level it rings down to, as a [`Db`](tutti_units::Db) below its peak, and
//! `tail_at(&controls, floor)` is what `tail(floor)` would return after `retarget` with those controls.
//! `retarget` sets the target of a control, which is reached by a ramp over the `steps` frames
//! the processor was built with, and `jump_to_target` skips the ramp.
//!
//! - [`DelayLine`] stores the last frames of a signal and reads any of them back, at a whole or
//!   fractional delay, as an [`InterpolationMode`] says (nearest, linear, cubic Hermite, or a
//!   Lagrange polynomial of a [`LagrangeOrder`]). Delay 0 is the frame pushed last, and
//!   its capacity is fixed when it is built.
//! - [`FeedbackLine`] is a line in a feedback loop whose delay may move at any rate: what it feeds
//!   back is limited so that the loop cannot grow, and [`echo_train_to_input_limited`] is how long
//!   it rings.
//! - [`ThiranAllPass`] is a fractional delay as an all-pass filter of a [`ThiranOrder`], flat in
//!   group delay at DC; it is recursive, so it is for a delay that stays put and not a swept one.
//! - [`CombFilter`] is a comb ([`CombForm`]) and [`AllPassFilter`] a Schroeder all-pass
//!   ([`AllPassForm`]) on one line: the loop `v[n] = x[n] + g v[n - D]` that their outputs are read
//!   from. Each takes its own coefficient (`retarget`), and the feedback comb's loop takes the
//!   damping of a [`OnePole`](tutti_dsp_section::OnePole). [`Comb`] runs a comb on every channel of
//!   a block with its coefficient on a ramp it owns.
//! - [`Delay`] is a feedback delay of any width over a block, with the times, feedbacks and
//!   cross-feedback of its [`DelayControls`] on ramps it owns, a time that follows a tempo through
//!   [`NoteTimes`], a [`FeedbackRouting`] between the channels, and [`DelaySignals`], the per-frame
//!   offsets added to the time and the feedback after their ramps. [`DelayLayout`] is what it is built to, [`DelayTime`] the
//!   longest delay it holds, and [`DELAY_SLEW`] the speed at which a delay time may move.
//! - [`stable_pair`] scales a feedback and a cross-feedback that feed one loop to a sum under
//!   [`Feedback::MAX_STABLE`](tutti_units::Feedback::MAX_STABLE).
//! - [`loop_gain`] is the gain per trip that makes a loop fall 60 dB in a given time, and
//!   [`echo_train_to_input`] is how long a loop of a given gain rings, for every input.
//!
//! Only the constructors allocate; every other method is allocation-free and safe to call from a
//! real-time audio callback. A filter or a delay whose loop a NaN or an infinity reached is reset
//! after the block that wrote it (the line asks [`is_finite`](DelayLine::is_finite) of one
//! accumulated sum, and does not scan itself).
//!
//! **Lengths.** A span of frames is [`Samples`](tutti_units::Samples), and zero is valid: a
//! [`DelayLine::new`] capacity of 0 holds delay 0 only. A loop of `D >= 1` frames, where zero is
//! wrong, is a `NonZeroUsize`: [`CombFilter::new`], [`AllPassFilter::new`] and [`Comb::new`]
//! take one, and [`CombFilter::delay`], [`AllPassFilter::delay`] and [`Comb::delay`] return one. A capacity is at most
//! [`MAX_CAPACITY`] frames: [`DelayLine::new`] saturates to it and
//! [`capacity`](DelayLine::capacity) reports what was built.
//!
//! **A loop of `D` frames.** The feedback tap is read at `D - 1` before the push
//! ([`DelayLine::loop_tap`]) and the output at `D` after it, so the period is `D`. A line of
//! capacity `D` runs [`DelayLine::tick`], which is that for one feedback gain. A [`CombFilter`] or an [`AllPassFilter`]
//! reads its output before the push, the same frame, so its line has capacity `D - 1`. A feedback
//! matrix or a filter in the loop is `loop_tap`, `push` and `read` composed by the caller. A
//! waveguide's fine tuning is `AllPassFilter::new(AllPassForm::Lattice, NonZeroUsize::MIN, g)`
//! in series with a whole delay (or a [`ThiranAllPass`], which tunes at DC): all-pass interpolation is stateful (it keeps the previous
//! output), so it is not a read mode of the `&self` [`DelayLine::read`], and PASP recommends it for
//! a fixed tuning, not for modulation. [`DelayTime::frames`] is a ceiling that sizes a capacity,
//! not a tuning. A wave injected at a point along a line is [`DelayLine::add`].
//!
//! **Non-finite and denormal values.** [`DelayLine::is_finite`] is `false` once a NaN or an infinity
//! has entered since the last reset, and stays so while the value circulates or not: a feedforward
//! consumer, which does not recirculate, does not reset on it. An `f32` line in a decaying loop
//! runs through the subnormals on its way to zero (a feedback comb of `D = 100` at gain 0.9 produced
//! 1170 subnormal outputs after an impulse), so the caller wraps the render in flush-to-zero. The
//! other crates of this family leave the same wrapping to the caller.
//!
//! The crate is `no_std` and uses `alloc` for the lines and the per-channel states.
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the delay controls, the layout and its routing and times, and the range-checked values and vocabularies they hold. It enables no `std`.
//!
//! # Examples
//!
//! A damped feedback comb, as Freeverb runs one: 1116 frames, a loop gain of 0.84 and a one-pole
//! in the loop that loses a fifth of the highs on each trip:
//!
//! ```
//! use core::num::NonZeroUsize;
//! use tutti_dsp_delay_line::{CombFilter, CombForm};
//! use tutti_dsp_section::OnePole;
//! use tutti_units::Bipolar;
//!
//! let mut comb = CombFilter::<f32>::new(
//!     CombForm::Feedback,
//!     NonZeroUsize::new(1116).unwrap(),
//!     Bipolar::new(0.84).unwrap(),
//! );
//! comb.retarget_damping(OnePole::from_coefficient(1.0 - 0.2));
//! let mut y = vec![0.0f32; 2300];
//! y[0] = 1.0;
//! comb.process(&mut y);
//! // The first echo is the impulse itself, at one trip; the second has been through the loop.
//! assert_eq!(y[1116], 1.0);
//! assert!(y[2232] > 0.0 && y[2232] < 0.84);
//! ```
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

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
