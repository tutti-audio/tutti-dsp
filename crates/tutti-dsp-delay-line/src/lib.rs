//! Echoes and the effects built from them: delay lines, comb filters, all-pass filters and a
//! multi-channel feedback delay.
//!
//! A *delay line* remembers the last samples of a signal so that you can play them back a moment
//! later. Add some of that back to the input and you have an echo; with very short delays you get
//! a comb filter, the metallic coloring behind flangers and reverbs. This crate has both the raw
//! buffer and finished effects, for `f32` and `f64` audio.
//!
//! Throughout, a *frame* is one time step of audio: one sample for each channel.
//!
//! # Quick start
//!
//! An echo of 20 frames at half the level each time, fed one click:
//!
//! ```
//! use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_delay_line::{Delay, DelayControls, DelayLayout, DelaySignals, DelayTime};
//! use tutti_dsp_interpolation::{Modulation, Offset};
//! use tutti_units::{Feedback, SampleRate, Samples, Seconds};
//!
//! // A mono delay of up to a second, at 1 kHz, so that 1 frame is 1 ms.
//! let rate = SampleRate::new(1_000.0).unwrap();
//! let longest = DelayTime::new(Seconds::new(1.0)).unwrap();
//! let layout = DelayLayout::new(ChannelCount::MONO, longest);
//! let mut delay = Delay::<f32>::new(&layout, rate, Samples::new(16));
//! delay.retarget(
//!     &DelayControls {
//!         time: Seconds::new(0.02),
//!         feedback: Feedback::new(0.5).unwrap(),
//!         ..DelayControls::DEFAULT
//!     },
//!     None,
//! );
//! delay.jump_to_target();
//!
//! let mut input = [0.0f32; 64];
//! input[0] = 1.0;
//! let mut output = [0.0f32; 64];
//! let mut block = Block::new(
//!     Planes::new(&input, ChannelCount::MONO).unwrap(),
//!     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
//! )
//! .unwrap();
//! // Nothing modulates the time or the feedback: offsets of zero leave them as they are.
//! let zeros = [0.0f32; 64];
//! let none = Modulation { law: Offset::Linear, frames: &zeros };
//! delay.process(DelaySignals { time: none, feedback: none }, &mut block).unwrap();
//! // The click comes back 20 frames later, and each echo is half the last.
//! assert_eq!((output[20], output[40], output[60]), (1.0, 0.5, 0.25));
//! ```
//!
//! # Which type should you use?
//!
//! For a finished effect:
//!
//! - An echo on one or many channels, set in seconds or in notes at a tempo, with ping-pong
//!   (echoes that bounce between left and right): [`Delay`]. It is built from a [`DelayLayout`] and changed with [`DelayControls`]; its
//!   longest delay is a [`DelayTime`], its channels feed each other by a [`FeedbackRouting`], and
//!   its time and feedback can be modulated sample by sample with [`DelaySignals`].
//! - A comb filter, the short delay that colors a sound: [`Comb`] for a block of channels,
//!   [`CombFilter`] for one.
//! - An all-pass filter, which smears a sound in time without coloring it: [`AllPassFilter`].
//!
//! To build your own:
//!
//! - To store a signal and read it back later: [`DelayLine`], with an [`InterpolationMode`] for
//!   delays between two samples.
//! - For a feedback loop whose delay is swept: [`FeedbackLine`], which cannot run away.
//! - For a fixed delay of a fraction of a sample, without dulling the sound: [`ThiranAllPass`].
//!
//! For the numbers a loop needs:
//!
//! - [`loop_gain`] gives the feedback that makes a loop die away in a chosen time.
//! - [`stable_pair`] scales two feedback paths so that together they cannot run away.
//! - [`echo_train_to_input`], [`echo_train_to_input_moving`] and
//!   [`echo_train_to_input_limited`] say how long a loop keeps sounding.
//!
//! # Changing settings while playing
//!
//! `retarget` changes a control. [`Delay`] and [`Comb`] then glide to it over the `steps` frames
//! they were built with (a delay time glides at [`DELAY_SLEW`]), so that nothing clicks, and
//! their `jump_to_target` skips the glide. The `retarget` of [`CombFilter`], [`AllPassFilter`]
//! and [`ThiranAllPass`] takes effect at once.
//!
//! # How long it keeps sounding
//!
//! The *tail* of an effect is how long it keeps producing output after its input stops. A
//! `tail(floor)` method takes the level to wait for, as a [`Db`](tutti_units::Db) below the peak
//! of the input, and returns a [`Tail`](tutti_units::Tail): `Finite(n)` is `n` frames,
//! `Unbounded` never fades, `Unknown` means no length is proven and `None` means there is no
//! tail. A `Finite` answer here may be longer than the real tail but never shorter.
//! [`Delay::tail_at`] answers for settings you have not applied yet.
//!
//! # Skipping silence
//!
//! Each delay line and filter here has `is_at_rest`: `true` when everything it remembers is
//! exactly 0, so that silent input gives exactly silent output. You can then skip processing.
//! [`Delay::advance`] and [`Comb::advance`] move their gliding settings on for the frames you
//! skipped.
//!
//! # Real-time use
//!
//! Only constructors and cloning allocate. Processing and changing settings never do, so they are
//! safe in an audio callback.
//!
//! # NaN, infinity and tiny numbers
//!
//! A NaN or an infinity that enters a feedback loop stays in it. The `process` method of each
//! filter and delay resets the loop after a block that received one. If you process frame by
//! frame with `tick`, check `is_finite` after each block and call `reset`.
//!
//! A delay line stores a value quieter than
//! [`negligible`](tutti_dsp_section::negligible) as exactly 0, so a fading echo reaches silence.
//! [`ThiranAllPass`] has no such cut: run audio code with *flush-to-zero* on (tiny numbers
//! become 0, as `flush_denormals::with_no_denormals` does), as the rest of tutti-dsp expects.
//!
//! # Lengths
//!
//! A number of frames is [`Samples`](tutti_units::Samples). A [`DelayLine`] of capacity 0 is
//! valid and holds only delay 0. A loop needs at least one frame, so [`CombFilter::new`],
//! [`AllPassFilter::new`] and [`Comb::new`] take a `NonZeroUsize`. No line is longer than
//! [`MAX_CAPACITY`]: a longer request is shortened to it.
//!
//! # Building a feedback loop
//!
//! A loop of `D` frames reads the value to feed back at `D - 1`, before it pushes
//! ([`DelayLine::loop_tap`]), and reads its output at `D` after. [`DelayLine::tick`] does this
//! for a single feedback gain. To put a filter or a mixing matrix in the loop, call `loop_tap`,
//! [`push`](DelayLine::push) and [`read`](DelayLine::read) yourself. A [`CombFilter`] and an
//! [`AllPassFilter`] read their output before the push, so their lines hold `D - 1` frames.
//! [`DelayLine::add`] feeds a signal into the middle of a line.
//!
//! To tune a loop to a fraction of a frame, as in a simulated string, put a fractional delay in
//! series with a whole one: a [`ThiranAllPass`], or a one-frame lattice
//! (`AllPassFilter::new(AllPassForm::Lattice, NonZeroUsize::MIN, g)`). An all-pass keeps a
//! memory, so it is not a mode of [`DelayLine::read`]. It suits a fixed tuning, not a modulated
//! one, as Smith advises. [`DelayTime::frames`] rounds up to size a buffer and is not a tuning.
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

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
