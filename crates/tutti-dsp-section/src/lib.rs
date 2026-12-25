//! Digital filters built from small sections: first- and second-order (biquad) sections with the
//! Audio EQ Cookbook designs, a state-variable filter, a one-pole smoother, and a [`Filter`] that
//! runs a section over a block of audio. After Julius O. Smith, *Introduction to Digital
//! Filters*, and Vadim Zavalishin, *The Art of VA Filter Design* (chapters 3 and 4).
//!
//! A section is plain coefficient data, one small state per channel and a `tick` method that
//! filters one sample frame. A response is a constructor on the section it is a special case of:
//!
//! - [`FirstOrder`]: the lowpass, highpass, allpass, DC blocker and shelves.
//! - [`TptFirstOrder`]: the lowpass, highpass, allpass and shelves in topology-preserving form,
//!   bounded while its coefficients move every frame.
//! - [`SecondOrder`]: the Cookbook's lowpass, highpass, bandpass, notch, allpass, peaking and
//!   shelving filters, and the two-pole resonator.
//! - [`Svf`] and [`SvfCoefficients`]: the trapezoidal state-variable filter, with the same
//!   responses, for a low cutoff and a fast sweep.
//! - [`OrthogonalAllPass`] and [`OrthogonalAllPassState`]: the first-order all-pass in its normalized
//!   (orthogonal) form, lossless at every frame, so a swept all-pass chain cannot gain energy.
//! - [`pinking`]: the filter that makes white noise pink, 3 dB down an octave, from first-order
//!   sections.
//! - [`q_from_bandwidth`] and [`q_from_cutoff_gain`]: the `Q` of a design from its bandwidth in
//!   octaves, and from the gain it has at its cutoff.
//! - [`OnePole`] and [`OnePoleState`]: the smoother. It is its own type, not a [`FirstOrder`]: its
//!   coefficient is `0 <= c <= 1`, so it is monotone and never overshoots, its state carries the
//!   rounding of each step, its step ignores a NaN target, and it stores `1 - c` at the precision
//!   of `c`. A `FirstOrder` built from the same pole loses all of that (in `f32` at 60 s and 48
//!   kHz its DC gain is 0.973).
//! - [`ring()`] returns how many frames a one-pole decay takes to fall to a given level, for
//!   sizing a smoothing time; [`ring_summed()`] is the same for a loop whose echoes an input can all
//!   add (a feedback loop's tail).
//!
//! A [`Filter`] reports its [`Tail`](tutti_units::Tail), how long a processor keeps producing output
//! after its input has gone silent: `Tail::Finite(n)` is `n` frames, `Tail::Unbounded` is forever and
//! `Tail::None` is none. A tail to a floor is the frame past which the output stays under the floor of
//! the input's peak for every input of that peak, the input of one sign that adds every echo included:
//! the sum of `|h|` past it is under the floor. It may be longer than the true ring-out but never
//! shorter, and [`Decay`] is the bound that gives it.
//!
//! A filter whose coefficients are modulated (a retarget every few frames) or whose `Q` is high
//! uses [`SvfCoefficients`]: every blend of two stable sets ([`Lerp`](tutti_dsp_interpolation::Lerp))
//! is stable as a frozen filter, but a direct-form [`FirstOrder`] or [`SecondOrder`] whose
//! coefficients move every few frames can still diverge. The first-order section that may move every
//! frame is [`TptFirstOrder`].
//!
//! # Coefficient jumps
//!
//! With its coefficients still, a filter's output is at most the input's peak times the sum of
//! `|h|` of its impulse response (about `4 Q / pi` for a resonance of high `Q`), and while they move
//! slowly against its ring it stays near that. A jump of the coefficients is not bounded by it: the
//! new set reads the state the old one built, and jumps repeated against the signal can take the
//! peak hundreds of times past that figure, though each set alone is stable.
//!
//! A cutoff or `Q` driven by a signal is [`ModulatedSvf`]: a [`Filter`] over a state-variable
//! response with a per-frame offset of each, read every [`ModulatedSvf::STRIDE`] frames.
//!
//! A cutoff that has to be designed at every sample skips [`Filter`] and its ramp: take the integrator gain
//! ([`IntegratorGain::from_cutoff`] is a `tan`; a table or an approximation of it does as well as its accuracy),
//! put it (an [`IntegratorGain`]) into the design with [`Svf::with_integrator_gain`], convert to [`SvfCoefficients`]
//! (one division) and call [`SvfCoefficients::tick`] on a state of your own. At a constant gain
//! this is the output of a [`Filter`] over the same design, bit for bit.
//!
//! [`Section`] is the one trait that generic code needs. [`Filter`] applies a section to the
//! channels of a [`Block`](tutti_buffers::Block), carries the coefficients from one design to the
//! next on a [`Ramp`](tutti_dsp_interpolation::Ramp) it owns, and resets a channel whose state a
//! NaN or an infinity has reached. [`Cascade`] and [`Parallel`] are sections made of sections; a
//! [`Series`] is a cascade whose count is chosen at run time, and [`SeriesFilter`] runs it. A
//! design that cannot exist (a cutoff at or above Nyquist, a gain that is not finite) is a
//! [`DesignError`].
//! The state-variable designs also have a clamped form ([`Svf::lowpass_clamped`] and the others) that
//! moves a cutoff into [`Svf::cutoff_range`] and a `Q` into [`Svf::MIN_Q`] up to [`Svf::MAX_Q`] and
//! returns the filter with no error, for a caller that has already limited its controls.
//!
//! The crate is `no_std` and uses `alloc` for the per-channel states of a [`Filter`].
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the section designs, the integrator gain and the pole, and of a `Series` and a `Parallel` of them. It enables no `std`.
//!
//! # Examples
//!
//! A peaking equalizer over a stereo block, moving to a new gain without a click:
//!
//! ```
//! use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_section::{Filter, SecondOrder};
//! use tutti_units::{Db, Hz, Q, SampleRate, Samples};
//!
//! let rate = SampleRate::HZ_48000;
//! let design = |gain: f64| {
//!     SecondOrder::peaking(Hz::new(1_000.0), Q::BUTTERWORTH, Db::new(gain), rate).unwrap()
//! };
//! let mut eq = Filter::new(ChannelCount::STEREO, design(0.0), Samples::new(16));
//! eq.retarget(design(6.0));
//!
//! let input = [0.5f32; 2 * 64];
//! let mut output = [0.0f32; 2 * 64];
//! let mut block = Block::new(
//!     Planes::new(&input, ChannelCount::STEREO).unwrap(),
//!     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
//! )
//! .unwrap();
//! eq.process(&mut block).unwrap();
//! // The bell has gain 1 at DC, so a constant comes to rest near its own level.
//! assert!((output[2 * 64 - 1] - 0.5).abs() < 0.01);
//! ```
//!
//! # Numerical behaviour
//!
//! An `f32` first-order direct-form section does not decay to zero by itself: its recursion ends in a
//! subnormal limit cycle (a lowpass at 100 Hz still outputs 3.9e-44 after 20 million frames of
//! silence; a 5 Hz DC blocker outputs -1.07e-42 after 30 million). Subnormal numbers (tiny values
//! near zero) are slow on many CPUs, so a section relies on the caller's flush-to-zero: run the
//! filter under `flush_denormals::with_no_denormals` in a real-time audio callback, or wrap a
//! per-sample loop or an offline [`Filter`] in it yourself.
//!
//! Under that flush-to-zero the ring of every section ends at exactly 0 and the state is then its
//! fixed point for silence (a state that is 0 stays 0, bit for bit): a [`FirstOrder`] and an
//! [`OrthogonalAllPass`] fall to the smallest normal float and are flushed, and an [`Svf`], a
//! [`SecondOrder`] and a [`OnePole`] toward 0 are taken to 0 once their state is under
//! [`negligible()`] (1e-19 in `f32`, 1e-150 in `f64`), because a recursion that adds a step to its
//! state stops where the step falls under the smallest normal float, with the state still normal
//! (see [`SvfCoefficients::tick`]). A runner can then ask whether a ring has ended by comparing its
//! state with 0.
//!
//! **Which type a section computes in.** At a low cutoff the poles of a direct form are near
//! `z = 1`, and its error grows as rate / frequency for one pole and as the square of that for two.
//! So a second-order direct form computes in `f64`; a first-order one computes in `F`, and so does
//! the state-variable form, which keeps its accuracy there. [`SecondOrder`] has no type parameter
//! and filters `f32` and `f64` audio alike, a [`Filter`] converting at its input and its output;
//! [`FirstOrder`] states what `f32` costs in its documentation. A [`SecondOrder`] in `f32` audio is
//! still at rest at the level of `f32` ([`Section::tick_for`]).
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

#[cfg(test)]
mod accuracy_tests;
mod carried;
mod cascade;
mod decay;
mod design;
mod filter;
mod first_order;
mod groups;
mod modulated_svf;
mod negligible;
mod one_pole;
mod orthogonal_all_pass;
mod pink;
mod pole;
#[cfg(test)]
mod rest_tests;
mod ring;
mod second_order;
mod section;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
mod series;
mod series_filter;
mod states;
mod svf;
#[cfg(test)]
mod testing;
mod tpt_first_order;

pub use carried::Carried;
pub use cascade::{Cascade, cascade_tail};
pub use decay::{Decay, bound_tail};
pub use design::{
    DesignError, MAX_CUTOFF_OF_RATE, MAX_GAIN, MAX_Q, MIN_CUTOFF, MIN_Q, clamp_cutoff, clamp_gain,
    cutoff_range, prewarp, prewarp_clamped, q_from_bandwidth, q_from_cutoff_gain,
};
pub use filter::Filter;
pub use first_order::{FirstOrder, FirstOrderState};
pub use modulated_svf::{ModulatedSvf, ModulatedSvfSignals};
pub use negligible::negligible;
pub use one_pole::{OnePole, OnePoleState};
pub use orthogonal_all_pass::{OrthogonalAllPass, OrthogonalAllPassState};
pub use pink::{PINKING_SECTIONS, pinking};
pub use pole::Pole;
pub use ring::{ring, ring_summed};
pub use second_order::{SecondOrder, SecondOrderState};
pub use section::Section;
pub use series::{Parallel, Series};
pub use series_filter::SeriesFilter;
pub use states::SectionStates;
pub use svf::{IntegratorGain, Svf, SvfCoefficients, SvfControls, SvfParts, SvfShape, SvfState};
pub use tpt_first_order::{TptFirstOrder, TptFirstOrderState};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
