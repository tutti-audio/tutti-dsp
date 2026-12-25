//! Artificial reverberation: Freeverb, a feedback delay network, a plate, a spring, and the
//! early-reflection and decorrelation stages that go with them.
//!
//! After Julius O. Smith, *Physical Audio Signal Processing* (cited as *PASP*, at
//! <https://ccrma.stanford.edu/~jos/pasp/>), built on the delay lines of `tutti-dsp-delay-line`. A
//! *frame* is one sample of every channel, *T60* is the time for a level to fall by 60 dB, and `fs`
//! is the sample rate.
//!
//! - [`Network`] describes a reverb: [`Stage`]s in series, [`Tap`]s (early reflections),
//!   [`AllPass`]es (diffusers) and an [`Fdn`] of [`Line`]s through a [`Matrix`] with an
//!   [`Absorption`] each. It says how a reverb decays ([`rt60`](Network::rt60),
//!   [`is_lossless`](Network::is_lossless)) and how long it rings ([`tail`](Network::tail)) without
//!   running it. [`Freeverb`], [`FdnReverb`], [`PlateReverb`] and [`SpringReverb`] each give theirs
//!   (`network`).
//! - [`Absorption`] is the loss in a feedback loop: from the decay times at DC and at Nyquist (a
//!   one-pole), or of three bands (a gain and two shelves), it makes each line of an [`FdnReverb`]
//!   fall at the same rate, whatever its length. [`MaxDecay`] is the longest decay a control may ask
//!   for, which sizes a reverb's tail.
//! - [`Freeverb`] (eight damped feedback combs and four all-passes a channel), [`FdnReverb`] (a
//!   feedback delay network of any number of lines through a [`Matrix`]), [`PlateReverb`] (Dattorro's
//!   figure-eight tank) and [`SpringReverb`] (a dispersive loop) process a [`Block`](tutti_buffers::Block).
//! - [`NestedAllPass`] is a diffuser: an all-pass whose delay holds another all-pass, of unit magnitude at
//!   every frequency.
//! - [`EarlyReflections`] is a tapped delay line; [`ShoeboxRoom`] makes the taps of a rectangular room
//!   by the image-source method. [`VelvetNoise`] is a sparse sequence and [`Decorrelator`] a velvet
//!   filter on each channel.
//!
//! **Controls and ramps.** Controls change smoothly: a new value is reached over about 20 ms, in
//! steps every 32 frames. Because the steps are counted from the build, over the frames processed and
//! advanced, and not from the start of each call, the output is the same however the input is
//! split into blocks; `reset` clears the signal and keeps the count. A value that can never be
//! valid (NaN, a decay of zero) returns an error and changes nothing; a value outside the allowed
//! range is moved to the nearest allowed value. `retarget` sets the target of a control, and
//! `jump_to_target` skips the ramp so that the reverb starts at its settings. `retarget_clamped`
//! takes any controls: what `retarget` refuses is moved into range by rules each doc states (a decay
//! at or under zero is the shortest, a band longer than the one below it is that band's time). A reverb
//! with a modulation or ramps that run by themselves has `advance(frames)`, which moves them on as
//! `frames` frames of silence would, bit for bit, for a caller that skips a silent stretch.
//!
//! **Tail.** [`Tail`](tutti_units::Tail) is how long a processor keeps producing output after its
//! input has gone silent, until it is a `floor` below the input's peak
//! ([`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR), 60 dB, is the usual one; a floor twice as deep takes
//! twice the trips). Each reverb's `tail(floor)` may be longer than the true ring-out but never
//! shorter. `tail_at(&controls, floor)` returns the tail the reverb would have at those controls without
//! changing it; it never gets shorter when a decay is made longer, so the largest value of a control
//! that you might later use gives the longest tail. `tail_ceiling(floor)` is the longest tail any controls
//! make. A lossless loop is [`Tail::Unbounded`], so an [`FdnReverb`], which takes decays of `None` (no limit),
//! has [`Tail::Unbounded`] for a ceiling and [`finite_tail_ceiling(floor)`](FdnReverb::finite_tail_ceiling)
//! for the decays it holds to [`MaxDecay`].
//!
//! **What is not in the reverbs.** A pre-delay, a stereo width control and a wet/dry level are not
//! part of any reverb here; add them around it (a [`Delay`](tutti_dsp_delay_line::Delay) before, a
//! mid/side gain after). What changes what [`process`](FdnReverb::process) reads is the reverb's: the
//! three decay bands, the size, the diffusion and the modulation of [`FdnReverb`], and the diffusion
//! and the modulation of [`PlateReverb`].
//!
//! **Non-finite and denormal values.** A NaN or an infinity that reaches a loop is passed on in the
//! block that wrote it and the loop is reset after that block; early reflections and the decorrelator
//! have no loop and the value leaves after their longest delay. A loop decays through the `f32`
//! subnormals, so the caller wraps the render in flush-to-zero, as the delay-line crate says.
//!
//! The crate is `no_std` without the `fft` feature and uses `alloc` for the lines.
//!
//! # Features
//!
//! - `fft` (off by default): `Shimmer`, an [`FdnReverb`] with a pitch shifter in its feedback. It
//!   makes the crate `std` (the FFT of `tutti-dsp-stft`).
//! - `serde` (off by default): `Serialize` and `Deserialize` of the feedback matrices, the layouts and controls of the reverbs, the shoebox room, the taps and all-passes, and the range-checked values. It enables no `std`.
//!
//! # Examples
//!
//! Eight lines through a Householder matrix at 48 kHz, with 3 s of decay at DC, 1.5 s in the mid band
//! and 0.6 s at Nyquist:
//!
//! ```
//! use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
//! use tutti_dsp_lti::TAIL_FLOOR;
//! use tutti_dsp_reverb::{FdnControls, FdnLayout, FdnReverb};
//! use tutti_units::{SampleRate, Seconds};
//!
//! let rate = SampleRate::HZ_48000;
//! let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 8), rate).unwrap();
//! reverb
//!     .retarget(&FdnControls {
//!         low: Some(Seconds::new(3.0)),
//!         mid: Some(Seconds::new(1.5)),
//!         high: Some(Seconds::new(0.6)),
//!         ..FdnControls::DEFAULT
//!     })
//!     .unwrap();
//! reverb.jump_to_target();
//!
//! let mut input = [0.0f32; 4_800];
//! input[0] = 1.0;
//! let mut output = [0.0f32; 2 * 4_800];
//! let mut block = Block::new(
//!     Planes::mono(&input),
//!     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
//! )
//! .unwrap();
//! reverb.process(&mut block).unwrap();
//!
//! // The network says the decay asked for, and the tail covers the ring-out.
//! let [dc, nyquist] = reverb.network().rt60().map(Option::unwrap);
//! assert!((dc.get() - 3.0).abs() < 1e-6 && (nyquist.get() - 0.6).abs() < 1e-6);
//! assert!(reverb.tail(TAIL_FLOOR).samples().is_some());
//! ```
//!
//! [`Tail::Unbounded`]: tutti_units::Tail::Unbounded
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

mod absorption;
mod chunk;
mod decorrelator;
mod early_reflections;
mod fdn_reverb;
mod freeverb;
mod loop_bound;
#[cfg(test)]
mod lowered;
mod matrix;
mod max_decay;
mod nested_all_pass;
mod network;
mod plate_reverb;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
#[cfg(feature = "fft")]
mod shimmer;
mod shoebox;
mod spring_reverb;
mod velvet;

pub use absorption::{Absorption, AbsorptionError};
pub use decorrelator::Decorrelator;
pub use early_reflections::{EarlyReflections, EarlyReflectionsError, MAX_TAP_DELAY};
pub use fdn_reverb::{FdnControlError, FdnControls, FdnError, FdnLayout, FdnReverb, MAX_LINES};
pub use freeverb::{Freeverb, FreeverbControls};
pub use matrix::{Circulant, Dense, Matrix, MatrixError, Reflection};
pub use max_decay::MaxDecay;
pub use nested_all_pass::NestedAllPass;
pub use network::{AllPass, Fdn, Line, Network, Stage, Tap};
pub use plate_reverb::{PlateControls, PlateError, PlateLayout, PlateReverb};
#[cfg(feature = "fft")]
pub use shimmer::Shimmer;
pub use shoebox::{Axis, Position, ReflectionOrder, ShoeboxError, ShoeboxRoom, Wall};
pub use spring_reverb::{
    SpringControlError, SpringControls, SpringError, SpringLayout, SpringLength, SpringReverb,
    StageCount,
};
pub use velvet::{VelvetDensity, VelvetLength, VelvetNoise, VelvetNoiseError, VelvetPulse};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
