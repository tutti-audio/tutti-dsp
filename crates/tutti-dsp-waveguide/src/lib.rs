//! String and wind models: the Karplus-Strong plucked string, a two-wave digital waveguide string,
//! the struck string of a piano with its felt hammer, a bowed string, a clarinet, a flute, a brass instrument and a double reed, tuned to a given pitch.
//!
//! Based on Julius O. Smith, *Physical Audio Signal Processing* ("Digital Waveguide Models"),
//! cited as *PASP* and found at <https://ccrma.stanford.edu/~jos/pasp/>, and on Jaffe and Smith,
//! "Extensions of the Karplus-Strong Plucked-String Algorithm" (1983), which tunes the loop with an
//! all-pass. *T60* is the time for a level to fall by 60 dB, and `fs` the sample rate.
//!
//! - [`KarplusStrong`] is the plucked string as Karplus and Strong (1983) build it: one delay loop
//!   with a loss filter in it, excited by the signal summed into it. The filter is by default the
//!   losses of a guitar string ([`StringLoss`]); the 1983 two-point average, weighted by
//!   [`DecayStretch`], is [`StringLoss::Average`], and [`DynamicsBandwidth`] is the
//!   low-pass on the excitation that makes a pluck soft or bright, and [`Inharmonicity`] is the
//!   stiffness whose dispersion all-pass stretches the partials above the harmonics.
//! - [`WaveguideString`] is a string as two traveling waves between two reflecting ends, excited
//!   and read at a position along it. It can be stiff ([`Inharmonicity`]), lose as a guitar string
//!   does or by decay times given, at any rate ([`StringLoss`]), and leave its bridge end to
//!   the caller, so that several strings meet at one bridge.
//! - [`StruckString`] is one note of a piano: one to three stiff waveguide strings on one bridge,
//!   each in a vertical and a horizontal polarization, mistuned a little, struck by one
//!   [`Hammer`]. Its strings ring of themselves for the times of a piano at the note's pitch, or
//!   for times given ([`StringDecay`]), and the bridge's admittance ([`Bridge`]), a vertical one,
//!   takes beside them from what they do together there. Its output is the force on the bridge.
//! - [`Hammer`] is a felt hammer: a mass against a string through a power-law felt with Stulov's
//!   hysteresis, solved each frame so that it adds no energy.
//! - [`BowedString`] is the waveguide string with a bow: a nonlinear friction junction ([`BowTable`])
//!   at the bow point, driven by the bow's velocity and force (PASP, "Bowed Strings"). Its output is
//!   the force on the bridge, without a body; its upper partials are lost by a [`BowedLoss`].
//! - [`Clarinet`] is a cylindrical bore as one delay loop with an inverting low-pass reflection at
//!   the open end and a single reed ([`ReedTable`]) at the mouthpiece, driven by the mouth
//!   pressure (PASP, "Single-Reed Instruments"). PASP gives its reed table in closed form; its
//!   bow table only as a figure, so [`BowTable`] documents the closed form this crate uses.
//! - [`Flute`] is an open bore as one delay loop, driven by an air jet through the mass of the air
//!   in the embouchure hole: the jet-drive model. Blowing harder sharpens the note and then
//!   overblows it; a [`JetRatio`] sets the jet's delay and a [`JetOffset`] the even harmonics.
//! - [`Brass`] is a brass instrument as one delay loop with a low-pass reflection at the bell and a
//!   lip-reed valve at the mouthpiece: a mass on a spring whose opening passes a Bernoulli flow
//!   (Fletcher 1993; Adachi and Sato 1996). The lips' tension picks the harmonic.
//! - [`ConicalBore`] is a truncated cone as one delay loop in parallel with the inertance of its
//!   missing apex (Benade 1988) and the compliance of a reed: all the harmonics of its pitch, and
//!   the octave as its second register. [`DoubleReed`] is a quasi-static double reed
//!   ([`DoubleReedFlow`]; Almeida, Vergez and Caussé 2007) on it, as an oboe or a bassoon is.
//! - [`LowestPitch`] sizes the lines of all of them, [`HighestPitch`] ends the range of a double
//!   reed, a bowed string and a brass, and chooses how far the last two are oversampled, and
//!   [`StringTuning`] is how a loop of one period is
//!   split into whole frames of delay and a first-order all-pass.
//!
//! The strings are [`DelayLine`](tutti_dsp_delay_line::DelayLine)s and an
//! [`AllPassFilter`](tutti_dsp_delay_line::AllPassFilter) in a loop, whose period is
//! `fs / f0` to the precision of the tuning: the whole delay, the phase delay of the loss filter
//! at the fundamental and the phase delay of the all-pass add up to it. A [`BowedString`] takes a
//! linear interpolator in the all-pass's place ([`BowedTuning`]), since the bow locks to the delay of
//! every harmonic; its stick and slip still fall on whole frames, so for high notes it runs its loop at
//! 2, 4 or 8 times the sample rate (see [`BowedString`]), as a [`Brass`] does for the lips' sake. A pitch is clamped between
//! the string's lowest and the highest its tuning designs (`fs / 6` for a [`KarplusStrong`] and
//! `fs / 8` for a [`WaveguideString`] and a [`BowedString`]). The loop of a [`Clarinet`] inverts the
//! wave once per trip, so the trip is half a period (the loop's phase is a half turn at the
//! fundamental) and its highest pitch is `fs / 6`; the highest of a [`Flute`] is `fs / 8`, as is that of a [`Brass`] bore and a
//! [`ConicalBore`]. The `tail` of a clarinet, a flute, a brass or a double reed is `Tail::Unknown` while it is blown.
//!
//! [`Tail`](tutti_units::Tail) is how long a processor keeps producing output after its input has
//! gone silent; a `tail` here may be longer than the true ring-out but never shorter, and
//! `tail_at(&controls, floor)` is what `tail(floor)` would return after `retarget` with those controls. Only the
//! constructors allocate; every other method is allocation-free and safe to call from a real-time
//! audio callback. A string's loop decays through the `f32` subnormals, so the caller wraps the
//! render in flush-to-zero, as the delay-line crate says of its loops.
//!
//! A pitch that moves does so in one of two ways. `retarget` takes the controls at once, and the
//! loop's length jumps. `retarget_in` takes them with the pitch reaching its target after a number
//! of frames: the loop's period moves in a straight line, and the loop is redesigned every 16
//! frames, with its memory rebuilt from the line where the whole delay changes, so the output has
//! no step larger than the string's own.
//! Both of those are ceilings over every input. `tail_now(level)` is the figure of the sound an
//! instrument holds now: how long it rings with nothing more put in, until it is under `level`. It
//! is read from the energy of the lines and filters, so it is
//! [`Tail::None`](tutti_units::Tail) once they can no longer reach the level, far sooner than the
//! ceiling for most instruments. Its `level` is an absolute
//! [`Amplitude`](tutti_units::Amplitude) of the output (1.0 is the output value 1, or 1 N for a
//! struck string), where the `floor` of `tail` is a [`Db`](tutti_units::Db) under the input's peak.
//! Like `tail` it is never short of the true ring-out, and `Tail::Unknown` while the instrument is
//! blown, bowed with a moving bow, under a hammer or in a glide. It reads every stored frame, up to
//! three times, so it is a figure to ask once a block.
//!
//! While a glide is on its way a string's `tail` is `Tail::Unknown`: the loop changes in time and the
//! bound is for one that does not. From the frame the glide arrives it is the figure at the target.
//! `advance` moves a glide on as running silent frames would, for a stretch skipped while `is_at_rest`.
//!
//! A string takes one channel, frame by frame ([`KarplusStrong::tick`]) or as a slice
//! ([`KarplusStrong::process`]). Excitation is the caller's: a burst of noise, an impulse, or a
//! signal driven through a [`PickComb`] for the position of a pick.
//!
//! The crate is `no_std` and uses `alloc` for the lines. It depends on `tutti-units`,
//! `tutti-dsp-delay-line` (the lines and the all-pass), `tutti-dsp-interpolation`,
//! `tutti-dsp-section` (the loss filter), `tutti-dsp-noise` (a flute's breath),
//! `tutti-dsp-fir` and `tutti-buffers` (the half-bands of an oversampled bowed string or brass) and
//! `tutti-dsp-lti` (the tail floor).
//!
//! # Features
//!
//! - `serde` (off by default): `Serialize` and `Deserialize` of the string, clarinet, flute, brass, cone and double-reed controls, the bow and reed tables, the bowed string's loss, the double reed's flow, and the range-checked values they hold. It enables no `std`.
//! - `param` (off by default): `ApexRatio`, `Inharmonicity`, `JetRatio`, `LipDamping`,
//!   `PressureRecovery`, `RadiationLoss`, `ReedAperture` and `ReflectionPole` are each a `tutti_param::ParamValue`, so each can be a `tutti_param::Param`. It enables no `std`.
//!
//! # Examples
//!
//! A string at 220 Hz that rings for two seconds, plucked by a short noise burst:
//!
//! ```
//! use tutti_dsp_waveguide::{KarplusStrong, KarplusStrongControls, LowestPitch};
//! use tutti_units::{Hz, SampleRate, Seconds};
//!
//! let rate = SampleRate::HZ_48000;
//! let mut string = KarplusStrong::<f32>::new(LowestPitch::DEFAULT, rate);
//! string.retarget(&KarplusStrongControls {
//!     frequency: Hz::new(220.0),
//!     decay: Some(Seconds::new(2.0)),
//!     ..KarplusStrongControls::DEFAULT
//! });
//! let mut block = vec![0.0f32; 4_800];
//! for (i, x) in block.iter_mut().take(218).enumerate() {
//!     *x = if i % 3 == 0 { 1.0 } else { -0.5 };
//! }
//! string.process(&mut block);
//! assert!(block.iter().all(|y| y.is_finite()) && block[1_000..].iter().any(|&y| y != 0.0));
//! ```
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
#![deny(missing_docs)]

extern crate alloc;

// The test binary's allocator, so that `assert_no_alloc` can see an allocation.
#[cfg(test)]
#[global_allocator]
static ALLOCATOR: assert_no_alloc::AllocDisabler = assert_no_alloc::AllocDisabler;

mod bowed_loss;
mod bowed_string;
mod brass;
mod clarinet;
mod conical_bore;
mod decimator;
mod double_reed;
mod dynamics;
mod flute;
mod glide;
mod guitar_strings;
mod hammer;
mod karplus_strong;
mod loop_bound;
mod piano_decay;
mod pick;
#[cfg(all(test, feature = "serde"))]
mod serde_tests;
mod shut_bore;
mod since;
mod stiffness;
mod stored;
mod stretch;
mod string_loss;
mod struck_string;
#[cfg(test)]
mod testing;
mod tuning;
mod waveguide_string;

pub use bowed_loss::{BowedLoss, BowedLossError};
pub use bowed_string::{BowTable, BowedControls, BowedString, CaptureVelocity};
pub use brass::{Brass, BrassControls, LipDamping};
pub use clarinet::{Clarinet, ClarinetControls, ReedClosure, ReedSlope, ReedTable, ReflectionPole};
pub use conical_bore::{ApexRatio, ConeControls, ConicalBore, RadiationLoss};
pub use double_reed::{
    DoubleReed, DoubleReedControls, DoubleReedFlow, PressureRecovery, ReedAperture,
};
pub use dynamics::DynamicsBandwidth;
pub use flute::{Flute, FluteControls, JetOffset, JetRatio};
pub use guitar_strings::GuitarStrings;
pub use hammer::{
    Felt, FeltExponent, FeltHysteresis, FeltRelaxation, FeltStiffness, Hammer, HammerControls,
    HammerMass, StrikeSpeed, StringImpedance,
};
pub use karplus_strong::{KarplusStrong, KarplusStrongControls};
pub use piano_decay::StringDecay;
pub use pick::PickComb;
pub use stiffness::Inharmonicity;
pub use stretch::DecayStretch;
pub use string_loss::{DecayPoint, StringLoss};
pub use struck_string::{
    Bridge, BridgeAdmittance, StrikePosition, StringCount, StruckControls, StruckString,
};
pub use tuning::{BowedTuning, HighestPitch, LowestPitch, StringTuning};
pub use waveguide_string::{StringTaps, WaveguideControls, WaveguideString};

// The README's examples are compiled as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
