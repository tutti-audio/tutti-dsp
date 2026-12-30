use alloc::boxed::Box;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Lerp, Modulation, Offset, lerp_step, step_distance};
use tutti_dsp_section::Parallel;
use tutti_units::{
    Db, Gain, Hz, Latency, OutOfRange, Real, SampleRate, Samples, Seconds, Tail, Unit,
};

use crate::driven::{Body, Driven};
use crate::rotor::{Rotor, Rotors};

/// The most modes a bank can have.
pub const MAX_MODES: usize = 64;

/// A number of modes, from 1 to 64.
///
/// `new` returns `None` outside the range and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_synthesis::ModeCount;
///
/// assert!(ModeCount::new(64).is_some());
/// assert!(ModeCount::new(65).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 64))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct ModeCount(u8);

/// One way a struck object vibrates: a single ringing tone that dies away.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mode {
    /// The pitch it rings at.
    ///
    /// A mode is not played if this is not above 0 Hz, not finite, or at or above the Nyquist
    /// frequency (half the sample rate).
    pub frequency: Hz,
    /// The time it takes to fall 60 dB, to a thousandth of its height (its *T60*).
    ///
    /// A mode whose decay is not above zero or not finite does not ring.
    pub decay: Seconds,
    /// The height of its ringing. A negative value turns it upside down.
    pub gain: Gain,
}

impl Mode {
    /// Returns a mode at `frequency` that falls 60 dB in `decay`, at `gain`.
    ///
    /// See [`ModalBank`] for an example.
    #[must_use]
    pub const fn new(frequency: Hz, decay: Seconds, gain: Gain) -> Self {
        Self {
            frequency,
            decay,
            gain,
        }
    }
}

/// What a struck object sounds like: its list of [`Mode`]s, from 1 to [`MAX_MODES`].
///
/// The first mode is the one that [`ModalControls`] name. Build a list with `try_from`, or let
/// [`circular_membrane`](Self::circular_membrane) or
/// [`rectangular_membrane`](Self::rectangular_membrane) work out a drum head.
///
/// # Errors
///
/// `try_from` returns an error if the slice is empty or longer than [`MAX_MODES`].
///
/// # Serde
///
/// With the `serde` feature the modes are saved as a sequence. Loading goes through [`TryFrom`], so
/// it refuses the same lengths.
#[derive(Clone, Debug, PartialEq)]
pub struct Modes(Box<[Mode]>);

/// The bank's modes, in order.
///
/// # Errors
///
/// When the slice is empty or longer than [`MAX_MODES`]; the error carries the count that was
/// refused (saturated at `u8::MAX`).
impl TryFrom<&[Mode]> for Modes {
    type Error = OutOfRange<ModeCount>;

    fn try_from(modes: &[Mode]) -> Result<Self, Self::Error> {
        ModeCount::try_from(u8::try_from(modes.len()).unwrap_or(u8::MAX))?;
        Ok(Self(modes.into()))
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for Modes {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_slice().serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Modes {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let modes = <alloc::vec::Vec<Mode> as serde::Deserialize>::deserialize(deserializer)?;
        Self::try_from(modes.as_slice()).map_err(serde::de::Error::custom)
    }
}

impl Modes {
    /// Returns how many modes there are.
    #[must_use]
    pub fn count(&self) -> ModeCount {
        // The length was checked against the range when the modes were built.
        ModeCount::new(self.0.len() as u8).unwrap_or(ModeCount::MAX)
    }

    /// Returns the modes, in order.
    #[must_use]
    pub fn as_slice(&self) -> &[Mode] {
        &self.0
    }

    /// Returns the first mode, which the controls name.
    #[must_use]
    pub fn first(&self) -> Mode {
        // There is at least one: the length was checked when the modes were built.
        self.0[0]
    }
}

impl AsRef<[Mode]> for Modes {
    fn as_ref(&self) -> &[Mode] {
        &self.0
    }
}

impl<'a> IntoIterator for &'a Modes {
    type Item = &'a Mode;
    type IntoIter = core::slice::Iter<'a, Mode>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// The settings of a [`ModalBank`] that you change while it plays: the pitch and damping of the
/// whole object.
///
/// Both are given for the first mode. Every other mode keeps its ratio to the first one's frequency
/// and decay.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModalControls {
    /// The first mode's frequency now. One that is not finite and above 0 Hz leaves the frequencies
    /// as configured.
    pub frequency: Hz,
    /// The first mode's T60 now. One that is not finite and above zero leaves the decays as
    /// configured.
    pub decay: Seconds,
}

impl ModalControls {
    /// Returns the settings that play `modes` as they are: the first mode's own frequency and
    /// decay.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_synthesis::{Mode, ModalControls, Modes};
    /// use tutti_units::{Gain, Hz, Seconds};
    ///
    /// let bar = [Mode::new(Hz::new(440.0), Seconds::new(1.0), Gain::UNITY)];
    /// let controls = ModalControls::from_first_mode(&Modes::try_from(&bar[..]).unwrap());
    /// assert_eq!(controls.frequency, Hz::new(440.0));
    /// ```
    #[must_use]
    pub fn from_first_mode(modes: &Modes) -> Self {
        let first = modes.first();
        Self {
            frequency: first.frequency,
            decay: first.decay,
        }
    }
}

impl Lerp for ModalControls {
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            frequency: Hz::new(lerp_step(self.frequency.get(), to.frequency.get(), k, n)),
            decay: Seconds::new(lerp_step(self.decay.get(), to.decay.get(), k, n)),
        }
    }

    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.frequency.get(), to.frequency.get())
            + step_distance(self.decay.get(), to.decay.get())
    }
}

/// Per-frame changes for [`ModalBank::process_modulated`].
///
/// Both are required. A signal of zeros changes nothing.
#[derive(Clone, Copy, Debug)]
pub struct ModalSignals<'a, F> {
    /// Added to the first mode's frequency, in hertz ([`Offset::Linear`]) or octaves
    /// ([`Offset::Octaves`]).
    ///
    /// [`Offset::Linear`]: tutti_dsp_interpolation::Offset::Linear
    /// [`Offset::Octaves`]: tutti_dsp_interpolation::Offset::Octaves
    pub frequency: Modulation<'a, F>,
    /// Added to the first mode's T60, in seconds or in octaves of it.
    pub decay: Modulation<'a, F>,
}

/// The frames over which the bank's coefficients move to a new design.
const RETARGET_SECONDS: Seconds = Seconds::new(0.005);

/// The modes of a bank as the sections of a parallel sum.
type Sections<F> = Rotors<F, MAX_MODES>;

/// A struck object: bars, bells and drum heads.
///
/// Send it a click and it rings. Each [`Mode`] is one tone that dies away, and the output is their
/// sum. This is *modal synthesis*.
///
/// The input is what strikes the object: one click, a burst of noise, or any sound.
///
/// # Examples
///
/// A bar with two modes, struck once:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_synthesis::{Mode, ModalBank, Modes};
/// use tutti_units::{Gain, Hz, SampleRate, Seconds};
///
/// let modes = [
///     Mode::new(Hz::new(440.0), Seconds::new(1.0), Gain::UNITY),
///     Mode::new(Hz::new(1_100.0), Seconds::new(0.5), Gain::UNITY),
/// ];
/// let modes = Modes::try_from(&modes[..]).unwrap();
/// let mut bank = ModalBank::<f32>::new(&modes, ChannelCount::MONO, SampleRate::HZ_48000);
///
/// let mut input = [0.0f32; 64];
/// input[0] = 1.0; // the strike
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// bank.process(&mut block).unwrap();
/// assert_eq!(output[0], 0.0); // ringing starts from zero
/// assert!(output[1..].iter().any(|&y| y != 0.0));
/// ```
///
/// # Changing settings while playing
///
/// [`retarget`](Self::retarget) moves to new settings over 5 ms and the ringing carries on.
/// [`process_modulated`](Self::process_modulated) moves them by a signal, read every
/// [`STRIDE`](Self::STRIDE) frames. Neither, however often, can make a ringing mode grow.
///
/// # Memory
///
/// Creating and cloning allocate. Nothing else does. The bank keeps state for [`MAX_MODES`] modes
/// on each channel, whatever its number of modes.
///
/// # Algorithm
///
/// A mode of frequency `f`, decay `T60` and gain `g` has the impulse response
///
/// ```text
/// h[n] = g r^n sin(w n),   w = 2 pi f / fs,   r = 10^(-3 / (T60 fs))
/// ```
///
/// so a click of height 1 rings the bank with the sum of `g e^(-t ln(1000) / T60) sin(2 pi f t)`,
/// and nothing of the input passes straight through. The sections are summed by [`Parallel`].
///
/// Each mode is kept as a state that turns and shrinks, `s[n] = r R(w) s[n-1] + (g x[n], 0)`, the
/// output being its second part. Such a state never grows without input, whatever radii below 1 it
/// is given, blends of two designs included. A direct-form filter can blow up when its coefficients
/// jump every few frames.
///
/// # Background
///
/// Julius O. Smith, *Physical Audio Signal Processing*, "Modal Expansion", and *Introduction to
/// Digital Filters*, "Parallel Second-Order Sections".
#[derive(Clone, Debug)]
pub struct ModalBank<F: Float> {
    bank: Driven<Struck<F>>,
}

/// What the sections of a bank are designed from.
#[derive(Clone, Debug)]
struct Struck<F> {
    rate: SampleRate,
    modes: Modes,
    float: core::marker::PhantomData<F>,
}

/// The offsets of a stride, each with its law.
#[derive(Clone, Copy, Debug)]
struct ModalOffsets {
    frequency: (Offset, f64),
    decay: (Offset, f64),
}

impl<F: Float> Body for Struck<F> {
    type Sections = Sections<F>;
    type Controls = ModalControls;
    type Offset = ModalOffsets;

    fn design(&self, controls: &ModalControls, offset: Option<ModalOffsets>) -> Sections<F> {
        let first = self.modes.first();
        let mut frequency = controls.frequency.get();
        let mut decay = controls.decay.get();
        if let Some(by) = offset {
            frequency = by.frequency.0.apply(frequency, by.frequency.1);
            decay = by.decay.0.apply(decay, by.decay.1);
        }
        let f_ratio = positive(frequency / first.frequency.get(), 1.0);
        let t_ratio = positive(decay / first.decay.get(), 1.0);
        let mut sections = Parallel::new();
        for mode in self.modes.as_slice() {
            // There is room: the count is at most `MAX_MODES`.
            let _ = sections.push(section(mode, f_ratio, t_ratio, self.rate));
        }
        Rotors(sections)
    }
}

/// The value of `x` read as a positive finite number, else `fallback`.
fn positive(x: f64, fallback: f64) -> f64 {
    if x.is_finite() && x > 0.0 {
        x
    } else {
        fallback
    }
}

/// The section of `mode` at its frequency and decay scaled by `f_ratio` and `t_ratio`, or a silent
/// one when the mode is not played.
fn section<F: Real>(mode: &Mode, f_ratio: f64, t_ratio: f64, rate: SampleRate) -> Rotor<F> {
    let frequency = Hz::new(mode.frequency.get() * f_ratio);
    let t60 = mode.decay.get() * t_ratio;
    let gain = mode.gain.get();
    if !(frequency.get() > 0.0
        && frequency.get() < rate.get() / 2.0
        && t60 > 0.0
        && gain.is_finite())
    {
        return Rotor::SILENT;
    }
    // 60 dB is an amplitude of 1/1000: the time constant is T60 / ln 1000. A mode so slow that the
    // radius rounds to 1 is kept just under it.
    let radius = <f64 as Real>::exp(-<f64 as Real>::ln(1_000.0) / (t60 * rate.get()))
        .min(1.0 - f64::EPSILON);
    let w = frequency.to_radians_per_frame(rate).get();
    Rotor::new(
        radius * <f64 as Real>::cos(w),
        radius * <f64 as Real>::sin(w),
        gain,
    )
}

impl<F: Float> ModalBank<F> {
    /// How many frames pass between two updates of a bank that a signal drives.
    pub const STRIDE: Samples = Samples::new(crate::driven::STRIDE as usize);

    /// Creates a silent bank of `modes` on `width` channels at `rate`.
    ///
    /// It starts at [`ModalControls::from_first_mode`] of `modes`. This allocates, so call it while
    /// setting up.
    ///
    /// See [`ModalBank`] for an example.
    #[must_use]
    pub fn new(modes: &Modes, width: ChannelCount, rate: SampleRate) -> Self {
        let steps = RETARGET_SECONDS.to_samples(rate).max(Samples::new(1));
        let body = Struck {
            rate,
            modes: modes.clone(),
            float: core::marker::PhantomData,
        };
        Self {
            bank: Driven::new(body, width, ModalControls::from_first_mode(modes), steps),
        }
    }

    /// Returns the modes as configured.
    #[must_use]
    pub fn modes(&self) -> &Modes {
        &self.bank.body.modes
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.bank.width()
    }

    /// Moves every mode towards `controls` over 5 ms, keeping the ringing.
    ///
    /// A frequency or decay that is not finite and above 0 leaves that of the modes as configured.
    /// This never allocates.
    ///
    /// # Examples
    ///
    /// A bank tuned an octave up:
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_synthesis::{Mode, ModalBank, ModalControls, Modes};
    /// use tutti_units::{Gain, Hz, SampleRate, Seconds};
    ///
    /// let bar = [Mode::new(Hz::new(440.0), Seconds::new(1.0), Gain::UNITY)];
    /// let modes = Modes::try_from(&bar[..]).unwrap();
    /// let mut bank = ModalBank::<f32>::new(&modes, ChannelCount::MONO, SampleRate::HZ_48000);
    /// bank.retarget(&ModalControls { frequency: Hz::new(880.0), decay: Seconds::new(1.0) });
    /// bank.jump_to_target(); // no glide
    /// ```
    pub fn retarget(&mut self, controls: &ModalControls) {
        let first = self.modes().first();
        self.bank.retarget(ModalControls {
            frequency: Hz::new(positive(controls.frequency.get(), first.frequency.get())),
            decay: Seconds::new(positive(controls.decay.get(), first.decay.get())),
        });
    }

    /// Moves to the new settings at once, skipping the glide.
    pub fn jump_to_target(&mut self) {
        self.bank.jump_to_target();
    }

    /// Silences the ringing. The settings keep their target.
    pub fn reset(&mut self) {
        self.bank.reset();
    }

    /// Moves the bank's clock on by `frames` silent frames without computing them.
    ///
    /// Call it for frames you skip, while the bank is [at rest](Self::is_at_rest) or just reset.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_synthesis::{Mode, ModalBank, Modes};
    /// use tutti_units::{Gain, Hz, SampleRate, Samples, Seconds};
    ///
    /// let bar = [Mode::new(Hz::new(440.0), Seconds::new(1.0), Gain::UNITY)];
    /// let modes = Modes::try_from(&bar[..]).unwrap();
    /// let mut bank = ModalBank::<f32>::new(&modes, ChannelCount::MONO, SampleRate::HZ_48000);
    /// assert!(bank.is_at_rest());
    /// bank.advance(Samples::new(48_000));
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        self.bank.advance(frames);
    }

    /// Returns the processing delay: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the bank keeps ringing after its input stops.
    ///
    /// The *tail* is the frame after which the output stays under `floor` relative to the input's
    /// peak, for any input of that peak. It is [`Tail::Unknown`] while the settings move, and after
    /// a signal has moved them, until the end of that stride.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_synthesis::{Mode, ModalBank, Modes};
    /// use tutti_units::{Db, Gain, Hz, SampleRate, Seconds, Tail};
    ///
    /// let bar = [Mode::new(Hz::new(440.0), Seconds::new(1.0), Gain::UNITY)];
    /// let modes = Modes::try_from(&bar[..]).unwrap();
    /// let bank = ModalBank::<f32>::new(&modes, ChannelCount::MONO, SampleRate::HZ_48000);
    /// assert!(matches!(bank.tail(Db::new(-60.0)), Tail::Finite(_)));
    /// ```
    ///
    /// # Algorithm
    ///
    /// The output after frame `T` is at most the peak times `sum_(k > T) |h[k]|`, for the bank's
    /// impulse response `h`. That is at most the sum of what each mode has left. Each mode's
    /// remainder, gain included, is bounded in closed form from its poles (the residue and secant
    /// forms of [`Decay`](tutti_dsp_section::Decay)), and taken to `floor` divided by the number of
    /// modes ([`Parallel`]). So a bank of many modes, or of large gains, rings longer than its
    /// slowest mode alone.
    ///
    /// The last answer is kept, so asking once per block with the same floor is cheap.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        self.bank.tail(floor)
    }

    /// Returns `true` if silent input would give exactly silent output, and change nothing.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.bank.is_at_rest()
    }

    /// Filters the block's input through the modes into its output, replacing what was there.
    ///
    /// A channel whose state is not finite after the block is reset. The block that has the NaN is
    /// passed on. This never allocates.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's input or output does not have the bank's number of
    /// channels.
    ///
    /// See [`ModalBank`] for an example.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        self.bank.process(true, |_| None, block)
    }

    /// Like [`process`](Self::process), with the settings moved by `signals`.
    ///
    /// Frame `i` of a signal belongs to frame `i` of the block. The offsets are added to the
    /// settings and are not smoothed. They are read every [`STRIDE`](Self::STRIDE) frames, counted
    /// from [`new`](Self::new) over every frame processed or [skipped](Self::advance), and hold
    /// until the next read.
    ///
    /// So the output does not depend on how the stream is cut into blocks. With signals of zeros it
    /// is `process`, bit for bit. This never allocates.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] as [`process`](Self::process) does, and if a signal is shorter
    /// than the block. Nothing is processed then.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_interpolation::{Modulation, Offset};
    /// use tutti_dsp_synthesis::{Mode, ModalBank, ModalSignals, Modes};
    /// use tutti_units::{Gain, Hz, SampleRate, Seconds};
    ///
    /// let bar = [Mode::new(Hz::new(440.0), Seconds::new(1.0), Gain::UNITY)];
    /// let modes = Modes::try_from(&bar[..]).unwrap();
    /// let mut bank = ModalBank::<f32>::new(&modes, ChannelCount::MONO, SampleRate::HZ_48000);
    /// let input = [0.0f32; 16];
    /// let mut output = [0.0f32; 16];
    /// let mut block = Block::new(
    ///     Planes::new(&input, ChannelCount::MONO).unwrap(),
    ///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    /// )
    /// .unwrap();
    /// let octave = [1.0f32; 16]; // one octave up
    /// let zeros = [0.0f32; 16];
    /// let signals = ModalSignals {
    ///     frequency: Modulation { law: Offset::Octaves, frames: &octave },
    ///     decay: Modulation { law: Offset::Linear, frames: &zeros },
    /// };
    /// bank.process_modulated(signals, &mut block).unwrap();
    /// ```
    pub fn process_modulated(
        &mut self,
        signals: ModalSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        let frames = block.frames();
        signals.frequency.check(frames)?;
        signals.decay.check(frames)?;
        let still = signals.frequency.is_zero(frames) && signals.decay.is_zero(frames);
        let read = |i| {
            let (frequency, decay) = (signals.frequency.offset(i), signals.decay.offset(i));
            (frequency != 0.0 || decay != 0.0).then_some(ModalOffsets {
                frequency: (signals.frequency.law, frequency),
                decay: (signals.decay.law, decay),
            })
        };
        self.bank.process(still, read, block)
    }
}

mod membrane;

impl<F: Float> StatefulProcessor for ModalBank<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.bank.is_ramping()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        Self::is_at_rest(self)
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
