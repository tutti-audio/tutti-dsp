use alloc::boxed::Box;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Lerp, Modulation, Offset, lerp_step, step_distance};
use tutti_dsp_section::Parallel;
use tutti_units::{
    Db, Gain, Hz, Latency, OutOfRange, Real, SampleRate, Samples, Seconds, Tail, Unit,
};

use crate::driven::{Body, Driven};
use crate::rotor::Rotor;

/// The most modes a bank has.
pub const MAX_MODES: usize = 64;

/// How many modes a bank has: `1..=64`.
///
/// `new` refuses a count outside the range and never clamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 64))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct ModeCount(u8);

/// One mode of a body.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mode {
    /// The frequency it rings at. One that is not above 0 Hz, is not finite or is at or above the
    /// Nyquist frequency is a mode that is not played.
    pub frequency: Hz,
    /// The time its amplitude takes to fall 60 dB (its T60). One that is not above zero or is not
    /// finite is a mode that does not ring.
    pub decay: Seconds,
    /// The amplitude of its impulse response's sinusoid; negative inverts it.
    pub gain: Gain,
}

impl Mode {
    /// A mode at `frequency` that falls 60 dB in `decay`, at `gain`.
    #[must_use]
    pub const fn new(frequency: Hz, decay: Seconds, gain: Gain) -> Self {
        Self {
            frequency,
            decay,
            gain,
        }
    }
}

/// The modes of a [`ModalBank`]: between 1 and [`MAX_MODES`] of them, the first the one the live
/// controls name.
///
/// [`circular_membrane`](Self::circular_membrane) and
/// [`rectangular_membrane`](Self::rectangular_membrane) design the modes of a drum head from the
/// physics of a membrane.
///
/// # Serde
///
/// With the `serde` feature the modes save as a sequence and are read back through [`TryFrom`], so
/// an empty sequence or one longer than [`MAX_MODES`] is refused.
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
    /// How many modes there are.
    #[must_use]
    pub fn count(&self) -> ModeCount {
        // The length was checked against the range when the modes were built.
        ModeCount::new(self.0.len() as u8).unwrap_or(ModeCount::MAX)
    }

    /// The modes, in order.
    #[must_use]
    pub fn as_slice(&self) -> &[Mode] {
        &self.0
    }

    /// The first mode, which the controls name.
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

/// The live controls of a [`ModalBank`]: the first mode now.
///
/// Every other mode keeps its configured ratio to the first one's frequency and to its decay, so
/// the controls move the whole body: a pitch, and a damping.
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
    /// The controls that play `modes` as configured: the first mode's own frequency and decay.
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

/// The signals of [`ModalBank::process_modulated`]: an offset of each control, one value per
/// frame. Both are required; a signal of zeros moves nothing.
#[derive(Clone, Copy, Debug)]
pub struct ModalSignals<'a, F> {
    /// The offset of the first mode's frequency, in Hz ([`Offset::Linear`]) or octaves
    /// ([`Offset::Octaves`]).
    ///
    /// [`Offset::Linear`]: tutti_dsp_interpolation::Offset::Linear
    /// [`Offset::Octaves`]: tutti_dsp_interpolation::Offset::Octaves
    pub frequency: Modulation<'a, F>,
    /// The offset of the first mode's T60, in seconds or octaves of it.
    pub decay: Modulation<'a, F>,
}

/// The frames over which the bank's coefficients move to a new design.
const RETARGET_SECONDS: Seconds = Seconds::new(0.005);

/// The modes of a bank as the sections of a parallel sum.
type Sections<F> = Parallel<Rotor<F>, MAX_MODES>;

/// Modal synthesis: a bank of damped two-pole resonators, one per mode, on every channel: the modal
/// expansion of a struck body.
///
/// Julius O. Smith, *Physical Audio Signal Processing*, "Modal Expansion": the response of a
/// body is a sum of modes, each a damped sinusoid, so its transfer function is a sum of
/// two-pole sections (*Introduction to Digital Filters*, "Parallel Second-Order Sections"). Mode
/// `k` of frequency `f`, decay (the time to fall 60 dB) `T60` and gain `g` is the impulse-invariant
/// section whose impulse response is the sampled damped sinusoid
///
/// ```text
/// h[n] = g r^n sin(w n),   w = 2 pi f / fs,   r = 10^(-3 / (T60 fs)),
/// H(z) = g r sin(w) z^-1 / (1 - 2 r cos(w) z^-1 + r^2 z^-2)
/// ```
///
/// so a unit impulse in rings the bank with the sum over the modes of
/// `g e^(-t ln(1000) / T60) sin(2 pi f t)` at `t = n / fs`, and the output has no direct term. The
/// sections are summed by [`Parallel`]. The input is the excitation. A mode that is not played (see
/// [`Mode`]) is silent.
///
/// # Controls that move
///
/// A [`retarget`](Self::retarget) moves the coefficients in a straight line over 5 ms and the
/// state is kept. [`process_modulated`](Self::process_modulated) moves the controls by a signal
/// per frame, read every [`STRIDE`](Self::STRIDE) frames. Either may happen at any rate: each mode
/// is kept as a state that turns and shrinks (`s[n] = r R(w) s[n-1] + (g x[n], 0)`, the output its
/// second component), which never grows without input under any sequence of radii below 1, the
/// blends of two designs included. A direct-form section diverges when its coefficients jump every
/// few frames.
///
/// Built on the control side, where it allocates (so does a `clone`); nothing after that does. The
/// bank holds `MAX_MODES` places of state per channel whatever its count, so the cost of a frame is
/// the count and the cost of clearing the places that are not run.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_synthesis::{Mode, ModalBank, ModalControls, Modes};
/// use tutti_units::{Gain, Hz, SampleRate, Seconds};
///
/// let rate = SampleRate::HZ_48000;
/// let modes = [
///     Mode::new(Hz::new(440.0), Seconds::new(1.0), Gain::UNITY),
///     Mode::new(Hz::new(1_100.0), Seconds::new(0.5), Gain::UNITY),
/// ];
/// let modes = Modes::try_from(&modes[..]).unwrap();
/// let mut bank = ModalBank::<f32>::new(&modes, ChannelCount::MONO, rate);
///
/// // Strike it: an impulse in rings every mode.
/// let mut input = [0.0f32; 64];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// bank.process(&mut block).unwrap();
/// assert_eq!(output[0], 0.0);
/// assert!(output[1..].iter().any(|&y| y != 0.0));
/// ```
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
        let mut sections = Sections::new();
        for mode in self.modes.as_slice() {
            // There is room: the count is at most `MAX_MODES`.
            let _ = sections.push(section(mode, f_ratio, t_ratio, self.rate));
        }
        sections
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
    Rotor {
        cos: F::from_design(radius * <f64 as Real>::cos(w)),
        sin: F::from_design(radius * <f64 as Real>::sin(w)),
        gain: F::from_design(gain),
    }
}

impl<F: Float> ModalBank<F> {
    /// The frames between two designs of a bank a signal drives.
    pub const STRIDE: Samples = Samples::new(crate::driven::STRIDE as usize);

    /// A silent bank of `modes` on `width` channels at `rate`, at the controls
    /// [`ModalControls::from_first_mode`] of `modes`. Allocates; call it on the control side.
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

    /// The modes as configured.
    #[must_use]
    pub fn modes(&self) -> &Modes {
        &self.bank.body.modes
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.bank.width()
    }

    /// Aims every mode at `controls`: the coefficients move there over 5 ms and the state is kept.
    /// A frequency or a decay that is not finite and above 0 leaves that of the modes as
    /// configured. Allocates nothing.
    pub fn retarget(&mut self, controls: &ModalControls) {
        let first = self.modes().first();
        self.bank.retarget(ModalControls {
            frequency: Hz::new(positive(controls.frequency.get(), first.frequency.get())),
            decay: Seconds::new(positive(controls.decay.get(), first.decay.get())),
        });
    }

    /// Moves the coefficients to the controls at once, skipping the ramp. Allocates nothing.
    pub fn jump_to_target(&mut self) {
        self.bank.jump_to_target();
    }

    /// Back to silence: every mode's state is zero, the coefficients keep their target. No
    /// allocation.
    pub fn reset(&mut self) {
        self.bank.reset();
    }

    /// Moves the ramp and the count of frames of the stride on as `frames` frames of silence with
    /// signals of zeros would, without touching the state. Call it for the frames a node skips,
    /// while the bank [is at rest](Self::is_at_rest) or has just been reset. Allocates nothing.
    pub fn advance(&mut self, frames: Samples) {
        self.bank.advance(frames);
    }

    /// The processing latency: none, the bank answers from its first frame.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the bank rings after its input stops: the frame past which the output stays under
    /// `floor` of the input's peak for every input of that peak, one of a single sign included, for
    /// the controls it is aimed at. [`Tail::Unknown`] while the controls move, and after a signal
    /// has moved them, up to the end of its stride.
    ///
    /// The frames past `T` of the output are at most the peak times `sum_(k > T) |h[k]|`, `h` the
    /// bank's impulse response, which is at most the sum of the modes' own remainders. Each mode's
    /// remainder, gain included, is bounded in closed form from its poles (the residue and secant
    /// forms of [`Decay`](tutti_dsp_section::Decay)), and each is taken to `floor` over the count of
    /// modes ([`Parallel`]), so a bank of many modes or of large gains rings longer than its slowest
    /// mode alone, by the share of the floor. The last answer is kept, so asking once a block with
    /// the same floor is a comparison.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        self.bank.tail(floor)
    }

    /// Whether the coefficients are still and every mode's state is exactly 0, so silent input
    /// gives exactly 0 out and changes nothing.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.bank.is_at_rest()
    }

    /// Runs the block's input through the modes into its output, channel by channel; the output
    /// replaces what was in it. A channel whose state is not finite after the block is reset after
    /// it (the block that wrote the NaN is passed on). Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the bank's width in channels.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        self.bank.process(true, |_| None, block)
    }

    /// [`process`](Self::process) with the controls moved by `signals`, frame `i` of a signal at
    /// frame `i` of the block. The offsets are added to the controls as they ramp and are not
    /// ramped themselves. They are read at the frames that are a multiple of
    /// [`STRIDE`](Self::STRIDE), counted from [`new`](Self::new) over every frame processed and
    /// [skipped](Self::advance), and hold up to the next, so the output does not depend on where
    /// the stream is cut into blocks. With signals of zeros it is `process`, bit for bit.
    /// Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] as `process`, and when a signal is shorter than the block. Nothing is
    /// processed then.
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

#[cfg(test)]
mod tests;
