use alloc::boxed::Box;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_section::{Filter, Parallel, SecondOrder};
use tutti_units::{
    Db, Gain, Hz, Latency, OutOfRange, Real, SampleRate, Samples, Seconds, Tail, Unit,
};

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

/// The frames over which the bank's coefficients move to a new design.
const RETARGET_SECONDS: Seconds = Seconds::new(0.005);

/// The modes of a bank as the sections of a parallel sum.
type Sections<F> = Parallel<SecondOrder<F>, MAX_MODES>;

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
/// poles are those of [`SecondOrder::resonator`] at radius `r`; the numerator is the one that makes
/// the impulse response the sinusoid, and the sections are summed by [`Parallel`]. The input is the
/// excitation. A mode that is not played (see [`Mode`]) is silent.
///
/// The bank is a [`Filter`] over the parallel sum, so a [`retarget`](Self::retarget) moves the
/// coefficients in a straight line over 5 ms and the state is kept. A direct-form section can
/// diverge when its coefficients move every few frames between far-apart designs
/// ([`SecondOrder`]), and the ramp is long; retarget at the block rate or slower.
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
    rate: SampleRate,
    modes: Modes,
    filter: Filter<Sections<F>>,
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
fn section<F: Real>(mode: &Mode, f_ratio: f64, t_ratio: f64, rate: SampleRate) -> SecondOrder<F> {
    let silent = SecondOrder {
        b0: F::ZERO,
        b1: F::ZERO,
        b2: F::ZERO,
        a1: F::ZERO,
        a2: F::ZERO,
    };
    let frequency = Hz::new(mode.frequency.get() * f_ratio);
    let t60 = mode.decay.get() * t_ratio;
    let gain = mode.gain.get();
    if !(frequency.get() > 0.0
        && frequency.get() < rate.get() / 2.0
        && t60 > 0.0
        && gain.is_finite())
    {
        return silent;
    }
    // 60 dB is an amplitude of 1/1000: the time constant is T60 / ln 1000. A mode so slow that the
    // radius rounds to 1 is kept just under it.
    let radius = <f64 as Real>::exp(-<f64 as Real>::ln(1_000.0) / (t60 * rate.get()))
        .min(1.0 - f64::EPSILON);
    // A frequency that is not above 0 Hz and below the Nyquist frequency has no design.
    let Ok(poles) = SecondOrder::<F>::resonator(frequency, radius, rate) else {
        return silent;
    };
    let w = frequency.to_radians_per_frame(rate).get();
    SecondOrder {
        b0: F::ZERO,
        b1: F::from_design(gain * radius * <f64 as Real>::sin(w)),
        b2: F::ZERO,
        a1: poles.a1,
        a2: poles.a2,
    }
}

impl<F: Float> ModalBank<F> {
    /// A silent bank of `modes` on `width` channels at `rate`, at the controls
    /// [`ModalControls::from_first_mode`] of `modes`. Allocates; call it on the control side.
    #[must_use]
    pub fn new(modes: &Modes, width: ChannelCount, rate: SampleRate) -> Self {
        let steps = RETARGET_SECONDS.to_samples(rate).max(Samples::new(1));
        let controls = ModalControls::from_first_mode(modes);
        let initial = Self::design(modes, &controls, rate);
        let mut filter = Filter::new(width, initial, steps);
        filter.jump_to_target();
        Self {
            rate,
            modes: modes.clone(),
            filter,
        }
    }

    /// The sections of `modes` at `controls`.
    fn design(modes: &Modes, controls: &ModalControls, rate: SampleRate) -> Sections<F> {
        let first = modes.first();
        let f_ratio = positive(controls.frequency.get() / first.frequency.get(), 1.0);
        let t_ratio = positive(controls.decay.get() / first.decay.get(), 1.0);
        let mut sections = Sections::new();
        for mode in modes.as_slice() {
            // There is room: the count is at most `MAX_MODES`.
            let _ = sections.push(section(mode, f_ratio, t_ratio, rate));
        }
        sections
    }

    /// The modes as configured.
    #[must_use]
    pub fn modes(&self) -> &Modes {
        &self.modes
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.filter.width()
    }

    /// Aims every mode at `controls`: the coefficients move there over 5 ms and the state is kept.
    /// Allocates nothing.
    pub fn retarget(&mut self, controls: &ModalControls) {
        self.filter
            .retarget(Self::design(&self.modes, controls, self.rate));
    }

    /// Moves the coefficients to the controls at once, skipping the ramp. Allocates nothing.
    pub fn jump_to_target(&mut self) {
        self.filter.jump_to_target();
    }

    /// Back to silence: every mode's state is zero, the coefficients keep their target. No
    /// allocation.
    pub fn reset(&mut self) {
        self.filter.reset();
    }

    /// The processing latency: none, the bank answers from its first frame.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the bank rings after its input stops: the frame past which the output stays under
    /// `floor` of the input's peak for every input of that peak, one of a single sign included, for
    /// the controls it is aimed at, and [`Tail::Unknown`] while the controls move.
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
        self.filter.tail(floor)
    }

    /// Whether the coefficients are still and every mode's state is exactly 0, so silent input
    /// gives exactly 0 out and changes nothing.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.filter.is_at_rest()
    }

    /// Runs the block's input through the modes into its output, channel by channel; the output
    /// replaces what was in it. A channel whose state is not finite after the block is reset after
    /// it (the block that wrote the NaN is passed on). Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the bank's width in channels.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        self.filter.process(block)
    }
}

mod membrane;

#[cfg(test)]
mod tests;
