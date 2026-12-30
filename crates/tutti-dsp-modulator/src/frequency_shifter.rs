use alloc::boxed::Box;
use alloc::vec;
use core::marker::PhantomData;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Modulation;
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_dsp_recursive_design::{InPhase, PhaseSplitter, Quadrature};
use tutti_dsp_section::Section;
use tutti_units::{Db, Hz, Latency, SampleRate, Samples, Tail};

use crate::per_frame::{CHUNK, LastOffset};

/// Changes to a [`FrequencyShifter`]'s shift, one value per frame.
///
/// It is required. A signal of zeros leaves the control exactly as it is. It must be at least as
/// long as the block.
#[derive(Clone, Copy, Debug)]
pub struct FrequencyShifterSignals<'a, F> {
    /// Added to [`FrequencyShifterControls::shift`], in hertz
    /// ([`Linear`](tutti_dsp_interpolation::Offset::Linear)). The sum is clamped to plus or minus
    /// half the sample rate. A value that is not finite counts as 0.
    pub shift: Modulation<'a, F>,
}

/// `shift` as the carriers take it: at most half the sample rate in magnitude, and 0 when it is not
/// finite.
fn domain(shift: Hz, sample_rate: SampleRate) -> Hz {
    let most = sample_rate.get() / 2.0;
    let finite = Hz::finite(shift.get()).unwrap_or(Hz::ZERO);
    Hz::new(finite.get().clamp(-most, most))
}

/// The settings of a [`FrequencyShifter`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrequencyShifterControls {
    /// How far every frequency moves: up if positive, down if negative.
    ///
    /// A shift larger than half the sample rate either way is taken as that. One that is not finite
    /// is no shift.
    pub shift: Hz,
}

impl FrequencyShifterControls {
    /// No shift.
    pub const DEFAULT: Self = Self { shift: Hz::ZERO };
}

impl Default for FrequencyShifterControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The two carriers of a shifter: the sine and the cosine of one phase that runs at the shift,
/// backwards when the shift is negative.
#[derive(Clone, Copy, Debug)]
struct Carrier {
    sine: Lfo,
    cosine: Lfo,
}

impl Carrier {
    /// Both at the start, running at `shift`: the sine at phase 0 and the cosine a quarter cycle
    /// ahead of it.
    fn new(shift: Hz, sample_rate: SampleRate) -> Self {
        let sine = Lfo::new(LfoWave::Sine, shift, sample_rate);
        let mut cosine = sine;
        cosine.locate(0.25);
        Self { sine, cosine }
    }

    /// Runs at `shift` from here on, the phase kept.
    fn retarget(&mut self, shift: Hz, sample_rate: SampleRate) {
        self.sine.retarget(shift, sample_rate);
        self.cosine.retarget(shift, sample_rate);
    }

    /// `(cos, sin)` of the phase now, in `F`.
    #[inline]
    fn read<F: Float>(&self) -> (F, F) {
        (
            F::from_design(self.cosine.value().get()),
            F::from_design(self.sine.value().get()),
        )
    }

    /// `frames` frames on, in constant time.
    #[inline]
    fn advance(&mut self, frames: Samples) {
        self.sine.advance(frames);
        self.cosine.advance(frames);
    }
}

/// One channel's states of the two chains.
type Pair = (<InPhase as Section>::State, <Quadrature as Section>::State);

/// Moves every frequency of a sound up or down by the same number of hertz.
///
/// Shifted by 1 kHz, a 3 kHz tone becomes 4 kHz and a 100 Hz one 1.1 kHz. So harmonics no longer
/// line up, unlike a pitch shifter, and speech sounds strange.
///
/// # Examples
///
/// A sine at 3 kHz shifted up by 1 kHz is at 4 kHz:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_modulator::{
///     FrequencyShifter, FrequencyShifterControls, FrequencyShifterSignals,
/// };
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let mut shifter = FrequencyShifter::<f64>::new(
///     ChannelCount::MONO,
///     rate,
///     &FrequencyShifterControls { shift: Hz::new(1_000.0) },
/// );
/// let w = core::f64::consts::TAU * 3_000.0 / 48_000.0;
/// let input: Vec<f64> = (0..4_800).map(|n| (w * n as f64).sin()).collect();
/// let mut output = vec![0.0f64; 4_800];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// let zeros = vec![0.0f64; 4_800];
/// let shift = Modulation { law: Offset::Linear, frames: &zeros };
/// shifter.process(FrequencyShifterSignals { shift }, &mut block).unwrap();
/// // The last 480 frames are 40 cycles of 4 kHz. Measure how much 4 kHz is in them.
/// let v = core::f64::consts::TAU * 4_000.0 / 48_000.0;
/// let (mut re, mut im) = (0.0, 0.0);
/// for (n, y) in output.iter().enumerate().skip(4_320) {
///     re += y * (v * n as f64).sin();
///     im += y * (v * n as f64).cos();
/// }
/// let amplitude = 2.0 * (re * re + im * im).sqrt() / 480.0;
/// assert!((amplitude - 1.0).abs() < 0.01);
/// ```
///
/// # How well it works
///
/// A frequency below zero folds back: a tone at `f` comes out at `|f + s|` for a shift `s`.
///
/// A small unwanted copy also appears, at `|f - s|`. Within
/// [`quadrature_band`](tutti_dsp_recursive_design::quadrature_band) it is at most 0.0061 of the
/// wanted tone (-44 dB). Outside that band a sine comes out as both.
///
/// # Behaviour
///
/// There is no latency, but the filters ring on for a while after the input stops
/// ([`tail`](Self::tail)). A new shift, through zero too, needs no ramp. If a NaN or an infinity
/// enters a channel's filter, that channel's state is cleared at the end of the block.
///
/// Channels share the carrier, so they stay in phase, and the output does not depend on how the
/// stream is cut into blocks. Only [`new`](Self::new) allocates.
///
/// # Algorithm
///
/// This is *single-sideband modulation*. A [`PhaseSplitter`] turns each channel into two copies,
/// `I` and `Q`, 90 degrees apart (two chains of all-pass filters, [`InPhase`] and [`Quadrature`]).
/// With `theta = 2 pi s t`, the output is `I cos(theta) + Q sin(theta)`, the real part of
/// `(I - jQ) e^{j theta}`.
///
/// If the two copies differ by `90 degrees + e`, the unwanted copy is `tan(e / 2)` of the wanted
/// one. Inside the band `|e|` is at most
/// [`QUADRATURE_ERROR`](tutti_dsp_recursive_design::QUADRATURE_ERROR).
///
/// As in the "Frequency shifter" of Vadim Zavalishin, *The Art of VA Filter Design*.
#[derive(Clone, Debug)]
pub struct FrequencyShifter<F: Float> {
    width: ChannelCount,
    sample_rate: SampleRate,
    in_phase: InPhase,
    quadrature: Quadrature,
    states: Box<[Pair]>,
    carrier: Carrier,
    shift: Hz,
    float: PhantomData<F>,
}

impl<F: Float> FrequencyShifter<F> {
    /// Creates a silent shifter of `width` channels, shifting by `controls`, with the carrier at
    /// phase
    /// 0. This allocates.
    ///
    /// See [`FrequencyShifter`] for an example.
    #[must_use]
    pub fn new(
        width: ChannelCount,
        sample_rate: SampleRate,
        controls: &FrequencyShifterControls,
    ) -> Self {
        let splitter = PhaseSplitter::new();
        let shift = domain(controls.shift, sample_rate);
        Self {
            width,
            sample_rate,
            in_phase: splitter.in_phase(),
            quadrature: splitter.quadrature(),
            states: vec![Pair::default(); width.count()].into_boxed_slice(),
            carrier: Carrier::new(shift, sample_rate),
            shift,
            float: PhantomData,
        }
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Takes a new shift, keeping the carrier's phase. This never allocates.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_modulator::{FrequencyShifter, FrequencyShifterControls};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let mut shifter = FrequencyShifter::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000,
    ///     &FrequencyShifterControls::DEFAULT);
    /// shifter.retarget(&FrequencyShifterControls { shift: Hz::new(-50.0) });
    /// ```
    pub fn retarget(&mut self, controls: &FrequencyShifterControls) {
        self.shift = domain(controls.shift, self.sample_rate);
        self.carrier.retarget(self.shift, self.sample_rate);
    }

    /// Silences the filters. The carrier keeps its phase, as it would running silence;
    /// [`restart`](Self::restart) goes back to its start.
    pub fn reset(&mut self) {
        self.states.fill(Pair::default());
    }

    /// Puts the carrier back at phase 0. The shift keeps its target and the filters their state;
    /// [`reset`](Self::reset) silences them.
    pub fn restart(&mut self) {
        self.carrier.sine.restart();
        self.carrier.cosine.restart();
        self.carrier.cosine.locate(0.25);
    }

    /// Moves on by `frames` frames of silence without processing them, in constant time.
    ///
    /// The carrier ends where [`process`](Self::process) with a signal of zeros would leave it, bit
    /// for bit, and the filters are silenced. No frames change nothing.
    ///
    /// So on a silent shifter (new, or [`reset`](Self::reset) then retargeted), `advance(n)` then
    /// `process` gives the same bits as processing `n` frames of silence first. On a ringing one,
    /// it is as if the ringing had finished. Call it for blocks you skip.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_modulator::{FrequencyShifter, FrequencyShifterControls};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let mut shifter = FrequencyShifter::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000,
    ///     &FrequencyShifterControls::DEFAULT);
    /// shifter.advance(Samples::new(48_000));
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        self.carrier.advance(frames);
        self.states.fill(Pair::default());
    }

    /// Returns the processing delay: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long it rings after its input stops, until it is `floor` below the level it rang
    /// at.
    ///
    /// The answer may be longer than the true ring-out, never shorter.
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR), -60 dB, is the usual figure.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_modulator::{FrequencyShifter, FrequencyShifterControls};
    /// use tutti_units::{Db, SampleRate, Tail};
    ///
    /// let shifter = FrequencyShifter::<f32>::new(ChannelCount::MONO, SampleRate::HZ_48000,
    ///     &FrequencyShifterControls::DEFAULT);
    /// assert!(matches!(shifter.tail(Db::new(-60.0)), Tail::Finite(_)));
    /// ```
    ///
    /// # Algorithm
    ///
    /// The output `I cos + Q sin` is at most `|I| + |Q|`. So each filter chain is asked for the
    /// floor less 6.02 dB (half the amplitude), and the answer is [`PhaseSplitter::tail`] to that
    /// level.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        // Half an amplitude is 20 log10(2) dB.
        let each = Db::new(floor.get() - 6.020_599_913_279_624);
        PhaseSplitter::new().tail(each)
    }

    /// Shifts each channel of the block's input into its output.
    ///
    /// The shift is moved by `signals` frame by frame. A signal of zeros is the controls alone, bit
    /// for bit. This never allocates.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's input or output does not have the shifter's number
    /// of channels, or [`BlockMismatch::Frames`] if the signal is shorter than the block. Nothing
    /// is processed then.
    ///
    /// See [`FrequencyShifter`] for an example.
    pub fn process(
        &mut self,
        signals: FrequencyShifterSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        signals.shift.check(block.frames())?;
        let n = block.frames().get();
        let (input, mut output) = block.split();
        let base = self.shift.get();
        let mut last = LastOffset::new();
        let mut carrier = self.carrier;
        // Every channel takes the same carrier, computed once a chunk. An offset of 0 moves
        // nothing by any law: the step is the control's, bit for bit.
        let mut wave = [(F::ZERO, F::ZERO); CHUNK];
        for start in (0..n).step_by(CHUNK) {
            let end = n.min(start + CHUNK);
            let wave = &mut wave[..end - start];
            for (i, pair) in (start..).zip(wave.iter_mut()) {
                if last.moved_to(signals.shift.offset(i)) {
                    // The LFOs keep the step under half a cycle a frame, which is the clamp.
                    carrier.retarget(Hz::new(signals.shift.apply(base, i)), self.sample_rate);
                }
                *pair = carrier.read::<F>();
                carrier.advance(Samples::new(1));
            }
            for (c, (i_state, q_state)) in self.states.iter_mut().enumerate() {
                let y = &mut output.plane_mut(c)[start..end];
                let x = &input.plane(c)[start..end];
                for ((y, &x), &(cos, sin)) in y.iter_mut().zip(x).zip(&*wave) {
                    let i = self.in_phase.tick_for::<F>(i_state, x.into());
                    let q = self.quadrature.tick_for::<F>(q_state, x.into());
                    *y = F::from_f64(i) * cos + F::from_f64(q) * sin;
                }
            }
        }
        for (i_state, q_state) in &mut self.states {
            clear_if_not_finite(i_state, q_state);
        }
        // Back to the control's step: `advance` runs at it.
        carrier.retarget(self.shift, self.sample_rate);
        self.carrier = carrier;
        Ok(())
    }
}

/// Clears a channel's states when a NaN or an infinity has entered either.
fn clear_if_not_finite(
    i_state: &mut <InPhase as Section>::State,
    q_state: &mut <Quadrature as Section>::State,
) {
    if !InPhase::is_finite(i_state) || !Quadrature::is_finite(q_state) {
        *i_state = Default::default();
        *q_state = Default::default();
    }
}

impl<F: Float> StatefulProcessor for FrequencyShifter<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        false
    }

    fn jump_to_target(&mut self) {}

    fn is_at_rest(&self) -> bool {
        self.states.iter().all(|&s| s == Pair::default())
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
