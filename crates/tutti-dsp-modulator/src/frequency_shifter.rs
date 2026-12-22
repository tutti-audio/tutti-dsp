use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Modulation;
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_dsp_recursive_design::{InPhase, PhaseSplitter, Quadrature};
use tutti_dsp_section::Section;
use tutti_units::{Db, Hz, Latency, SampleRate, Samples, Tail};

use crate::per_frame::{CHUNK, LastOffset};

/// The per-frame offsets a [`FrequencyShifter`] adds to its controls, in the audio's float. A
/// control that nothing drives takes a signal of zeros, which leaves the control's value as it is,
/// bit for bit. A signal is at least as long as the frames a call renders:
/// [`process`](FrequencyShifter::process) refuses a shorter one and renders nothing.
#[derive(Clone, Copy, Debug)]
pub struct FrequencyShifterSignals<'a, F> {
    /// The offset of the shift, added by its law to the shift of the controls, frame by frame (a
    /// [`Linear`](tutti_dsp_interpolation::Offset::Linear) offset is hertz). The sum is clamped into
    /// plus or minus half the sample rate. A frame that is not finite is 0.
    pub shift: Modulation<'a, F>,
}

/// `shift` as the carriers take it: at most half the sample rate in magnitude, and 0 when it is not
/// finite.
fn domain(shift: Hz, sample_rate: SampleRate) -> Hz {
    let most = sample_rate.get() / 2.0;
    let finite = Hz::finite(shift.get()).unwrap_or(Hz::ZERO);
    Hz::new(finite.get().clamp(-most, most))
}

/// The controls of a [`FrequencyShifter`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrequencyShifterControls {
    /// How far every frequency moves: up when positive, down when negative. At most half the
    /// sample rate in magnitude (a larger shift is that one); one that is not finite is no shift.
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
type Pair<F> = (
    <InPhase<F> as Section>::State,
    <Quadrature<F> as Section>::State,
);

/// A frequency shifter of any width: every frequency of the input moved by a shift in hertz, up or
/// down, by single-sideband modulation of the quadrature pair of a phase splitter (as in the
/// "Frequency shifter" of Vadim Zavalishin, *The Art of VA Filter Design*).
///
/// A [`PhaseSplitter`] turns each channel into the analytic signal `I - jQ`, the pair of all-pass
/// chains whose outputs are 90 degrees apart. With the carrier phase `theta[n] = 2 pi s n / fs` for the
/// shift `s`, which runs backwards when `s` is negative, the output is `I cos(theta) + Q sin(theta)`,
/// the real part of `(I - jQ) e^{j theta}`: a sine at `f` comes out at `f + s`, or at `|f + s|` when
/// that is below zero. A pair whose phases differ by `90 degrees + e` leaves a second sideband at `|f - s|`
/// with `tan(e / 2)` of the wanted one's amplitude, so within
/// [`quadrature_band`](tutti_dsp_recursive_design::quadrature_band), where `|e|` is at most
/// [`QUADRATURE_ERROR`](tutti_dsp_recursive_design::QUADRATURE_ERROR), the unwanted sideband is at
/// most 0.0061 of the wanted one (-44 dB). Outside that band the pair is not in quadrature and a
/// sine there comes out as both sidebands.
///
/// The carrier is shared by the channels, an [`Lfo`]'s exact phase count read as the ideal sine and
/// cosine, so they stay in phase and any cut of the stream into blocks renders the same bits. A
/// change of the shift, through zero too, bends the carrier's phase slope and never jumps it, so it
/// needs no ramp. The network is a phase network,
/// not a delay, so it has no latency; it rings for its slowest pole's decay ([`tail`](Self::tail)).
/// If a NaN or an infinity enters a channel's filter state, that state is cleared at the end of the
/// block, so the damage is limited to that block.
///
/// The chains are the splitter's sections ([`InPhase`] and [`Quadrature`]), ticked a frame at a
/// time. A [`FrequencyShifterSignals`] moves the shift at every frame; the carrier's phase at a
/// frame is the sum of the steps of the frames before it. Everything is allocated in [`new`](Self::new), which is the only call that allocates.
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
/// // The last 480 frames are 40 cycles of 4 kHz: its correlation with a 4 kHz sine is about 1/2.
/// let v = core::f64::consts::TAU * 4_000.0 / 48_000.0;
/// let (mut re, mut im) = (0.0, 0.0);
/// for (n, y) in output.iter().enumerate().skip(4_320) {
///     re += y * (v * n as f64).sin();
///     im += y * (v * n as f64).cos();
/// }
/// let amplitude = 2.0 * (re * re + im * im).sqrt() / 480.0;
/// assert!((amplitude - 1.0).abs() < 0.01);
/// ```
#[derive(Clone, Debug)]
pub struct FrequencyShifter<F: Float> {
    width: ChannelCount,
    sample_rate: SampleRate,
    in_phase: InPhase<F>,
    quadrature: Quadrature<F>,
    states: Box<[Pair<F>]>,
    carrier: Carrier,
    shift: Hz,
}

impl<F: Float> FrequencyShifter<F> {
    /// A silent shifter of `width` channels at `sample_rate`, shifting by `controls`, the carrier at
    /// phase 0. Allocates.
    #[must_use]
    pub fn new(
        width: ChannelCount,
        sample_rate: SampleRate,
        controls: &FrequencyShifterControls,
    ) -> Self {
        let splitter = PhaseSplitter::<F>::new();
        let shift = domain(controls.shift, sample_rate);
        Self {
            width,
            sample_rate,
            in_phase: splitter.in_phase(),
            quadrature: splitter.quadrature(),
            states: vec![Pair::<F>::default(); width.count()].into_boxed_slice(),
            carrier: Carrier::new(shift, sample_rate),
            shift,
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Takes `controls`; the carrier's phase is kept. Allocates nothing.
    pub fn retarget(&mut self, controls: &FrequencyShifterControls) {
        self.shift = domain(controls.shift, self.sample_rate);
        self.carrier.retarget(self.shift, self.sample_rate);
    }

    /// Silences the two networks. The signal state alone is cleared: the carrier keeps its phase,
    /// as running silence would leave it ([`restart`](Self::restart) goes back to its start).
    pub fn reset(&mut self) {
        self.states.fill(Pair::<F>::default());
    }

    /// Puts the carrier back at phase 0. The shift keeps its target, and the networks their state:
    /// [`reset`](Self::reset) silences them.
    pub fn restart(&mut self) {
        self.carrier.sine.restart();
        self.carrier.cosine.restart();
        self.carrier.cosine.locate(0.25);
    }

    /// Moves the shifter on by `frames` frames of silence without running them, in constant time:
    /// the carrier is where `frames` frames of [`process`](Self::process) at offsets of 0 would leave
    /// it, bit for bit, and the two networks are silenced.
    ///
    /// For a shifter whose networks are silent (new or [`reset`](Self::reset), then retargeted),
    /// `advance(n)` then `process` gives the same output, bit for bit, as `process` of `n` frames of
    /// silence then `process`: the carrier's phase is integer arithmetic and identical, and a silent
    /// network stays silent through silent input. For one that is ringing, the output is as if the
    /// ring-out had finished. A node that skips its blocks while it is idle calls this with the
    /// frames it skipped. No frames change nothing.
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        self.carrier.advance(frames);
        self.states.fill(Pair::<F>::default());
    }

    /// The processing latency: none, the network is a phase network and not a delay.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the shifter rings after its input stops, until it is `floor` below the level it rang
    /// at ([`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR), -60 dB, is the usual figure; -120 dB the
    /// nodes' idle floor). The result may be longer than the true ring-out but never shorter.
    ///
    /// The output is `i cos + q sin` of the two chains' outputs, so it is under `|i| + |q|`. Each
    /// chain is asked for the floor less 6.02 dB, half the amplitude, so that the two together are
    /// under `floor`, and the figure is [`PhaseSplitter::tail`] to that level.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        // Half an amplitude is 20 log10(2) dB.
        let each = Db::new(floor.get() - 6.020_599_913_279_624);
        PhaseSplitter::<F>::new().tail(each)
    }

    /// Shifts channel `c` of the block's input into channel `c` of its output, every channel on the
    /// one carrier, its shift at each frame moved by the offset of `signals`. A signal of zeros is
    /// the controls alone, bit for bit. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the shifter's width, or
    /// [`BlockMismatch::Frames`] when a signal in `signals` is shorter than the block. Nothing is
    /// processed then.
    pub fn process(
        &mut self,
        signals: FrequencyShifterSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let frames = block.frames();
        signals.shift.check(frames)?;
        // Offsets of zero move nothing by any law, so the loop that reads no signal gives the same
        // bits, and where the stream is cut changes nothing.
        if !signals.shift.is_zero(frames) {
            self.run_offsets(signals.shift, block);
            return Ok(());
        }
        let (input, mut output) = block.split();
        let start = self.carrier;
        // Every channel walks the same frames from the same phase; with no channel the carrier
        // still advances by the block.
        let mut end = start;
        if self.width.count() == 0 {
            for _ in 0..frames.get() {
                end.advance(Samples::new(1));
            }
        }
        for (c, (i_state, q_state)) in self.states.iter_mut().enumerate() {
            let mut carrier = start;
            for (y, &x) in output.plane_mut(c).iter_mut().zip(input.plane(c)) {
                let i = self.in_phase.tick(i_state, x);
                let q = self.quadrature.tick(q_state, x);
                let (cos, sin) = carrier.read::<F>();
                carrier.advance(Samples::new(1));
                *y = i * cos + q * sin;
            }
            clear_if_not_finite::<F>(i_state, q_state);
            end = carrier;
        }
        self.carrier = end;
        Ok(())
    }

    /// The block with a shift of its own at each frame.
    fn run_offsets(&mut self, shift: Modulation<'_, F>, block: &mut Block<'_, F>) {
        let n = block.frames().get();
        let (input, mut output) = block.split();
        let base = self.shift.get();
        let mut last = LastOffset::new();
        let mut carrier = self.carrier;
        let mut wave = [(F::ZERO, F::ZERO); CHUNK];
        for start in (0..n).step_by(CHUNK) {
            let end = n.min(start + CHUNK);
            let wave = &mut wave[..end - start];
            for (i, pair) in (start..).zip(wave.iter_mut()) {
                if last.moved_to(shift.offset(i)) {
                    // The LFOs keep the step under half a cycle a frame, which is the clamp.
                    carrier.retarget(Hz::new(shift.apply(base, i)), self.sample_rate);
                }
                *pair = carrier.read::<F>();
                carrier.advance(Samples::new(1));
            }
            for (c, (i_state, q_state)) in self.states.iter_mut().enumerate() {
                let y = &mut output.plane_mut(c)[start..end];
                let x = &input.plane(c)[start..end];
                for ((y, &x), &(cos, sin)) in y.iter_mut().zip(x).zip(&*wave) {
                    let i = self.in_phase.tick(i_state, x);
                    let q = self.quadrature.tick(q_state, x);
                    *y = i * cos + q * sin;
                }
            }
        }
        for (i_state, q_state) in &mut self.states {
            clear_if_not_finite::<F>(i_state, q_state);
        }
        // Back to the control's step: `advance` and the loop with no signal run at it.
        carrier.retarget(self.shift, self.sample_rate);
        self.carrier = carrier;
    }
}

/// Clears a channel's states when a NaN or an infinity has entered either.
fn clear_if_not_finite<F: Float>(
    i_state: &mut <InPhase<F> as Section>::State,
    q_state: &mut <Quadrature<F> as Section>::State,
) {
    if !InPhase::<F>::is_finite(i_state) || !Quadrature::<F>::is_finite(q_state) {
        *i_state = Default::default();
        *q_state = Default::default();
    }
}

#[cfg(test)]
mod tests;
