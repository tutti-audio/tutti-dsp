use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_dsp_recursive_design::{InPhase, PhaseSplitter, Quadrature};
use tutti_dsp_section::Section;
use tutti_units::{Db, Hz, Latency, SampleRate, Samples, Tail};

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
/// time. Everything is allocated in [`new`](Self::new), which is the only call that allocates.
///
/// # Examples
///
/// A sine at 3 kHz shifted up by 1 kHz is at 4 kHz:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_modulator::{FrequencyShifter, FrequencyShifterControls};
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
/// shifter.process(&mut block).unwrap();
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
        Self {
            width,
            sample_rate,
            in_phase: splitter.in_phase(),
            quadrature: splitter.quadrature(),
            states: vec![Pair::<F>::default(); width.count()].into_boxed_slice(),
            carrier: Carrier::new(
                Hz::finite(controls.shift.get()).unwrap_or(Hz::ZERO),
                sample_rate,
            ),
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Takes `controls`; the carrier's phase is kept. Allocates nothing.
    pub fn retarget(&mut self, controls: &FrequencyShifterControls) {
        self.carrier.retarget(
            Hz::finite(controls.shift.get()).unwrap_or(Hz::ZERO),
            self.sample_rate,
        );
    }

    /// Silences the networks and puts the carrier back at phase 0. The shift keeps its target.
    pub fn reset(&mut self) {
        self.states.fill(Pair::<F>::default());
        self.carrier.sine.reset();
        self.carrier.cosine.reset();
        self.carrier.cosine.locate(0.25);
    }

    /// Moves the shifter on by `frames` frames of silence without running them, in constant time:
    /// the carrier is where `frames` frames of [`process`](Self::process) would leave it, bit for
    /// bit, and the two networks are silenced.
    ///
    /// For a shifter whose networks are silent (new or [`reset`](Self::reset), then retargeted),
    /// `advance(n)` then `process` gives the same output, bit for bit, as `process` of `n` frames of
    /// silence then `process`: the carrier's phase is integer arithmetic and identical, and a silent
    /// network stays silent through silent input. For one that is ringing, the output is as if the
    /// ring-out had finished. A node that skips its blocks while it is idle calls this with the
    /// frames it skipped.
    pub fn advance(&mut self, frames: Samples) {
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
    /// under `floor`, and the figure is the longer of the two chains' tails to that level.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        // Half an amplitude is 20 log10(2) dB.
        let each = Db::new(floor.get() - 6.020_599_913_279_624);
        self.in_phase.tail(each).max(self.quadrature.tail(each))
    }

    /// Shifts channel `c` of the block's input into channel `c` of its output, every channel on the
    /// one carrier. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the shifter's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_channels(self.width, self.width)?;
        let frames = block.frames();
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
            if !InPhase::<F>::is_finite(i_state) || !Quadrature::<F>::is_finite(q_state) {
                *i_state = Default::default();
                *q_state = Default::default();
            }
            end = carrier;
        }
        self.carrier = end;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
