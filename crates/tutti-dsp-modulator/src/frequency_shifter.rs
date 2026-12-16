//! [`FrequencyShifter`]: single-sideband modulation of the quadrature pair of a phase splitter.

use alloc::boxed::Box;
use alloc::vec;
use core::fmt;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Lerp;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_dsp_recursive_design::PhaseSplitter;
use tutti_dsp_section::Section;
use tutti_units::{Hz, Latency, SampleRate, Samples, Tail};

/// The controls of a [`FrequencyShifter`].
#[derive(Clone, Copy, Debug, PartialEq)]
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

    /// One frame on.
    #[inline]
    fn advance(&mut self) {
        self.sine.advance(Samples::new(1));
        self.cosine.advance(Samples::new(1));
    }
}

/// What a shifter runs per channel, behind the one type the chains of a splitter cannot be named
/// as (`PhaseSplitter` hands them out as `impl Section`).
trait Channels<F: Float>: fmt::Debug + Send + Sync {
    fn clone_box(&self) -> Box<dyn Channels<F>>;
    fn reset(&mut self);
    fn tail(&self) -> Tail;
    /// Channel `c`: `y = I cos(theta) + Q sin(theta)` from the carrier's phase `start`, and the
    /// channel's state reset if the block left it non-finite. Returns the carrier a frame past the
    /// block's last.
    fn run(&mut self, c: usize, x: &[F], y: &mut [F], start: Carrier) -> Carrier;
}

/// One channel's states beside the two chains every channel shares.
struct Pairs<I: Section, Q: Section> {
    in_phase: I,
    quadrature: Q,
    states: Box<[(I::State, Q::State)]>,
}

impl<I: Section, Q: Section> fmt::Debug for Pairs<I, Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pairs")
            .field("states", &self.states)
            .finish_non_exhaustive()
    }
}

/// The longer of two tails: unbounded or unknown wins.
fn longer(a: Tail, b: Tail) -> Tail {
    match (a.samples(), b.samples()) {
        (Some(x), Some(y)) => Tail::Finite(x.max(y)),
        (None, _) => a,
        (_, None) => b,
    }
}

impl<F, I, Q> Channels<F> for Pairs<I, Q>
where
    F: Float,
    I: Section<Sample = F> + Send + Sync + 'static,
    Q: Section<Sample = F> + Send + Sync + 'static,
    I::State: Send + Sync,
    Q::State: Send + Sync,
{
    fn clone_box(&self) -> Box<dyn Channels<F>> {
        Box::new(Self {
            in_phase: self.in_phase,
            quadrature: self.quadrature,
            states: self.states.clone(),
        })
    }

    fn reset(&mut self) {
        self.states.fill((I::State::default(), Q::State::default()));
    }

    fn tail(&self) -> Tail {
        longer(
            self.in_phase.tail(TAIL_FLOOR),
            self.quadrature.tail(TAIL_FLOOR),
        )
    }

    fn run(&mut self, c: usize, x: &[F], y: &mut [F], start: Carrier) -> Carrier {
        let mut carrier = start;
        let (i_state, q_state) = &mut self.states[c];
        for (y, &x) in y.iter_mut().zip(x) {
            let i = self.in_phase.tick(i_state, x);
            let q = self.quadrature.tick(q_state, x);
            let (cos, sin) = carrier.read::<F>();
            carrier.advance();
            *y = i * cos + q * sin;
        }
        if !I::is_finite(i_state) || !Q::is_finite(q_state) {
            *i_state = I::State::default();
            *q_state = Q::State::default();
        }
        carrier
    }
}

/// A frequency shifter of any width: every frequency of the input moved by a shift in hertz, up or
/// down, by single-sideband modulation (Vadim Zavalishin, *The Art of VA Filter Design*, section
/// 10.12, "Frequency shifter").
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
/// The name is not `FrequencyShifterBank`: the per-channel networks are independent but they are one
/// effect over one carrier, not a bank of filters to index.
///
/// The carrier is shared by the channels, an [`Lfo`]'s exact phase count read as the ideal sine and
/// cosine, so they stay in phase and any cut of the stream into blocks renders the same bits. A
/// change of the shift, through zero too, bends the carrier's phase slope and never jumps it, so it
/// needs no ramp. The network is a phase network,
/// not a delay, so it has no latency; it rings for its slowest pole's decay ([`tail`](Self::tail)).
/// A channel whose state a NaN or an infinity reached is reset after the block that wrote it.
///
/// The chains are held behind one boxed trait object, since a splitter hands them out as
/// `impl Section`; the call is one per channel per block, not per frame. Everything is allocated in
/// [`new`](Self::new).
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
#[derive(Debug)]
pub struct FrequencyShifter<F: Float> {
    width: ChannelCount,
    sample_rate: SampleRate,
    channels: Box<dyn Channels<F>>,
    carrier: Carrier,
}

impl<F: Float> Clone for FrequencyShifter<F> {
    fn clone(&self) -> Self {
        Self {
            width: self.width,
            sample_rate: self.sample_rate,
            channels: self.channels.clone_box(),
            carrier: self.carrier,
        }
    }
}

impl<F: Float + Lerp> FrequencyShifter<F> {
    /// A silent shifter of `width` channels at `sample_rate`, shifting by `controls`, the carrier at
    /// phase 0. Allocates: build it on the control side.
    #[must_use]
    pub fn new(
        width: ChannelCount,
        sample_rate: SampleRate,
        controls: &FrequencyShifterControls,
    ) -> Self {
        let splitter = PhaseSplitter::<F>::new();
        let channels = Pairs {
            in_phase: splitter.in_phase(),
            quadrature: splitter.quadrature(),
            states: vec![Default::default(); width.count()].into_boxed_slice(),
        };
        Self {
            width,
            sample_rate,
            channels: Box::new(channels),
            carrier: Carrier::new(controls.shift.finite_or(Hz::ZERO), sample_rate),
        }
    }
}

impl<F: Float> FrequencyShifter<F> {
    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Takes `controls`; the carrier's phase is kept. No allocation.
    pub fn retarget(&mut self, controls: &FrequencyShifterControls) {
        self.carrier
            .retarget(controls.shift.finite_or(Hz::ZERO), self.sample_rate);
    }

    /// Silences the networks and puts the carrier back at phase 0. The shift keeps its target.
    pub fn reset(&mut self) {
        self.channels.reset();
        self.carrier.sine.reset();
        self.carrier.cosine.reset();
        self.carrier.cosine.locate(0.25);
    }

    /// The processing latency: none, the network is a phase network and not a delay.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the shifter rings after its input stops, until it is [`TAIL_FLOOR`] down: the
    /// longer of its two chains' tails.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.channels.tail()
    }

    /// Shifts channel `c` of the block's input into channel `c` of its output, every channel on the
    /// one carrier. No allocation.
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
                end.advance();
            }
        }
        for c in 0..self.width.count() {
            end = self
                .channels
                .run(c, input.plane(c), output.plane_mut(c), start);
        }
        self.carrier = end;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
