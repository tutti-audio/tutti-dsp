use alloc::boxed::Box;
use alloc::vec;
use core::num::NonZeroUsize;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_dsp_section::{OrthogonalAllPass, OrthogonalAllPassState, Section};
use tutti_units::{Db, Feedback, Hz, Latency, Normalized, Real, SampleRate, Samples, Tail};

use crate::PhaserLayout;

/// The shortest glide of a [`locate`](Phaser::locate), in seconds.
const GLIDE: f64 = 0.05;

/// The fractions of the fastest provable decay that [`loop_ring`] tries.
const LADDER: [f64; 8] = [0.95, 0.9, 0.8, 0.7, 0.55, 0.4, 0.25, 0.1];

/// The band of frequencies a [`Phaser`]'s all-pass filters sweep across, from `min` (the low end of
/// the sweep) to `max` (the high end).
///
/// A range-checked value: [`new`](Self::new) refuses a bound that is not finite, a `min` that is not
/// above zero and a `min` above the `max`, and never clamps. A [`PhaserLayout`] refuses a top above
/// [`ceiling`](Self::ceiling) of its rate.
///
/// # Choosing a range
///
/// **The ring-out grows without bound at both ends of the band.** An all-pass at a break frequency `f`
/// delays by `1 / tan(pi f / fs)` frames at DC when `f` is under a quarter of the rate and by
/// `tan(pi f / fs)` at Nyquist above it, and the ring of a chain of `N` stages in a loop of feedback
/// `g` is about the loop's `ln(floor) / ln(g)` trips of `1 + N` times the larger of the two (the
/// ring [`Phaser::is_at_rest`] ends; [`Phaser::tail`] bounds it). The top is clamped to 90 percent of Nyquist by [`ceiling`](Self::ceiling),
/// where the delay is `tan(0.45 pi) = 6.31` frames a stage; at 99.9 percent it would be 637 frames a
/// stage, and as the top nears Nyquist it has no bound.
/// The bottom is not limited, and its delay is the larger of the two for a
/// low `min`: 76 frames a stage at 200 Hz, 764 at 20 Hz and 15 thousand at
/// 1 Hz, at 48 kHz.
///
/// # Examples
///
/// ```
/// use tutti_dsp_time_varying_delay::{SweepRange, SweepRangeError};
/// use tutti_units::{Hz, SampleRate};
///
/// let range = SweepRange::new(Hz::new(200.0), Hz::new(4_000.0)).unwrap();
/// assert_eq!(range, SweepRange::DEFAULT);
/// assert_eq!(
///     SweepRange::new(Hz::new(0.0), Hz::new(1.0)),
///     Err(SweepRangeError::NotPositive(Hz::new(0.0)))
/// );
/// assert_eq!(SweepRange::ceiling(SampleRate::HZ_48000), Hz::new(21_600.0));
/// ```
///
/// With the `serde` feature a range saves as its `min` and `max` and is read back through
/// [`new`](Self::new), so a bound that is not finite, a `min` that is not above zero and a `min`
/// above the `max` are refused.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "SweepRangeForm", try_from = "SweepRangeForm")
)]
pub struct SweepRange {
    min: Hz,
    max: Hz,
}

/// Why a [`SweepRange`] is invalid.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SweepRangeError {
    /// A bound is not finite.
    #[error("the sweep range {min:?}..{max:?} is not finite")]
    NotFinite {
        /// The refused bottom.
        min: Hz,
        /// The refused top.
        max: Hz,
    },
    /// The bottom is not above 0 Hz, where an all-pass has no break frequency.
    #[error("the sweep bottom {0:?} is not above 0 Hz")]
    NotPositive(Hz),
    /// The bottom is above the top.
    #[error("the sweep bottom {min:?} is above its top {max:?}")]
    Order {
        /// The refused bottom.
        min: Hz,
        /// The refused top.
        max: Hz,
    },
}

impl SweepRange {
    /// The default sweep: 200 to 4000 Hz.
    pub const DEFAULT: Self = Self {
        min: Hz::new(200.0),
        max: Hz::new(4_000.0),
    };

    /// The range from `min` to `max`.
    ///
    /// # Errors
    ///
    /// [`SweepRangeError::NotFinite`] if either bound is NaN or infinite,
    /// [`NotPositive`](SweepRangeError::NotPositive) if `min` is 0 or below, and
    /// [`Order`](SweepRangeError::Order) if `min > max`.
    pub fn new(min: Hz, max: Hz) -> Result<Self, SweepRangeError> {
        let (lo, hi) = (min.get(), max.get());
        if !(lo.is_finite() && hi.is_finite()) {
            return Err(SweepRangeError::NotFinite { min, max });
        }
        if lo <= 0.0 {
            return Err(SweepRangeError::NotPositive(min));
        }
        if lo > hi {
            return Err(SweepRangeError::Order { min, max });
        }
        Ok(Self { min, max })
    }

    /// The share of the Nyquist frequency a top may reach: 0.9.
    pub const NYQUIST_FRACTION: f64 = 0.9;

    /// The highest top a phaser at `rate` takes: [`NYQUIST_FRACTION`](Self::NYQUIST_FRACTION) of its
    /// Nyquist frequency. A [`PhaserLayout`] refuses a range above it, so a stage's group delay at the
    /// top is at most `tan(0.45 pi)` frames, 6.31, and the tail of a phaser is bounded (see the
    /// type's docs).
    #[must_use]
    pub fn ceiling(rate: SampleRate) -> Hz {
        Hz::new(rate.get() / 2.0 * Self::NYQUIST_FRACTION)
    }

    /// The bottom: where the break frequency sits at the LFO's trough.
    #[must_use]
    pub const fn min(&self) -> Hz {
        self.min
    }

    /// The top: where the break frequency sits at the LFO's peak, at full depth.
    #[must_use]
    pub const fn max(&self) -> Hz {
        self.max
    }
}

impl Default for SweepRange {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The saved form of [`SweepRange`]: the arguments of [`SweepRange::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "SweepRange")]
struct SweepRangeForm {
    min: Hz,
    max: Hz,
}

#[cfg(feature = "serde")]
impl From<SweepRange> for SweepRangeForm {
    fn from(range: SweepRange) -> Self {
        Self {
            min: range.min,
            max: range.max,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<SweepRangeForm> for SweepRange {
    type Error = SweepRangeError;

    fn try_from(form: SweepRangeForm) -> Result<Self, SweepRangeError> {
        Self::new(form.min, form.max)
    }
}

/// The settings of a [`Phaser`] that can change while it runs: sweep rate, depth and feedback.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PhaserControls {
    /// How fast the notches sweep. Phaser rates are slow, typically 0.1 to 2 Hz. A negative rate
    /// runs the LFO backwards, and a rate that is not finite is not taken.
    pub rate: Hz,
    /// How much of the [`SweepRange`] the sweep covers, `0..=1`: 1 sweeps the whole range, 0 parks
    /// the break frequency at its bottom.
    pub depth: Normalized,
    /// How much of the chain's output recirculates into its input: deepens and sharpens the
    /// notches.
    pub feedback: Feedback,
}

impl PhaserControls {
    /// A gentle default: 0.3 Hz, half depth, half feedback.
    pub const DEFAULT: Self = Self {
        rate: Hz::new(0.3),
        depth: Normalized::new(0.5).unwrap(),
        feedback: Feedback::new(0.5).unwrap(),
    };
}

impl Default for PhaserControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A phaser of any width: on each channel a chain of `stages` first-order all-pass sections
/// `(c + z^-1) / (1 + c z^-1)`, all at one break frequency that an LFO sweeps across a
/// [`SweepRange`], with the chain's output fed back into its input (after Julius O. Smith,
/// *Physical Audio Signal Processing*, on the phaser). It is built to a [`PhaserLayout`] and told
/// [`PhaserControls`] while it runs.
///
/// **The output is the chain's, the wet signal.** One all-pass has gain 1 at every frequency and its
/// phase falls from 0 at DC to a half turn at Nyquist (a quarter turn at its break frequency), so a
/// chain of `N` has a phase that falls `N` half turns, and the sum with the direct signal has a notch
/// wherever that phase passes an odd multiple of a half turn: `floor(N / 2)` of them, at
/// `tan(pi f / fs) = g tan((2m + 1) pi / (2N))` for `m = 0 ..`, with `g = tan(pi f_break / fs)`. Two
/// stages put the one notch at the break frequency itself. A flanger's delay has a notch for every
/// `1 / delay` of frequency; a phaser's are few and unevenly spaced.
///
/// # Stability
///
/// **The sweep is stable at any rate, because the stage is lossless.** A stage is the orthogonal
/// (normalized) form of the all-pass, `y = c x + r s`, `s' = r x - c s` with `r = sqrt(1 - c^2)`, which
/// has the transfer function `(c + z^-1) / (1 + c z^-1)` of [`FirstOrder::allpass`](tutti_dsp_section::FirstOrder::allpass) at a frozen `c`
/// and keeps `y^2 + s'^2 = x^2 + s^2` at every frame, so a chain never gains energy however `c` moves, at
/// audio rate too. The loop through the feedback is then the operator `g z^-1 A`, with `A` a
/// contraction, whose gain is at most `g < 1`: the norm of the output (the root of its energy) is at
/// most `1 / (1 - g)` times the input's, for any sweep. The direct-form section ([`FirstOrder::tick`](tutti_dsp_section::FirstOrder::tick)) does not give that:
/// its state obeys `s' = (1 - c^2) x - c s`, which is bounded without feedback but is not lossless, and
/// in a loop at feedback 0.99 under an LFO of 1 to 24 kHz it overflows. A modulated
/// second-order filter is a state-variable filter instead
/// ([`SvfCoefficients`](tutti_dsp_section::SvfCoefficients)). The break frequency is clamped between the
/// range's ends, and the range's top is below Nyquist, so `|c| < 1`.
///
/// The channels' LFOs are the layout's `spread` of a cycle apart. The depth and the feedback are ramped
/// over the layout's `steps`; the rate keeps the LFOs' phases.
///
/// A channel whose chain holds a NaN or an infinity after a block is reset after that block: the block
/// that wrote it is passed on and the next starts from silence. The LFO keeps running.
///
/// Only [`new`](Self::new) allocates; every other method is allocation-free.
///
/// # Examples
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_time_varying_delay::{Phaser, PhaserControls, PhaserLayout, SweepRange};
/// use tutti_units::{SampleRate, Samples};
///
/// let layout = PhaserLayout::new(
///     ChannelCount::MONO,
///     SampleRate::HZ_48000,
///     NonZeroUsize::new(4).unwrap(),
///     SweepRange::DEFAULT,
///     Samples::new(240),
/// )
/// .unwrap();
/// let mut phaser = Phaser::<f32>::new(&layout, &PhaserControls::DEFAULT);
/// let input = [0.5f32; 64];
/// let mut output = [0.0f32; 64];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// phaser.process(&mut block).unwrap();
/// assert!(output.iter().all(|y| y.is_finite()));
/// ```
#[derive(Clone, Debug)]
pub struct Phaser<F> {
    sample_rate: SampleRate,
    range: SweepRange,
    stages: NonZeroUsize,
    lfos: Box<[Lfo]>,
    /// What is added to the natural logarithm of each channel's break frequency after a `locate`:
    /// it falls in a line to 0.
    glides: Box<[Ramp<f64>]>,
    /// The glide, in frames.
    glide_frames: Samples,
    /// The cycles each channel's LFO is ahead of the one before it.
    spread: f64,
    /// The word of every stage, channel-major: `states[c * stages + s]`.
    states: Box<[OrthogonalAllPassState<F>]>,
    /// Each channel's last output, fed back into its input.
    last: Box<[F]>,
    depth: Ramp<f64>,
    feedback: Ramp<F>,
    /// The greatest feedback, and the highest break frequency, a frame has run since the chains
    /// were last silent.
    fed: (f64, f64),
}

/// The break frequency of the wave `u` at the depth `depth`, over `range`.
#[inline]
fn swept(range: SweepRange, u: f64, depth: f64) -> f64 {
    let (min, max) = (range.min.get(), range.max.get());
    min + (max - min) * (u * 0.5 + 0.5) * depth
}

/// `frequency` moved by the `glide` of the frame, in the range; a glide of 0 leaves its bits.
#[inline]
fn glided(range: SweepRange, frequency: f64, glide: f64) -> f64 {
    if glide == 0.0 {
        return frequency;
    }
    (frequency * <f64 as Real>::exp(glide)).clamp(range.min.get(), range.max.get())
}

impl<F: Float> Phaser<F> {
    /// Creates a silent phaser built to `layout`, every control at what `controls` say, with no ramp
    /// on the first frame. A new depth or feedback set by [`retarget`](Self::retarget) takes the
    /// layout's `steps` frames to arrive. Allocates, so call it when setting up and not from a
    /// real-time audio callback.
    #[must_use]
    pub fn new(layout: &PhaserLayout, controls: &PhaserControls) -> Self {
        let width = layout.width();
        let stages = layout.stages();
        let lfo = Lfo::new(
            LfoWave::Sine,
            Hz::finite(controls.rate.get()).unwrap_or(Hz::ZERO),
            layout.sample_rate(),
        );
        let mut this = Self {
            sample_rate: layout.sample_rate(),
            range: layout.range(),
            stages,
            lfos: (0..width.count()).map(|_| lfo).collect(),
            glides: (0..width.count()).map(|_| Ramp::new(0.0)).collect(),
            glide_frames: Samples::new(
                layout
                    .steps()
                    .get()
                    .max(<f64 as Real>::round(GLIDE * layout.sample_rate().get()) as usize),
            ),
            spread: layout.spread().get(),
            states: vec![OrthogonalAllPassState::default(); width.count() * stages.get()]
                .into_boxed_slice(),
            last: vec![F::ZERO; width.count()].into_boxed_slice(),
            depth: Ramp::new(0.0).with_steps(layout.steps()),
            feedback: Ramp::new(F::ZERO).with_steps(layout.steps()),
            fed: (0.0, 0.0),
        };
        this.locate(0.0);
        this.retarget(controls);
        this.jump_to_target();
        this
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.last.len())
    }

    /// Returns the number of all-pass sections on each channel.
    #[must_use]
    pub fn stages(&self) -> NonZeroUsize {
        self.stages
    }

    /// Sets the targets of the phaser's ramps from `controls`: the depth and the feedback are ramped
    /// over the phaser's `steps`, the rate keeps the LFOs' phases (a rate that is not finite is not
    /// taken). Setting a target that is already set leaves the ramp as it is.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_time_varying_delay::{Phaser, PhaserControls, PhaserLayout, SweepRange};
    /// use tutti_units::{Hz, SampleRate, Samples};
    ///
    /// let layout = PhaserLayout::new(
    ///     ChannelCount::MONO,
    ///     SampleRate::HZ_48000,
    ///     NonZeroUsize::new(4).unwrap(),
    ///     SweepRange::DEFAULT,
    ///     Samples::new(240),
    /// )
    /// .unwrap();
    /// let mut phaser = Phaser::<f32>::new(&layout, &PhaserControls::DEFAULT);
    /// // A rate that is not finite is not taken: the target stays where it was.
    /// let before = phaser.tail(TAIL_FLOOR);
    /// phaser.retarget(&PhaserControls { rate: Hz::new(f64::NAN), ..PhaserControls::DEFAULT });
    /// assert_eq!(phaser.tail(TAIL_FLOOR), before);
    /// ```
    pub fn retarget(&mut self, controls: &PhaserControls) {
        if controls.rate.get().is_finite() {
            for lfo in &mut self.lfos {
                lfo.retarget(controls.rate, self.sample_rate);
            }
        }
        self.depth.retarget(controls.depth.get());
        self.feedback.retarget(F::from_unit(controls.feedback));
    }

    /// Moves the depth and the feedback to their targets immediately, skipping the transition, and
    /// ends the glide of a [`locate`](Self::locate). Call
    /// it after the first `retarget` so the phaser starts at its settings.
    pub fn jump_to_target(&mut self) {
        self.depth.jump_to_target();
        self.feedback.jump_to_target();
        for glide in &mut self.glides {
            glide.jump_to_target();
        }
    }

    /// Silences every chain and its feedback. The controls keep their targets and the LFOs their
    /// phases.
    pub fn reset(&mut self) {
        self.states.fill(OrthogonalAllPassState::default());
        self.last.fill(F::ZERO);
        self.fed = (0.0, 0.0);
    }

    /// Whether every state the next frame reads is exactly 0, so that silent input gives exactly 0 out
    /// for ever: each stage's state and the last output fed back. The LFOs' phases are not state: they
    /// move by [`advance`](Self::advance). One pass over the stages' states, which are a few a channel.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.last.iter().all(|v| *v == F::ZERO)
            && self
                .states
                .iter()
                .all(|s| *s == OrthogonalAllPassState::default())
    }

    /// Sets the LFOs to `cycles` cycles since the start, channel `c` its spread of `c` times the
    /// layout's ahead, as [`Lfo::locate`](tutti_dsp_oscillator::Lfo::locate) does, to lock the
    /// phaser to a position in a song. The all-pass states, the feedback and the ramps are left as they are, which
    /// [`advance`](Self::advance) does not do. A `cycles` that is not finite is ignored.
    /// Allocates nothing.
    ///
    /// **The break frequency does not jump.** It glides to the new position of the sweep: the
    /// ratio of the old frequency to the new is kept as an offset `o` of its natural logarithm,
    /// which falls in a line to 0 over `n` frames, the larger of the layout's `steps` and 50 ms.
    /// After `n` frames the sweep is that of the new position, exactly.
    /// [`jump_to_target`](Self::jump_to_target) goes there at once.
    ///
    /// **The bound on a frame's step**, whenever the locates come, to rounding. Write `s` for the
    /// sweep's frequency (of the LFO's phase and the depth's ramp), `f` for the break frequency,
    /// `min..max` for the [`SweepRange`] and `v = ln(max / min) / n`. Then from one frame to the
    /// next `ln f` moves at most `p + d + v`: `p` the step of `ln s` the LFO's phase makes by
    /// itself (on the frame of a locate, the step it would have made without it), `d` the step the
    /// depth's ramp makes, and `v` more. Proof: `ln f` is `ln s + o` clamped to the range. A
    /// locate takes `o` from two frequencies of the range, the one the next frame had and the new
    /// one, so `|o| <= ln(max / min)`, and `o` falls by `|o| / n <= v` a frame, the frame of the
    /// locate included. A clamp moves no two values apart.
    ///
    /// **What that is in a stage.** With `g = tan(pi f / fs)`, `d ln g / d ln f = x / sin x` for
    /// `x = 2 pi f / fs`, which rises with `f`, so it is at most `K`, its value at `max`. A
    /// stage's coefficients are `c = tanh(ln g / 2)` and `r = sqrt(1 - c^2)`, the cosine and sine
    /// of an angle that moves by `sech(ln g / 2) / 2 <= 1 / 2` a unit of `ln g`, and its phase at
    /// any one frequency moves by at most 1 radian a unit of `ln g`. So on top of the sweep's own
    /// motion a locate moves the angle by at most `K v / 2` radians a frame (`c` and `r` by no
    /// more each), and the phase of the chain, frozen at each frame, by at most `stages * K v`.
    /// Over the default range at 48 kHz, `n` = 2400 and `K = pi / 3`: the angle moves at most
    /// 0.00066 radians a frame and the phase of four stages 0.0053, under a 100 Hz sine's own
    /// 0.013. At the [`ceiling`](SweepRange::ceiling) `K` is 9.15.
    ///
    /// **The output's sample step has no proven bound.** The bound above is of the coefficients;
    /// what the output does also turns on what the states hold as they move, which the lossless
    /// stage bounds in energy and not from one sample to the next, and on the resonance of the
    /// feedback, which a glide carries across the input. It is measured at these points and no
    /// others: four stages over the default range at 48 kHz, the LFO at 1 Hz and full depth, a
    /// sine of 100 Hz, 1 kHz or 5 kHz, feedback 0, 0.5 or 0.9, and a locate every 144 or every
    /// 1200 frames, at the frame `48 b`, to `0.37 b + 0.5` cycles. There the largest sample step
    /// with the locates is within 5% of the largest without them. Elsewhere it can be many times
    /// that, a still sweep (rate 0) above all, which has no motion of its own to compare with.
    pub fn locate(&mut self, cycles: f64) {
        if !cycles.is_finite() {
            return;
        }
        let depth = self.depth.now();
        for (c, (lfo, glide)) in self.lfos.iter_mut().zip(&mut self.glides).enumerate() {
            let was = glided(
                self.range,
                swept(self.range, lfo.value().get(), depth),
                glide.now(),
            );
            lfo.locate(cycles + c as f64 * self.spread);
            let new = swept(self.range, lfo.value().get(), depth);
            *glide = Ramp::new(<f64 as Real>::ln(was / new));
            glide.retarget_in(0.0, self.glide_frames);
        }
    }

    /// Sets the LFOs to `cycles` cycles since the start, each channel's spread with it, as
    /// [`locate`](Self::locate) does, with no glide of its own: the states, the control ramps and
    /// the glide of an earlier `locate` run on. A `cycles` that is not finite is ignored.
    /// Allocates nothing.
    ///
    /// For an effect that follows a song: called with the song's position at every frame, the sweep
    /// is exactly there, or, after a `locate` across a jump of the song, glides onto it. Where the
    /// position is not the one the LFOs have, the sweep steps.
    pub fn follow(&mut self, cycles: f64) {
        if !cycles.is_finite() {
            return;
        }
        for (c, lfo) in self.lfos.iter_mut().enumerate() {
            lfo.locate(cycles + c as f64 * self.spread);
        }
    }

    /// Moves the phaser on by `frames` frames of silence without running them, in constant time:
    /// each LFO and each control ramp is where `frames` frames of [`process`](Self::process) would
    /// leave it, and every chain and its feedback are silenced.
    ///
    /// For a phaser whose chains are silent (new or [`reset`](Self::reset)), `advance(n)` then
    /// `process` gives the same output, bit for bit, as `process` of `n` frames of silence then
    /// `process`: the LFO phases are integer arithmetic and identical, and a silent chain stays
    /// silent through silent input. For one that is ringing, the output is as if the ring-out had
    /// finished. A node that skips its blocks while it is idle calls this with the frames it skipped.
    /// No frames change nothing.
    pub fn advance(&mut self, frames: Samples) {
        if frames == Samples::ZERO {
            return;
        }
        for lfo in &mut self.lfos {
            lfo.advance(frames);
        }
        self.depth.advance(frames);
        self.feedback.advance(frames);
        for glide in &mut self.glides {
            glide.advance(frames);
        }
        self.reset();
    }

    /// The processing latency: none, the sweep is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the phaser rings after its input stops, until it is `floor` below the peak
    /// of its input, whatever the input (`tutti-dsp-lti`'s `TAIL_FLOOR`, -60 dB, is the
    /// usual figure), for the depth and the feedback it is at and aimed at, however the break
    /// frequency moves inside the band they sweep. The result may be longer than the true ring-out
    /// but never shorter.
    ///
    /// **The bound.** A stage is `y = c x + r s`, `s' = r x - c s` with `c^2 + r^2 = 1`, and `|c| <=
    /// C < 1` over the band (`C` is reached at one of its ends). Weigh every signal of frame `n` by
    /// `k^-n` for a `k < 1`, a tilde for the weighed one. Each frame keeps `y^2 + s'^2 = x^2 + s^2`,
    /// so from a silent stage the sums over any run of frames obey `sum y~^2 <= sum x~^2 + (1 -
    /// k^2) sum s~^2`; and `s'^2 <= |c| s^2 + (1 + |c|) x^2` gives `(k^2 - C) sum s~^2 <= (1 + C)
    /// sum x~^2` while `k^2 > C`. So a stage's weighed norm grows by at most `a`, with `a^2 = (1 - C
    /// k^2) / (k^2 - C)`, **whatever its coefficient does from frame to frame**, and a chain of `N`
    /// by at most `a^N`. The loop feeds the last output back through a gain of at most `g`, so
    /// while `q = g a^N / k < 1` the response to an impulse has a weighed norm of at most `B = a^N /
    /// (1 - q)`, whenever it comes: `|h(n, m)| <= B k^(n - m)`. An input of peak 1 that stops at
    /// frame 0 then holds at most `B k^n / (1 - k)` at frame `n`, and the figure is the least `n`
    /// where that is at `floor`, the least over a few `k` between 1 and the lowest with `q < 1`. One
    /// exists for every feedback under 1, so the figure is finite. It is exact arithmetic: it does
    /// not count the rounding of the stages' states.
    ///
    /// The bound is over the band and the feedback of the frames from the input to the output, so
    /// the figure takes the highest feedback and break frequency a frame has run since the chains
    /// were last [at rest](Self::is_at_rest) or reset, when they are past the present ones: what
    /// those left in the chain is counted, and a lower control shortens the figure once the chains
    /// have fallen silent. While a [`locate`](Self::locate) glides, the band is the whole
    /// [`SweepRange`].
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_time_varying_delay::{Phaser, PhaserControls, PhaserLayout, SweepRange};
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::{Db, SampleRate, Samples, Tail};
    ///
    /// let layout = PhaserLayout::new(
    ///     ChannelCount::MONO,
    ///     SampleRate::HZ_48000,
    ///     NonZeroUsize::new(4).unwrap(),
    ///     SweepRange::DEFAULT,
    ///     Samples::new(240),
    /// )
    /// .unwrap();
    /// let phaser = Phaser::<f32>::new(&layout, &PhaserControls::DEFAULT);
    /// let Tail::Finite(to_usual) = phaser.tail(TAIL_FLOOR) else {
    ///     unreachable!()
    /// };
    /// let Tail::Finite(to_idle) = phaser.tail(Db::new(-120.0)) else {
    ///     unreachable!()
    /// };
    /// assert!(to_idle > to_usual);
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        self.ring(self.depth.target(), self.feedback.target().into(), floor)
    }

    /// Returns what [`tail`](Self::tail) at `floor` would return after
    /// [`retarget`](Self::retarget) with `controls`, without changing the phaser.
    #[must_use]
    pub fn tail_at(&self, controls: &PhaserControls, floor: Db) -> Tail {
        let feedback = F::from_unit(controls.feedback).into();
        self.ring(controls.depth.get(), feedback, floor)
    }

    /// Returns the longest [`tail`](Self::tail) at `floor` any controls of this phaser can have
    /// with feedback at most `feedback_max`: the whole [`SweepRange`] at that feedback.
    #[must_use]
    pub fn tail_ceiling(&self, feedback_max: Feedback, floor: Db) -> Tail {
        let top = self.range.max.get();
        self.band_ring(top, F::from_unit(feedback_max).into(), floor)
    }

    /// The tail with the depth and the feedback going to the given values: the larger of where each
    /// ramp is and where it goes. A glide may sit anywhere in the range.
    fn ring(&self, depth_to: f64, feedback_to: f64, floor: Db) -> Tail {
        let depth = self.depth.now().max(depth_to);
        let feedback = f64::max(self.feedback.now().into(), feedback_to);
        let top = self.top(depth);
        // Silent chains carry nothing of what fed them.
        let (feedback, top) = if self.is_at_rest() {
            (feedback, top)
        } else {
            (feedback.max(self.fed.0), top.max(self.fed.1))
        };
        self.band_ring(top, feedback, floor)
    }

    /// The highest break frequency of the sweep at a depth of at most `depth`: the range's, while
    /// a glide runs.
    fn top(&self, depth: f64) -> f64 {
        if self.glides.iter().any(|g| g.now() != 0.0) {
            self.range.max.get()
        } else {
            swept(self.range, 1.0, depth)
        }
    }

    /// The tail for a break frequency anywhere from the range's bottom to `top`.
    fn band_ring(&self, top: f64, feedback: f64, floor: Db) -> Tail {
        // A pole's modulus falls to 0 at a quarter of the rate and rises on both sides of it, so the
        // largest of a band is at an end. The band is inside the range the phaser was built to,
        // which the design takes; 1, which no bound has a figure for, is the answer for any other.
        let pole = |f: f64| {
            OrthogonalAllPass::<f64>::new(Hz::new(f), self.sample_rate)
                .map_or(1.0, |stage| stage.spectral_radius())
        };
        let largest = pole(self.range.min.get()).max(pole(top));
        loop_ring(self.stages.get(), largest, feedback, floor)
    }

    /// Runs channel `c` of the block's input through its chain into channel `c` of its output: frame
    /// `i` of each channel is the input plus the last output scaled by the feedback, through the
    /// stages at the break frequency the LFO gives that frame.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the phaser's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        let (input, mut output) = block.split();
        // Chains at rest carry nothing of an earlier call.
        if self.is_at_rest() {
            self.fed = (0.0, 0.0);
        }
        if frames != Samples::ZERO {
            // The ramps are straight lines, so no frame's control is past their ends and targets.
            let feedback: f64 = self.feedback.now().into();
            let top = self.top(self.depth.now());
            self.fed = (self.fed.0.max(feedback), self.fed.1.max(top));
        }
        let depth = self.depth.block(frames);
        let feedback = self.feedback.block(frames);
        if frames != Samples::ZERO {
            let top = self.top(self.depth.now());
            self.fed = (
                self.fed.0.max(self.feedback.now().into()),
                self.fed.1.max(top),
            );
        }
        let range = self.range;
        let stages = self.stages.get();
        for c in 0..width.count() {
            let x = input.plane(c);
            let y = output.plane_mut(c);
            let chain = &mut self.states[c * stages..(c + 1) * stages];
            let lfo = &mut self.lfos[c];
            let glide = self.glides[c].block(frames);
            let mut last = self.last[c];
            for (i, (y, &x)) in y.iter_mut().zip(x).enumerate() {
                let frequency = swept(range, lfo.value().get(), depth.value_at(i));
                let frequency = glided(range, frequency, glide.value_at(i));
                lfo.advance(Samples::new(1));
                // The frequency is inside the range the phaser was built to, which is above 0 Hz and
                // below Nyquist, so the design exists.
                let stage = OrthogonalAllPass::new(Hz::new(frequency), self.sample_rate)
                    .unwrap_or(OrthogonalAllPass::IDENTITY);
                let mut v = x + last * feedback.value_at(i);
                for s in chain.iter_mut() {
                    v = stage.tick(s, v);
                }
                last = v;
                *y = v;
            }
            self.last[c] = last;
            if !(last.is_finite() && chain.iter().all(OrthogonalAllPass::<F>::is_finite)) {
                chain.fill(OrthogonalAllPassState::default());
                self.last[c] = F::ZERO;
            }
        }
        Ok(())
    }
}

/// The frames a loop of `gain` round `stages` lossless all-pass stages, each with a pole of modulus
/// at most `pole`, rings until it is under `floor` of the input's peak: the bound of
/// [`Phaser::tail`]. [`Tail::Unknown`] for a `pole` or a `gain` of 1 or more, which have none.
///
/// The decay per frame is `k = 1 - d`, and `d` is searched rather than `k`: it is small where the
/// ring is long.
fn loop_ring(stages: usize, pole: f64, gain: f64, floor: Db) -> Tail {
    if pole >= 1.0 || gain >= 1.0 {
        return Tail::Unknown;
    }
    let ln = <f64 as Real>::ln;
    // The logarithms of the chain's weighed gain and of the loop's, where `k^2 > pole`.
    let gains = |d: f64| {
        let k = 1.0 - d;
        let chain = 0.5 * stages as f64 * (ln(1.0 - pole * k * k) - ln(k * k - pole));
        (chain, ln(gain) + chain - ln(k))
    };
    let provable = |d: f64| (1.0 - d) * (1.0 - d) > pole && gains(d).1 < 0.0;
    // The fastest decay with a loop gain under 1, by halving: the loop gain rises with `d`.
    let (mut low, mut high) = (0.0, 1.0 - <f64 as Real>::sqrt(pole));
    for _ in 0..64 {
        let mid = 0.5 * (low + high);
        if provable(mid) {
            low = mid;
        } else {
            high = mid;
        }
    }
    let level = floor.to_amplitude().get();
    let mut best = f64::INFINITY;
    for fraction in LADDER {
        let d = low * fraction;
        if d > 0.0 && provable(d) {
            let (chain, around) = gains(d);
            let bound = chain - ln(1.0 - <f64 as Real>::exp(around));
            best = best.min((bound - ln(d) - ln(level)) / -ln(1.0 - d));
        }
    }
    // No rung where the decay is under what `f64` tells from none.
    if best.is_nan() || best == f64::INFINITY && level > 0.0 {
        return Tail::Unknown;
    }
    // `as` saturates.
    Tail::Finite(Samples::new(<f64 as Real>::ceil(best.max(0.0)) as usize))
}

#[cfg(test)]
mod tests;
