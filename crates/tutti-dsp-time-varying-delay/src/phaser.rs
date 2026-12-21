use alloc::boxed::Box;
use alloc::vec;
use core::num::NonZeroUsize;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::echo_train_to_input;
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_oscillator::{Lfo, LfoWave};
use tutti_dsp_section::{FirstOrder, OrthogonalAllPass, OrthogonalAllPassState, Section};
use tutti_units::{Db, Feedback, Hz, Latency, Normalized, SampleRate, Samples, Tail};

use crate::PhaserLayout;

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
/// `tan(pi f / fs)` at Nyquist above it, and the tail of a chain of `N` stages in a loop of feedback
/// `g` is the loop's `ln(floor) / ln(g)` trips of `1 + N` times the larger of the two (the
/// [`Phaser::tail`] figure). The top is clamped to 90 percent of Nyquist by [`ceiling`](Self::ceiling),
/// where the delay is `tan(0.45 pi) = 6.31` frames a stage; at 99.9 percent it would be 637 frames a
/// stage, and as the top nears Nyquist it has no bound (a tail of 4.6 thousand frames at 21.6 kHz, 914
/// thousand at 23.999 kHz and 91 million at 23.99999 kHz, for four stages at feedback 0.5, 48 kHz and
/// a bottom of 200 Hz). The bottom is not limited, and its delay is the larger of the two for a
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
/// has the transfer function `(c + z^-1) / (1 + c z^-1)` of [`FirstOrder::allpass`] at a frozen `c`
/// and keeps `y^2 + s'^2 = x^2 + s^2` at every frame, so a chain never gains energy however `c` moves, at
/// audio rate too. The loop through the feedback is then the operator `g z^-1 A`, with `A` a
/// contraction, whose gain is at most `g < 1`: the energy of the output is at most `1 / (1 - g)`
/// times the input's, for any sweep. The direct-form section ([`FirstOrder::tick`]) does not give that:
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
    /// The word of every stage, channel-major: `states[c * stages + s]`.
    states: Box<[OrthogonalAllPassState<F>]>,
    /// Each channel's last output, fed back into its input.
    last: Box<[F]>,
    depth: Ramp<f64>,
    feedback: Ramp<F>,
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
            lfos: (0..width.count())
                .map(|c| {
                    let mut lfo = lfo;
                    lfo.locate(c as f64 * layout.spread().get());
                    lfo
                })
                .collect(),
            states: vec![OrthogonalAllPassState::default(); width.count() * stages.get()]
                .into_boxed_slice(),
            last: vec![F::ZERO; width.count()].into_boxed_slice(),
            depth: Ramp::new(0.0).steps(layout.steps()),
            feedback: Ramp::new(F::ZERO).steps(layout.steps()),
        };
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

    /// Moves the depth and the feedback to their targets immediately, skipping the transition. Call
    /// it after the first `retarget` so the phaser starts at its settings.
    pub fn jump_to_target(&mut self) {
        self.depth.jump_to_target();
        self.feedback.jump_to_target();
    }

    /// Silences every chain and its feedback. The controls keep their targets and the LFOs their
    /// phases.
    pub fn reset(&mut self) {
        self.states.fill(OrthogonalAllPassState::default());
        self.last.fill(F::ZERO);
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
    pub fn advance(&mut self, frames: Samples) {
        for lfo in &mut self.lfos {
            lfo.advance(frames);
        }
        self.depth.advance(frames);
        self.feedback.advance(frames);
        self.reset();
    }

    /// The processing latency: none, the sweep is the effect.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// The all-pass of a break frequency of the sweep, designed as [`FirstOrder::allpass`] designs it:
    /// the break frequency is inside the range the phaser was built to, which is above 0 Hz and
    /// below Nyquist, so the design exists. Only its figures are read (the tail's).
    fn design(&self, frequency: Hz) -> FirstOrder<F> {
        FirstOrder::allpass(frequency, self.sample_rate).unwrap_or(FirstOrder::IDENTITY)
    }

    /// How long the phaser rings after its input stops, until it is `floor` below the peak of its
    /// input, whatever the input ([`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR), -60 dB, is the usual figure; -120 dB the
    /// nodes' idle floor), for the controls it is aimed at. The result may be longer than the true
    /// ring-out but never shorter.
    ///
    /// The feedback loop `g z^-1 A(z)^N` loses `g` a trip, a trip takes the frame of the delay and
    /// the group delay of the chain, at most `N` times the greatest of one stage's, and the first
    /// echo is the chain's own ring-out. An input of one sign adds every echo, so the trips are
    /// counted to the floor of the sum of the echoes past them, `g^n / (1 - g)`, and not of one echo
    /// ([`echo_train_to_input`]). A stage's group delay is greatest at DC for a break frequency under a
    /// quarter of the rate (`1 / tan(pi f / fs)` frames) and at Nyquist above it (`tan(pi f / fs)`), so
    /// the range's ends bound it.
    ///
    /// The figure is pinned by the worst input of peak 1 at both floors, with the feedback at its highest
    /// ([`tail_ceiling`](Self::tail_ceiling)); it is not a proof for a chain whose stages are not
    /// bounded in peak (a stage's absolute sum is up to `1 + 2 |c|`, so a chain of `N` may keep more of
    /// the peak in a pass than `g`, which its energy does not bound).
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let gain: f64 = f64::max(self.feedback.now().into(), self.feedback.target().into());
        self.tail_at_gain(gain, floor)
    }

    /// Returns what [`tail`](Self::tail) at `floor` would return after [`retarget`](Self::retarget) with
    /// `controls`, without changing the phaser. Only the feedback enters it: the range is fixed when
    /// the phaser is built.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_time_varying_delay::{Phaser, PhaserControls, PhaserLayout, SweepRange};
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::{Feedback, SampleRate, Samples};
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
    /// let louder = PhaserControls { feedback: Feedback::new(0.9).unwrap(), ..PhaserControls::DEFAULT };
    /// let asked = phaser.tail_at(&louder, TAIL_FLOOR);
    /// phaser.retarget(&louder);
    /// assert_eq!(phaser.tail(TAIL_FLOOR), asked);
    /// ```
    #[must_use]
    pub fn tail_at(&self, controls: &PhaserControls, floor: Db) -> Tail {
        let gain: f64 = f64::max(
            self.feedback.now().into(),
            F::from_unit(controls.feedback).into(),
        );
        self.tail_at_gain(gain, floor)
    }

    /// Returns the longest [`tail`](Self::tail) at `floor` any controls of this phaser can have with feedback at
    /// most `feedback_max`: use it to report a worst case before the controls are known. The range is
    /// fixed when the phaser is built, so only the feedback is left to bound.
    #[must_use]
    pub fn tail_ceiling(&self, feedback_max: Feedback, floor: Db) -> Tail {
        self.tail_at_gain(feedback_max.into(), floor)
    }

    /// The tail at a loop gain of `gain` and a floor of `floor`.
    fn tail_at_gain(&self, gain: f64, floor: Db) -> Tail {
        let n = self.stages.get() as f64;
        let ends = [self.range.min, self.range.max].map(|f| self.design(f));
        let group_delay = ends
            .iter()
            .map(|s| {
                let c: f64 = s.a1.into();
                // The group delay of `(c + z^-1) / (1 + c z^-1)` at DC is `(1 - c) / (1 + c)` and at
                // Nyquist `(1 + c) / (1 - c)`.
                f64::max((1.0 - c) / (1.0 + c), (1.0 + c) / (1.0 - c))
            })
            .fold(0.0, f64::max);
        let ring_out = ends
            .iter()
            .map(|s| s.tail(floor))
            .fold(Tail::None, Tail::max);
        let Tail::Finite(ring_out) = ring_out else {
            return Tail::Unbounded;
        };
        // A trip is the frame of the delay and the chain's group delay; the chain's own ring-out is
        // added to the first echo of each of the `n` stages.
        let trips = echo_train_to_input(1.0 + n * group_delay, 0, 1, gain, floor);
        let frames = trips.get().saturating_add(n as usize * ring_out.get());
        Tail::Finite(Samples::new(frames))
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
        let depth = self.depth.block(frames);
        let feedback = self.feedback.block(frames);
        let span = self.range.max.get() - self.range.min.get();
        let stages = self.stages.get();
        for c in 0..width.count() {
            let x = input.plane(c);
            let y = output.plane_mut(c);
            let chain = &mut self.states[c * stages..(c + 1) * stages];
            let lfo = &mut self.lfos[c];
            let mut last = self.last[c];
            for (i, (y, &x)) in y.iter_mut().zip(x).enumerate() {
                let sweep = lfo.value().get() * 0.5 + 0.5;
                lfo.advance(Samples::new(1));
                let frequency = self.range.min.get() + span * sweep * depth.at(i);
                // The frequency is inside the range the phaser was built to, which is above 0 Hz and
                // below Nyquist, so the design exists.
                let stage = OrthogonalAllPass::new(Hz::new(frequency), self.sample_rate)
                    .unwrap_or(OrthogonalAllPass::IDENTITY);
                let mut v = x + last * feedback.at(i);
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

#[cfg(test)]
mod tests;
