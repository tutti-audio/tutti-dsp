use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Lerp, Modulation, Offset, Ramp, lerp_step, step_distance};
use tutti_units::{Db, Hz, Latency, Real, SampleRate, Samples, Tail};

use crate::svf::Tone;
use crate::{Filter, SvfCoefficients, SvfControls, SvfState};

/// The per-frame offsets a [`ModulatedSvf`] adds to its controls, in the audio's float. Both are
/// required: a control that nothing drives takes a signal of zeros, which leaves the control's value
/// as it is, bit for bit. A signal is at least as long as the frames a call renders:
/// [`process`](ModulatedSvf::process) refuses a shorter one and renders nothing.
#[derive(Clone, Copy, Debug)]
pub struct ModulatedSvfSignals<'a, F> {
    /// The offset of the cutoff, added by its law to the ramped cutoff in Hz
    /// ([`Octaves`](tutti_dsp_interpolation::Offset::Octaves) for a cutoff in octaves). The sum is
    /// clamped into [`cutoff_range`](crate::cutoff_range).
    pub cutoff: Modulation<'a, F>,
    /// The offset of `Q`, added by its law to the ramped `Q`. The sum is clamped into
    /// [`MIN_Q`](crate::MIN_Q) up to [`MAX_Q`](crate::MAX_Q).
    pub q: Modulation<'a, F>,
}

/// The values a design of a modulated frame starts from, which ramp beside the coefficients.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Base {
    /// The cutoff in Hz.
    cutoff: f64,
    q: f64,
    tone: Tone,
}

impl Base {
    /// Of controls that are already clamped.
    fn from_controls(controls: &SvfControls) -> Self {
        Self {
            cutoff: controls.cutoff.get(),
            q: controls.q.get(),
            tone: Tone::from_shape(controls.shape),
        }
    }
}

impl Lerp for Base {
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            cutoff: lerp_step(self.cutoff, to.cutoff, k, n),
            q: lerp_step(self.q, to.q, k, n),
            tone: self.tone.lerp(&to.tone, k, n),
        }
    }

    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.cutoff, to.cutoff)
            + step_distance(self.q, to.q)
            + self.tone.distance(&to.tone)
    }
}

/// The offsets of a stride, each with the law of the signal it was read from.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Offsets {
    cutoff: (Offset, f64),
    q: (Offset, f64),
}

impl Offsets {
    /// The offsets of frame `i`, or none when both are 0.
    #[inline]
    fn read<F: Real>(signals: &ModulatedSvfSignals<'_, F>, i: usize) -> Option<Self> {
        let (cutoff, q) = (signals.cutoff.offset(i), signals.q.offset(i));
        (cutoff != 0.0 || q != 0.0).then_some(Self {
            cutoff: (signals.cutoff.law, cutoff),
            q: (signals.q.law, q),
        })
    }
}

/// The last design of a modulated frame and what it was made from.
#[derive(Clone, Copy, Debug)]
struct Memo<F> {
    base: Base,
    offsets: Offsets,
    /// `None` when the offsets move nothing: the frame runs what the `Filter` runs.
    coefficients: Option<SvfCoefficients<F>>,
}

impl<F: Real> Memo<F> {
    /// The design of `offsets` on `base`: the last one when it was made from the same values, so
    /// that an offset that repeats costs a compare.
    #[inline]
    fn design(
        memo: &mut Option<Self>,
        base: Base,
        offsets: Offsets,
        rate: SampleRate,
    ) -> Option<SvfCoefficients<F>> {
        if let Some(last) = memo
            && last.offsets == offsets
            && last.base == base
        {
            return last.coefficients;
        }
        // A frame or a result that is not finite leaves the value (`Offset::apply`).
        let cutoff = offsets.cutoff.0.apply(base.cutoff, offsets.cutoff.1);
        let q = offsets.q.0.apply(base.q, offsets.q.1);
        let coefficients = (cutoff != base.cutoff || q != base.q)
            .then(|| SvfCoefficients::from(base.tone.solve(Hz::new(cutoff), q, rate)));
        *memo = Some(Self {
            base,
            offsets,
            coefficients,
        });
        coefficients
    }
}

/// A state-variable filter whose cutoff and `Q` a signal drives: a [`Filter`] over an
/// [`SvfCoefficients`] response, with a per-frame offset of each ([`ModulatedSvfSignals`]).
///
/// **The controls** ([`SvfControls`]) move as a [`Filter`]'s design does: [`retarget`] reaches the
/// new response in the `steps` the filter was built with. A frame whose offsets move nothing runs
/// the coefficients that [`Filter`] would run at that frame, bit for bit: with signals of zeros the
/// output is that of a `Filter` over [`SvfControls::design`] with the same retargets.
///
/// **A modulated frame** is designed from the cutoff, the `Q` and the gain as they ramp, beside the
/// coefficients and over the same steps, plus the offsets, which are not ramped themselves. A
/// response that changes under modulation ramps its mix and tuning the same way. While a ramp is in
/// flight this differs from the blend of coefficients an unmodulated frame runs; the two agree from
/// the frame the ramp arrives.
///
/// **The stride.** The offsets are read every [`STRIDE`](Self::STRIDE) frames: at the frames that
/// are a multiple of it, counted from [`new`](Self::new) over everything
/// [`process`](Self::process) renders and [`advance`](Self::advance) skips, so the output does not
/// depend on where the stream is cut into blocks. The offsets of that frame hold for the frames up
/// to the next one, and the offsets of the frames between are not read. A design (a `tan` and a
/// division, several times the cost of a frame of the filter) is made once a stride, and every
/// frame while a ramp is in flight, so a control that jumps moves a frame at a time under
/// modulation too. An offset that repeats costs a compare and no design.
///
/// A NaN or an infinity in the input reaches the state: the channel is reset after the block that
/// wrote it, as [`Filter`] does, and a ring ends at exactly 0 (see [`SvfCoefficients::tick`]).
///
/// [`retarget`]: Self::retarget
///
/// # Examples
///
/// A lowpass at 500 Hz driven an octave up:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_interpolation::{Modulation, Offset};
/// use tutti_dsp_section::{ModulatedSvf, ModulatedSvfSignals, SvfControls, SvfShape};
/// use tutti_units::{Hz, Q, SampleRate, Samples};
///
/// let controls = SvfControls {
///     shape: SvfShape::LowPass,
///     cutoff: Hz::new(500.0),
///     q: Q::BUTTERWORTH,
/// };
/// let mut filter =
///     ModulatedSvf::<f32>::new(ChannelCount::MONO, controls, SampleRate::HZ_48000, Samples::new(16));
///
/// let (octaves, still) = ([1.0f32; 64], [0.0f32; 64]);
/// let signals = ModulatedSvfSignals {
///     cutoff: Modulation { law: Offset::Octaves, frames: &octaves },
///     q: Modulation { law: Offset::Linear, frames: &still },
/// };
/// let (input, mut output) = ([1.0f32; 64], [0.0f32; 64]);
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// filter.process(signals, &mut block).unwrap();
/// assert!((output[63] - 1.0).abs() < 1e-2);
/// ```
#[derive(Clone, Debug)]
pub struct ModulatedSvf<F: Real> {
    filter: Filter<SvfCoefficients<F>>,
    base: Ramp<Base>,
    /// The controls aimed at, clamped.
    target: SvfControls,
    rate: SampleRate,
    /// The frames rendered and skipped since `new`, which the stride counts in.
    frame: u64,
    /// The offsets of the stride in progress, where one of them is not 0.
    offsets: Option<Offsets>,
    memo: Option<Memo<F>>,
    /// Whether the last call rendered with an offset that was not 0.
    modulated: bool,
}

/// The frames of a stride.
const STRIDE: u64 = 8;

impl<F: Float> ModulatedSvf<F> {
    /// The frames between two designs of a modulated filter.
    pub const STRIDE: Samples = Samples::new(STRIDE as usize);

    /// Creates a filter for `width` channels at the response of `initial`, moved into the ranges of
    /// the clamped designs, with a zero state. A later [`retarget`](Self::retarget) takes `steps`
    /// frames.
    ///
    /// # Real-time
    ///
    /// Allocates the states. Call it during setup, not from a real-time audio callback.
    #[must_use]
    pub fn new(
        width: ChannelCount,
        initial: SvfControls,
        rate: SampleRate,
        steps: Samples,
    ) -> Self {
        let target = initial.clamped(rate);
        Self {
            filter: Filter::new(width, SvfCoefficients::from(target.design(rate)), steps),
            base: Ramp::new(Base::from_controls(&target)).with_steps(steps),
            target,
            rate,
            frame: 0,
            offsets: None,
            memo: None,
            modulated: false,
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.filter.width()
    }

    /// The processing latency: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.filter.latency()
    }

    /// The controls aimed at, as the clamped designs read them.
    #[must_use]
    pub fn target(&self) -> SvfControls {
        self.target
    }

    /// Moves the filter smoothly to the response of `to` over its `steps` frames, keeping the
    /// state. Every value is moved into the range of the clamped designs, so none is refused; the
    /// controls already aimed at leave the ramps as they are. Allocates nothing.
    pub fn retarget(&mut self, to: SvfControls) {
        self.target = to.clamped(self.rate);
        self.filter
            .retarget(SvfCoefficients::from(self.target.design(self.rate)));
        self.base.retarget(Base::from_controls(&self.target));
    }

    /// Arrives at the response aimed at without a ramp.
    pub fn jump_to_target(&mut self) {
        self.filter.jump_to_target();
        self.base.jump_to_target();
    }

    /// Returns every channel to the zero state, as if the input had always been silent. The
    /// controls, the ramps and the count of frames keep their values.
    pub fn reset(&mut self) {
        self.filter.reset();
    }

    /// Moves the ramps and the count of frames on as running `frames` frames of silence with
    /// offsets of 0 would, without touching the state. Call it for the frames a node skips.
    pub fn advance(&mut self, frames: Samples) {
        if frames.get() == 0 {
            return;
        }
        self.filter.advance(frames);
        self.base.advance(frames);
        // A skip that reaches the next stride leaves the offsets of this one behind, and the
        // strides it enters had offsets of 0.
        if frames.get() as u64 >= STRIDE - self.frame % STRIDE {
            self.offsets = None;
        }
        self.frame = self.frame.wrapping_add(frames.get() as u64);
        self.modulated = self.offsets.is_some();
    }

    /// Whether every state is exactly 0, so silent input gives exactly 0 out, whatever the offsets.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.filter
            .states()
            .iter()
            .all(|state| *state == SvfState::default())
    }

    /// How long the filter rings after its input stops, as [`Filter::tail`]: the frame past which
    /// the output stays under `floor` of the input's peak for every input of that peak, for the
    /// response aimed at.
    ///
    /// [`Tail::Unknown`] while a ramp is in flight, and after a call that rendered with an offset
    /// that was not 0 (or with the design of one, up to the end of its stride): a frozen design's
    /// bound does not cover coefficients that move. What the states carry from them afterwards is
    /// counted, as [`Filter::tail`] says.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.modulated || self.base.is_moving() {
            return Tail::Unknown;
        }
        self.filter.tail(floor)
    }

    /// Filters one block with the offsets of `signals`, frame `i` of a signal at frame `i` of the
    /// block. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the filter's width, or a signal is
    /// shorter than the block. Nothing is processed then.
    pub fn process(
        &mut self,
        signals: ModulatedSvfSignals<'_, F>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        signals.cutoff.check(frames)?;
        signals.q.check(frames)?;
        if frames.get() == 0 {
            return Ok(());
        }
        // Offsets of zero move nothing by any law, so with none left from a stride in progress
        // this is the `Filter` alone, and the choice changes no bit.
        let still =
            self.offsets.is_none() && signals.cutoff.is_zero(frames) && signals.q.is_zero(frames);
        let base = self.base.block(frames);
        let first = self.frame;
        if still {
            self.filter.process(block)?;
        } else {
            let (rate, offsets, memo) = (self.rate, &mut self.offsets, &mut self.memo);
            let ramping = base.blended().get();
            let mut design = None;
            self.filter.process_choosing(block, |i, ramped| {
                let anchor = first.wrapping_add(i as u64).is_multiple_of(STRIDE);
                if anchor {
                    *offsets = Offsets::read(&signals, i);
                }
                // The design holds up to the next stride, and is made again where the values it
                // starts from can have moved: while they ramp, up to the frame they arrive at, and
                // at the first frame of a call, after whatever was done between calls.
                if anchor || i <= ramping {
                    design = offsets.and_then(|at| Memo::design(memo, base.value_at(i), at, rate));
                }
                design.unwrap_or(ramped)
            })?;
        }
        self.frame = first.wrapping_add(frames.get() as u64);
        if self.frame.is_multiple_of(STRIDE) {
            self.offsets = None;
        }
        self.modulated = !still;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
