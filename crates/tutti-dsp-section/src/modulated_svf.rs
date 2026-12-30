use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Lerp, Modulation, Offset, Ramp, lerp_step, step_distance};
use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{Db, Hz, Latency, Real, SampleRate, Samples, Tail};

use crate::svf::Tone;
use crate::{Filter, SvfCoefficients, SvfControls, SvfState};

/// The signals that move a [`ModulatedSvf`], one value per sample each.
///
/// Each value is an offset added to the setting. Give a signal of zeros to leave a setting alone.
///
/// Both must be at least as long as the block, or [`process`](ModulatedSvf::process) refuses it.
#[derive(Clone, Copy, Debug)]
pub struct ModulatedSvfSignals<'a, F> {
    /// The offset of the cutoff. Its `law` says how it is added: in hertz, or in
    /// [`Octaves`](tutti_dsp_interpolation::Offset::Octaves).
    ///
    /// The result is kept inside [`cutoff_range`](crate::cutoff_range).
    pub cutoff: Modulation<'a, F>,
    /// The offset of `Q`. The result is kept within [`MIN_Q`](crate::MIN_Q) up to
    /// [`MAX_Q`](crate::MAX_Q).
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

/// A filter whose cutoff and `Q` follow a signal, for sweeps, wobbles and envelopes.
///
/// It is a state-variable filter ([`Svf`](crate::Svf)) on any number of channels. You set the
/// response with [`SvfControls`] and move it with [`ModulatedSvfSignals`].
///
/// # Examples
///
/// A low-pass at 500 Hz, driven an octave up:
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
/// // In a synthesizer these come from an oscillator or an envelope.
/// let (octaves, still) = ([1.0f32; 64], [0.0f32; 64]);
/// let signals = ModulatedSvfSignals {
///     cutoff: Modulation { law: Offset::Octaves, frames: &octaves },
///     q: Modulation { law: Offset::Linear, frames: &still },
/// };
/// let (input, mut output) = ([1.0f32; 64], [0.0f32; 64]);
/// let mut block = Block::new(Planes::mono(&input), PlanesMut::mono(&mut output))?;
/// filter.process(signals, &mut block)?;
/// assert!((output[63] - 1.0).abs() < 1e-2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # How often the signal is read
///
/// The signals are read every [`STRIDE`](Self::STRIDE) samples (8), and that value holds until the
/// next read. The values in between are not used.
///
/// Reads are counted from [`new`](Self::new), across [`process`](Self::process) and
/// [`advance`](Self::advance). So the output does not depend on how the audio is cut into blocks.
///
/// # Changing the settings
///
/// [`retarget`](Self::retarget) glides to new settings over the filter's `steps` samples. The
/// signals themselves are not smoothed.
///
/// With signals of zeros, the output is that of a [`Filter`] over [`SvfControls::design`] given the
/// same changes.
///
/// A moved sample is designed from the cutoff, `Q` and gain as they glide, plus the offsets. During
/// a glide this differs slightly from what an unmoved sample runs.
///
/// # Cost
///
/// Designing takes several times the work of filtering one sample. It happens once per stride while
/// the signal changes, and at every sample while a glide is under way. A repeated offset is not
/// designed again.
///
/// # Bad input
///
/// A NaN or an infinity in the input resets that channel after the block, as in [`Filter`].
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
    /// How many samples pass between two reads of the signals: 8.
    pub const STRIDE: Samples = Samples::new(STRIDE as usize);

    /// Creates a filter for `width` channels with the settings `initial`.
    ///
    /// The settings are moved into range, as in
    /// [`Svf::lowpass_clamped`](crate::Svf::lowpass_clamped). Later changes take `steps` samples.
    ///
    /// This allocates, so call it during setup and not in an audio callback.
    ///
    /// See [`ModulatedSvf`] for an example.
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.filter.width()
    }

    /// Returns the delay the filter adds: none.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.filter.latency()
    }

    /// Returns the settings the filter is moving to, after they were brought into range.
    #[must_use]
    pub fn target(&self) -> SvfControls {
        self.target
    }

    /// Glides to the settings `to`.
    ///
    /// Values out of range are moved into range. Settings equal to the current target change
    /// nothing. It does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{ModulatedSvf, SvfControls, SvfShape};
    /// use tutti_units::{Hz, Q, SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let mut controls =
    ///     SvfControls { shape: SvfShape::LowPass, cutoff: Hz::new(500.0), q: Q::BUTTERWORTH };
    /// let mut filter = ModulatedSvf::<f32>::new(ChannelCount::MONO, controls, rate, Samples::new(16));
    /// controls.cutoff = Hz::new(1e9);
    /// filter.retarget(controls);
    /// // Too high a cutoff is brought down to the top of the range.
    /// assert_eq!(filter.target().cutoff, Hz::new(0.499 * 48_000.0));
    /// filter.jump_to_target();
    /// ```
    pub fn retarget(&mut self, to: SvfControls) {
        self.target = to.clamped(self.rate);
        self.filter
            .retarget(SvfCoefficients::from(self.target.design(self.rate)));
        self.base.retarget(Base::from_controls(&self.target));
    }

    /// Skips any glide and takes the target settings at once.
    ///
    /// A new filter already starts at its initial settings.
    ///
    /// See [`retarget`](Self::retarget) for an example.
    pub fn jump_to_target(&mut self) {
        self.filter.jump_to_target();
        self.base.jump_to_target();
    }

    /// Returns every channel to silence and forgets what the signals said. The settings are kept,
    /// and a glide ends at them. The position in the stream is kept.
    pub fn reset(&mut self) {
        self.filter.reset();
        self.base.jump_to_target();
        self.offsets = None;
        self.modulated = false;
    }

    /// Moves any glide on by `frames` samples without processing audio.
    ///
    /// Call it for the samples you skip, so the filter stays in step with the stream. It acts as
    /// silence with offsets of 0 would, except that the stored values are left as they are.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{ModulatedSvf, SvfControls, SvfShape};
    /// use tutti_units::{Hz, Q, SampleRate, Samples};
    ///
    /// let controls =
    ///     SvfControls { shape: SvfShape::HighPass, cutoff: Hz::new(500.0), q: Q::BUTTERWORTH };
    /// let mut filter =
    ///     ModulatedSvf::<f32>::new(ChannelCount::MONO, controls, SampleRate::HZ_48000, Samples::new(16));
    /// filter.advance(Samples::new(1_000));
    /// assert!(filter.is_at_rest());
    /// ```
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

    /// Returns `true` if silent input would give exactly silent output, whatever the signals.
    ///
    /// See [`advance`](Self::advance) for an example.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.filter
            .states()
            .iter()
            .all(|state| *state == SvfState::default())
    }

    /// Returns how long the filter keeps sounding after its input stops, as [`Filter::tail`].
    ///
    /// It is [`Tail::Unknown`] while a glide is under way, and after a block that was moved by a
    /// signal. No bound is known while the coefficients move.
    ///
    /// Afterwards the ring those coefficients left in the states is counted, as in
    /// [`Filter::tail`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_section::{ModulatedSvf, SvfControls, SvfShape};
    /// use tutti_units::{Db, Hz, Q, SampleRate, Samples, Tail};
    ///
    /// let mut controls =
    ///     SvfControls { shape: SvfShape::LowPass, cutoff: Hz::new(500.0), q: Q::BUTTERWORTH };
    /// let mut filter =
    ///     ModulatedSvf::<f32>::new(ChannelCount::MONO, controls, SampleRate::HZ_48000, Samples::new(16));
    /// let floor = Db::new(-60.0);
    /// assert!(matches!(filter.tail(floor), Tail::Finite(_)));
    /// controls.cutoff = Hz::new(100.0);
    /// filter.retarget(controls);
    /// assert_eq!(filter.tail(floor), Tail::Unknown);
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.modulated || self.base.is_moving() {
            return Tail::Unknown;
        }
        self.filter.tail(floor)
    }

    /// Filters one block, with the offsets of `signals` for the same samples.
    ///
    /// It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's channels are not the filter's width, or a signal is
    /// shorter than the block. Nothing is processed then.
    ///
    /// See [`ModulatedSvf`] for an example.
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

impl<F: Float> StatefulProcessor for ModulatedSvf<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.base.is_moving()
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
