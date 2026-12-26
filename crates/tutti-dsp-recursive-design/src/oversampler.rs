use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, MaxBlock, Planes, PlanesMut};
use tutti_units::{Db, Latency, Real, SampleRate, SampleSpan, Samples, Unit};

use crate::{HalfBandError, PolyphaseHalfBand, StopbandAttenuation, TransitionWidth};

/// The attenuation of an [`IirOversampling`] until
/// [`with_attenuation`](IirOversampling::with_attenuation) sets it: 80 dB puts the images of a tone
/// 80 dB below it, past what a 12-bit signal resolves.
const DEFAULT_ATTENUATION: StopbandAttenuation = StopbandAttenuation::new(Db::new(80.0)).unwrap();

/// How much of the band an [`IirOversampler`] keeps flat, as a share of half the base sample rate.
///
/// It is above 0 and below 1. A value near 1 keeps more of the top and needs a higher-order first
/// filter.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::IirPassband;
///
/// assert_eq!(IirPassband::new(0.9), Some(IirPassband::DEFAULT));
/// assert_eq!(IirPassband::new(1.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Unit)]
#[unit(range(
    what = "a passband edge above 0 and below 1 of the base Nyquist",
    valid = |raw| raw.is_finite() && raw > 0.0 && raw < 1.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct IirPassband(f64);

impl IirPassband {
    /// The default, 0.9.
    pub const DEFAULT: Self = Self(0.9);
}

impl Default for IirPassband {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The block is longer than the oversampler was built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("a block of {frames} frames is longer than the prepared maximum of {max}")]
pub struct IirBlockTooLong {
    /// The frames asked for.
    pub frames: Samples,
    /// The longest block it takes.
    pub max: Samples,
}

/// The output block is not as long as the block that went in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("the output is {found} frames; the block in flight is {expected}")]
pub struct IirBlockLengthMismatch {
    /// The frames that [`upsample`](IirOversampler::upsample) or [`open`](IirOversampler::open)
    /// started with.
    pub expected: Samples,
    /// The frames of the output.
    pub found: Samples,
}

/// The error returned when an [`IirOversampler`] refuses a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum IirOversamplerError {
    /// The block is longer than the oversampler was built for.
    #[error(transparent)]
    TooLong(#[from] IirBlockTooLong),
    /// The block has another number of channels.
    #[error(transparent)]
    Width(#[from] BlockMismatch),
    /// The output is not the length of the block that went in.
    #[error(transparent)]
    Length(#[from] IirBlockLengthMismatch),
}

/// How many times the base sample rate an [`IirOversampler`] runs at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum IirOversamplingFactor {
    /// Twice the base rate.
    X2,
    /// Four times.
    X4,
    /// Eight times.
    X8,
}

impl IirOversamplingFactor {
    /// Returns the factor as a number: 2, 4 or 8.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::IirOversamplingFactor;
    ///
    /// assert_eq!(IirOversamplingFactor::X4.get(), 4);
    /// ```
    #[must_use]
    pub const fn get(self) -> usize {
        1 << self.stages()
    }

    /// The 2x stages in the cascade.
    const fn stages(self) -> usize {
        match self {
            Self::X2 => 1,
            Self::X4 => 2,
            Self::X8 => 3,
        }
    }
}

/// A description of a cheap oversampler, which runs part of your processing at 2, 4 or 8 times the
/// sample rate.
///
/// Distortion makes new frequencies, and those above half the sample rate fold back as harsh tones
/// (*aliasing*). Run it at a higher rate to avoid most of that.
///
/// This one uses recursive half-band filters. It costs far fewer multiplications than
/// `tutti-dsp-fir`'s `Oversampling`, but it bends the phase. Choose that one when the shape of the
/// wave matters.
///
/// [`plan`](Self::plan) designs the filters for a rate, and
/// [`IirOversamplingPlan::oversampler`] makes the [`IirOversampler`] that runs them.
///
/// # Examples
///
/// One block up to twice the rate and back:
///
/// ```
/// use tutti_buffers::{ChannelCount, MaxBlock, Planes, PlanesMut};
/// use tutti_dsp_recursive_design::{IirOversampling, IirOversamplingFactor};
/// use tutti_units::{SampleRate, Samples};
///
/// let plan = IirOversampling::new(IirOversamplingFactor::X2)
///     .plan(SampleRate::HZ_48000)
///     .unwrap();
/// let mut os = plan.oversampler::<f32>(ChannelCount::MONO, MaxBlock::new(Samples::new(64)).unwrap());
///
/// let input = [0.0f32; 64];
/// os.upsample(&Planes::mono(&input)).unwrap();
/// // The block is twice as long at the higher rate. This one is passed through unchanged.
/// let (up, mut processed) = os.oversampled();
/// assert_eq!(up.frames(), Samples::new(128));
/// processed.plane_mut(0).copy_from_slice(up.plane(0));
/// let mut output = [0.0f32; 64];
/// os.downsample(&mut PlanesMut::mono(&mut output)).unwrap();
/// ```
///
/// # The stages
///
/// Each 2 times stage is a [`PolyphaseHalfBand`], run so that it works at the lower rate on the way
/// up and on the way down. A stage costs `(order − 1) / 2` multiplications per pair of output
/// frames.
///
/// Stage `j` (from 0 at the base rate) runs at `base × 2^(j+1)`. It is flat up to `p × base / 2`,
/// for a [`IirPassband`] of `p`, so its transition is `(2^j − p) / 2^(j+1)` of its rate wide. The
/// filter is the lowest order that reaches the attenuation. Every stage has a gain of 1 at 0 Hz.
///
/// # Latency
///
/// A half-band has no exact delay: it varies across the band. The figure,
/// [`IirOversamplingPlan::latency`], is the delay at 0 Hz rounded up to a whole frame. It is larger
/// near the top of the passed band.
///
/// # Bad input
///
/// A recursive filter keeps a NaN or an infinity for ever. So a block that puts one in, or takes
/// one out, is passed on and that channel's filters are cleared afterwards.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IirOversampling {
    factor: IirOversamplingFactor,
    attenuation: StopbandAttenuation,
    passband: IirPassband,
}

impl IirOversampling {
    /// Creates an oversampler of `factor` times, at 80 dB of attenuation with a [`IirPassband`] of
    /// 0.9.
    ///
    /// See [`IirOversampling`] for an example.
    #[must_use]
    pub const fn new(factor: IirOversamplingFactor) -> Self {
        Self {
            factor,
            attenuation: DEFAULT_ATTENUATION,
            passband: IirPassband::DEFAULT,
        }
    }

    /// Sets how far down, in decibels, the unwanted copies (*images*) of a tone are.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{IirOversampling, IirOversamplingFactor, IirPassband, StopbandAttenuation};
    /// use tutti_units::{Db, SampleRate};
    ///
    /// let looser = IirOversampling::new(IirOversamplingFactor::X2)
    ///     .with_attenuation(StopbandAttenuation::new(Db::new(60.0)).unwrap())
    ///     .with_passband(IirPassband::new(0.8).unwrap());
    /// assert!(looser.plan(SampleRate::HZ_48000).is_ok());
    /// ```
    #[must_use]
    pub const fn with_attenuation(mut self, attenuation: StopbandAttenuation) -> Self {
        self.attenuation = attenuation;
        self
    }

    /// Sets how much of the band stays flat.
    ///
    /// See [`with_attenuation`](Self::with_attenuation) for an example.
    #[must_use]
    pub const fn with_passband(mut self, passband: IirPassband) -> Self {
        self.passband = passband;
        self
    }

    /// Returns the factor.
    #[must_use]
    pub const fn factor(&self) -> IirOversamplingFactor {
        self.factor
    }

    /// Designs the filters for audio at `rate`.
    ///
    /// This allocates, so call it while setting up.
    ///
    /// # Errors
    ///
    /// Returns [`HalfBandError::Unreachable`] if no order up to 15 reaches the attenuation at a
    /// stage's transition, and [`HalfBandError::TooNarrow`] if a transition is too narrow. A
    /// [`IirPassband`] near 1 makes the first transition narrow. Returns
    /// [`HalfBandError::RateOverflow`] if the rate times the factor is not a sample rate.
    ///
    /// # Panics
    ///
    /// Never: the widths of the stages are inside the range of a [`TransitionWidth`].
    ///
    /// See [`IirOversampling`] for an example.
    pub fn plan(&self, rate: SampleRate) -> Result<IirOversamplingPlan, HalfBandError> {
        let stages = self.factor.stages();
        let passband = self.passband.get();
        let mut designs = Vec::with_capacity(stages);
        for j in 0..stages {
            let two_j = f64::from(1u32 << j);
            let width = TransitionWidth::new((two_j - passband) / (2.0 * two_j))
                .expect("a width inside (0, 1/2)");
            designs.push(PolyphaseHalfBand::for_attenuation(self.attenuation, width)?);
        }
        let nominal: f64 = designs
            .iter()
            .enumerate()
            .map(|(j, d)| d.group_delay_at_dc() / f64::from(1u32 << j))
            .sum();
        let high = SampleRate::new(rate.get() * self.factor.get() as f64)
            .ok_or(HalfBandError::RateOverflow)?;
        Ok(IirOversamplingPlan {
            shared: Arc::new(Plan {
                factor: self.factor,
                high,
                designs,
                nominal,
            }),
        })
    }
}

#[derive(Debug)]
struct Plan {
    factor: IirOversamplingFactor,
    /// The base rate times the factor.
    high: SampleRate,
    /// Stage `j`, from the base rate up.
    designs: Vec<PolyphaseHalfBand>,
    /// The round trip's centre of mass in base frames, before rounding.
    nominal: f64,
}

/// The designed filters of an [`IirOversampling`] at one sample rate.
///
/// It never changes, and clones and every [`IirOversampler`] made from it share it.
#[derive(Clone, Debug)]
pub struct IirOversamplingPlan {
    shared: Arc<Plan>,
}

impl IirOversamplingPlan {
    /// Returns the factor.
    #[must_use]
    pub fn factor(&self) -> IirOversamplingFactor {
        self.shared.factor
    }

    /// Returns the higher sample rate: the base rate times the factor.
    #[must_use]
    pub fn high_rate(&self) -> SampleRate {
        self.shared.high
    }

    /// Returns the filter of stage `j`, from 0 at the base rate, or `None` past the last.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::{IirOversampling, IirOversamplingFactor};
    /// use tutti_units::SampleRate;
    ///
    /// let plan = IirOversampling::new(IirOversamplingFactor::X4)
    ///     .plan(SampleRate::HZ_48000)
    ///     .unwrap();
    /// assert!(plan.stage(0).unwrap().stopband_attenuation().get() >= 80.0);
    /// assert!(plan.stage(2).is_none());
    /// ```
    #[must_use]
    pub fn stage(&self, j: usize) -> Option<&PolyphaseHalfBand> {
        self.shared.designs.get(j)
    }

    /// Returns the delay of the round trip in base frames: the delay at 0 Hz, rounded up.
    ///
    /// It is nominal, since the delay varies with frequency; [`delay`](Self::delay) is the figure
    /// before rounding.
    ///
    /// # Panics
    ///
    /// Panics if the delay is over `2^32 − 1` frames, which no half-band design reaches.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::new(Samples::new(
            Real::ceil(self.shared.nominal - ROUNDING_SLACK) as usize,
        ))
        .expect("the delay of at most three half-band IIR stages is far under 2^32 frames")
    }

    /// Returns the delay at 0 Hz in base frames, before rounding.
    #[must_use]
    pub fn delay(&self) -> SampleSpan {
        SampleSpan::clamped(self.shared.nominal)
    }

    /// Creates an [`IirOversampler`] of `width` channels for blocks of up to `max_block` base
    /// frames.
    ///
    /// This allocates, so call it while setting up.
    ///
    /// See [`IirOversampling`] for an example.
    #[must_use]
    pub fn oversampler<F: Float>(
        &self,
        width: ChannelCount,
        max_block: MaxBlock,
    ) -> IirOversampler<F> {
        let channels = width.count();
        let block = max_block.get();
        let stages: Vec<StageState<F>> = self
            .shared
            .designs
            .iter()
            .map(|d| StageState::new(d, channels))
            .collect();
        let high = channels * block * self.shared.factor.get();
        let scratch = block * self.shared.factor.get();
        IirOversampler {
            plan: self.clone(),
            width,
            up_stages: stages.clone(),
            down: stages,
            scratch_a: vec![F::ZERO; scratch],
            scratch_b: vec![F::ZERO; scratch],
            high: vec![F::ZERO; high],
            processed: vec![F::ZERO; high],
            frames: 0,
            max_block: block,
        }
    }
}

/// What the rounding of the latency forgives of floating-point error in the sum: a delay that is
/// a whole number to within this is that number.
const ROUNDING_SLACK: f64 = 1e-9;

/// One stage's sections and their state, for every channel.
#[derive(Clone, Debug)]
struct StageState<F> {
    /// The coefficients of branch `A0` then those of `A1`, split at `split`.
    coefficients: Box<[F]>,
    split: usize,
    /// One state per section, `coefficients.len()` per channel.
    sections: Vec<F>,
    /// The last odd frame of the previous block of each channel: `A1`'s input of a down stage
    /// trails the even frames by one.
    last_odd: Vec<F>,
}

impl<F: Float> StageState<F> {
    fn new(design: &PolyphaseHalfBand, channels: usize) -> Self {
        let split = design.branch(crate::Branch::A0).len();
        let coefficients: Box<[F]> = design
            .branch(crate::Branch::A0)
            .chain(design.branch(crate::Branch::A1))
            .map(F::from_design)
            .collect();
        Self {
            sections: vec![F::ZERO; channels * coefficients.len()],
            split,
            coefficients,
            last_odd: vec![F::ZERO; channels],
        }
    }

    fn reset(&mut self) {
        self.sections.fill(F::ZERO);
        self.last_odd.fill(F::ZERO);
    }

    fn reset_channel(&mut self, c: usize) {
        let n = self.coefficients.len();
        self.sections[c * n..(c + 1) * n].fill(F::ZERO);
        self.last_odd[c] = F::ZERO;
    }

    /// The state of channel `c` and the coefficients of branch `A0` and `A1`, with the state of
    /// each.
    fn branches(&mut self, c: usize) -> (Branch<'_, F>, Branch<'_, F>, &mut F) {
        let n = self.coefficients.len();
        let (a0, a1) = self.coefficients.split_at(self.split);
        let (s0, s1) = self.sections[c * n..(c + 1) * n].split_at_mut(self.split);
        (
            Branch { a: a0, s: s0 },
            Branch { a: a1, s: s1 },
            &mut self.last_odd[c],
        )
    }
}

/// A cascade of first-order all-pass sections `(a + z^-1) / (1 + a z^-1)`, with their states.
struct Branch<'a, F> {
    a: &'a [F],
    s: &'a mut [F],
}

impl<F: Float> Branch<'_, F> {
    #[inline]
    fn step(&mut self, x: F) -> F {
        let mut v = x;
        for (&a, s) in self.a.iter().zip(self.s.iter_mut()) {
            let y = a * v + *s;
            *s = v - a * y;
            v = y;
        }
        v
    }
}

/// Channel `c`, `x` up by two into `out` (`2 * x.len()` frames): `out[2i]` is branch `A0` of
/// `x[i]`, `out[2i + 1]` branch `A1`.
fn up_stage<F: Float>(stage: &mut StageState<F>, c: usize, x: &[F], out: &mut [F]) {
    let (mut a0, mut a1, _) = stage.branches(c);
    for (&x, pair) in x.iter().zip(out.as_chunks_mut::<2>().0.iter_mut()) {
        pair[0] = a0.step(x);
        pair[1] = a1.step(x);
    }
}

/// Channel `c`, `v` down by two into `out` (`v.len() / 2` frames): the mean of branch `A0` of the
/// even frames and branch `A1` of the odd frames one frame earlier.
fn down_stage<F: Float>(stage: &mut StageState<F>, c: usize, v: &[F], out: &mut [F]) {
    let half = F::from_design(0.5);
    let (mut a0, mut a1, last_odd) = stage.branches(c);
    for (pair, o) in v.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
        let even = a0.step(pair[0]);
        let odd = a1.step(*last_odd);
        *last_odd = pair[1];
        *o = half * (even + odd);
    }
}

fn all_finite<F: Float>(x: &[F]) -> bool {
    x.iter().all(|v| v.is_finite())
}

/// Runs blocks of audio at a higher sample rate, as an [`IirOversamplingPlan`] designed it.
///
/// A block goes through [`upsample`](Self::upsample), your processing in
/// [`oversampled`](Self::oversampled), and [`downsample`](Self::downsample). The higher-rate blocks
/// are `factor` times as long, one plane per channel.
///
/// See [`IirOversampling`] for an example.
#[derive(Clone, Debug)]
pub struct IirOversampler<F: Float = f32> {
    plan: IirOversamplingPlan,
    width: ChannelCount,
    /// Stage `j`, from the base rate up.
    up_stages: Vec<StageState<F>>,
    down: Vec<StageState<F>>,
    scratch_a: Vec<F>,
    scratch_b: Vec<F>,
    /// The up-sampled block, planar.
    high: Vec<F>,
    /// What the caller wrote at the higher rate, planar.
    processed: Vec<F>,
    /// The base frames of the block in flight.
    frames: usize,
    max_block: usize,
}

impl<F: Float> IirOversampler<F> {
    /// Returns the plan it runs.
    #[must_use]
    pub fn plan(&self) -> &IirOversamplingPlan {
        &self.plan
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns the delay in base frames; see [`IirOversamplingPlan::latency`].
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.plan.latency()
    }

    /// Silences the filters, so the next block starts from silence. It does not allocate.
    pub fn reset(&mut self) {
        for stage in self.up_stages.iter_mut().chain(&mut self.down) {
            stage.reset();
        }
        self.frames = 0;
    }

    /// Raises `input` to the higher rate, for [`oversampled`](Self::oversampled) to show.
    ///
    /// It does not allocate. A block with a NaN or an infinity is passed on, and that channel is
    /// cleared after it.
    ///
    /// # Errors
    ///
    /// Returns [`IirOversamplerError::Width`] if `input` has another number of channels, and
    /// [`IirOversamplerError::TooLong`] if it is longer than the prepared maximum. Nothing changes
    /// then.
    ///
    /// See [`IirOversampling`] for an example.
    pub fn upsample<S: Float>(&mut self, input: &Planes<'_, S>) -> Result<(), IirOversamplerError> {
        if input.channels() != self.width {
            return Err(BlockMismatch::Input {
                expected: self.width,
                found: input.channels(),
            }
            .into());
        }
        let n = self.check(input.frames())?;
        self.frames = n;
        let stages = self.up_stages.len();
        let high_frames = n << stages;
        for c in 0..self.width.count() {
            let (mut current, mut next) = (&mut self.scratch_a[..], &mut self.scratch_b[..]);
            for (d, &x) in current.iter_mut().zip(input.plane(c)) {
                *d = x.convert_to::<F>();
            }
            let mut clean = all_finite(&current[..n]);
            for j in 0..stages {
                let n_in = n << j;
                if j + 1 < stages {
                    up_stage(
                        &mut self.up_stages[j],
                        c,
                        &current[..n_in],
                        &mut next[..2 * n_in],
                    );
                    clean &= all_finite(&next[..2 * n_in]);
                    core::mem::swap(&mut current, &mut next);
                } else {
                    let out = &mut self.high[c * high_frames..(c + 1) * high_frames];
                    up_stage(&mut self.up_stages[j], c, &current[..n_in], out);
                    clean &= all_finite(out);
                }
            }
            if !clean {
                for stage in &mut self.up_stages {
                    stage.reset_channel(c);
                }
            }
        }
        Ok(())
    }

    /// `frames` as a count, or [`IirBlockTooLong`] past the prepared maximum.
    fn check(&self, frames: Samples) -> Result<usize, IirBlockTooLong> {
        if frames.get() > self.max_block {
            return Err(IirBlockTooLong {
                frames,
                max: Samples::new(self.max_block),
            });
        }
        Ok(frames.get())
    }

    /// Starts a block of `frames` base frames at the higher rate, with nothing to raise.
    ///
    /// Write `frames × factor` frames into the returned block, then call
    /// [`downsample`](Self::downsample). It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`IirBlockTooLong`] if `frames` is past the prepared maximum. Nothing changes then.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, MaxBlock};
    /// use tutti_dsp_recursive_design::{IirOversampling, IirOversamplingFactor};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let plan = IirOversampling::new(IirOversamplingFactor::X2)
    ///     .plan(SampleRate::HZ_48000)
    ///     .unwrap();
    /// let mut os = plan.oversampler::<f32>(ChannelCount::MONO, MaxBlock::new(Samples::new(64)).unwrap());
    /// assert_eq!(os.open(Samples::new(32)).unwrap().frames(), Samples::new(64));
    /// assert!(os.open(Samples::new(65)).is_err());
    /// ```
    pub fn open(&mut self, frames: Samples) -> Result<PlanesMut<'_, F>, IirBlockTooLong> {
        self.frames = self.check(frames)?;
        Ok(self.oversampled().1)
    }

    /// Returns the higher-rate block to read and the one to write.
    ///
    /// [`downsample`](Self::downsample) reads the second, so copy the first into it to pass the
    /// sound through.
    ///
    /// See [`IirOversampling`] for an example.
    #[expect(
        clippy::missing_panics_doc,
        reason = "both views are whole planes of the width, so the checked constructors cannot refuse"
    )]
    pub fn oversampled(&mut self) -> (Planes<'_, F>, PlanesMut<'_, F>) {
        let len = self.width.count() * (self.frames << self.up_stages.len());
        // Both slices are `width` planes of the same frames laid one after another.
        (
            Planes::new(&self.high[..len], self.width).expect("planar by construction"),
            PlanesMut::new(&mut self.processed[..len], self.width).expect("planar by construction"),
        )
    }

    /// Lowers what you wrote back to the base rate, into `output`.
    ///
    /// `output` is as long as the block that was raised or opened. It does not allocate. A block
    /// with a NaN or an infinity, or that makes one, is passed on and that channel is cleared after
    /// it.
    ///
    /// # Errors
    ///
    /// Returns [`IirOversamplerError::Width`], [`IirOversamplerError::TooLong`] or
    /// [`IirOversamplerError::Length`] if `output` has another number of channels, is longer than
    /// the maximum, or differs in length from the block that went in. Nothing is written or changed
    /// then.
    ///
    /// See [`IirOversampling`] for an example.
    pub fn downsample<S: Float>(
        &mut self,
        output: &mut PlanesMut<'_, S>,
    ) -> Result<(), IirOversamplerError> {
        if output.channels() != self.width {
            return Err(BlockMismatch::Output {
                expected: self.width,
                found: output.channels(),
            }
            .into());
        }
        let n = self.check(output.frames())?;
        if n != self.frames {
            return Err(IirBlockLengthMismatch {
                expected: Samples::new(self.frames),
                found: output.frames(),
            }
            .into());
        }
        let stages = self.down.len();
        let high_frames = n << stages;
        for c in 0..self.width.count() {
            let (mut current, mut next) = (&mut self.scratch_a[..], &mut self.scratch_b[..]);
            current[..high_frames]
                .copy_from_slice(&self.processed[c * high_frames..(c + 1) * high_frames]);
            let mut clean = all_finite(&current[..high_frames]);
            for k in 0..stages {
                let j = stages - 1 - k;
                let n_out = n << j;
                down_stage(
                    &mut self.down[j],
                    c,
                    &current[..2 * n_out],
                    &mut next[..n_out],
                );
                clean &= all_finite(&next[..n_out]);
                core::mem::swap(&mut current, &mut next);
            }
            for (o, &y) in output.plane_mut(c)[..n].iter_mut().zip(&current[..n]) {
                *o = y.convert_to::<S>();
            }
            if !clean {
                for stage in &mut self.down {
                    stage.reset_channel(c);
                }
            }
        }
        Ok(())
    }
}

// Shared between threads through an `Arc`.
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<Plan>();
    send_sync::<IirOversamplingPlan>();
};

// Hashable, as the other errors are.
const _: () = {
    const fn hash<T: core::hash::Hash>() {}
    hash::<IirOversamplerError>();
};

#[cfg(test)]
mod tests;
