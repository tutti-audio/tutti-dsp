use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, MaxBlock, Planes, PlanesMut};
use tutti_units::{Db, Latency, Real, SampleRate, SampleSpan, Samples, Unit};

use crate::{HalfBandError, PolyphaseHalfBand, StopbandAttenuation, TransitionWidth};

/// The attenuation of an [`IirOversampling`] until
/// [`with_attenuation`](IirOversampling::with_attenuation) sets it: 80 dB puts the images of a tone 80 dB
/// below it, past what a 12-bit signal resolves.
const DEFAULT_ATTENUATION: StopbandAttenuation = StopbandAttenuation::new(Db::new(80.0)).unwrap();

/// The top of the band the oversampler keeps flat, as a fraction of the base rate's Nyquist
/// frequency: above 0 and below 1.
///
/// [`new`](Self::new) refuses anything else and never clamps. The first stage's transition is
/// `1 - p` of the base rate wide, so a value near 1 asks for a high order.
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
    /// The default edge, 0.9 of the base Nyquist frequency.
    pub const DEFAULT: Self = Self(0.9);
}

impl Default for IirPassband {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A block longer than the oversampler's prepared maximum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("a block of {frames} frames is longer than the prepared maximum of {max}")]
pub struct IirBlockTooLong {
    /// The frames asked for.
    pub frames: Samples,
    /// The `max_block` the state was built for.
    pub max: Samples,
}

/// A block to down-sample that is not the length of the block that was opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("the output is {found} frames; the block in flight is {expected}")]
pub struct IirBlockLengthMismatch {
    /// The frames [`upsample`](IirOversampler::upsample) or [`open`](IirOversampler::open) opened.
    pub expected: Samples,
    /// The frames of the output.
    pub found: Samples,
}

/// What [`IirOversampler`] refuses a block for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum IirOversamplerError {
    /// The block is longer than the prepared maximum.
    #[error(transparent)]
    TooLong(#[from] IirBlockTooLong),
    /// The block is not the width the oversampler was built for.
    #[error(transparent)]
    Width(#[from] BlockMismatch),
    /// The output is not the length of the block in flight.
    #[error(transparent)]
    Length(#[from] IirBlockLengthMismatch),
}

/// How many times the base rate an [`IirOversampler`] runs at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum IirOversamplingFactor {
    /// Twice the base rate: one stage.
    X2,
    /// Four times: two stages.
    X4,
    /// Eight times: three stages.
    X8,
}

impl IirOversamplingFactor {
    /// The factor as a number: 2, 4 or 8.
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

/// A polyphase IIR oversampler, described without a sample rate: a cascade of 2x stages of
/// [`PolyphaseHalfBand`] filters that takes a block up by 2, 4 or 8, lets the caller process it at
/// the higher rate, and brings it back down.
///
/// It has the shape of `tutti-dsp-fir`'s half-band `Oversampler` (a planner, a plan, a state of a
/// width, `upsample`, `oversampled`, `downsample`, `open` and `reset`), with all-pass branches in
/// place of linear-phase taps: far fewer multiplications for the same stopband, at the price of a
/// phase that is not linear.
///
/// Built as `IirOversampling::new(factor)` and the options
/// [`with_attenuation`](Self::with_attenuation) and [`with_passband`](Self::with_passband);
/// [`plan`](Self::plan) binds the rate.
///
/// # The stages
///
/// A 2x stage is the half-band `H(z) = (A0(z^2) + z^-1 A1(z^2)) / 2` of its [`PolyphaseHalfBand`]
/// run in its polyphase form. Up, zero-stuffing the input and filtering by `2H` reduces to feeding
/// each input frame `x[n]` to both branches at the lower rate: `y[2n] = A0{x}[n]` and
/// `y[2n + 1] = A1{x}[n]`. Down, keeping every second frame of `H v` reduces to
/// `w[n] = (A0{v[2m]}[n] + A1{v[2m - 1]}[n]) / 2`: the branch `A0` sees the even frames and `A1`
/// the odd frames one frame earlier. Each section of a branch is the first-order all-pass
/// `(a + z^-1) / (1 + a z^-1)`, one multiplication and one state, so a stage costs
/// `(order - 1) / 2` multiplications per output frame pair.
///
/// Stage `j` (counted from the base rate) runs at `base * 2^(j + 1)`. Its transition is centred on
/// the previous stage's Nyquist frequency, from the passband edge `p * base / 2` to its mirror, so
/// it is `(2^j - p) / 2^(j + 1)` of the stage's rate wide, and the filter is the lowest order whose
/// stopband attenuation reaches the one asked for ([`PolyphaseHalfBand::for_attenuation`]). Every
/// stage has unity gain at DC.
///
/// # Latency
///
/// A half-band has no exact delay: its group delay varies across the band. The DC group delay of
/// stage `j`, `g_j` frames of the stage's rate ([`PolyphaseHalfBand::group_delay_at_dc`]), is how
/// far the centre of mass of its impulse response lies, and the round trip's centre of mass lies
///
/// ```text
/// T = sum over j of g_j / 2^j        base frames
/// ```
///
/// after the input's. [`IirOversamplingPlan::latency`] is `T` rounded up to a whole number of
/// frames. It is nominal: the phase is not linear and the delay is larger near the passband edge.
///
/// # Non-finite input
///
/// A recursive state keeps a NaN or an infinity for ever, so a block that puts a non-finite value
/// into a stage, or takes one out of it, is passed on and the channel's state is cleared after it.
///
/// # Examples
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
/// // The block is twice as long at the higher rate; a pass-through copies it back.
/// let (up, mut processed) = os.oversampled();
/// assert_eq!(up.frames(), Samples::new(128));
/// processed.plane_mut(0).copy_from_slice(up.plane(0));
/// let mut output = [0.0f32; 64];
/// os.downsample(&mut PlanesMut::mono(&mut output)).unwrap();
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IirOversampling {
    factor: IirOversamplingFactor,
    attenuation: StopbandAttenuation,
    passband: IirPassband,
}

impl IirOversampling {
    /// An oversampler by `factor`, at 80 dB of attenuation with a [`IirPassband`] of 0.9.
    #[must_use]
    pub const fn new(factor: IirOversamplingFactor) -> Self {
        Self {
            factor,
            attenuation: DEFAULT_ATTENUATION,
            passband: IirPassband::DEFAULT,
        }
    }

    /// The stopband attenuation of each half-band: what an image of a tone below the passband is
    /// attenuated by.
    #[must_use]
    pub const fn with_attenuation(mut self, attenuation: StopbandAttenuation) -> Self {
        self.attenuation = attenuation;
        self
    }

    /// The edge of the flat band.
    #[must_use]
    pub const fn with_passband(mut self, passband: IirPassband) -> Self {
        self.passband = passband;
        self
    }

    /// The factor.
    #[must_use]
    pub const fn factor(&self) -> IirOversamplingFactor {
        self.factor
    }

    /// Designs the cascade for signals at `rate`. This allocates; call it while setting up, not
    /// from the audio callback.
    ///
    /// # Errors
    ///
    /// The [`HalfBandError`] of the stage that cannot be designed: a [`HalfBandError::Unreachable`]
    /// when no order up to 15 reaches the attenuation at a stage's transition (a passband near 1
    /// makes the first stage's transition narrow), and [`HalfBandError::TooNarrow`] when a
    /// transition is too narrow to place.
    ///
    /// # Panics
    ///
    /// Never: the widths of the stages are inside the range of a [`TransitionWidth`].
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
        let high = SampleRate::new(rate.get() * self.factor.get() as f64).unwrap_or(rate);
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

/// The designed cascade of an [`IirOversampling`] at one rate: immutable, shared by every clone and
/// by every [`IirOversampler`] made from it.
#[derive(Clone, Debug)]
pub struct IirOversamplingPlan {
    shared: Arc<Plan>,
}

impl IirOversamplingPlan {
    /// The factor.
    #[must_use]
    pub fn factor(&self) -> IirOversamplingFactor {
        self.shared.factor
    }

    /// The rate of the oversampled signal: the base rate times the factor.
    #[must_use]
    pub fn high_rate(&self) -> SampleRate {
        self.shared.high
    }

    /// The half-band design of stage `j`, counted from the base rate (stage 0 runs at twice it):
    /// its order, its stopband attenuation and its ripple. `None` past the last stage.
    #[must_use]
    pub fn stage(&self, j: usize) -> Option<&PolyphaseHalfBand> {
        self.shared.designs.get(j)
    }

    /// The delay of one round trip through the oversampler, in base frames: the group delay at DC
    /// (where the centre of mass of the impulse response lies) rounded up to a whole frame.
    ///
    /// The figure is nominal. The phase is not linear, so the delay of a frequency differs from it
    /// and is larger near the passband edge; [`delay`](Self::delay) is the figure before rounding.
    ///
    /// # Panics
    ///
    /// If the delay is longer than a [`Latency`] holds, `2^32 - 1` frames, which no half-band
    /// design reaches.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::new(Samples::new(
            Real::ceil(self.shared.nominal - ROUNDING_SLACK) as usize,
        ))
        .expect("the delay of at most three half-band IIR stages is far under 2^32 frames")
    }

    /// The round trip's group delay at DC in base frames, before [`latency`](Self::latency) rounds
    /// it up.
    #[must_use]
    pub fn delay(&self) -> SampleSpan {
        SampleSpan::clamped(self.shared.nominal)
    }

    /// The oversampler of `width` channels for blocks of at most `max_block` base frames, its
    /// sections and oversampled signal in `F`. This allocates; call it while setting up, not from
    /// the audio callback.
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

/// The oversampler of a width: the sections of every stage and the buffers of the oversampled
/// signal, for blocks of at most the `max_block` of [`IirOversamplingPlan::oversampler`]. `F` is the
/// format the sections and the oversampled signal run in.
///
/// A block goes through [`upsample`](Self::upsample), is processed at the higher rate in
/// [`oversampled`](Self::oversampled) (read from the first view, written to the second), and
/// comes back through [`downsample`](Self::downsample). The two views hold `factor` times the
/// frames of the block, planar, one plane per channel.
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
    /// The plan this state runs.
    #[must_use]
    pub fn plan(&self) -> &IirOversamplingPlan {
        &self.plan
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// The round trip's delay in base frames; see [`IirOversamplingPlan::latency`].
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.plan.latency()
    }

    /// Clears the sections, so the next block starts from silence. This does not allocate, so it
    /// is safe to call from the audio callback.
    pub fn reset(&mut self) {
        for stage in self.up_stages.iter_mut().chain(&mut self.down) {
            stage.reset();
        }
        self.frames = 0;
    }

    /// Up-samples `input` into [`oversampled`](Self::oversampled)'s first view, which is then
    /// `input.frames() * factor` frames. A block that carries a NaN or an infinity is passed on
    /// and the state of its channel is cleared after it.
    /// This does not allocate, so it is safe to call from the audio callback.
    ///
    /// # Errors
    ///
    /// [`IirOversamplerError::Width`] when `input` is not the oversampler's width and
    /// [`IirOversamplerError::TooLong`] when it is longer than the prepared maximum; the state is
    /// unchanged.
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

    /// Opens a block of `frames` base frames for a generator that has no input to up-sample:
    /// returns the higher-rate view (`frames * factor` frames) to write, which
    /// [`downsample`](Self::downsample) then reads.
    /// This does not allocate, so it is safe to call from the audio callback.
    ///
    /// # Errors
    ///
    /// [`IirBlockTooLong`] when `frames` is past the prepared maximum; the state is unchanged.
    pub fn open(&mut self, frames: Samples) -> Result<PlanesMut<'_, F>, IirBlockTooLong> {
        self.frames = self.check(frames)?;
        Ok(self.oversampled().1)
    }

    /// The block [`upsample`](Self::upsample) took, at the higher rate, and where its processed
    /// form is written: `frames * factor` frames each. The second view is what
    /// [`downsample`](Self::downsample) reads, so a pass-through copies the first into it.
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

    /// Down-samples what was written to [`oversampled`](Self::oversampled)'s second view into
    /// `output`, the same number of base frames as the block that was up-sampled. A block that
    /// carries a NaN or an infinity, or makes one, is passed on and the state of its channel is
    /// cleared after it.
    /// This does not allocate, so it is safe to call from the audio callback.
    ///
    /// # Errors
    ///
    /// [`IirOversamplerError::Width`] when `output` is not the oversampler's width,
    /// [`IirOversamplerError::TooLong`] when it is longer than the prepared maximum and
    /// [`IirOversamplerError::Length`] when it is not the frames of the block that was up-sampled
    /// or opened; nothing is written and the state is unchanged.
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
