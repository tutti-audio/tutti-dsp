use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, MaxBlock, Planes, PlanesMut};
use tutti_units::{Db, Hz, Latency, SampleRate, SampleSpan, Samples, Tail, Unit};

use crate::direct::SIDE;
use crate::{FirDesign, FirError, FirResponse, Stopband};

/// The attenuation of an [`Oversampling`] until
/// [`with_attenuation`](Oversampling::with_attenuation) sets it: 100 dB puts the images of a tone
/// 100 dB below it, past what a 16-bit signal resolves and a few dB under what `f32` does, for
/// about 70 taps in the first stage.
const DEFAULT_ATTENUATION: Stopband = Stopband::new(Db::new(100.0)).unwrap();

/// How much of the band an oversampler keeps flat, as a share of half the base sample rate.
///
/// It is above 0 and below 1. A value near 1 keeps more of the top frequencies and needs a longer
/// first filter.
///
/// # Examples
///
/// ```
/// use tutti_dsp_fir::Passband;
///
/// assert_eq!(Passband::new(0.9), Some(Passband::DEFAULT));
/// assert_eq!(Passband::new(1.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Unit)]
#[unit(range(
    what = "a passband edge above 0 and below 1 of the base Nyquist",
    valid = |raw| raw.is_finite() && raw > 0.0 && raw < 1.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Passband(f64);

impl Passband {
    /// The default, 0.9: flat up to 19.8 kHz at 44.1 kHz and 21.6 kHz at 48 kHz.
    pub const DEFAULT: Self = Self(0.9);
}

impl Default for Passband {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The block is longer than the oversampler was built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("a block of {frames} frames is longer than the prepared maximum of {max}")]
pub struct BlockTooLong {
    /// The frames asked for.
    pub frames: Samples,
    /// The longest block it takes.
    pub max: Samples,
}

/// The output block is not as long as the block that went in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("the output is {found} frames; the block in flight is {expected}")]
pub struct BlockLengthMismatch {
    /// The frames that [`upsample`](Oversampler::upsample) or [`open`](Oversampler::open) started
    /// with.
    pub expected: Samples,
    /// The frames of the output.
    pub found: Samples,
}

/// The error returned when an [`Oversampler`] refuses a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum OversamplerError {
    /// The block is longer than the oversampler was built for.
    #[error(transparent)]
    TooLong(#[from] BlockTooLong),
    /// The block has another number of channels.
    #[error(transparent)]
    Width(#[from] BlockMismatch),
    /// The output is not the length of the block that went in.
    #[error(transparent)]
    Length(#[from] BlockLengthMismatch),
}

/// How many times the base sample rate an [`Oversampler`] runs at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum OversamplingFactor {
    /// Twice the base rate.
    X2,
    /// Four times.
    X4,
    /// Eight times.
    X8,
}

impl OversamplingFactor {
    /// Returns the factor as a number: 2, 4 or 8.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_fir::OversamplingFactor;
    ///
    /// assert_eq!(OversamplingFactor::X4.get(), 4);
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

/// A description of an oversampler, which runs part of your processing at a higher sample rate.
///
/// Distortion and other nonlinear effects make new frequencies. Those above half the sample rate
/// fold back as harsh, unrelated tones (*aliasing*). Running them at 2, 4 or 8 times the rate and
/// filtering on the way down removes most of that.
///
/// [`plan`](Self::plan) designs the filters for a sample rate, and
/// [`OversamplingPlan::oversampler`] makes the [`Oversampler`] that runs them. Both allocate, so do
/// them while setting up.
///
/// # Examples
///
/// One block up to twice the rate and back:
///
/// ```
/// use tutti_buffers::{ChannelCount, MaxBlock, Planes, PlanesMut};
/// use tutti_dsp_fir::{Oversampling, OversamplingFactor};
/// use tutti_units::{SampleRate, Samples};
///
/// let plan = Oversampling::new(OversamplingFactor::X2).plan(SampleRate::HZ_48000).unwrap();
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
/// # How it works
///
/// Going up by 2 puts a zero between samples and low-passes. Going down low-passes and keeps every
/// second sample. Factors of 4 and 8 repeat this in *stages*.
///
/// Each low-pass is a *half-band* filter, whose every other tap is zero. Stage `j`, counted from
/// the base rate, runs at `base × 2^(j+1)` and is flat up to `p × base / 2`, for a [`Passband`] of
/// `p`.
///
/// Its transition is `base × (2^j - p)` wide, so the first stage is the longest. A transition is
/// capped at `base × 2^(j-1)`, because Kaiser's estimate misses the attenuation of a shorter filter
/// by several decibels.
///
/// See Julius O. Smith, *Spectral Audio Signal Processing*, "Upsampling and Downsampling".
///
/// # Latency
///
/// The filters keep the shape of the wave, so every frequency comes out the same whole number of
/// frames late: [`OversamplingPlan::latency`]. For 4 and 8 times, the last stage waits a few extra
/// high-rate frames to make the number whole.
///
/// # Level and precision
///
/// Each stage has a gain of 1 in its passed band. The filters run in the float of the
/// [`Oversampler`]; `f32` resolves about -144 dB. The ripple of the passed band is the sum of the
/// stages', each about `10^(-attenuation / 20)`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Oversampling {
    factor: OversamplingFactor,
    attenuation: Stopband,
    passband: Passband,
}

impl Oversampling {
    /// Creates an oversampler of `factor` times, at 100 dB of attenuation with a [`Passband`] of
    /// 0.9.
    ///
    /// See [`Oversampling`] for an example.
    #[must_use]
    pub const fn new(factor: OversamplingFactor) -> Self {
        Self {
            factor,
            attenuation: DEFAULT_ATTENUATION,
            passband: Passband::DEFAULT,
        }
    }

    /// Sets how far down, in decibels, the unwanted copies of a tone are.
    ///
    /// These copies, or *images*, appear when the rate changes. The passed band ripples by about
    /// `10^(-attenuation / 20)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_fir::{Oversampling, OversamplingFactor, Passband, Stopband};
    /// use tutti_units::{Db, SampleRate};
    ///
    /// // A shorter filter, so less delay, for less cleaning and a narrower flat band.
    /// let strict = Oversampling::new(OversamplingFactor::X2);
    /// let loose = strict
    ///     .with_attenuation(Stopband::new(Db::new(60.0)).unwrap())
    ///     .with_passband(Passband::new(0.8).unwrap());
    /// let latency = |o: Oversampling| o.plan(SampleRate::HZ_48000).unwrap().latency().get();
    /// assert!(latency(loose) < latency(strict));
    /// ```
    #[must_use]
    pub const fn with_attenuation(mut self, attenuation: Stopband) -> Self {
        self.attenuation = attenuation;
        self
    }

    /// Sets how much of the band stays flat.
    ///
    /// See [`with_attenuation`](Self::with_attenuation) for an example.
    #[must_use]
    pub const fn with_passband(mut self, passband: Passband) -> Self {
        self.passband = passband;
        self
    }

    /// Returns the factor.
    #[must_use]
    pub const fn factor(&self) -> OversamplingFactor {
        self.factor
    }

    /// Designs the filters for audio at `rate`.
    ///
    /// This allocates, so call it while setting up.
    ///
    /// # Errors
    ///
    /// Returns [`FirError`]:
    ///
    /// - [`RateOverflow`](FirError::RateOverflow) if the rate times the factor is not a sample
    ///   rate.
    /// - [`TransitionTooWide`](FirError::TransitionTooWide) or [`TooLong`](FirError::TooLong) if a
    ///   stage cannot be designed. A [`Passband`] near 1 makes a long first stage.
    ///
    /// # Examples
    ///
    /// Four times the rate, for blocks of up to 64 frames:
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, MaxBlock, Planes, PlanesMut};
    /// use tutti_dsp_fir::{Oversampling, OversamplingFactor};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let plan = Oversampling::new(OversamplingFactor::X4).plan(SampleRate::HZ_48000).unwrap();
    /// let mut os = plan.oversampler::<f32>(ChannelCount::MONO, MaxBlock::new(Samples::new(64)).unwrap());
    ///
    /// let input = [0.5f32; 64];
    /// os.upsample(&Planes::mono(&input)).unwrap();
    /// let (high, mut processed) = os.oversampled();
    /// assert_eq!(high.frames(), Samples::new(256));
    /// // A waveshaper would run here, at four times the rate.
    /// processed.plane_mut(0).copy_from_slice(high.plane(0));
    /// let mut output = [0.0f32; 64];
    /// os.downsample(&mut PlanesMut::mono(&mut output)).unwrap();
    /// // The block comes out `plan.latency()` frames late.
    /// assert!(plan.latency().get().get() > 0);
    /// ```
    pub fn plan(&self, rate: SampleRate) -> Result<OversamplingPlan, FirError> {
        // A half-band of `N = 4m + 3` taps has a centre tap of 1/2 at offset `D = 2m + 1` and zeros
        // at every other even offset from it, so only the `2m + 2` outer taps multiply. Going up,
        // an output at an odd index is the centre tap alone (a delay by `D`, times the 2 that
        // undoes the zero-stuffing) and one at an even index is `2 sum(c[j] x[i - j])` over the
        // outer taps. Going down, an output is the outer taps over every second input frame plus
        // the centre tap over the frame `D` back.
        //
        // Stage `j` delays by `D_j` frames of its own rate, `D_j` odd. At the oversampled rate
        // `F = 2^s` the round trip delays by `T = 2 sum_j D_j 2^(s - 1 - j)` frames, which `F` need
        // not divide (for `s >= 2` it does not). The last up stage reads its input `q / 2` frames
        // late, a delay of `q = (-T) mod F` high-rate frames, so the latency `(T + q) / F` is a
        // whole number of base frames.
        let base = rate.get();
        let stages = self.factor.stages();
        let scaled = |times: f64| SampleRate::new(base * times).ok_or(FirError::RateOverflow);
        let high = scaled(self.factor.get() as f64)?;
        let passband = self.passband.get();
        let mut taps = Vec::with_capacity(stages);
        for j in 0..stages {
            let two_j = f64::from(1u32 << j);
            let transition = base * (two_j - passband).min(two_j / 2.0);
            let stage_rate = scaled(f64::from(2u32 << j))?;
            let fir = FirDesign::new(FirResponse::HalfBand, Hz::new(transition))
                .with_attenuation(self.attenuation)
                .design(stage_rate)?;
            let delay = fir.delay().get();
            let outer: Box<[f64]> = fir.taps().iter().copied().step_by(2).collect();
            let centre = fir.taps()[delay];
            taps.push(StageTaps {
                outer,
                centre,
                delay,
            });
        }
        let factor = self.factor.get();
        // The round trip's delay in frames of the oversampled rate, and the pad that makes it whole
        // base frames.
        let round_trip: usize = taps
            .iter()
            .enumerate()
            .map(|(j, s)| 2 * s.delay * (1 << (stages - 1 - j)))
            .sum();
        let pad = (factor - round_trip % factor) % factor;
        Ok(OversamplingPlan {
            shared: Arc::new(Plan {
                factor: self.factor,
                high,
                taps,
                lead: pad / 2,
                latency: Samples::new((round_trip + pad) / factor),
            }),
        })
    }
}

/// One half-band stage's taps.
#[derive(Clone, Debug)]
struct StageTaps<F = f64> {
    /// The `2m + 2` taps at even indices, from the first to the last tap of the filter. They
    /// include the centre's two neighbours; the centre itself is at an odd index. Symmetric.
    outer: Box<[F]>,
    /// The centre tap, 1/2.
    centre: F,
    /// `(N - 1) / 2`, odd.
    delay: usize,
}

#[derive(Debug)]
struct Plan {
    factor: OversamplingFactor,
    /// The base rate times the factor.
    high: SampleRate,
    taps: Vec<StageTaps>,
    /// The frames the last up stage reads its input late by.
    lead: usize,
    latency: Samples,
}

/// The designed filters of an [`Oversampling`] at one sample rate.
///
/// It never changes, and cloning it is cheap: clones and every [`Oversampler`] made from it share
/// the taps.
#[derive(Clone, Debug)]
pub struct OversamplingPlan {
    shared: Arc<Plan>,
}

impl OversamplingPlan {
    /// Returns the factor.
    #[must_use]
    pub fn factor(&self) -> OversamplingFactor {
        self.shared.factor
    }

    /// Returns the higher sample rate: the base rate times the factor.
    #[must_use]
    pub fn high_rate(&self) -> SampleRate {
        self.shared.high
    }

    /// Returns how many frames, at the base rate, a block comes out late after going up and down.
    ///
    /// Every frequency in the flat band is delayed by exactly this much.
    /// [`up_delay`](Self::up_delay) and [`down_delay`](Self::down_delay) split it.
    ///
    /// # Panics
    ///
    /// Never: a stage has at most 2^20 taps, so the figure fits.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::new(self.shared.latency).expect(
            "each stage is at most 2^20 taps, so the round trip is under 2^25 base-rate frames",
        )
    }

    /// Returns the delay of the way down alone, in base frames.
    ///
    /// This is how late a generator is that writes at the higher rate after [`Oversampler::open`].
    #[must_use]
    pub fn down_delay(&self) -> SampleSpan {
        SampleSpan::clamped(self.stage_delay() as f64 / self.shared.factor.get() as f64)
    }

    /// Returns the delay of the way up alone, in base frames.
    ///
    /// This is how far the block of [`Oversampler::oversampled`] trails the input. Use it in a
    /// processor that only looks at the higher rate, such as a true-peak meter.
    ///
    /// `up_delay` plus `down_delay` is the [`latency`](Self::latency).
    #[must_use]
    pub fn up_delay(&self) -> SampleSpan {
        let high_frames = self.stage_delay() + 2 * self.shared.lead;
        SampleSpan::clamped(high_frames as f64 / self.shared.factor.get() as f64)
    }

    /// Returns how long the round trip still sounds after its delay has passed: the latency again.
    #[must_use]
    pub fn tail(&self) -> Tail {
        Tail::Finite(self.shared.latency)
    }

    /// The summed stage delays, in frames of the higher rate.
    fn stage_delay(&self) -> usize {
        let stages = self.shared.taps.len();
        self.shared
            .taps
            .iter()
            .enumerate()
            .map(|(j, s)| s.delay << (stages - 1 - j))
            .sum()
    }

    /// Creates an [`Oversampler`] of `width` channels for blocks of up to `max_block` base frames.
    ///
    /// Its filters and higher-rate signal use the float `F`. This allocates, so call it while
    /// setting up.
    ///
    /// See [`Oversampling`] for an example.
    #[must_use]
    pub fn oversampler<F: Float>(
        &self,
        width: ChannelCount,
        max_block: MaxBlock,
    ) -> Oversampler<F> {
        let stages = self.shared.taps.len();
        let block = max_block.get();
        let channels = width.count();
        let taps = self
            .shared
            .taps
            .iter()
            .map(|s| StageTaps {
                outer: s.outer.iter().map(|&t| F::from_design(t)).collect(),
                centre: F::from_design(s.centre),
                delay: s.delay,
            })
            .collect();
        let up = (0..stages)
            .map(|j| {
                let lead = if j + 1 == stages { self.shared.lead } else { 0 };
                let history = self.shared.taps[j].outer.len() - 1 + lead;
                Line::new(channels, history, block << j)
            })
            .collect();
        let down = (0..stages)
            .map(|k| {
                let history = 2 * self.shared.taps[stages - 1 - k].delay;
                Line::new(channels, history, block << (stages - k))
            })
            .collect();
        let high = channels * block * self.shared.factor.get();
        Oversampler {
            plan: self.clone(),
            width,
            taps,
            up_stages: up,
            down,
            high: vec![F::ZERO; high],
            processed: vec![F::ZERO; high],
            frames: 0,
            poisoned: false,
            max_block: block,
        }
    }
}

/// Zeros every delay line of `lines`.
fn clear<F: Float>(lines: &mut [Line<F>]) {
    for line in lines {
        line.buffer.fill(F::ZERO);
    }
}

/// A stage's input, one row per channel: `history` frames of what came before, then the block.
#[derive(Clone, Debug)]
struct Line<F> {
    buffer: Vec<F>,
    history: usize,
    /// The frames of one row: the history and the longest block.
    row: usize,
}

impl<F: Float> Line<F> {
    fn new(channels: usize, history: usize, max_input: usize) -> Self {
        let row = history + max_input;
        Self {
            buffer: vec![F::ZERO; channels * row],
            history,
            row,
        }
    }

    /// The row of channel `c`.
    fn row(&self, c: usize) -> &[F] {
        &self.buffer[c * self.row..(c + 1) * self.row]
    }

    /// Where the block of `len` frames of channel `c` goes.
    fn input_mut(&mut self, c: usize, len: usize) -> &mut [F] {
        let start = c * self.row + self.history;
        &mut self.buffer[start..start + len]
    }

    /// Keeps the last `history` frames of the history and the `len` frames of block of channel `c`.
    fn advance(&mut self, c: usize, len: usize) {
        let start = c * self.row;
        self.buffer
            .copy_within(start + len..start + len + self.history, start);
    }
}

/// The outer taps' sums of [`SIDE`] neighbouring input frames, side by side: sum `j` is
/// `sum_k taps[k] line[j + k]`, added in the order of `k` from -0, which is where `Sum` starts, so
/// each has the bits of its sum taken alone. `line` holds `taps.len() - 1 + SIDE` frames.
#[inline]
fn up_evens<F: Float>(taps: &[F], line: &[F]) -> [F; SIDE] {
    let mut sums = [-F::ZERO; SIDE];
    for (&h, window) in taps.iter().zip(line.array_windows::<SIDE>()) {
        for (sum, &x) in sums.iter_mut().zip(window) {
            *sum += h * x;
        }
    }
    sums
}

/// As [`up_evens`], with each sum's frames and the sums' starts two apart: sum `j` is
/// `sum_k taps[k] line[2 j + 2 k]`. `line` holds `2 (taps.len() - 1) + 2 SIDE` frames.
#[inline]
fn down_outers<F: Float>(taps: &[F], line: &[F]) -> [F; SIDE] {
    let mut sums = [-F::ZERO; SIDE];
    let windows = line.array_windows::<{ 2 * SIDE }>().step_by(2);
    for (&h, window) in taps.iter().zip(windows) {
        for (sum, &x) in sums.iter_mut().zip(window.iter().step_by(2)) {
            *sum += h * x;
        }
    }
    sums
}

/// Channel `c` of `line`, `n_in` frames, up by two into `out`, whose `2 * n_in` frames are the
/// filtered, zero-stuffed signal: `out[2i]` is twice the outer taps over the input, `out[2i + 1]`
/// the centre tap's delayed input, twice.
fn up_stage<F: Float>(
    taps: &StageTaps<F>,
    line: &mut Line<F>,
    c: usize,
    n_in: usize,
    out: &mut [F],
) {
    let width = taps.outer.len();
    let row = line.row(c);
    let out = &mut out[..2 * n_in];
    let (groups, rest) = out.as_chunks_mut::<{ 2 * SIDE }>();
    let done = groups.len() * SIDE;
    for (g, group) in groups.iter_mut().enumerate() {
        let i = g * SIDE;
        let evens = up_evens(&taps.outer, &row[i..i + width - 1 + SIDE]);
        let centres = &row[i + width / 2..][..SIDE];
        for ((pair, even), &x) in group
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(evens)
            .zip(centres)
        {
            let centre = taps.centre * x;
            *pair = [even + even, centre + centre];
        }
    }
    for (i, pair) in (done..).zip(rest.as_chunks_mut::<2>().0) {
        let window = &row[i..i + width];
        let even: F = taps.outer.iter().zip(window).map(|(&h, &x)| h * x).sum();
        let centre = taps.centre * row[i + width / 2];
        *pair = [even + even, centre + centre];
    }
    line.advance(c, n_in);
}

/// Channel `c` of `line`, `2 * n_out` frames, down by two into `out`: the half-band evaluated at
/// the frames that survive.
fn down_stage<F: Float, O: Float>(
    taps: &StageTaps<F>,
    line: &mut Line<F>,
    c: usize,
    n_out: usize,
    out: &mut [O],
) {
    let delay = taps.delay;
    let row = line.row(c);
    let (groups, rest) = out[..n_out].as_chunks_mut::<SIDE>();
    let done = groups.len() * SIDE;
    // A group reads its windows' frames two apart, up to the one past its last frame's window.
    let reach = 2 * (taps.outer.len() - 1) + 2 * SIDE;
    for (g, group) in groups.iter_mut().enumerate() {
        let i = g * SIDE;
        let outers = down_outers(&taps.outer, &row[2 * i..2 * i + reach]);
        let centres = &row[2 * i + delay..][..2 * SIDE - 1];
        for ((o, outer), &x) in group.iter_mut().zip(outers).zip(centres.iter().step_by(2)) {
            *o = (outer + taps.centre * x).convert_to::<O>();
        }
    }
    for (i, o) in (done..).zip(rest) {
        let window = row[2 * i..].iter().step_by(2);
        let outer: F = taps.outer.iter().zip(window).map(|(&h, &x)| h * x).sum();
        *o = (outer + taps.centre * row[2 * i + delay]).convert_to::<O>();
    }
    line.advance(c, 2 * n_out);
}

/// Runs blocks of audio at a higher sample rate, as an [`OversamplingPlan`] designed it.
///
/// A block goes through three steps: [`upsample`](Self::upsample), your processing in
/// [`oversampled`](Self::oversampled), and [`downsample`](Self::downsample). The higher-rate blocks
/// are `factor` times as long, one plane per channel.
///
/// See [`Oversampling`] for an example.
///
/// # Bad input
///
/// A NaN or an infinity does not stay beyond the block it is in, whether it came in or you wrote
/// it. That block comes out as far as the delay allows, and the oversampler is then reset.
///
/// What would have sounded after the block is lost with it.
#[derive(Clone, Debug)]
pub struct Oversampler<F: Float = f32> {
    plan: OversamplingPlan,
    width: ChannelCount,
    /// The plan's taps in `F`.
    taps: Vec<StageTaps<F>>,
    /// Stage `j`, from the base rate up.
    up_stages: Vec<Line<F>>,
    /// Stage `s - 1 - k`, from the top rate down.
    down: Vec<Line<F>>,
    /// The up-sampled block, planar.
    high: Vec<F>,
    /// What the caller wrote at the higher rate, planar.
    processed: Vec<F>,
    /// The base frames of the block in flight.
    frames: usize,
    /// Whether the block in flight had a non-finite input sample.
    poisoned: bool,
    max_block: usize,
}

impl<F: Float> Oversampler<F> {
    /// Returns the plan it runs.
    #[must_use]
    pub fn plan(&self) -> &OversamplingPlan {
        &self.plan
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns the delay in base frames; see [`OversamplingPlan::latency`].
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.plan.latency()
    }

    /// Silences the filters, so the next block starts from silence. It does not allocate.
    pub fn reset(&mut self) {
        clear(&mut self.up_stages);
        clear(&mut self.down);
        self.frames = 0;
        self.poisoned = false;
    }

    /// Raises `input` to the higher rate, for [`oversampled`](Self::oversampled) to show.
    ///
    /// It does not allocate. If `input` holds a NaN or an infinity, the raised block has it, and
    /// the filters are cleared after it.
    ///
    /// # Errors
    ///
    /// Returns [`OversamplerError::Width`] if `input` has another number of channels, and
    /// [`OversamplerError::TooLong`] if it is longer than the prepared maximum. Nothing changes
    /// then.
    ///
    /// See [`Oversampling`] for an example.
    pub fn upsample<S: Float>(&mut self, input: &Planes<'_, S>) -> Result<(), OversamplerError> {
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
        let mut finite = true;
        for c in 0..self.width.count() {
            for (line, &x) in self.up_stages[0]
                .input_mut(c, n)
                .iter_mut()
                .zip(input.plane(c))
            {
                *line = x.convert_to::<F>();
                finite &= line.is_finite();
            }
            for j in 0..stages {
                let n_in = n << j;
                let taps = &self.taps[j];
                if j + 1 < stages {
                    let (done, next) = self.up_stages.split_at_mut(j + 1);
                    up_stage(taps, &mut done[j], c, n_in, next[0].input_mut(c, 2 * n_in));
                } else {
                    let out = &mut self.high[c * high_frames..(c + 1) * high_frames];
                    up_stage(taps, &mut self.up_stages[j], c, n_in, out);
                }
            }
        }
        if !finite {
            clear(&mut self.up_stages);
        }
        self.poisoned = !finite;
        Ok(())
    }

    /// `frames` as a count, or [`BlockTooLong`] past the prepared maximum.
    fn check(&self, frames: Samples) -> Result<usize, BlockTooLong> {
        if frames.get() > self.max_block {
            return Err(BlockTooLong {
                frames,
                max: Samples::new(self.max_block),
            });
        }
        Ok(frames.get())
    }

    /// Starts a block of `frames` base frames at the higher rate, with nothing to raise.
    ///
    /// Write `frames × factor` frames into the returned block, then call
    /// [`downsample`](Self::downsample). This halves the rate with [`X2`](OversamplingFactor::X2).
    /// It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockTooLong`] if `frames` is past the prepared maximum. Nothing changes then.
    ///
    /// # Examples
    ///
    /// From 48 kHz down to 24 kHz. A tone at 18 kHz does not fit at the lower rate, so it is
    /// removed:
    ///
    /// ```
    /// use core::f64::consts::TAU;
    /// use tutti_buffers::{ChannelCount, MaxBlock, PlanesMut};
    /// use tutti_dsp_fir::{Oversampling, OversamplingFactor};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// // The plan is made at the lower rate.
    /// let plan = Oversampling::new(OversamplingFactor::X2).plan(SampleRate::from_hz(24_000).unwrap()).unwrap();
    /// let mut os = plan.oversampler::<f32>(ChannelCount::MONO, MaxBlock::new(Samples::new(256)).unwrap());
    ///
    /// let mut high = os.open(Samples::new(256)).unwrap();
    /// for (n, sample) in high.plane_mut(0).iter_mut().enumerate() {
    ///     *sample = (TAU * 18_000.0 * n as f64 / 48_000.0).sin() as f32;
    /// }
    /// let mut low = [0.0f32; 256];
    /// os.downsample(&mut PlanesMut::mono(&mut low)).unwrap();
    ///
    /// // Past the filter's start, nothing is left.
    /// assert!(low[128..].iter().all(|x| x.abs() < 1e-4));
    /// ```
    pub fn open(&mut self, frames: Samples) -> Result<PlanesMut<'_, F>, BlockTooLong> {
        self.frames = self.check(frames)?;
        self.poisoned = false;
        Ok(self.oversampled().1)
    }

    /// Returns the higher-rate block to read and the one to write.
    ///
    /// The first is what [`upsample`](Self::upsample) made. The second is what
    /// [`downsample`](Self::downsample) reads, so copy the first into it to pass the sound through.
    ///
    /// See [`Oversampling`] for an example.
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
    /// `output` is as long as the block that was raised or opened. It does not allocate.
    ///
    /// A NaN or an infinity in the input or in what you wrote still produces output, and then
    /// resets the oversampler.
    ///
    /// # Errors
    ///
    /// Returns [`OversamplerError::Width`] if `output` has another number of channels,
    /// [`OversamplerError::TooLong`] if it is longer than the prepared maximum, and
    /// [`OversamplerError::Length`] if its length differs from the block that went in. Nothing is
    /// written and nothing changes then.
    ///
    /// See [`Oversampling`] for an example.
    pub fn downsample<S: Float>(
        &mut self,
        output: &mut PlanesMut<'_, S>,
    ) -> Result<(), OversamplerError> {
        if output.channels() != self.width {
            return Err(BlockMismatch::Output {
                expected: self.width,
                found: output.channels(),
            }
            .into());
        }
        let n = self.check(output.frames())?;
        if n != self.frames {
            return Err(BlockLengthMismatch {
                expected: Samples::new(self.frames),
                found: output.frames(),
            }
            .into());
        }
        let stages = self.down.len();
        let high_frames = n << stages;
        let finite = self.processed[..self.width.count() * high_frames]
            .iter()
            .all(|x| x.is_finite());
        for c in 0..self.width.count() {
            self.down[0]
                .input_mut(c, high_frames)
                .copy_from_slice(&self.processed[c * high_frames..(c + 1) * high_frames]);
            let out = &mut output.plane_mut(c)[..n];
            for k in 0..stages {
                let n_out = n << (stages - 1 - k);
                let taps = &self.taps[stages - 1 - k];
                if k + 1 < stages {
                    let (done, next) = self.down.split_at_mut(k + 1);
                    down_stage(taps, &mut done[k], c, n_out, next[0].input_mut(c, n_out));
                } else {
                    down_stage(taps, &mut self.down[k], c, n_out, out);
                }
            }
        }
        if self.poisoned || !finite {
            clear(&mut self.up_stages);
            clear(&mut self.down);
            self.poisoned = false;
        }
        Ok(())
    }
}

// Shared between threads through an `Arc`.
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<Plan>();
    send_sync::<OversamplingPlan>();
};

// Hashable, as the other errors are.
const _: () = {
    const fn hash<T: core::hash::Hash>() {}
    hash::<OversamplerError>();
};

#[cfg(test)]
mod tests;
