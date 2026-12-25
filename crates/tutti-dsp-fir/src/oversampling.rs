use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, MaxBlock, Planes, PlanesMut};
use tutti_units::{Db, Hz, Latency, SampleRate, SampleSpan, Samples, Tail, Unit};

use crate::direct::SIDE;
use crate::{FirDesign, FirError, FirResponse, Stopband};

/// The attenuation of an [`Oversampling`] until [`with_attenuation`](Oversampling::with_attenuation) sets it:
/// 100 dB puts the images of a tone 100 dB below it, past what a 16-bit signal resolves and a few dB
/// under what `f32` does, for about 70 taps in the first stage.
const DEFAULT_ATTENUATION: Stopband = Stopband::new(Db::new(100.0)).unwrap();

/// The top of the band the oversampler keeps flat, as a fraction of the base rate's Nyquist
/// frequency: above 0 and below 1.
///
/// [`new`](Self::new) refuses anything else and never clamps. The first stage's transition is `1 - p`
/// of the base rate wide, so a value near 1 asks for a long filter.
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
    /// The default edge, 0.9 of the base Nyquist frequency: 19.8 kHz at 44.1 kHz and 21.6 kHz at
    /// 48 kHz.
    pub const DEFAULT: Self = Self(0.9);
}

impl Default for Passband {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A block longer than the oversampler's prepared maximum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("a block of {frames} frames is longer than the prepared maximum of {max}")]
pub struct BlockTooLong {
    /// The frames asked for.
    pub frames: Samples,
    /// The `max_block` the state was built for.
    pub max: Samples,
}

/// A block to down-sample that is not the length of the block that was opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("the output is {found} frames; the block in flight is {expected}")]
pub struct BlockLengthMismatch {
    /// The frames [`upsample`](Oversampler::upsample) or [`open`](Oversampler::open) opened.
    pub expected: Samples,
    /// The frames of the output.
    pub found: Samples,
}

/// What [`Oversampler`] refuses a block for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum OversamplerError {
    /// The block is longer than the prepared maximum.
    #[error(transparent)]
    TooLong(#[from] BlockTooLong),
    /// The block is not the width the oversampler was built for.
    #[error(transparent)]
    Width(#[from] BlockMismatch),
    /// The output is not the length of the block in flight.
    #[error(transparent)]
    Length(#[from] BlockLengthMismatch),
}

/// How many times the base rate an [`Oversampler`] runs at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum OversamplingFactor {
    /// Twice the base rate: one stage.
    X2,
    /// Four times: two stages.
    X4,
    /// Eight times: three stages.
    X8,
}

impl OversamplingFactor {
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

/// A half-band oversampler, described without a sample rate: a cascade of 2x stages that takes a
/// block up by 2, 4 or 8, lets the caller process it at the higher rate, and brings it back down.
///
/// Built as `Oversampling::new(factor)` and the options [`with_attenuation`](Self::with_attenuation) and
/// [`with_passband`](Self::with_passband); [`plan`](Self::plan) binds the rate.
///
/// # Planner and state
///
/// An [`Oversampling`] describes the oversampler (its [`OversamplingFactor`], the stopband
/// attenuation and the [`Passband`]) with no rate; [`plan`](Oversampling::plan) binds a rate and
/// designs the filters into an [`OversamplingPlan`], immutable and cheap to clone (the taps sit
/// behind an `Arc`). [`OversamplingPlan::oversampler`] allocates the [`Oversampler`] of a width, with its
/// delay lines and the buffers of the oversampled signal. Both run on the control side;
/// [`Oversampler::upsample`] and [`Oversampler::downsample`] allocate nothing.
///
/// # The cascade
///
/// Upsampling by 2 is zero-stuffing followed by a low-pass that removes the image, and downsampling
/// by 2 is a low-pass that removes what would alias followed by keeping every second frame (Julius
/// O. Smith, *Spectral Audio Signal Processing*, "Upsampling and Downsampling"). The low-pass of
/// each stage is a half-band filter, whose every other tap is zero, so only half the taps multiply.
///
/// Stage `j` (counted from the base rate) runs at `base * 2^(j+1)` and is a Kaiser half-band
/// ([`FirResponse::HalfBand`]) cut at a quarter of its rate. Its transition is centred on the
/// previous stage's Nyquist, between the passband edge `p * base / 2` and its mirror: it is
/// `base * (2^j - p)` wide, so the first stage has the narrowest transition and the later ones,
/// which only reject images already far from the signal, are shorter. A transition wider than a
/// quarter of the stage's rate, `base * 2^(j-1)`, is cut to it: Kaiser's length estimate misses its
/// attenuation by several dB for a filter that short, and a narrower transition still clears the
/// same passband and stopband.
///
/// A half-band of `N = 4m + 3` taps has a centre tap of 1/2 at offset `D = 2m + 1` and zeros at
/// every other even offset from it, so only the `2m + 2` outer taps multiply. Up, the input is
/// zero-stuffed: an output at an odd index is the centre tap alone (a pure delay by `D`, times the
/// 2 that undoes the zero-stuffing) and an output at an even index is `2 * sum(c[j] * x[i - j])`
/// over the outer taps. Down, an output is the same outer taps over every second input frame plus
/// the centre tap over the frame `D` back, and the filter is evaluated only at the frames that
/// survive decimation. Every stage has unity gain in its passband.
///
/// # Latency
///
/// A stage's delay is `D_j = (N_j - 1) / 2` frames of its own rate, and `D_j` is odd. The round
/// trip, at the oversampled rate `F = 2^s` for `s` stages, delays by
///
/// ```text
/// T = 2 * sum over j < s of D_j * 2^(s - 1 - j)
/// ```
///
/// frames, which is a whole number of base frames only when `F` divides it. The first stage's delay
/// is odd, so for `s >= 2` it does not. The last up stage therefore reads its input `q / 2` frames
/// late, a pure delay of `q = (-T) mod F` frames at the oversampled rate (`q` is even, because `T`
/// and `F` are, so the delay is whole frames of the last stage's input), and
///
/// ```text
/// latency = (T + q) / F        base frames
/// ```
///
/// is a whole number: [`OversamplingPlan::latency`]. A two-times oversampler needs no padding, and
/// its latency is the first stage's delay.
///
/// # Gain and precision
///
/// The filters and the oversampled signal run in the `F` of [`Oversampler`]. `f32` resolves about
/// -144 dB, past the default attenuation. The ripple of a passband the cascade crosses twice is the
/// sum of its stages' ripples, each about `10^(-attenuation / 20)`.
///
/// # Examples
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
/// // The block is twice as long at the higher rate; a pass-through copies it back.
/// let (up, mut processed) = os.oversampled();
/// assert_eq!(up.frames(), Samples::new(128));
/// processed.plane_mut(0).copy_from_slice(up.plane(0));
/// let mut output = [0.0f32; 64];
/// os.downsample(&mut PlanesMut::mono(&mut output)).unwrap();
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Oversampling {
    factor: OversamplingFactor,
    attenuation: Stopband,
    passband: Passband,
}

impl Oversampling {
    /// An oversampler by `factor`, at 100 dB of attenuation with a [`Passband`] of 0.9.
    #[must_use]
    pub const fn new(factor: OversamplingFactor) -> Self {
        Self {
            factor,
            attenuation: DEFAULT_ATTENUATION,
            passband: Passband::DEFAULT,
        }
    }

    /// The stopband attenuation of each half-band, in positive dB: what an image of a tone below the
    /// passband is attenuated by, and about the size of the passband's ripple
    /// (`10^(-attenuation / 20)`). A [`Stopband`] is above 0 dB and within what the taps resolve.
    #[must_use]
    pub const fn with_attenuation(mut self, attenuation: Stopband) -> Self {
        self.attenuation = attenuation;
        self
    }

    /// The edge of the flat band.
    #[must_use]
    pub const fn with_passband(mut self, passband: Passband) -> Self {
        self.passband = passband;
        self
    }

    /// The factor.
    #[must_use]
    pub const fn factor(&self) -> OversamplingFactor {
        self.factor
    }

    /// Designs the cascade for signals at `rate`. This allocates; call it while setting up, not from
    /// the audio callback.
    ///
    /// # Errors
    ///
    /// The [`FirError`] of the half-band that cannot be designed:
    ///
    /// - [`FirError::RateOverflow`] for a rate whose scaled rate is not a sample rate;
    /// - [`FirError::TransitionTooWide`] or [`FirError::TooLong`] when a stage's transition does not
    ///   fit, or its filter would exceed the longest a design builds (a [`Passband`] near 1 makes a
    ///   long first stage).
    pub fn plan(&self, rate: SampleRate) -> Result<OversamplingPlan, FirError> {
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

/// The designed cascade of an [`Oversampling`] at one rate: immutable, shared by every clone and by
/// every [`Oversampler`] made from it.
#[derive(Clone, Debug)]
pub struct OversamplingPlan {
    shared: Arc<Plan>,
}

impl OversamplingPlan {
    /// The factor.
    #[must_use]
    pub fn factor(&self) -> OversamplingFactor {
        self.shared.factor
    }

    /// The rate of the oversampled signal: the base rate times the factor.
    #[must_use]
    pub fn high_rate(&self) -> SampleRate {
        self.shared.high
    }

    /// The delay of one round trip through the oversampler, in frames at the base rate.
    ///
    /// Every frequency of the passband is delayed by exactly this much, because every half-band is
    /// linear-phase: a block passed through [`Oversampler::upsample`] and
    /// [`Oversampler::downsample`] comes out this many frames late. The value is a whole number of
    /// base-rate frames. The stages' own delay is a whole number only for a factor of 2, so for a
    /// larger factor the last up stage reads its input a few higher-rate frames late to pad it;
    /// [`up_delay`](Self::up_delay) and [`down_delay`](Self::down_delay) split the figure.
    ///
    /// # Panics
    ///
    /// Never: a stage has at most 2^20 taps, so the round trip is far under `2^32 - 1` frames.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::new(self.shared.latency).expect(
            "each stage is at most 2^20 taps, so the round trip is under 2^25 base-rate frames",
        )
    }

    /// The group delay of the down-sampling half alone, in base frames: how far a generator that
    /// writes at the higher rate ([`Oversampler::open`]) is delayed. It is half the round trip
    /// before the latency's padding to whole frames.
    #[must_use]
    pub fn down_delay(&self) -> SampleSpan {
        SampleSpan::clamped(self.stage_delay() as f64 / self.shared.factor.get() as f64)
    }

    /// The group delay of the up-sampling half alone, in base frames: how far the block of
    /// [`Oversampler::oversampled`] trails the input, the padding of the last stage included. A
    /// processor that only up-samples (a true-peak detector reading the oversampled signal) reports
    /// it. It is the stage delays plus the pad (`factor * latency` less the down-sampling half), so
    /// `up_delay + down_delay` is the [`latency`](Self::latency).
    #[must_use]
    pub fn up_delay(&self) -> SampleSpan {
        let high_frames = self.stage_delay() + 2 * self.shared.lead;
        SampleSpan::clamped(high_frames as f64 / self.shared.factor.get() as f64)
    }

    /// How long the round trip rings after its onset (the [`latency`](Self::latency)): the response
    /// spans twice the latency, so the frames after the onset are the latency again.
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

    /// The oversampler of `width` channels for blocks of at most `max_block` base frames, its filters
    /// and oversampled signal in `F`. This allocates; call it while setting up, not from the audio
    /// callback.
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
/// filtered, zero-stuffed signal: `out[2i]` is twice the outer taps over the input, `out[2i + 1]` the
/// centre tap's delayed input, twice.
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

/// Channel `c` of `line`, `2 * n_out` frames, down by two into `out`: the half-band evaluated at the
/// frames that survive.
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

/// The oversampler of a width: the delay lines of every stage and the buffers of the oversampled
/// signal, for blocks of at most the `max_block` of [`OversamplingPlan::oversampler`]. `F` is the format
/// the filters and the oversampled signal run in.
///
/// A block goes through [`upsample`](Self::upsample), is processed at the higher rate in
/// [`oversampled`](Self::oversampled) (read from the first view, written to the second), and comes back
/// through [`downsample`](Self::downsample). The two views hold `factor` times the frames of the
/// block, planar, one plane per channel.
///
/// A NaN or an infinity does not stay past the block it is in, whether it came in the input or was
/// written to the second view: the block comes out as far as the filters' delay lets it, and the
/// oversampler is then as [`reset`](Self::reset) leaves it, so the next block starts from rest.
/// What of the sample's response would have fallen after the block is dropped with it.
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
    /// The plan this state runs.
    #[must_use]
    pub fn plan(&self) -> &OversamplingPlan {
        &self.plan
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// The round trip's delay in base frames; see [`OversamplingPlan::latency`].
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.plan.latency()
    }

    /// Clears the delay lines, so the next block starts from silence. This does not allocate, so it is
    /// safe to call from the audio callback.
    pub fn reset(&mut self) {
        clear(&mut self.up_stages);
        clear(&mut self.down);
        self.frames = 0;
        self.poisoned = false;
    }

    /// Up-samples `input` into [`oversampled`](Self::oversampled)'s first view, which is then
    /// `input.frames() * factor` frames.
    /// This does not allocate, so it is safe to call from the audio callback. When `input` holds a
    /// NaN or an infinity (as `F`), the up-sampled block has it and the up-sampling delay lines are
    /// cleared after it; [`downsample`](Self::downsample) then clears the rest.
    ///
    /// # Errors
    ///
    /// [`OversamplerError::Width`] when `input` is not the oversampler's width and
    /// [`OversamplerError::TooLong`] when it is longer than the prepared maximum; the state is
    /// unchanged.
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

    /// Opens a block of `frames` base frames for a generator that has no input to up-sample: returns
    /// the higher-rate view (`frames * factor` frames) to write, which
    /// [`downsample`](Self::downsample) then reads.
    /// This does not allocate, so it is safe to call from the audio callback.
    ///
    /// # Errors
    ///
    /// [`BlockTooLong`] when `frames` is past the prepared maximum; the state is unchanged.
    pub fn open(&mut self, frames: Samples) -> Result<PlanesMut<'_, F>, BlockTooLong> {
        self.frames = self.check(frames)?;
        self.poisoned = false;
        Ok(self.oversampled().1)
    }

    /// The block [`upsample`](Self::upsample) took, at the higher rate, and where its processed form
    /// is written: `frames * factor` frames each. The second view is what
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

    /// Down-samples what was written to [`oversampled`](Self::oversampled)'s second view into `output`,
    /// the same number of base frames as the block that was up-sampled.
    /// This does not allocate, so it is safe to call from the audio callback. When the block's input
    /// or the second view holds a NaN or an infinity, `output` is written as it would be and the
    /// oversampler is reset after it.
    ///
    /// # Errors
    ///
    /// [`OversamplerError::Width`] when `output` is not the oversampler's width,
    /// [`OversamplerError::TooLong`] when it is longer than the prepared maximum and
    /// [`OversamplerError::Length`] when it is not the frames of the block that was up-sampled or
    /// opened; nothing is written and the state is unchanged.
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
