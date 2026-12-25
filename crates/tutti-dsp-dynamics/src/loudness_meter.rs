use alloc::boxed::Box;
use alloc::vec;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes};
use tutti_dsp_section::{Cascade, DesignError, Section, SvfCoefficients, SvfState};
use tutti_units::{Db, SampleRate, Seconds};

use crate::k_weighting::KWeighting;
use crate::key::LOUDEST_INPUT;
use crate::weights::ChannelWeights;

/// The constant of BS.1770's loudness (eq. 2): the K-weighting's gain at 997 Hz (+0.691 dB) taken
/// out, so a sine of that frequency in one channel at 0 dBFS reads -3.01 LKFS.
pub(crate) const LOUDNESS_OFFSET: Db = Db::new(-0.691);

/// The hops in a gating block: 400 ms of 100 ms, an overlap of 75% (Annex 1, eq. 3).
const BLOCK_HOPS: usize = 4;

/// The hops in the short-term window: 3 s of 100 ms.
pub(crate) const SHORT_TERM_HOPS: usize = 30;

/// The absolute gate, in LKFS (eq. 6).
const ABSOLUTE_GATE: f64 = -70.0;

/// The relative gate, below the loudness of the blocks over the absolute gate, in LU (eq. 6).
const RELATIVE_GATE: f64 = 10.0;

/// The relative gate of the loudness range, below the power mean of the short-term loudness over
/// the absolute gate, in LU (EBU Tech 3342 V4, section 3.1).
const RANGE_RELATIVE_GATE: f64 = 20.0;

/// The lower percentile of the loudness range, in percent (Tech 3342 V4, section 3.1).
const RANGE_LOW_PERCENTILE: f64 = 10.0;

/// The upper percentile of the loudness range, in percent (Tech 3342 V4, section 3.1).
const RANGE_HIGH_PERCENTILE: f64 = 95.0;

/// The width of a bin of the loudness histograms, in LU.
const BIN: f64 = 0.1;

/// The bins of a histogram: from the absolute gate, -70 LUFS, up to +30 LUFS; a loudness over the
/// top lands in the last bin.
const BINS: usize = 1000;

/// A loudness meter over `K`-weighted, channel-weighted power: the measurement of ITU-R BS.1770-5
/// (Annex 1) for the channels of a [`ChannelWeights`].
///
/// Each channel runs through the [`KWeighting`]; the mean square of a gating block of 400 ms, in
/// steps of 100 ms (75% overlap), is summed over the channels with their weights `G`, and a block's
/// loudness is `-0.691 + 10 log10 (sum G z)` LKFS (eq. 2 to 4). The loudness of a signal is then:
///
/// - [`integrated`](Self::integrated): the gated loudness of everything since the start (BS.1770-5,
///   eq. 5 to 7): the blocks over an absolute gate of -70 LKFS, then those within 10 LU of their own
///   loudness;
/// - [`momentary`](Self::momentary): the last gating block, 400 ms, and
///   [`short_term`](Self::short_term): the last 3 s. BS.1770-5 defines neither; the two windows are
///   those of EBU Tech 3341 V4 (the Momentary Loudness is a sliding rectangular window of 0.4 s,
///   the Short-term Loudness of 3 s, neither gated);
/// - [`loudness_range`](Self::loudness_range): the spread of the short-term loudness (EBU Tech 3342
///   V4, November 2023), over a histogram of fixed size.
///
/// A 997 Hz sine at 0 dBFS in one channel reads -3.01 LKFS (Annex 1), and the same sine in both
/// channels of a stereo pair reads 3.01 LKFS more: each channel's power is summed.
///
/// The integrated measurement and the loudness range are read from histograms of 1000 bins of
/// 0.1 LU, so the meter's memory is fixed when it is built whatever the length of the signal, and
/// nothing is left out of a long one. A finite sample louder than `2^100` (600 dB over full scale)
/// is read as `2^100`, so no sum of squares overflows. A frame whose K-weighted value is not finite counts for
/// nothing, and the weighting's state of that channel resets after the call, so a NaN shows in the
/// reading for at most one call.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes};
/// use tutti_dsp_dynamics::{ChannelWeight, ChannelWeights, LoudnessMeter};
/// use tutti_units::SampleRate;
///
/// let rate = SampleRate::HZ_48000;
/// let weights = ChannelWeights::new([ChannelWeight::Unity]).unwrap();
/// let mut meter = LoudnessMeter::<f32>::new(rate, &weights).unwrap();
///
/// // Three seconds of a 997 Hz sine at full scale in one channel.
/// let sine: Vec<f32> = (0..144_000)
///     .map(|n| (core::f64::consts::TAU * 997.0 * f64::from(n) / 48_000.0).sin() as f32)
///     .collect();
/// assert_eq!(meter.momentary(), None); // nothing has been measured yet
/// meter.process(&Planes::mono(&sine)).unwrap();
/// assert!((meter.momentary().unwrap().get() + 3.01).abs() < 0.01);
/// assert!((meter.short_term().unwrap().get() + 3.01).abs() < 0.01);
/// assert!((meter.integrated().unwrap().get() + 3.01).abs() < 0.01);
/// ```
#[derive(Clone, Debug)]
pub struct LoudnessMeter<F: Float> {
    weights: Box<[f64]>,
    weighting: Cascade<SvfCoefficients<F>, 2>,
    /// The weighting's two sections' states, for each channel.
    states: Box<[[SvfState<F>; 2]]>,
    window: HopWindow,
    /// The gating blocks, for the integrated loudness.
    blocks: GatedHistogram,
    /// The short-term loudness of every hop, for the loudness range.
    range: GatedHistogram,
}

/// Loudness values over the absolute gate, in bins of [`BIN`] LU from -70 LUFS: the count and the
/// summed power of each bin, a store whose size does not grow with the signal. The integrated
/// loudness is read from one of gating blocks, the loudness range from one of short-term windows.
#[derive(Clone, Debug)]
struct GatedHistogram {
    counts: Box<[u64]>,
    /// The summed power of the values of each bin.
    powers: Box<[f64]>,
    /// The values counted, over the absolute gate.
    total: u64,
    /// Their summed power, for the mean the relative gate is taken from.
    power: f64,
}

impl GatedHistogram {
    fn new() -> Self {
        Self {
            counts: vec![0; BINS].into_boxed_slice(),
            powers: vec![0.0; BINS].into_boxed_slice(),
            total: 0,
            power: 0.0,
        }
    }

    fn reset(&mut self) {
        self.counts.fill(0);
        self.powers.fill(0.0);
        self.total = 0;
        self.power = 0.0;
    }

    /// Counts a value of mean power `power`; one under the absolute gate, silence or a power too
    /// large to be finite counts for nothing.
    fn record(&mut self, power: f64) {
        let level = loudness(power).get();
        if !power.is_finite() || level.is_nan() || level <= ABSOLUTE_GATE {
            return;
        }
        // Truncation floors the non-negative offset; a loudness over the top saturates into the
        // last bin.
        let bin = (((level - ABSOLUTE_GATE) / BIN) as usize).min(BINS - 1);
        self.counts[bin] += 1;
        self.powers[bin] += power;
        self.total += 1;
        self.power += power;
    }

    /// The loudness of the mean power of every value counted, less `gate` LU: the relative gate.
    fn relative_gate(&self, gate: f64) -> Option<f64> {
        (self.total != 0).then(|| loudness(self.power / self.total as f64).get() - gate)
    }

    /// BS.1770-5, eq. 7: the loudness of the mean power of the values over the relative gate. A
    /// bin counts whole when the loudness of its mean power is over the gate, so only the values of
    /// the one bin the gate falls in, within 0.1 LU of it, can fall on the other side of it.
    fn integrated(&self) -> Option<Db> {
        let gate = self.relative_gate(RELATIVE_GATE)?;
        let (n, sum) = self
            .counts
            .iter()
            .zip(&self.powers)
            .filter(|&(&count, &power)| count != 0 && loudness(power / count as f64).get() > gate)
            .fold((0u64, 0.0), |(n, sum), (&count, &power)| {
                (n + count, sum + power)
            });
        (n != 0).then(|| loudness(sum / n as f64))
    }

    /// The loudness at the middle of `bin`.
    fn centre(bin: usize) -> f64 {
        ABSOLUTE_GATE + (bin as f64 + 0.5) * BIN
    }

    /// The bin that holds the value of zero-based rank `rank` in ascending order, among the bins
    /// from `first`.
    fn bin_of_rank(&self, first: usize, rank: u64) -> usize {
        let mut seen = 0u64;
        for (bin, &count) in self.counts.iter().enumerate().skip(first) {
            seen += count;
            if seen > rank {
                return bin;
            }
        }
        BINS - 1
    }

    /// Tech 3342's loudness range of the values counted.
    fn range(&self) -> Option<Db> {
        let relative = self.relative_gate(RANGE_RELATIVE_GATE)?;
        // The first bin whose middle is over the relative gate.
        let offset = ((relative - ABSOLUTE_GATE) / BIN - 0.5).max(0.0);
        let floor = offset as usize;
        let first = (floor + usize::from((floor as f64) < offset)).min(BINS - 1);
        let n: u64 = self.counts[first..].iter().sum();
        if n == 0 {
            return None;
        }
        // Tech 3342's `round((n - 1) p / 100 + 1)`, one-based, as a zero-based rank.
        let rank = |percent: f64| ((n - 1) as f64 * percent / 100.0 + 0.5) as u64;
        let low = self.bin_of_rank(first, rank(RANGE_LOW_PERCENTILE));
        let high = self.bin_of_rank(first, rank(RANGE_HIGH_PERCENTILE));
        Some(Db::new(Self::centre(high) - Self::centre(low)))
    }
}

/// The sums of weighted power over the hops of the last [`SHORT_TERM_HOPS`], in a ring, and the hop
/// in progress.
#[derive(Clone, Debug)]
pub(crate) struct HopWindow {
    /// The frames a hop spans.
    hop: usize,
    sums: [f64; SHORT_TERM_HOPS],
    /// The hops the ring holds, up to [`SHORT_TERM_HOPS`].
    filled: usize,
    /// The ring's oldest slot once it is full.
    head: usize,
    /// The frames of the hop in progress, and their summed power.
    frames: usize,
    power: f64,
    /// The hops completed since the start.
    completed: u64,
}

impl HopWindow {
    /// An empty window at `rate`: the hop is 100 ms rounded to a frame.
    pub(crate) fn new(rate: SampleRate) -> Self {
        Self {
            hop: Seconds::new(0.1).to_samples(rate).get().max(1),
            sums: [0.0; SHORT_TERM_HOPS],
            filled: 0,
            head: 0,
            frames: 0,
            power: 0.0,
            completed: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.sums = [0.0; SHORT_TERM_HOPS];
        self.filled = 0;
        self.head = 0;
        self.frames = 0;
        self.power = 0.0;
        self.completed = 0;
    }

    /// Moves the hop in progress on by `frames` of silence: its position. The ring holds only silence,
    /// and the sum over it runs from the oldest hop to the newest whichever slot is the head, so
    /// neither the head's slot nor the count of hops completed (which only the leveller's own count of
    /// them is compared with) is a bit a reading shows.
    pub(crate) fn advance(&mut self, frames: usize) {
        self.frames = (self.frames + frames % self.hop) % self.hop;
    }

    /// Whether the ring holds only silence and a silent hop leaves it as it is: the ring is full of
    /// hops of no power and the hop in progress has none.
    pub(crate) fn is_silent(&self) -> bool {
        self.filled == SHORT_TERM_HOPS && self.power == 0.0 && self.sums.iter().all(|&s| s == 0.0)
    }

    /// The frames a hop spans.
    pub(crate) fn hop(&self) -> usize {
        self.hop
    }

    /// The frames until the hop in progress completes.
    pub(crate) fn frames_to_hop(&self) -> usize {
        self.hop - self.frames
    }

    /// The hops completed since the start.
    pub(crate) fn completed(&self) -> u64 {
        self.completed
    }

    /// Takes one frame's weighted power; true when it completes a hop.
    #[inline]
    fn push(&mut self, power: f64) -> bool {
        self.power += power;
        self.frames += 1;
        if self.frames < self.hop {
            return false;
        }
        let slot = (self.head + self.filled) % SHORT_TERM_HOPS;
        self.sums[slot] = self.power;
        if self.filled < SHORT_TERM_HOPS {
            self.filled += 1;
        } else {
            self.head = (self.head + 1) % SHORT_TERM_HOPS;
        }
        self.frames = 0;
        self.power = 0.0;
        self.completed += 1;
        true
    }

    /// The mean power per frame of the last `hops` hops, or of the fewer there are (at least one),
    /// summed afresh so no error accumulates; `None` before the first hop.
    pub(crate) fn power_over(&self, hops: usize) -> Option<f64> {
        let n = hops.min(self.filled);
        if n == 0 {
            return None;
        }
        let first = self.head + self.filled - n;
        let sum: f64 = (first..first + n)
            .map(|i| self.sums[i % SHORT_TERM_HOPS])
            .sum();
        Some(sum / (n * self.hop) as f64)
    }

    /// The loudness of the last `hops` hops, as [`power_over`](Self::power_over) has it.
    pub(crate) fn loudness_over(&self, hops: usize) -> Option<Db> {
        self.power_over(hops).map(loudness)
    }
}

/// The loudness `-0.691 + 10 log10 power` of a weighted mean square.
fn loudness(power: f64) -> Db {
    Db::from_power(power) + LOUDNESS_OFFSET
}

impl<F: Float> LoudnessMeter<F> {
    /// A meter at `rate` over the channels of `weights`. Allocates, a fixed size whatever the
    /// signal's length. Do not call it from the audio thread.
    ///
    /// # Errors
    ///
    /// [`DesignError`] when `rate` is too low for the K-weighting's shelf: its corner, 1.68 kHz, must
    /// be under half the rate, so rates under about 3.4 kHz are refused.
    pub fn new(rate: SampleRate, weights: &ChannelWeights) -> Result<Self, DesignError> {
        let weighting = KWeighting::new(rate)?.sections::<F>();
        let weights: Box<[f64]> = weights
            .as_slice()
            .iter()
            .take(tutti_buffers::MAX_CHANNELS)
            .map(|w| w.power())
            .collect();
        Ok(Self {
            states: vec![[SvfState::default(); 2]; weights.len()].into_boxed_slice(),
            weights,
            weighting,
            window: HopWindow::new(rate),
            blocks: GatedHistogram::new(),
            range: GatedHistogram::new(),
        })
    }

    /// The channels the meter measures.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.weights.len())
    }

    /// Back to the start: the weighting's state, the windows and the histograms empty. No
    /// allocation.
    pub fn reset(&mut self) {
        self.states.fill([SvfState::default(); 2]);
        self.window.reset();
        self.blocks.reset();
        self.range.reset();
    }

    /// Measures `input`: its frames advance the windows. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Input`] when `input` is not the channels of the weights; nothing is measured
    /// then.
    pub fn process(&mut self, input: &Planes<'_, F>) -> Result<(), BlockMismatch> {
        if input.channels() != self.width() {
            return Err(BlockMismatch::Input {
                expected: self.width(),
                found: input.channels(),
            });
        }
        // A finite sample is limited to `2^100` where it enters. The K-weighting raises it by
        // under 2^3, so it is finite in `f32` and its square at most 2^206 in `f64`, where every
        // sum is taken: times 1.41 a channel, 2^6 channels, the fewer than 2^64 frames of a block
        // and the fewer than 2^64 blocks a histogram counts, under 2^341 against `f64`'s 2^1024.
        let loudest = F::from_design(LOUDEST_INPUT);
        for i in 0..input.frames().get() {
            let mut power = 0.0;
            for (c, (state, &weight)) in self.states.iter_mut().zip(&self.weights).enumerate() {
                let x = input.plane(c)[i];
                let x = if x.is_finite() {
                    x.clamp(-loudest, loudest)
                } else {
                    x
                };
                let y = Self::weigh(&self.weighting, state, x);
                // A value that is not finite counts for nothing; its channel resets below.
                if y.is_finite() {
                    let y: f64 = y.into();
                    power += weight * y * y;
                }
            }
            if self.window.push(power) {
                self.hop_completed();
            }
        }
        for state in &mut self.states {
            if !state.iter().all(SvfCoefficients::<F>::is_finite) {
                *state = [SvfState::default(); 2];
            }
        }
        Ok(())
    }

    /// One frame `x` through the weighting's two sections, whose states are `state`.
    #[inline]
    fn weigh(weighting: &Cascade<SvfCoefficients<F>, 2>, state: &mut [SvfState<F>; 2], x: F) -> F {
        let [shelf, high_pass] = weighting.as_slice() else {
            return x;
        };
        let y = shelf.tick(&mut state[0], x);
        high_pass.tick(&mut state[1], y)
    }

    /// A hop has completed: the gating block that ends with it is counted, and once the short-term
    /// window is full its loudness joins the loudness range's histogram.
    fn hop_completed(&mut self) {
        if self.window.filled >= SHORT_TERM_HOPS
            && let Some(power) = self.window.power_over(SHORT_TERM_HOPS)
        {
            self.range.record(power);
        }
        if self.window.filled >= BLOCK_HOPS
            && let Some(power) = self.window.power_over(BLOCK_HOPS)
        {
            self.blocks.record(power);
        }
    }

    /// The hops completed since the start; the [`Leveller`](crate::Leveller) follows them.
    pub(crate) fn window(&self) -> &HopWindow {
        &self.window
    }

    pub(crate) fn window_mut(&mut self) -> &mut HopWindow {
        &mut self.window
    }

    /// Whether the meter has come to rest on silence: the window holds only silence and every state
    /// of the weighting is 0, so that a silent frame measures no power and changes no
    /// state a reading shows. The count of hops completed moves on, and nothing reads it here.
    pub(crate) fn is_at_rest(&self) -> bool {
        self.window.is_silent()
            && self
                .states
                .iter()
                .all(|state| state.iter().all(|s| s.get() == [F::ZERO; 2]))
    }

    /// The momentary loudness in LKFS: the last gating block of 400 ms; `None` before one has
    /// completed. Silence is `-inf`.
    #[must_use]
    pub fn momentary(&self) -> Option<Db> {
        (self.window.filled >= BLOCK_HOPS)
            .then(|| self.window.loudness_over(BLOCK_HOPS))
            .flatten()
    }

    /// The short-term loudness in LKFS: the last 3 s; `None` before 3 s have completed.
    #[must_use]
    pub fn short_term(&self) -> Option<Db> {
        (self.window.filled >= SHORT_TERM_HOPS)
            .then(|| self.window.loudness_over(SHORT_TERM_HOPS))
            .flatten()
    }

    /// The gated integrated loudness in LKFS of every gating block since the start (BS.1770-4 and
    /// -5, Annex 1, eq. 5 to 7): the blocks over -70 LKFS, then those over the relative gate 10 LU
    /// under the loudness of the first set. `None` when no block is over the absolute gate.
    ///
    /// The blocks are counted in bins of 0.1 LU with their summed power, so the mean is exact and
    /// only the blocks within a bin of the relative gate can fall on the other side of it. The
    /// work is a pass over the 1000 bins; it allocates nothing.
    #[must_use]
    pub fn integrated(&self) -> Option<Db> {
        self.blocks.integrated()
    }

    /// The loudness range (LRA) in LU of everything since the start, as EBU Tech 3342 V4 defines it
    /// (section 3.1): the short-term loudness, a 3 s window every 100 ms (the standard asks for at
    /// least 10 Hz), is gated at -70 LUFS and then 20 LU under the power mean of what passed, and
    /// the range is the 95th percentile less the 10th of what is left. `None` when no short-term
    /// loudness is over the absolute gate, which includes the first 2.9 s.
    ///
    /// The values are counted in bins of 0.1 LU from -70 LUFS to +30 LUFS, so the store is fixed in
    /// size whatever the length of the signal and each percentile is read to the middle of its bin,
    /// within 0.05 LU. The work is a pass over the 1000 bins; it allocates nothing. The standard's
    /// own test signals end with 1.5 s of silence for the window's latency; feed it before reading
    /// a file's range.
    #[must_use]
    pub fn loudness_range(&self) -> Option<Db> {
        self.range.range()
    }
}

#[cfg(test)]
mod tests;
