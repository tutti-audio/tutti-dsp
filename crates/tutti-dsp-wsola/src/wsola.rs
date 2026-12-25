use alloc::boxed::Box;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut, StreamCounts};
use tutti_dsp_window::{CosineWindow, Window};
use tutti_units::{Latency, Real, Samples, StretchFactor, Unit};

/// The length of a grain in frames: even, from 16 to 16384.
///
/// The grain is the segment cut from the input and windowed; the output advances half a grain per
/// grain. `new` refuses a length outside the range or an odd one and never clamps. A grain of 20 to
/// 30 ms (1024 to 2048 frames at 48 kHz) suits speech and music; it must be longer than the
/// longest period to be stretched without the grain being a single period.
///
/// # Examples
///
/// ```
/// use tutti_dsp_wsola::GrainLength;
///
/// assert_eq!(GrainLength::new(1_024).map(GrainLength::get), Some(1_024));
/// assert_eq!(GrainLength::new(1_025), None);
/// assert_eq!(GrainLength::new(8), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(
    what = "an even number of frames from 16 to 16384",
    valid = |raw| raw >= 16 && raw <= 16_384 && raw.is_multiple_of(2)
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct GrainLength(usize);

/// Why a [`WsolaLayout`] cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum WsolaError {
    /// The search tolerance is longer than the grain: the candidates would not overlap it.
    #[error("the tolerance of {tolerance:?} frames is longer than the grain of {grain} frames")]
    Tolerance {
        /// The tolerance asked for.
        tolerance: Samples,
        /// The grain's length.
        grain: usize,
    },
}

/// What a [`Wsola`] is built to: the grain's length and how far the search for the best join reaches.
///
/// The tolerance is the most the cut of a grain moves from the place the stretch gives, either way, in
/// frames. It bounds the search (`2 tolerance + 1` candidates a grain), so it is the cost, and it must
/// reach half the longest period of the sound for the joins to be able to line up in phase: 20 ms of
/// tolerance serves a voice down to 25 Hz. A tolerance of zero is plain overlap-add.
///
/// # The work of a call
///
/// A grain is cut for every half grain of output, and its whole search falls in the one call of
/// [`process`](Wsola::process) that reaches it: `(2 T + 1) N` pairs of a template frame and a
/// candidate frame, for a grain of `N` and a tolerance of `T`, however short the block. The other
/// calls only copy. Measured for one grain of a stereo `f32` stretcher on an AMD Ryzen 9 9950X:
///
/// | grain and tolerance | pairs | one grain |
/// | ------------------- | ----- | --------- |
/// | 1024 and 480 | 0.98 million | 0.19 ms |
/// | 2048 and 960 | 3.9 million | 0.8 ms |
/// | 16384 and 16384 | 537 million | 99 ms |
///
/// A block of 64 frames at 48 kHz lasts 1.33 ms, and one of 512 frames 10.7 ms. Stretchers built
/// and fed together reach their grains in the same calls, so their searches add up there: size the
/// layout so that all of them fit. For a small block, take a shorter tolerance first, as the cost
/// is proportional to it, then a shorter grain.
///
/// # Examples
///
/// ```
/// use tutti_dsp_wsola::{GrainLength, WsolaLayout};
/// use tutti_units::Samples;
///
/// let grain = GrainLength::new(1_024).unwrap();
/// assert!(WsolaLayout::new(grain, Samples::new(256)).is_ok());
/// assert!(WsolaLayout::new(grain, Samples::new(2_000)).is_err());
/// ```
///
/// # Serde
///
/// With the `serde` feature a layout saves as its `grain` and `tolerance` and is read back through
/// [`new`](Self::new), so a tolerance longer than the grain is refused with its error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WsolaLayout {
    grain: GrainLength,
    tolerance: Samples,
}

impl WsolaLayout {
    /// A layout of `grain` with a search of `tolerance` frames either side.
    ///
    /// # Errors
    ///
    /// [`WsolaError::Tolerance`] when the tolerance is longer than the grain.
    pub fn new(grain: GrainLength, tolerance: Samples) -> Result<Self, WsolaError> {
        if tolerance.get() > grain.get() {
            return Err(WsolaError::Tolerance {
                tolerance,
                grain: grain.get(),
            });
        }
        Ok(Self { grain, tolerance })
    }

    /// The grain's length.
    #[must_use]
    pub const fn grain(&self) -> GrainLength {
        self.grain
    }

    /// How far the search reaches either side of the place the stretch gives.
    #[must_use]
    pub const fn tolerance(&self) -> Samples {
        self.tolerance
    }
}

/// The saved form of a [`WsolaLayout`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "WsolaLayout")]
struct WsolaLayoutForm {
    grain: GrainLength,
    tolerance: Samples,
}

#[cfg(feature = "serde")]
impl serde::Serialize for WsolaLayout {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        WsolaLayoutForm {
            grain: self.grain,
            tolerance: self.tolerance,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for WsolaLayout {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let WsolaLayoutForm { grain, tolerance } = WsolaLayoutForm::deserialize(deserializer)?;
        Self::new(grain, tolerance).map_err(serde::de::Error::custom)
    }
}

/// The input ring holds this many grains of history and lookahead beyond the search's own width.
const RING_GRAINS: usize = 4;

/// The candidates a search scores side by side.
const LANES: usize = 32;

/// The score of each candidate `region[j..j + template.len()]` into `scores[j]`, for `N` candidates
/// summed together: the dot product with the template over the root of the candidate's energy, 0
/// for a silent candidate or one that holds a NaN, negative infinity for one that holds an
/// infinity or overflows.
///
/// Each candidate's sums run in the order they would alone, so they are the same to the bit for any
/// `N`, and no candidate's sum waits on another's.
fn together<const N: usize>(template: &[f64], region: &[f64], scores: &mut [f64; N]) {
    let (mut dot, mut energy) = ([0.0; N], [0.0; N]);
    let frames = &region[..template.len() + N - 1];
    for (&t, x) in template.iter().zip(frames.array_windows::<N>()) {
        for k in 0..N {
            dot[k] += t * x[k];
            energy[k] += x[k] * x[k];
        }
    }
    for (k, score) in scores.iter_mut().enumerate() {
        let value = if energy[k] > 0.0 {
            dot[k] / <f64 as Real>::sqrt(energy[k])
        } else {
            0.0
        };
        *score = if value.is_finite() {
            value
        } else {
            f64::NEG_INFINITY
        };
    }
}

/// Every candidate of `region` scored into `scores`, [`LANES`] together; the last group overlaps
/// the one before where the count is no multiple of it.
fn correlate(template: &[f64], region: &[f64], scores: &mut [f64]) {
    match scores.len().checked_sub(LANES) {
        Some(last) => {
            for first in (0..scores.len()).step_by(LANES) {
                let at = first.min(last);
                if let Some(group) = scores[at..].first_chunk_mut::<LANES>() {
                    together(template, &region[at..], group);
                }
            }
        }
        None => {
            for (at, score) in scores.iter_mut().enumerate() {
                together(template, &region[at..], core::array::from_mut(score));
            }
        }
    }
}

/// A streaming time-stretcher by waveform-similarity overlap-add (WSOLA) over `width` channels in
/// the float `F`.
///
/// After Verhelst and Roelands 1993 (see the crate documentation for the paper read). The stream is
/// cut into grains of `N` frames weighted by a periodic Hann window, which added `N / 2` apart sum
/// to one. Grain `k` of the output is placed at `k N / 2`; it is cut from the input at the place
/// `k N / (2 stretch)` the stretch gives, moved by the offset `d` within the tolerance `T` that
/// maximises the normalized cross-correlation `sum t[n] x[c + d + n] / sqrt(sum x[c + d + n]^2)` of
/// the candidate with the template `t`, the `N` input frames that followed the last grain's cut by
/// `N / 2` (what the input did next). The first candidate scanned is `d = 0`, then
/// `+1, -1, +2, ...`, and a candidate must score above the best to replace it, so the nearest of
/// equal matches wins and an input that continues exactly (a stretch of one) is cut at `d = 0` and
/// reproduced as it is. The correlation is of the channels' mean, so every channel is cut at one
/// place and a stereo image survives; a channel's own samples are what is windowed and added.
///
/// The stream starts [`latency`](Self::latency) frames of silence ahead of the input, so at unity every
/// call given `n` input frames can give `n` output frames. The stretch applies from the next grain,
/// without a restart. A [`StretchFactor`] is `0.25` to `4`, so the input moves a quarter to four frames
/// a grain's half for each half grain of output: the ring of input is `4 N + 2 T` frames, which holds
/// the span the search and the template read at either end of that range.
///
/// At a stretch other than one a transient is repeated once for each grain that covers it, at most
/// `ceil(2 * stretch) + 1` times, each copy one frame wide and weighted by the grain's window; a
/// stretch under one can attenuate a click that falls between two windows. The bound and the
/// attenuation are pinned by the transient test. Stretching a transient once is a
/// harmonic/percussive separation (Driedger, Mueller and Ewert 2014, Sec. III), which this type
/// does not do.
///
/// A non-finite input frame reaches the output for the grains whose cut holds it, scores no candidate
/// that reads it, and leaves no state behind: the ring and the overlap are not recursive, so the
/// frame is overwritten or added out within a grain and nothing latches.
///
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process), [`retarget`](Self::retarget)
/// and [`reset`](Self::reset) allocate nothing. A grain's search reads `(2 T + 1) N` pairs of frames,
/// with a multiplication and an addition each for the correlation and for the energy, whatever the
/// signal; the candidates are summed 32 at a time and the last 32 may repeat some, at most `31 N`
/// pairs more. [`WsolaLayout`] states the time.
///
/// # Examples
///
/// Stretching a sine to twice its length keeps its pitch:
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_wsola::{GrainLength, Wsola, WsolaLayout};
/// use tutti_units::{Samples, StretchFactor};
///
/// let layout = WsolaLayout::new(GrainLength::new(512).unwrap(), Samples::new(64)).unwrap();
/// let mut stretcher = Wsola::<f64>::new(ChannelCount::MONO, &layout);
/// stretcher.retarget(StretchFactor::new(2.0).unwrap());
///
/// let input: Vec<f64> = (0..4_800).map(|n| (n as f64 * 0.1).sin()).collect();
/// let mut output = vec![0.0; 12_000];
/// let counts = stretcher
///     .process(Planes::mono(&input), PlanesMut::mono(&mut output))
///     .unwrap();
/// // All the input was taken, and about twice as many frames came out.
/// assert_eq!(counts.consumed.get(), 4_800);
/// assert!(counts.produced.get() > 9_000 && counts.produced.get() < 10_500);
/// ```
#[derive(Clone, Debug)]
pub struct Wsola<F: Float> {
    width: ChannelCount,
    grain: usize,
    hop: usize,
    tolerance: usize,
    /// The input ring of every channel, `ring` frames each, and the mean of the channels, which the
    /// search reads. Frame `u` of the stream is at `u % ring`.
    ring: usize,
    input: Box<[F]>,
    mean: Box<[f64]>,
    /// The grain's weights.
    window: Box<[F]>,
    /// The template of a search, the frames its candidates read and their scores.
    template: Box<[f64]>,
    region: Box<[f64]>,
    scores: Box<[f64]>,
    /// The overlap-add of every channel, `grain` frames each, and the finished frames of the last
    /// grain, `hop` frames each, with how many of them are read.
    overlap: Box<[F]>,
    ready: Box<[F]>,
    ready_at: usize,
    /// The frames of the stream given so far, counting the silence that leads it.
    fed: usize,
    /// Where the next grain would be cut without the search, in frames of the stream.
    position: f64,
    /// Where the last grain was cut, if there was one.
    last: Option<i64>,
    stretch: StretchFactor,
}

impl<F: Float> Wsola<F> {
    /// A stretcher of `width` channels on `layout`, at [`StretchFactor::UNITY`], silent. Allocates.
    #[must_use]
    pub fn new(width: ChannelCount, layout: &WsolaLayout) -> Self {
        let grain = layout.grain().get();
        let tolerance = layout.tolerance().get();
        let channels = width.count();
        let ring = RING_GRAINS * grain + 2 * tolerance;
        let window = CosineWindow::HANN
            .coefficients(grain)
            .into_iter()
            .map(F::from_design)
            .collect();
        let mut stretcher = Self {
            width,
            grain,
            hop: grain / 2,
            tolerance,
            ring,
            input: (0..channels * ring).map(|_| F::ZERO).collect(),
            mean: (0..ring).map(|_| 0.0).collect(),
            window,
            template: (0..grain).map(|_| 0.0).collect(),
            region: (0..grain + 2 * tolerance).map(|_| 0.0).collect(),
            scores: (0..2 * tolerance + 1).map(|_| 0.0).collect(),
            overlap: (0..channels * grain).map(|_| F::ZERO).collect(),
            ready: (0..channels * (grain / 2)).map(|_| F::ZERO).collect(),
            ready_at: grain / 2,
            fed: 0,
            position: 0.0,
            last: None,
            stretch: StretchFactor::UNITY,
        };
        stretcher.reset();
        stretcher
    }

    /// The channels of every block the stretcher takes and writes.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// The frames from an input impulse to its output at unity: one grain and the tolerance, which the
    /// first grain waits for. A stretch moves where the impulse lands, not this figure.
    ///
    /// # Panics
    ///
    /// Never: a grain is at most 16384 frames and the tolerance at most the grain.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::new(Samples::new(self.grain + self.tolerance))
            .expect("a grain is at most 16384 frames and the tolerance at most the grain")
    }

    /// The stretch in force.
    #[must_use]
    pub fn stretch(&self) -> StretchFactor {
        self.stretch
    }

    /// Reads `stretch` from the next grain on, with no restart. Allocates nothing.
    pub fn retarget(&mut self, stretch: StretchFactor) {
        self.stretch = stretch;
    }

    /// Back to silence at the stretch in force: the stream starts again, with
    /// [`latency`](Self::latency) frames of silence ahead of it. Allocates nothing.
    pub fn reset(&mut self) {
        self.input.fill(F::ZERO);
        self.mean.fill(0.0);
        self.overlap.fill(F::ZERO);
        self.ready.fill(F::ZERO);
        self.ready_at = self.hop;
        self.fed = self.grain + self.tolerance;
        self.position = 0.0;
        self.last = None;
    }

    /// The input frame `u` of channel `c`, zero before the stream.
    #[inline]
    fn sample(&self, c: usize, u: i64) -> F {
        if u < 0 {
            F::ZERO
        } else {
            self.input[c * self.ring + u as usize % self.ring]
        }
    }

    /// The mean of the channels at frame `u`, zero before the stream.
    #[inline]
    fn mean_at(&self, u: i64) -> f64 {
        if u < 0 {
            0.0
        } else {
            self.mean[u as usize % self.ring]
        }
    }

    /// Where the next grain is cut without the search.
    fn nominal(&self) -> i64 {
        <f64 as Real>::round(self.position) as i64
    }

    /// The frame after the last one the next grain reads: the search's furthest candidate and the
    /// template.
    fn needed_to(&self) -> usize {
        let search = self.nominal() + (self.tolerance + self.grain) as i64;
        let template = self.last.map_or(0, |p| p + (self.hop + self.grain) as i64);
        search.max(template).max(0) as usize
    }

    /// The first frame the next grain reads: the ring must still hold it.
    fn needed_from(&self) -> usize {
        let search = self.nominal() - self.tolerance as i64;
        let template = self.last.map_or(search, |p| p + self.hop as i64);
        search.min(template).max(0) as usize
    }

    /// The offset within the tolerance, scanned as `0, +1, -1, +2, ...`, at which the candidate best
    /// continues the template.
    fn best_offset(&mut self, nominal: i64, last: i64) -> i64 {
        let start = last + self.hop as i64;
        for n in 0..self.grain {
            self.template[n] = self.mean_at(start + n as i64);
        }
        // Every frame any candidate reads, laid out in a row: candidate `j` is the `grain` frames
        // from `j`, the offset `j - tolerance`.
        let first = nominal - self.tolerance as i64;
        for i in 0..self.region.len() {
            self.region[i] = self.mean_at(first + i as i64);
        }
        correlate(&self.template, &self.region, &mut self.scores);
        let score = |d: i64| self.scores[(self.tolerance as i64 + d) as usize];
        let (mut best_d, mut best) = (0, score(0));
        for k in 1..=self.tolerance as i64 {
            for d in [k, -k] {
                let s = score(d);
                if s > best {
                    (best_d, best) = (d, s);
                }
            }
        }
        best_d
    }

    /// Cuts, windows and adds the next grain, and readies the hop of output it finishes.
    fn grain(&mut self) {
        let nominal = self.nominal();
        let cut = match self.last {
            Some(last) => nominal + self.best_offset(nominal, last),
            None => nominal,
        };
        let channels = self.width.count();
        for c in 0..channels {
            for n in 0..self.grain {
                let x = self.sample(c, cut + n as i64) * self.window[n];
                self.overlap[c * self.grain + n] += x;
            }
        }
        for c in 0..channels {
            let channel = &mut self.overlap[c * self.grain..(c + 1) * self.grain];
            self.ready[c * self.hop..(c + 1) * self.hop].copy_from_slice(&channel[..self.hop]);
            channel.copy_within(self.hop.., 0);
            channel[self.hop..].fill(F::ZERO);
        }
        self.ready_at = 0;
        self.last = Some(cut);
        self.position += self.hop as f64 / self.stretch.get();
    }

    /// Appends frame `k` of `input` to the stream.
    fn push(&mut self, input: &Planes<'_, F>, k: usize) {
        let slot = self.fed % self.ring;
        let channels = self.width.count();
        let mut sum = 0.0;
        for c in 0..channels {
            let x = input.plane(c)[k];
            self.input[c * self.ring + slot] = x;
            sum += x.into();
        }
        self.mean[slot] = sum / channels as f64;
        self.fed += 1;
    }

    /// Fills `output` from `input`, as far as the input reaches.
    ///
    /// Input frames are taken as the grains need them, no earlier, and counted in
    /// [`consumed`](StreamCounts::consumed): the caller drops that many frames from the front of the
    /// input and no more. At a stretch `s` that is `1 / s` frames for each frame of output over a run.
    /// When the input is short of what `output` needs, the output is written as far as it reaches, the
    /// rest is silence, and [`produced`](StreamCounts::produced) says how far. The stream ends at the last
    /// input frame given: the grains that need more wait for it. The render is the same bits however the
    /// stream is cut into calls, at a stretch that does not change between them. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Input`] or [`BlockMismatch::Output`] when `input` or `output` is not
    /// [`width`](Self::width) channels. Nothing is processed then.
    pub fn process(
        &mut self,
        input: Planes<'_, F>,
        mut output: PlanesMut<'_, F>,
    ) -> Result<StreamCounts, BlockMismatch> {
        if input.channels() != self.width {
            return Err(BlockMismatch::Input {
                expected: self.width,
                found: input.channels(),
            });
        }
        if output.channels() != self.width {
            return Err(BlockMismatch::Output {
                expected: self.width,
                found: output.channels(),
            });
        }
        let (wanted, available) = (output.frames().get(), input.frames().get());
        let (mut produced, mut consumed) = (0, 0);
        while produced < wanted {
            if self.ready_at < self.hop {
                let take = (self.hop - self.ready_at).min(wanted - produced);
                for c in 0..self.width.count() {
                    let from = c * self.hop + self.ready_at;
                    output.plane_mut(c)[produced..produced + take]
                        .copy_from_slice(&self.ready[from..from + take]);
                }
                self.ready_at += take;
                produced += take;
            } else if self.fed >= self.needed_to() {
                self.grain();
            } else {
                // The ring has room to the frame the next grain still reads, a ring on.
                let room = (self.needed_from() + self.ring).saturating_sub(self.fed);
                let take = (self.needed_to() - self.fed)
                    .min(room)
                    .min(available - consumed);
                if take == 0 {
                    break;
                }
                for _ in 0..take {
                    self.push(&input, consumed);
                    consumed += 1;
                }
            }
        }
        for c in 0..self.width.count() {
            output.plane_mut(c)[produced..].fill(F::ZERO);
        }
        Ok(StreamCounts {
            consumed: Samples::new(consumed),
            produced: Samples::new(produced),
        })
    }
}

#[cfg(test)]
mod tests;
