use alloc::boxed::Box;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut, StreamCounts};
use tutti_dsp_window::{CosineWindow, Window};
use tutti_units::{Latency, Real, Samples, StretchFactor, Unit};

/// The length of a grain in frames: an even number from 16 to 16384.
///
/// A *grain* is a short piece of the input. The stretcher cuts grains, fades each in and out, and
/// lays them down half a grain apart.
///
/// 20 to 30 ms (1024 to 2048 frames at 48 kHz) suits speech and music. A grain should be longer
/// than the longest wave in the sound, so that it does not hold just one.
///
/// # Examples
///
/// A length outside the range, or an odd one, is refused and never rounded:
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

/// The reason a [`WsolaLayout`] cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum WsolaError {
    /// The tolerance is longer than the grain, so the places tried would not overlap it.
    #[error("the tolerance of {tolerance:?} frames is longer than the grain of {grain} frames")]
    Tolerance {
        /// The tolerance asked for.
        tolerance: Samples,
        /// The grain's length in frames.
        grain: usize,
    },
}

/// The settings a [`Wsola`] is built with: the grain length and the search tolerance.
///
/// For each grain the stretcher searches for the place in the input that joins best to the grain
/// before. The *tolerance* is how many frames it may move from where the stretch alone would put
/// it, in either direction. A tolerance of 0 does no search.
///
/// The tolerance should reach half the longest wave in the sound, or the joins cannot line up. 20
/// ms serves a voice down to 25 Hz.
///
/// # Examples
///
/// The tolerance may be at most the grain length:
///
/// ```
/// use tutti_dsp_wsola::{GrainLength, WsolaError, WsolaLayout};
/// use tutti_units::Samples;
///
/// let grain = GrainLength::new(1_024).unwrap();
/// assert!(WsolaLayout::new(grain, Samples::new(256)).is_ok());
/// assert!(matches!(
///     WsolaLayout::new(grain, Samples::new(2_000)),
///     Err(WsolaError::Tolerance { .. })
/// ));
/// ```
///
/// # How long a call takes
///
/// A new grain is needed for every half grain of output. Its whole search happens in the one call
/// of [`process`](Wsola::process) that reaches it, however short the block. The other calls only
/// copy.
///
/// For a grain of `N` frames and a tolerance of `T`, one search compares `(2 T + 1) N` pairs of
/// frames. Measured for one grain of a stereo `f32` stretcher on an AMD Ryzen 9 9950X
/// (`benches/wsola.rs`):
///
/// | grain and tolerance | pairs | one grain |
/// | ------------------- | ----- | --------- |
/// | 1024 and 480 | 0.98 million | 0.19 ms |
/// | 2048 and 960 | 3.9 million | 0.8 ms |
///
/// The largest layout, 16384 and 16384, has 537 million pairs, over 500 times the first row: far
/// longer than an audio block lasts.
///
/// A block of 64 frames at 48 kHz lasts 1.33 ms, and one of 512 frames 10.7 ms. Stretchers built
/// and fed together search in the same calls, so their times add up. For a small block, first take
/// a shorter tolerance, then a shorter grain.
///
/// # Serde
///
/// With the `serde` feature a layout saves as its `grain` and `tolerance`. It is read back through
/// [`new`](Self::new), so a tolerance longer than the grain is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WsolaLayout {
    grain: GrainLength,
    tolerance: Samples,
}

impl WsolaLayout {
    /// Creates a layout with grains of `grain` frames and a search of up to `tolerance` frames
    /// either way.
    ///
    /// See [`WsolaLayout`](Self#examples) for an example.
    ///
    /// # Errors
    ///
    /// Returns [`WsolaError::Tolerance`] if the tolerance is longer than the grain.
    pub fn new(grain: GrainLength, tolerance: Samples) -> Result<Self, WsolaError> {
        if tolerance.get() > grain.get() {
            return Err(WsolaError::Tolerance {
                tolerance,
                grain: grain.get(),
            });
        }
        Ok(Self { grain, tolerance })
    }

    /// Returns the grain length.
    #[must_use]
    pub const fn grain(&self) -> GrainLength {
        self.grain
    }

    /// Returns how many frames the search may move a grain, in either direction.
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

/// A time-stretcher: it changes how long a stream of audio lasts and keeps its pitch.
///
/// You feed it input and take output in blocks of any size. A *stretch factor* of 2 makes the sound
/// twice as long, and 0.5 half as long. The range is 0.25 to 4.
///
/// # Examples
///
/// Slowing a tone down to half speed:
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
/// let counts = stretcher.process(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// // All the input was taken, and about twice as many frames came out.
/// assert_eq!(counts.consumed.get(), 4_800);
/// assert!(counts.produced.get() > 9_000 && counts.produced.get() < 10_500);
/// ```
///
/// # The delay it adds
///
/// The output starts with [`latency`](Self::latency) frames of silence. So at a stretch of 1, every
/// call given `n` frames can return `n` frames, and the output is the input, that much later.
///
/// # Sharp sounds
///
/// At a stretch other than 1, a *transient* (a sharp sound such as a drum hit) lands in every grain
/// that covers it. It can be heard up to `ceil(2 * stretch) + 1` times. Below a stretch of 1 it can
/// also be quieter, if it falls between two grains.
///
/// This is how stretchers of this kind behave. Driedger, Mueller and Ewert, "Improving time-scale
/// modification of music signals using harmonic-percussive separation", *IEEE Signal Processing
/// Letters* 21(1), 2014, Sec. III, name stuttering at transients as their mark. Their remedy is to
/// separate the drums from the tones first and stretch the two differently, which this type does
/// not do.
///
/// # Several channels
///
/// All channels are cut at the same place, chosen from their average, so the stereo image stays.
///
/// # Bad input
///
/// A NaN or an infinity in the input reaches the output for the grains that contain it, and no
/// longer. Nothing feeds back, so it cannot stick. In the search, a place that holds a NaN counts
/// as silent, and one that holds an infinity is not chosen.
///
/// # Algorithm
///
/// Grain `k` of the output is placed at `k N / 2`, for a grain of `N` frames, and weighted by a
/// periodic Hann window. Copies of that window `N / 2` apart add up to 1.
///
/// The grain is cut from the input at `k N / (2 stretch)`, moved by an offset `d` within the
/// tolerance. The offset chosen maximises the normalized cross-correlation
/// `sum t[n] x[c + d + n] / sqrt(sum x[c + d + n]^2)` with the template `t`: the `N` input frames
/// that followed the last grain's cut by `N / 2`, which is what the input did next.
///
/// The search tries `d = 0`, then `+1, -1, +2, ...`, and only a better score replaces the best. So
/// the nearest of equal matches wins, and at a stretch of 1 the input comes out as it was.
///
/// The method is Verhelst and Roelands 1993; see the [crate page](crate#algorithm).
///
/// # Memory and time
///
/// [`new`](Self::new) and cloning allocate. [`process`](Self::process),
/// [`retarget`](Self::retarget) and [`reset`](Self::reset) do not. The input ring holds `4 N + 2 T`
/// frames a channel, for a grain of `N` and a tolerance of `T`, enough for the whole range of
/// stretch.
///
/// The cost of a search is the same whatever the signal: see [`WsolaLayout`]. It scores 32 places
/// at a time, and the last 32 may repeat some, so it compares at most `31 N` pairs more than the
/// count given there.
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
    /// Creates a silent stretcher for `width` channels, at a stretch of 1.
    ///
    /// This allocates, so call it while setting up.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_wsola::{GrainLength, Wsola, WsolaLayout};
    /// use tutti_units::{Samples, StretchFactor};
    ///
    /// let layout = WsolaLayout::new(GrainLength::new(1_024).unwrap(), Samples::new(256)).unwrap();
    /// let stretcher = Wsola::<f32>::new(ChannelCount::STEREO, &layout);
    /// assert_eq!(stretcher.width(), ChannelCount::STEREO);
    /// assert_eq!(stretcher.stretch(), StretchFactor::UNITY);
    /// ```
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

    /// Returns the number of channels of the input and output blocks.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns the delay from input to output at a stretch of 1: the grain length plus the
    /// tolerance.
    ///
    /// A change of stretch moves where a sound comes out, but not this figure.
    ///
    /// # Panics
    ///
    /// Never: a layout's sizes are always within the range of a [`Latency`].
    ///
    /// # Examples
    ///
    /// A click comes out this many frames later:
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_wsola::{GrainLength, Wsola, WsolaLayout};
    /// use tutti_units::Samples;
    ///
    /// let layout = WsolaLayout::new(GrainLength::new(256).unwrap(), Samples::new(32)).unwrap();
    /// let mut stretcher = Wsola::<f64>::new(ChannelCount::MONO, &layout);
    /// let late = stretcher.latency().get().get();
    /// assert_eq!(late, 256 + 32);
    ///
    /// let mut input = [0.0; 1_024];
    /// input[100] = 1.0;
    /// let mut output = [0.0; 1_024];
    /// stretcher.process(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
    /// assert!((output[100 + late] - 1.0).abs() < 1e-12);
    /// ```
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::new(Samples::new(self.grain + self.tolerance))
            .expect("a grain is at most 16384 frames and the tolerance at most the grain")
    }

    /// Returns the stretch factor in use.
    #[must_use]
    pub fn stretch(&self) -> StretchFactor {
        self.stretch
    }

    /// Sets the stretch factor, from the next grain on.
    ///
    /// The stream is not restarted.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_wsola::{GrainLength, Wsola, WsolaLayout};
    /// use tutti_units::{Samples, StretchFactor};
    ///
    /// let layout = WsolaLayout::new(GrainLength::new(512).unwrap(), Samples::new(64)).unwrap();
    /// let mut stretcher = Wsola::<f32>::new(ChannelCount::MONO, &layout);
    /// let slower = StretchFactor::new(1.25).unwrap();
    /// stretcher.retarget(slower);
    /// assert_eq!(stretcher.stretch(), slower);
    /// ```
    pub fn retarget(&mut self, stretch: StretchFactor) {
        self.stretch = stretch;
    }

    /// Forgets all audio and starts the stream again, keeping the stretch factor.
    ///
    /// # Examples
    ///
    /// After a reset, silent input gives silent output:
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_wsola::{GrainLength, Wsola, WsolaLayout};
    /// use tutti_units::Samples;
    ///
    /// let layout = WsolaLayout::new(GrainLength::new(64).unwrap(), Samples::new(8)).unwrap();
    /// let mut stretcher = Wsola::<f64>::new(ChannelCount::MONO, &layout);
    /// let mut output = [0.0; 256];
    /// stretcher.process(Planes::mono(&[1.0; 256]), PlanesMut::mono(&mut output)).unwrap();
    ///
    /// stretcher.reset();
    /// stretcher.process(Planes::mono(&[0.0; 256]), PlanesMut::mono(&mut output)).unwrap();
    /// assert_eq!(output, [0.0; 256]);
    /// ```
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

    /// The offset within the tolerance, scanned as `0, +1, -1, +2, ...`, at which the candidate
    /// best continues the template.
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

    /// Stretches: reads from `input` and writes `output`.
    ///
    /// It returns two counts. [`consumed`](StreamCounts::consumed) is how many input frames were
    /// taken: drop that many from the front of your input, and give the rest again next time.
    /// [`produced`](StreamCounts::produced) is how many output frames were written.
    ///
    /// Input is taken only as it is needed. At a stretch `s`, that is on average `1 / s` frames for
    /// each frame of output.
    ///
    /// If there is not enough input to fill `output`, the rest of `output` is set to silence and
    /// `produced` says where it begins. The last grains wait for more input.
    ///
    /// While the stretch does not change, the output is the same however the stream is cut into
    /// calls.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] or [`BlockMismatch::Output`] if `input` or `output` does
    /// not have [`width`](Self::width) channels. Nothing is processed then.
    ///
    /// # Examples
    ///
    /// With too little input, only part of the output is written:
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_wsola::{GrainLength, Wsola, WsolaLayout};
    /// use tutti_units::Samples;
    ///
    /// let layout = WsolaLayout::new(GrainLength::new(256).unwrap(), Samples::new(32)).unwrap();
    /// let mut stretcher = Wsola::<f64>::new(ChannelCount::MONO, &layout);
    /// let mut output = [1.0; 2_048];
    /// let counts = stretcher.process(Planes::mono(&[0.5; 512]), PlanesMut::mono(&mut output)).unwrap();
    /// assert_eq!(counts.consumed.get(), 512);
    /// assert!(counts.produced.get() < 2_048);
    /// assert_eq!(output[2_047], 0.0);
    /// ```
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
