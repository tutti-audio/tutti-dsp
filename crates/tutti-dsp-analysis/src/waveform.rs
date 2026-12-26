use alloc::vec::Vec;

use core::num::NonZeroUsize;

use tutti_units::{Real, Samples};

/// The sums kept side by side, so that the compiler runs them together.
const LANES: usize = 8;

/// The lowest sample, highest sample and level of one block of a [`Waveform`].
///
/// All three are finite.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WaveformBlock {
    /// The lowest sample.
    pub min: f32,
    /// The highest sample.
    pub max: f32,
    /// The RMS (root mean square) level: how strong the block is on average, `sqrt(sum(x^2) / n)`.
    pub rms: f32,
}

impl WaveformBlock {
    /// Combines the blocks of several channels, to draw them in one row.
    ///
    /// It is not the block of the channels mixed: a signal and its inverse would mix to silence,
    /// and this shows both. Each block counts alike, so all must cover the same number of samples.
    /// With no blocks the result is silent.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_analysis::WaveformBlock;
    ///
    /// let left = WaveformBlock { min: -0.5, max: 0.5, rms: 0.5 };
    /// let right = WaveformBlock { min: -1.0, max: 0.25, rms: 0.5 };
    /// let both = WaveformBlock::union(&[left, right]);
    /// assert_eq!((both.min, both.max, both.rms), (-1.0, 0.5, 0.5));
    /// ```
    #[must_use]
    pub fn union(blocks: &[Self]) -> Self {
        if blocks.is_empty() {
            return Self::default();
        }
        let mut sums = Sums::default();
        for &block in blocks {
            sums.add_block(block, 1);
        }
        sums.block()
    }
}

/// The outline of a recording, for drawing it on screen.
///
/// Drawing a long recording from its samples would read all of them each time. A `Waveform` keeps
/// the lowest sample, the highest and the level of each block of equal length, which is enough to
/// draw it.
///
/// Make one with [`Waveform::new`], or with a [`WaveformBuilder`] as audio arrives.
/// [`zoomed_out`](Self::zoomed_out) makes a coarser one without the samples, so an app keeps a few
/// and draws from the nearest to its zoom.
///
/// A `Waveform` is of one channel. It allocates, so make it off the audio thread.
///
/// A sample that is NaN or infinite counts as zero, and one beyond the range of `f32` as the
/// largest `f32`.
///
/// # Examples
///
/// Six samples in blocks of four:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_analysis::Waveform;
///
/// let samples = [0.0f32, 0.5, -0.25, 0.0, 1.0, 1.0];
/// let waveform = Waveform::new(&samples, NonZeroUsize::new(4).unwrap());
/// let blocks = waveform.blocks();
/// // The last block has the two samples that were left.
/// assert_eq!(blocks.len(), 2);
/// assert_eq!((blocks[0].min, blocks[0].max), (-0.25, 0.5));
/// assert_eq!((blocks[1].min, blocks[1].max, blocks[1].rms), (1.0, 1.0, 1.0));
/// ```
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(try_from = "Stored")
)]
pub struct Waveform {
    samples_per_block: NonZeroUsize,
    len: Samples,
    blocks: Vec<WaveformBlock>,
}

impl Waveform {
    /// Measures the samples of one channel in blocks of `samples_per_block`.
    ///
    /// The last block holds the samples left over. See [`Waveform`](Self#examples) for an example.
    #[must_use]
    pub fn new<F: Real>(samples: &[F], samples_per_block: NonZeroUsize) -> Self {
        let mut builder = WaveformBuilder::new(samples_per_block);
        builder.push(samples);
        builder.finish()
    }

    /// Returns the blocks in order: block `i` begins at sample `i * samples_per_block`.
    #[must_use]
    pub fn blocks(&self) -> &[WaveformBlock] {
        &self.blocks
    }

    /// Returns the length of every block but the last, which may be shorter.
    #[must_use]
    pub fn samples_per_block(&self) -> NonZeroUsize {
        self.samples_per_block
    }

    /// Returns the number of samples that were measured.
    #[must_use]
    pub fn len(&self) -> Samples {
        self.len
    }

    /// Returns `true` if no samples were measured.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Returns a waveform with every `factor` blocks made into one.
    ///
    /// Its lowest and highest samples are exact, and its levels match to within the rounding of
    /// `f32`.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_analysis::Waveform;
    ///
    /// let samples = [0.0f32, 0.5, -0.25, 0.0, 1.0, 1.0];
    /// let two = NonZeroUsize::new(2).unwrap();
    /// let four = Waveform::new(&samples, two).zoomed_out(two);
    /// assert_eq!(four.samples_per_block().get(), 4);
    /// assert_eq!((four.blocks()[0].min, four.blocks()[0].max), (-0.25, 0.5));
    /// ```
    #[must_use]
    pub fn zoomed_out(&self, factor: NonZeroUsize) -> Self {
        let len = self.len.get();
        let step = self.samples_per_block.get();
        let mut start = 0;
        let merge = |blocks: &[WaveformBlock]| {
            let mut sums = Sums::default();
            for &block in blocks {
                // The last block may be shorter, and counts for less.
                sums.add_block(block, step.min(len - start));
                start += step.min(len - start);
            }
            sums.block()
        };
        Self {
            samples_per_block: self.samples_per_block.saturating_mul(factor),
            len: self.len,
            blocks: self.blocks.chunks(factor.get()).map(merge).collect(),
        }
    }
}

/// Makes a [`Waveform`] from audio that arrives in pieces, as from a file or a recording.
///
/// The pieces may have any length: the result is the same, to the bit, as from all samples at once.
///
/// # Examples
///
/// Drawing while recording, from the blocks that are already full:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_analysis::{Waveform, WaveformBuilder};
///
/// let samples = [0.0f32, 0.5, -0.25, 0.0, 1.0, 1.0];
/// let four = NonZeroUsize::new(4).unwrap();
/// let mut builder = WaveformBuilder::new(four);
/// builder.push(&samples[..3]);
/// assert!(builder.blocks().is_empty());
/// builder.push(&samples[3..]);
/// assert_eq!(builder.blocks().len(), 1);
/// assert_eq!(builder.finish(), Waveform::new(&samples, four));
/// ```
#[derive(Clone, Debug)]
pub struct WaveformBuilder {
    samples_per_block: NonZeroUsize,
    blocks: Vec<WaveformBlock>,
    /// The block that is not full yet.
    open: Sums,
}

impl WaveformBuilder {
    /// Creates a builder that has measured nothing.
    ///
    /// See [`WaveformBuilder`](Self#examples) for an example.
    #[must_use]
    pub fn new(samples_per_block: NonZeroUsize) -> Self {
        Self {
            samples_per_block,
            blocks: Vec::new(),
            open: Sums::default(),
        }
    }

    /// Measures the next samples of the channel.
    ///
    /// See [`WaveformBuilder`](Self#examples) for an example.
    pub fn push<F: Real>(&mut self, mut samples: &[F]) {
        let full = self.samples_per_block.get();
        while !samples.is_empty() {
            let (now, later) = samples.split_at(samples.len().min(full - self.open.count));
            self.open.add(now);
            samples = later;
            if self.open.count == full {
                self.blocks.push(self.open.block());
                self.open = Sums::default();
            }
        }
    }

    /// Returns the blocks that are full. A block once returned does not change.
    #[must_use]
    pub fn blocks(&self) -> &[WaveformBlock] {
        &self.blocks
    }

    /// Returns the waveform of all samples, the last block holding those left over.
    ///
    /// See [`WaveformBuilder`](Self#examples) for an example.
    #[must_use]
    pub fn finish(mut self) -> Waveform {
        let len = self
            .blocks
            .len()
            .saturating_mul(self.samples_per_block.get());
        let len = len.saturating_add(self.open.count);
        if self.open.count > 0 {
            self.blocks.push(self.open.block());
        }
        Waveform {
            samples_per_block: self.samples_per_block,
            len: Samples::new(len),
            blocks: self.blocks,
        }
    }
}

/// A block being measured. Sample `i` of the block goes into lane `i % LANES`, however the samples
/// are cut into pieces, so the sums round alike.
#[derive(Clone, Copy, Debug)]
struct Sums {
    min: [f64; LANES],
    max: [f64; LANES],
    squares: [f64; LANES],
    count: usize,
}

impl Default for Sums {
    fn default() -> Self {
        Self {
            min: [f64::INFINITY; LANES],
            max: [f64::NEG_INFINITY; LANES],
            squares: [0.0; LANES],
            count: 0,
        }
    }
}

impl Sums {
    fn add<F: Real>(&mut self, samples: &[F]) {
        let to_lane_zero = (LANES - self.count % LANES) % LANES;
        let (head, rest) = samples.split_at(to_lane_zero.min(samples.len()));
        for &sample in head {
            self.add_to_lane(self.count % LANES, sample.into());
            self.count += 1;
        }
        let (groups, tail) = rest.as_chunks::<LANES>();
        for group in groups {
            for (lane, &sample) in group.iter().enumerate() {
                self.add_to_lane(lane, sample.into());
            }
        }
        for (lane, &sample) in tail.iter().enumerate() {
            self.add_to_lane(lane, sample.into());
        }
        self.count += rest.len();
    }

    #[inline(always)]
    fn add_to_lane(&mut self, lane: usize, sample: f64) {
        let largest = f64::from(f32::MAX);
        let sample = if sample.is_finite() { sample } else { 0.0 };
        let sample = sample.clamp(-largest, largest);
        self.min[lane] = if sample < self.min[lane] {
            sample
        } else {
            self.min[lane]
        };
        self.max[lane] = if sample > self.max[lane] {
            sample
        } else {
            self.max[lane]
        };
        self.squares[lane] += sample * sample;
    }

    /// Adds a block of `count` samples that was measured before.
    fn add_block(&mut self, block: WaveformBlock, count: usize) {
        self.min[0] = self.min[0].min(block.min.into());
        self.max[0] = self.max[0].max(block.max.into());
        let rms = f64::from(block.rms);
        self.squares[0] += rms * rms * count as f64;
        self.count += count;
    }

    /// The block of the samples added, of which there is at least one.
    fn block(&self) -> WaveformBlock {
        let mean = self.squares.iter().sum::<f64>() / self.count as f64;
        WaveformBlock {
            min: self.min.iter().copied().fold(f64::INFINITY, f64::min) as f32,
            max: self.max.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32,
            rms: Real::sqrt(mean) as f32,
        }
    }
}

/// A stored [`Waveform`] before it is checked.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(rename = "Waveform")]
struct Stored {
    samples_per_block: NonZeroUsize,
    len: Samples,
    blocks: Vec<WaveformBlock>,
}

#[cfg(feature = "serde")]
impl TryFrom<Stored> for Waveform {
    type Error = &'static str;

    fn try_from(stored: Stored) -> Result<Self, Self::Error> {
        let Stored {
            samples_per_block,
            len,
            blocks,
        } = stored;
        if blocks.len() != len.get().div_ceil(samples_per_block.get()) {
            return Err("the number of blocks is not that of the samples");
        }
        let is_block = |block: &WaveformBlock| {
            let finite = [block.min, block.max, block.rms]
                .iter()
                .all(|x| x.is_finite());
            finite && block.min <= block.max && block.rms >= 0.0
        };
        if !blocks.iter().all(is_block) {
            return Err("a block has no valid extent or level");
        }
        Ok(Self {
            samples_per_block,
            len,
            blocks,
        })
    }
}

#[cfg(test)]
mod tests;
