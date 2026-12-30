use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut, StreamCounts};
use tutti_dsp_stft::{ColaGeometry, FftFloat, Stft};
use tutti_spectrum::{Bin, Complex, GridViewMut};
use tutti_units::{Db, Latency, Samples, Tail};

use super::{
    HpssConfig, KernelLength, MaskRule, SORTED_ROWS, mask_pair, median_across_frame, median_of,
    median_of_rows, residual_share,
};

/// Which part of the signal an [`Hpss`] writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Part {
    /// What is steady over time, such as long notes.
    Harmonic,
    /// What is broad in frequency, such as drum hits.
    Percussive,
    /// What belongs to neither under a binary rule with a margin above 1. Silence under any other
    /// rule.
    Residual,
    /// Both of the first two, for the cost of one analysis.
    ///
    /// The output has twice the input's channels: harmonic on the first half, percussive on the
    /// second.
    HarmonicAndPercussive,
}

/// Splits a stream into its harmonic and percussive parts.
///
/// # Examples
///
/// Both parts at once. With a soft rule they add up to the input, delayed:
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spectral_mask::{Hpss, HpssConfig, Part};
/// use tutti_dsp_stft::{ColaGeometry, HopSize, StftGeometry, WindowLength};
/// use tutti_units::{SampleRate, Samples};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(512)).unwrap(),
///     HopSize::new(Samples::new(128)).unwrap(),
/// );
/// let mut hpss = Hpss::<f64>::new(
///     ChannelCount::MONO,
///     ColaGeometry::try_from(geometry)?,
///     HpssConfig::default(),
///     Part::HarmonicAndPercussive,
/// );
/// // One window, plus 8 frames of look-ahead for the 17-frame median.
/// let latency = hpss.latency().get().get();
/// assert_eq!(latency, 512 + 8 * 128);
///
/// let input: Vec<f64> = (0..4_096).map(|n| (n as f64 * 0.1).sin()).collect();
/// let mut output = vec![0.0; 2 * 4_096];
/// hpss.process(Planes::mono(&input), PlanesMut::new(&mut output, ChannelCount::STEREO)?)?;
///
/// let (harmonic, percussive) = output.split_at(4_096);
/// for n in latency..4_096 {
///     assert!((harmonic[n] + percussive[n] - input[n - latency]).abs() < 1e-9);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Why is it later than the other processors?
///
/// A median along time needs frames on both sides of the one it masks. So the output is one window
/// plus `longest_time.half()` hops late. All channels share one mask, made from the sum of their
/// sizes, so a stereo image survives.
///
/// # Can the time window change while running?
///
/// Yes. [`set_time`](Self::set_time) takes any window up to [`longest_time`](Self::longest_time),
/// fixed by [`with_longest_time`](Self::with_longest_time). The latency stays that of the longest,
/// so it is stated once. The new mask starts at the next frame and fades in over the overlap. After
/// one [window](tutti_dsp_stft::StftGeometry::length) past the frames already made, the output is
/// bit for bit that of a processor built with the new window.
///
/// A short window on a long limit still pays the long latency.
///
/// # Bad input
///
/// A NaN or infinity reaches the output only for the frames that contain it. The stored frames are
/// then cleared, so nothing sticks.
///
/// # Allocation
///
/// [`new`](Self::new) and [`with_longest_time`](Self::with_longest_time) allocate. Nothing after
/// that does.
///
/// # Background
///
/// Over a whole signal, with silence assumed before and after, the result is that of
/// [`hpss_masks`](super::hpss_masks) with a median window that is never cut short.
#[derive(Clone)]
pub struct Hpss<F: Float + FftFloat> {
    stft: Stft<F>,
    state: State<F>,
}

impl<F: Float + FftFloat> fmt::Debug for Hpss<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Hpss")
            .field("stft", &self.stft)
            .field("config", &self.state.config)
            .field("part", &self.state.part)
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat> Hpss<F> {
    /// Creates a processor of `width` channels that writes `part`.
    ///
    /// # Panics
    ///
    /// Panics if `part` is [`Part::HarmonicAndPercussive`] and twice `width` is more than a
    /// [`ChannelCount`] holds.
    ///
    /// See [`Hpss`] for an example.
    #[must_use]
    pub fn new(
        width: ChannelCount,
        geometry: ColaGeometry,
        config: HpssConfig,
        part: Part,
    ) -> Self {
        let bins = geometry.geometry().bins().get();
        let outputs = match part {
            Part::Harmonic | Part::Percussive | Part::Residual => width,
            Part::HarmonicAndPercussive => ChannelCount::try_from(2 * width.count())
                .expect("twice the width is a channel count"),
        };
        Self {
            stft: Stft::with_outputs(width, outputs, geometry),
            state: State::new(width.count(), bins, config, part, config.time),
        }
    }

    /// Makes room for time windows up to `longest`, and sets the latency for it.
    ///
    /// A `longest` shorter than the current window counts as the current one. It allocates and
    /// restarts the stream, so call it while building.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_spectral_mask::{Hpss, HpssConfig, KernelLength, Part};
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, StftGeometry, WindowLength};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::HZ_48000,
    ///     WindowLength::new(Samples::new(512)).unwrap(),
    ///     HopSize::new(Samples::new(128)).unwrap(),
    /// );
    /// let mut hpss = Hpss::<f32>::new(
    ///     ChannelCount::MONO,
    ///     ColaGeometry::try_from(geometry).unwrap(),
    ///     HpssConfig::default(),
    ///     Part::Harmonic,
    /// )
    /// .with_longest_time(KernelLength::new(33).unwrap());
    /// let latency = hpss.latency();
    /// assert_eq!(latency.get(), Samples::new(512 + 16 * 128));
    /// hpss.set_time(KernelLength::new(5).unwrap());
    /// assert_eq!(hpss.latency(), latency);
    /// ```
    #[must_use]
    pub fn with_longest_time(mut self, longest: KernelLength) -> Self {
        let longest = longest.max(self.state.config.time);
        self.state = State::new(
            self.state.channels,
            self.state.bins,
            self.state.config,
            self.state.part,
            longest,
        );
        self.stft.restart();
        self
    }

    /// Returns the longest time window allowed, which sets the [`latency`](Self::latency).
    #[must_use]
    pub fn longest_time(&self) -> KernelLength {
        self.state.longest
    }

    /// Changes the time window from the next frame on, up to [`longest_time`](Self::longest_time).
    ///
    /// The latency stays. It allocates nothing.
    ///
    /// See [`with_longest_time`](Self::with_longest_time) for an example.
    pub fn set_time(&mut self, length: KernelLength) {
        self.state.config.time = length.min(self.state.longest);
    }

    /// Returns the number of input channels, which is also the channels of each part written.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.stft.width()
    }

    /// Returns the number of output channels.
    ///
    /// It is [`width`](Self::width), or twice it for [`Part::HarmonicAndPercussive`].
    #[must_use]
    pub fn output_width(&self) -> ChannelCount {
        self.stft.output_width()
    }

    /// Returns the settings in use.
    #[must_use]
    pub fn config(&self) -> HpssConfig {
        self.state.config
    }

    /// Changes the mask rule from the next frame on. It allocates nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_spectral_mask::{Hpss, HpssConfig, KernelLength, Margin, MaskRule, Part};
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, StftGeometry, WindowLength};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::HZ_48000,
    ///     WindowLength::new(Samples::new(512)).unwrap(),
    ///     HopSize::new(Samples::new(128)).unwrap(),
    /// );
    /// let mut hpss = Hpss::<f32>::new(
    ///     ChannelCount::MONO,
    ///     ColaGeometry::try_from(geometry)?,
    ///     HpssConfig::default(),
    ///     Part::Residual,
    /// );
    /// hpss.set_rule(MaskRule::Binary(Margin::new(2.0).unwrap()));
    /// hpss.set_frequency(KernelLength::new(31).unwrap());
    /// assert_eq!(hpss.config().rule, MaskRule::Binary(Margin::new(2.0).unwrap()));
    /// assert_eq!(hpss.config().frequency.get(), 31);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn set_rule(&mut self, rule: MaskRule) {
        self.state.config.rule = rule;
    }

    /// Changes the frequency window from the next frame on. It allocates nothing.
    ///
    /// See [`set_rule`](Self::set_rule) for an example.
    pub fn set_frequency(&mut self, length: KernelLength) {
        self.state.config.frequency = length;
    }

    /// Returns the part being written.
    #[must_use]
    pub fn part(&self) -> Part {
        self.state.part
    }

    /// Returns the delay from input to output: one window plus `longest_time.half()` hops.
    ///
    /// No setter changes it.
    ///
    /// # Panics
    ///
    /// Panics if that is longer than `u32::MAX` samples, far past what an FFT can allocate.
    #[must_use]
    pub fn latency(&self) -> Latency {
        let hop = self.stft.geometry().hop().get();
        let lookahead = self.state.longest.half() * hop;
        Latency::new(Samples::new(self.stft.latency().get().get() + lookahead))
            .expect("a window and the median's lookahead are far under 2^32 frames, as the transform's memory holds them")
    }

    /// Returns how long output can continue after the delayed input ends: a window less one frame.
    ///
    /// The medians only choose the mask of the frame written, so they add no length. A mask that
    /// differs between bins spreads a frame's sound over its window, which the figure covers.
    ///
    /// The sound ends in exact silence, so `floor` makes no difference.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        self.stft.tail()
    }

    /// Forgets all that was heard, keeping the settings and the place in time.
    ///
    /// The windows go on falling on the input samples they would have fallen on, so what follows
    /// comes out as from one that had heard silence long enough for everything before to end. It
    /// is for a stream that goes on. After a finish or a discard, use
    /// [`restart`](Self::restart).
    pub fn reset(&mut self) {
        self.stft.reset();
        self.state.reset();
    }

    /// Starts a new stream, as one just built with these settings: the first window starts at
    /// the next sample.
    pub fn restart(&mut self) {
        self.stft.restart();
        self.state.reset();
    }

    /// Returns how many more input frames the next `output` frames take. It allocates nothing.
    ///
    /// See [`Stft::input_needed`](tutti_dsp_stft::Stft::input_needed) for an example.
    #[must_use]
    pub fn input_needed(&self, output: Samples) -> Samples {
        self.stft.input_needed(output)
    }

    /// Fills `output` with the chosen part of `input`, as far as the input reaches.
    ///
    /// Extra input is kept, up to about three windows. [`consumed`](StreamCounts::consumed) says
    /// how many frames to drop from the front of your input. If the input runs short, the rest of
    /// `output` is silence and [`produced`](StreamCounts::produced) says where it begins. To get
    /// the last frames of a signal, call [`finish`](Self::finish). It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] when `input` does not have [`width`](Self::width) channels,
    /// or [`BlockMismatch::Output`] when `output` does not have
    /// [`output_width`](Self::output_width). Nothing is processed then.
    ///
    /// See [`Hpss`] for an example.
    pub fn process(
        &mut self,
        input: Planes<'_, F>,
        output: PlanesMut<'_, F>,
    ) -> Result<StreamCounts, BlockMismatch> {
        let state = &mut self.state;
        self.stft
            .process(input, output, |_, spectra| state.step(spectra))
    }

    /// Runs the stream on by `output` frames without producing them.
    ///
    /// Each frame is still stored, so the medians are in step afterwards. The counts are those
    /// [`process`](Self::process) would return. The next window of output is missing the skipped
    /// frames' share of the overlap. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] when `input` does not have [`width`](Self::width) channels.
    /// Nothing is processed then.
    ///
    /// See [`Stft::discard`](tutti_dsp_stft::Stft::discard) for an example.
    pub fn discard(
        &mut self,
        input: Planes<'_, F>,
        output: Samples,
    ) -> Result<StreamCounts, BlockMismatch> {
        let state = &mut self.state;
        self.stft.discard(input, output, |_, mut spectra| {
            state.push(spectra.as_mut_slice());
        })
    }

    /// Returns how many frames [`finish`](Self::finish) would give now.
    ///
    /// It covers the window and the median's look-ahead. After `n` input frames since the start or
    /// a [`reset`](Self::reset), it is `window + hop - n % hop + longest_time.half() * hop`.
    #[must_use]
    pub fn finish_len(&self) -> Samples {
        let hop = self.stft.geometry().hop().get();
        Samples::new(self.stft.finish_len().get() + self.state.longest.half() * hop)
    }

    /// Writes the end of the stream, by feeding silence.
    ///
    /// The stored frames go through the medians with silence after them. Call it after the last
    /// input frame has been taken, with `output` at least [`finish_len`](Self::finish_len) long. It
    /// returns the frames written, the same as if that much silence were fed, and the rest of
    /// `output` is silence. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] when `output` does not have
    /// [`output_width`](Self::output_width) channels. Nothing is processed then.
    ///
    /// See [`Stft::finish`](tutti_dsp_stft::Stft::finish) for an example.
    pub fn finish(&mut self, mut output: PlanesMut<'_, F>) -> Result<Samples, BlockMismatch> {
        let wanted = self.finish_len().get().min(output.frames().get());
        let state = &mut self.state;
        let mut done = 0;
        // Each call feeds the transform a window of silence; the lookahead may need more than one.
        while done < wanted {
            let written = self
                .stft
                .finish(output.slice_mut(done..wanted), |_, spectra| {
                    state.step(spectra);
                })?
                .get();
            if written == 0 {
                break;
            }
            done += written;
        }
        output.slice_mut(done..).silence();
        Ok(Samples::new(done))
    }
}

/// The history and the scratch of the separation: everything but the transform.
#[derive(Clone)]
struct State<F> {
    config: HpssConfig,
    part: Part,
    channels: usize,
    bins: usize,
    /// The longest window along time, which the ring holds.
    longest: KernelLength,
    /// The ring of the last `longest.get()` frames' magnitudes, `bins` each.
    magnitudes: Vec<F>,
    /// The same frames' spectra, `channels * bins` each.
    spectra: Vec<Complex<F>>,
    /// The slot the next frame goes to.
    head: usize,
    /// The rows of magnitudes in a row that are all zero.
    quiet: usize,
    /// The percussive-enhanced magnitudes of the centre frame.
    percussive: Vec<F>,
    /// The harmonic-enhanced magnitudes of the centre frame.
    harmonic: Vec<F>,
    /// The window of a median.
    scratch: Vec<F>,
}

impl<F: Float + FftFloat> State<F> {
    fn new(
        channels: usize,
        bins: usize,
        config: HpssConfig,
        part: Part,
        longest: KernelLength,
    ) -> Self {
        let frames = longest.get();
        let zero = Complex::new(F::ZERO, F::ZERO);
        Self {
            config,
            part,
            channels,
            bins,
            longest,
            magnitudes: vec![F::ZERO; frames * bins],
            spectra: vec![zero; frames * channels * bins],
            head: 0,
            quiet: frames,
            percussive: vec![F::ZERO; bins],
            harmonic: vec![F::ZERO; bins],
            // A median reads at most every frame of the ring, or every bin of a frame, whatever
            // the window along frequency is changed to.
            scratch: vec![F::ZERO; frames.max(bins)],
        }
    }

    /// Silence in every frame of the ring.
    fn reset(&mut self) {
        self.magnitudes.fill(F::ZERO);
        self.spectra.fill(Complex::new(F::ZERO, F::ZERO));
        self.head = 0;
        self.quiet = self.longest.get();
    }

    /// One analysis frame: store it, and put the masked centre frame in its place.
    fn step(&mut self, mut spectra: GridViewMut<'_, Complex<F>, Bin>) {
        if self.push(spectra.as_mut_slice()) {
            self.mask(spectra);
        } else if self.part == Part::HarmonicAndPercussive {
            // A frame that is passed on goes to both parts, as two processors would pass it.
            let inputs = self.channels * self.bins;
            spectra.as_mut_slice().copy_within(..inputs, inputs);
        }
    }

    /// Stores one analysis frame in the ring, and whether it was stored: a frame with a non-finite
    /// value is not, and clears the ring, so it passes on as it is and nothing after it leans on
    /// it. `rows` starts with the input's channels; rows past them are not read.
    fn push(&mut self, rows: &[Complex<F>]) -> bool {
        let spectra = &rows[..self.channels * self.bins];
        let finite = spectra.iter().all(|c| c.re.is_finite() && c.im.is_finite());
        if !finite {
            self.reset();
            return false;
        }
        let (frames, bins, channels) = (self.longest.get(), self.bins, self.channels);
        let slot = self.head;
        self.head = (slot + 1) % frames;
        let stored = &mut self.spectra[slot * channels * bins..][..channels * bins];
        stored.copy_from_slice(spectra);
        let magnitudes = &mut self.magnitudes[slot * bins..][..bins];
        for (bin, magnitude) in magnitudes.iter_mut().enumerate() {
            let sum: f64 = (0..channels)
                .map(|c| {
                    let value = stored[c * bins + bin];
                    tutti_spectrum::magnitude(value)
                })
                .sum();
            *magnitude = F::from_design(sum);
        }
        self.quiet = if magnitudes.iter().all(|&m| m == F::ZERO) {
            self.quiet.saturating_add(1)
        } else {
            0
        };
        true
    }

    /// Replaces the frame just stored by the masked centre frame of the ring.
    fn mask(&mut self, mut spectra: GridViewMut<'_, Complex<F>, Bin>) {
        let (frames, bins, channels) = (self.longest.get(), self.bins, self.channels);
        // The frame `half` hops before the newest is the middle of the ring: the oldest is at
        // `head`.
        let centre = (self.head + self.longest.half()) % frames;
        // The first slot of the window along time, the centre in its middle.
        let time = self.config.time;
        let first = (centre + frames - time.half()) % frames;
        median_across_frame(
            &self.magnitudes[centre * bins..][..bins],
            self.config.frequency,
            &mut self.scratch,
            &mut self.percussive,
        );
        let magnitudes = &self.magnitudes;
        if time.get() <= SORTED_ROWS {
            let frame = |i: usize| &magnitudes[(first + i) % frames * bins..][..bins];
            median_of_rows(time.get(), frame, &mut self.harmonic);
        } else {
            let window = &mut self.scratch[..time.get()];
            for (bin, harmonic) in self.harmonic.iter_mut().enumerate() {
                for (i, slot) in window.iter_mut().enumerate() {
                    *slot = magnitudes[(first + i) % frames * bins + bin];
                }
                *harmonic = median_of(window);
            }
        }
        let centre_spectra = &self.spectra[centre * channels * bins..][..channels * bins];
        for bin in 0..bins {
            let harmonic: f64 = self.harmonic[bin].into();
            let (h, p) = mask_pair(harmonic, self.percussive[bin].into(), self.config.rule);
            // The gain of the first `channels` rows, and of the rows after them when both
            // parts are written.
            let (gain, second) = match self.part {
                Part::Harmonic => (h, None),
                Part::Percussive => (p, None),
                Part::Residual => (residual_share(h, p), None),
                Part::HarmonicAndPercussive => (h, Some(p)),
            };
            let rows = spectra.as_mut_slice();
            for (first_row, gain) in [(0, Some(gain)), (channels, second)] {
                let Some(gain) = gain else { continue };
                let gain = F::from_design(gain);
                for c in 0..channels {
                    let value = centre_spectra[c * bins + bin];
                    rows[(first_row + c) * bins + bin] =
                        Complex::new(value.re * gain, value.im * gain);
                }
            }
        }
    }
}

impl<F: Float + FftFloat> StatefulProcessor for Hpss<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        false
    }

    fn jump_to_target(&mut self) {}

    fn is_at_rest(&self) -> bool {
        let geometry = self.stft.geometry();
        // Past a history of silent rows, a window more lets the last masked frame out.
        let window = geometry.length().get().div_ceil(geometry.hop().get());
        self.stft.is_at_rest() && self.state.quiet >= self.state.longest.get() + window
    }

    fn advance(&mut self, frames: Samples) {
        self.stft.advance(frames);
        // The count of silent frames did not go on with the skipped ones. Once, at the first of
        // them, the frames kept for the medians are emptied and the count is put where silence
        // takes it.
        if frames != Samples::ZERO && !StatefulProcessor::is_at_rest(self) {
            self.state.reset();
            let geometry = self.stft.geometry();
            let window = geometry.length().get().div_ceil(geometry.hop().get());
            self.state.quiet = self.state.longest.get() + window;
        }
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
