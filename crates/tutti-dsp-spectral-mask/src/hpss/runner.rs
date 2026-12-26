use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut, StreamCounts};
use tutti_dsp_stft::{ColaGeometry, FftFloat, Stft};
use tutti_spectrum::{Bin, Complex, GridViewMut};
use tutti_units::{Latency, Samples, Tail};

use super::{
    HpssConfig, KernelLength, MaskRule, SORTED_ROWS, mask_pair, median_across_frame, median_of,
    median_of_rows, residual_share,
};

/// Which part of the signal the processor writes: one part, on the channels of the input, or the
/// harmonic and the percussive side by side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Part {
    /// The harmonic part: what is steady along time.
    Harmonic,
    /// The percussive part: what is broad along frequency.
    Percussive,
    /// What a binary rule with a margin above 1 assigns to neither; silence under any other rule.
    Residual,
    /// Both of the first two, from one analysis and one pass of the medians: the output has twice
    /// the channels of the input, the harmonic part on the first half and the percussive part on
    /// the second.
    HarmonicAndPercussive,
}

/// The harmonic/percussive separation of a stream, written as one [`Part`] of it.
///
/// It runs in the hook of an [`Stft`], as [`PhaseVocoder`](tutti_dsp_stft::PhaseVocoder) does.
/// Each frame's magnitude (the sum over the channels, so one mask serves them all and a stereo
/// image survives) goes into a ring of [`longest_time`](Self::longest_time) frames. The median
/// along time runs over the [`HpssConfig::time`] frames of that ring centred on the frame
/// `longest_time.half()` hops back, because the centre of a median needs the frames after it; the
/// median along frequency runs over the centre frame's bins; the
/// masks of [`HpssConfig::rule`] scale the centre frame's complex spectrum, and that goes to the
/// synthesis. A run of the processor over the whole of a signal, with the first and last
/// `time.half()` frames taken as silence, is the separation [`hpss_masks`](super::hpss_masks)
/// makes with a median window that is never cut short.
///
/// The output is the input `latency` frames late: the transform's window, and the median's
/// lookahead of `longest_time.half()` hops.
///
/// **Changing the time window.** [`set_time`](Self::set_time) changes the window of the median
/// along time on a live processor, up to the [`longest_time`](Self::longest_time) fixed at
/// construction ([`with_longest_time`](Self::with_longest_time); the window it is built with,
/// unless a longer one is asked for). The centre frame and so the latency stay where they are,
/// whatever the window: a node is told the latency once. The change is the mask's alone and takes
/// effect at the next analysis frame, so the overlap-add fades from the old window's frames to
/// the new one's by the synthesis window: within one [window](tutti_dsp_stft::StftGeometry::length) of output
/// after the frames already made, the output is, bit for bit, that of a processor which had the
/// new window all along.
/// A short window on a long ring costs the ring's latency; a processor that will never change it
/// keeps the ring as long as its window. Harmonic plus percussive (under a soft rule) is the input, so
/// the two halves of [`Part::HarmonicAndPercussive`], or two processors on one geometry, one for
/// each part, sum to the delayed input.
///
/// Built on the control side: the rings and the scratch are sized there and nothing after
/// allocates.
///
/// A non-finite input sample reaches the output for the frames whose windows hold it, and the
/// ring of past frames is cleared after the frame that read it: nothing latches and no reset is
/// needed.
///
/// # Examples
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
/// let mut hpss = Hpss::<f32>::new(
///     ChannelCount::MONO,
///     ColaGeometry::try_from(geometry).unwrap(),
///     HpssConfig::default(),
///     Part::Percussive,
/// );
/// let input = vec![0.0f32; 4_096];
/// let mut output = vec![0.0f32; 4_096];
/// let counts = hpss.process(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// assert_eq!(counts.produced.get(), 4_096);
/// ```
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
    /// A processor of `width` channels on `geometry` that writes `part` of the signal.
    ///
    /// # Panics
    ///
    /// If `part` is [`Part::HarmonicAndPercussive`] and twice `width` is past what a
    /// [`ChannelCount`] holds.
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

    /// The processor with room for a window along time of up to `longest` frames, for
    /// [`set_time`](Self::set_time): its latency is that of `longest`, whatever window is in force.
    /// A `longest` shorter than the window in force is that window. Allocates, and the stream
    /// starts again: call it when building.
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
        self.stft.reset();
        self
    }

    /// The longest window along time [`set_time`](Self::set_time) takes, which sets the
    /// [`latency`](Self::latency).
    #[must_use]
    pub fn longest_time(&self) -> KernelLength {
        self.state.longest
    }

    /// Takes `length` as the window of the median along time from the next analysis frame on, or
    /// the [`longest_time`](Self::longest_time) if it is longer. The ring of past frames and the
    /// latency stay. Allocates nothing.
    pub fn set_time(&mut self, length: KernelLength) {
        self.state.config.time = length.min(self.state.longest);
    }

    /// The channels of every block the processor takes, and of every part it writes.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.stft.width()
    }

    /// The channels of every block the processor writes: [`width`](Self::width), or twice it for
    /// [`Part::HarmonicAndPercussive`].
    #[must_use]
    pub fn output_width(&self) -> ChannelCount {
        self.stft.output_width()
    }

    /// The settings in force: those the processor was built with, as
    /// [`set_rule`](Self::set_rule), [`set_frequency`](Self::set_frequency) and
    /// [`set_time`](Self::set_time) have changed them.
    #[must_use]
    pub fn config(&self) -> HpssConfig {
        self.state.config
    }

    /// Takes `rule` as the mask rule from the next analysis frame on. The ring of past frames
    /// stays. Allocates nothing.
    pub fn set_rule(&mut self, rule: MaskRule) {
        self.state.config.rule = rule;
    }

    /// Takes `length` as the window of the median along frequency from the next analysis frame
    /// on. The ring of past frames stays. Allocates nothing.
    pub fn set_frequency(&mut self, length: KernelLength) {
        self.state.config.frequency = length;
    }

    /// The part of the signal the processor writes.
    #[must_use]
    pub fn part(&self) -> Part {
        self.state.part
    }

    /// The frames from an input impulse to its output: the transform's window plus the median
    /// along time's lookahead, `longest_time.half()` hops. No setter changes it.
    ///
    /// # Panics
    ///
    /// If the window and the lookahead are longer than a [`Latency`] holds, `2^32 - 1` frames, a
    /// length whose transform no memory fits.
    #[must_use]
    pub fn latency(&self) -> Latency {
        let hop = self.stft.geometry().hop().get();
        let lookahead = self.state.longest.half() * hop;
        Latency::new(Samples::new(self.stft.latency().get().get() + lookahead))
            .expect("a window and the median's lookahead are far under 2^32 frames, as the transform's memory holds them")
    }

    /// The ring-out: the frames the output can still sound past the frame that the last input
    /// frame comes out at, [`latency`](Self::latency) frames after it, and it is silent from then
    /// on. It is the transform's ([`Stft::tail`]), a window less one frame.
    ///
    /// The median along time reads the frames around the centre frame to choose its mask, and the
    /// centre frame's own spectrum is what is written, `longest_time.half()` hops late, which the latency
    /// counts. So a centre frame of silence comes out as silence whatever the ring holds, and the
    /// medians add no length. A mask that differs from bin to bin does spread the centre frame's
    /// sound over its whole window, which is what the figure covers.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.stft.tail()
    }

    /// Back to silence: the stream starts again, with [`latency`](Self::latency) frames of
    /// silence ahead of it.
    pub fn reset(&mut self) {
        self.stft.reset();
        self.state.reset();
    }

    /// The input frames the next `output` frames take, beyond the input already given. No
    /// allocation.
    #[must_use]
    pub fn input_needed(&self, output: Samples) -> Samples {
        self.stft.input_needed(output)
    }

    /// Fills `output` from `input`, as far as the input reaches.
    ///
    /// Frames are taken from `input` as the output needs them; what the output does not need is
    /// kept up to the ring's room (about three windows) and counted in
    /// [`consumed`](StreamCounts::consumed), so the caller drops that many frames from the front
    /// of the input and no more. When the input is short of what `output` needs, the output is
    /// written as far as it reaches, the rest is silence, and [`produced`](StreamCounts::produced)
    /// says how far. The last [`latency`](Self::latency) frames of the signal come out only as the
    /// caller goes on feeding silence. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Input`] when `input` is not [`width`](Self::width) channels and
    /// [`BlockMismatch::Output`] when `output` is not [`output_width`](Self::output_width).
    /// Nothing is processed then.
    pub fn process(
        &mut self,
        input: Planes<'_, F>,
        output: PlanesMut<'_, F>,
    ) -> Result<StreamCounts, BlockMismatch> {
        let state = &mut self.state;
        self.stft
            .process(input, output, |_, spectra| state.step(spectra))
    }

    /// Runs the stream `output` frames on as [`process`](Self::process) would, without the
    /// synthesis: each frame is analysed and stored in the ring of past frames, and nothing is
    /// masked, inverse-transformed, windowed, overlap-added or read out.
    ///
    /// After `discard` the cursors, the ring and the frames taken are those `process` over the
    /// same input and the same `output` leaves, wherever in a stream it is called: the ring is as
    /// if the frames had been synthesised. What differs is the overlap-add: the frames run here
    /// added nothing to it, and the hops they would have finished are cleared (so nothing from
    /// earlier frames wraps into a later hop), so the output of the next window of frames is
    /// short of the frames that would have overlapped it, and from there on it is `process`'s.
    /// The counts are `process`'s: `produced` is the output frames discarded. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Input`] when `input` is not [`width`](Self::width) channels. Nothing is
    /// processed then.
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

    /// The output frames [`finish`](Self::finish) gives now: the frames a window of silence
    /// completes, and the `longest_time.half()` hops of the median's lookahead after them. After
    /// `n` input frames since the start or a [`reset`](Self::reset) that is
    /// `window + hop - n % hop + longest_time.half() * hop`: at least [`latency`](Self::latency),
    /// the window and the lookahead.
    #[must_use]
    pub fn finish_len(&self) -> Samples {
        let hop = self.stft.geometry().hop().get();
        Samples::new(self.stft.finish_len().get() + self.state.longest.half() * hop)
    }

    /// Feeds silence after the last input frame and writes the output it completes into
    /// `output`, as far as `output` reaches: the last window of the input comes out, and the
    /// last `longest_time.half()` frames of the ring go through the median with the frames after them
    /// read as silence, as the frames before the stream's start are.
    ///
    /// Call it once the last input frame has been taken ([`consumed`](StreamCounts::consumed) has
    /// counted every frame the caller has), with `output` of at least
    /// [`finish_len`](Self::finish_len) frames. Returns the frames written, at most
    /// `finish_len`; what follows them is silence. The frames written are those of a stream fed
    /// that much silence. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Output`] when `output` is not [`output_width`](Self::output_width)
    /// channels. Nothing is processed then.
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

#[cfg(test)]
mod tests;
