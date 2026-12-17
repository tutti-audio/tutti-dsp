//! [`Hpss`]: the separation applied to audio inside an [`Stft`].

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_stft::{ColaGeometry, FftFloat, Stft, StreamCounts};
use tutti_spectrum::{Bin, Complex, GridViewMut};
use tutti_units::{Latency, Samples};

use super::{HpssConfig, mask_pair, median_across_bins, median_of, residual_share};

/// Which part of the signal the processor writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The harmonic part: what is steady along time.
    Harmonic,
    /// The percussive part: what is broad along frequency.
    Percussive,
    /// What a binary rule with a margin above 1 assigns to neither; silence under any other rule.
    Residual,
}

/// The harmonic/percussive separation of a stream, written as one [`Part`] of it.
///
/// It runs in the hook of an [`Stft`], as [`PhaseVocoder`](tutti_dsp_stft::PhaseVocoder) does.
/// Each frame's magnitude (the sum over the channels, so one mask serves them all and a stereo
/// image survives) goes into a ring of [`HpssConfig::time`] frames. The median along time runs
/// over that ring, centred on the frame `time.half()` hops back, because the centre of a median
/// needs the frames after it; the median along frequency runs over the centre frame's bins; the
/// masks of [`HpssConfig::rule`] scale the centre frame's complex spectrum, and that goes to the
/// synthesis. A run of the processor over the whole of a signal, with the first and last
/// `time.half()` frames taken as silence, is the separation [`hpss_masks`](super::hpss_masks)
/// makes with a median window that is never cut short.
///
/// The output is the input `latency` frames late: the transform's window, and the median's
/// lookahead of `time.half()` hops. Harmonic plus percussive (under a soft rule) is the input, so
/// two processors on one geometry, one for each part, sum to the delayed input.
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
    #[must_use]
    pub fn new(
        width: ChannelCount,
        geometry: ColaGeometry,
        config: HpssConfig,
        part: Part,
    ) -> Self {
        let bins = geometry.geometry().bins().get();
        Self {
            stft: Stft::new(width, geometry),
            state: State::new(width.count(), bins, config, part),
        }
    }

    /// The channels of every block the processor takes and writes.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.stft.width()
    }

    /// The settings the processor was built with.
    #[must_use]
    pub fn config(&self) -> HpssConfig {
        self.state.config
    }

    /// The part of the signal the processor writes.
    #[must_use]
    pub fn part(&self) -> Part {
        self.state.part
    }

    /// The frames from an input impulse to its output: the transform's window plus the median
    /// along time's lookahead, `time.half()` hops.
    #[must_use]
    pub fn latency(&self) -> Latency {
        let hop = self.stft.geometry().hop().get();
        let lookahead = self.state.config.time.half() * hop;
        Latency::new(Samples::new(
            self.stft.latency().samples().get() + lookahead,
        ))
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
    /// caller goes on feeding silence. No allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Input`] or [`BlockMismatch::Output`] when `input` or `output` is not
    /// [`width`](Self::width) channels. Nothing is processed then.
    pub fn process(
        &mut self,
        input: Planes<'_, F>,
        output: PlanesMut<'_, F>,
    ) -> Result<StreamCounts, BlockMismatch> {
        let state = &mut self.state;
        self.stft
            .process(input, output, |_, spectra| state.step(spectra))
    }
}

/// The history and the scratch of the separation: everything but the transform.
#[derive(Clone)]
struct State<F> {
    config: HpssConfig,
    part: Part,
    channels: usize,
    bins: usize,
    /// The ring of the last `time.get()` frames' magnitudes, `bins` each.
    magnitudes: Vec<F>,
    /// The same frames' spectra, `channels * bins` each.
    spectra: Vec<Complex<F>>,
    /// The slot the next frame goes to.
    head: usize,
    /// The percussive-enhanced magnitudes of the centre frame.
    percussive: Vec<F>,
    /// The window of a median.
    scratch: Vec<F>,
}

impl<F: Float + FftFloat> State<F> {
    fn new(channels: usize, bins: usize, config: HpssConfig, part: Part) -> Self {
        let frames = config.time.get();
        let zero = Complex::new(F::ZERO, F::ZERO);
        Self {
            config,
            part,
            channels,
            bins,
            magnitudes: vec![F::ZERO; frames * bins],
            spectra: vec![zero; frames * channels * bins],
            head: 0,
            percussive: vec![F::ZERO; bins],
            scratch: vec![F::ZERO; frames.max(config.frequency.get())],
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
        let finite = spectra
            .as_mut_slice()
            .iter()
            .all(|c| c.re.is_finite() && c.im.is_finite());
        if !finite {
            // The frame passes on as it is, and nothing after it leans on it.
            self.reset();
            return;
        }
        let (frames, bins, channels) = (self.config.time.get(), self.bins, self.channels);
        let slot = self.head;
        self.head = (slot + 1) % frames;
        let stored = &mut self.spectra[slot * channels * bins..][..channels * bins];
        stored.copy_from_slice(spectra.as_mut_slice());
        let magnitudes = &mut self.magnitudes[slot * bins..][..bins];
        for (bin, magnitude) in magnitudes.iter_mut().enumerate() {
            let sum: f64 = (0..channels)
                .map(|c| {
                    let value = stored[c * bins + bin];
                    f64::hypot(value.re.into(), value.im.into())
                })
                .sum();
            *magnitude = F::from_design(sum);
        }

        // The frame `half` hops before the newest is the middle of the ring: the oldest is at
        // `head`.
        let centre = (self.head + self.config.time.half()) % frames;
        median_across_bins(
            &self.magnitudes[centre * bins..][..bins],
            self.config.frequency,
            &mut self.scratch,
            &mut self.percussive,
        );
        let window = &mut self.scratch[..frames];
        let centre_spectra = &self.spectra[centre * channels * bins..][..channels * bins];
        for bin in 0..bins {
            for (slot, frame) in window.iter_mut().zip(self.magnitudes.chunks_exact(bins)) {
                *slot = frame[bin];
            }
            let harmonic: f64 = median_of(window).into();
            let (h, p) = mask_pair(harmonic, self.percussive[bin].into(), self.config.rule);
            let gain = match self.part {
                Part::Harmonic => h,
                Part::Percussive => p,
                Part::Residual => residual_share(h, p),
            };
            let gain = F::from_design(gain);
            for c in 0..channels {
                let value = centre_spectra[c * bins + bin];
                spectra.as_mut_slice()[c * bins + bin] =
                    Complex::new(value.re * gain, value.im * gain);
            }
        }
    }
}

#[cfg(test)]
mod tests;
