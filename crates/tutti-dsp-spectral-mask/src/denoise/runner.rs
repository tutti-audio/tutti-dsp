//! [`Denoiser`]: a gain rule applied to audio inside an [`Stft`].

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_stft::{ColaGeometry, FftFloat, Stft, StreamCounts};
use tutti_spectrum::{Bin, Complex, GridViewMut, Spectrum, SpectrumMut};
use tutti_units::{Latency, Samples};

use super::{GainRule, NoiseProfile};
use crate::hpss::MaskError;

/// A spectral denoiser of `width` channels in the float `F`, by the gain rule `R`: each analysis
/// frame's bins are scaled by the gain the rule gives from the frame's magnitude and a
/// [`NoiseProfile`].
///
/// It runs in the hook of an [`Stft`], as [`PhaseVocoder`](tutti_dsp_stft::PhaseVocoder) does.
/// The magnitude a rule reads is the mean over the channels, so one gain serves them all and a
/// stereo image survives, and the profile is on that scale: for one channel the magnitude of the
/// bins of the same transform (capture it with a [`NoiseAverager`](super::NoiseAverager) over
/// [`analyze`](tutti_dsp_stft::analyze) of a stretch of noise, on the same geometry), and for
/// several the average over the channels' bins. A profile of silence passes the signal unchanged.
///
/// The output is the input [`latency`](Self::latency) frames late, the transform's window: the
/// gain of a frame needs no frame after it.
///
/// Built on the control side: the rule's state, the profile and the scratch are sized there, and
/// nothing after allocates.
///
/// A non-finite input sample reaches the output for the frames whose windows hold it, and the
/// rule's state is cleared after the frame that read it: nothing latches and no reset is needed.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spectral_mask::{Denoiser, NoiseProfile, SpectralSubtraction};
/// use tutti_dsp_stft::{ColaGeometry, HopSize, StftGeometry, WindowLength};
/// use tutti_units::{SampleRate, Samples};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(512)).unwrap(),
///     HopSize::new(Samples::new(128)).unwrap(),
/// );
/// let profile = NoiseProfile::<f32>::silent(geometry.bins());
/// let mut denoiser = Denoiser::new(
///     ChannelCount::MONO,
///     ColaGeometry::try_from(geometry).unwrap(),
///     SpectralSubtraction::default(),
///     &profile,
/// )
/// .unwrap();
/// let input = vec![0.25f32; 2_048];
/// let mut output = vec![0.0f32; 2_048];
/// let counts = denoiser.process(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// assert_eq!(counts.produced.get(), 2_048);
/// ```
#[derive(Clone)]
pub struct Denoiser<F: Float + FftFloat, R: GainRule> {
    stft: Stft<F>,
    state: State<F, R>,
}

impl<F: Float + FftFloat, R: GainRule> fmt::Debug for Denoiser<F, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Denoiser")
            .field("stft", &self.stft)
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat, R: GainRule> Denoiser<F, R> {
    /// A denoiser of `width` channels on `geometry`, by `rule`, against `profile`.
    ///
    /// # Errors
    ///
    /// [`MaskError::Shape`] when `profile` is not the bins of `geometry`.
    pub fn new(
        width: ChannelCount,
        geometry: ColaGeometry,
        rule: R,
        profile: &NoiseProfile<F>,
    ) -> Result<Self, MaskError> {
        let bins = geometry.geometry().bins();
        let mut own = NoiseProfile::silent(bins);
        own.copy_from(profile)?;
        Ok(Self {
            stft: Stft::new(width, geometry),
            state: State {
                rule,
                profile: own,
                magnitudes: vec![F::ZERO; bins.get()],
                gains: vec![F::ZERO; bins.get()],
                channels: width.count(),
                bins: bins.get(),
            },
        })
    }

    /// The channels of every block the denoiser takes and writes.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.stft.width()
    }

    /// The gain rule, with the state it keeps.
    #[must_use]
    pub fn rule(&self) -> &R {
        &self.state.rule
    }

    /// The frames from an input impulse to its output: the transform's window.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.stft.latency()
    }

    /// Takes `profile` as the noise from the next analysis frame on. No allocation.
    ///
    /// # Errors
    ///
    /// [`MaskError::Shape`] when `profile` is not the bins of the geometry. Nothing changes then.
    pub fn set_profile(&mut self, profile: &NoiseProfile<F>) -> Result<(), MaskError> {
        self.state.profile.copy_from(profile)
    }

    /// Back to silence: the stream starts again, with [`latency`](Self::latency) frames of
    /// silence ahead of it, and the rule forgets the frames before.
    pub fn reset(&mut self) {
        self.stft.reset();
        self.state.rule.reset();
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

    /// Runs the stream `output` frames on as [`process`](Self::process) would, without the
    /// synthesis: each frame is analysed and the rule runs on it, and nothing is
    /// inverse-transformed, windowed, overlap-added or read out.
    ///
    /// After `discard` the cursors, the rule's state and the frames taken are those `process` over
    /// the same input and the same `output` leaves, wherever in a stream it is called: the rule is
    /// as if the frames had been synthesised. What differs is the overlap-add: the frames run here
    /// added nothing to it, and the hops they would have finished are cleared (so nothing from
    /// earlier frames wraps into a later hop), so the output of the next window of frames is
    /// short of the frames that would have overlapped it, and from there on it is `process`'s.
    /// The counts are `process`'s: `produced` is the output frames discarded. No allocation.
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
        self.stft
            .discard(input, output, |_, spectra| state.step(spectra))
    }

    /// The output frames [`finish`](Self::finish) gives now: the frames a window of silence
    /// completes. After `n` input frames since the start or a [`reset`](Self::reset) that is
    /// `window + hop - n % hop`: at least the window, which is [`latency`](Self::latency), and a
    /// hop at most beyond it.
    #[must_use]
    pub fn finish_len(&self) -> Samples {
        self.stft.finish_len()
    }

    /// Feeds a window of silence after the last input frame and writes the output it completes
    /// into `output`, as far as `output` reaches: the last window of the input comes out.
    ///
    /// Call it once the last input frame has been taken ([`consumed`](StreamCounts::consumed) has
    /// counted every frame the caller has), with `output` of at least
    /// [`finish_len`](Self::finish_len) frames. Returns the frames written, at most
    /// `finish_len`; what follows them is silence. No allocation.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Output`] when `output` is not [`width`](Self::width) channels. Nothing is
    /// processed then.
    pub fn finish(&mut self, output: PlanesMut<'_, F>) -> Result<Samples, BlockMismatch> {
        let state = &mut self.state;
        self.stft.finish(output, |_, spectra| state.step(spectra))
    }
}

/// The rule, the profile and the scratch of the denoiser: everything but the transform.
#[derive(Clone)]
struct State<F, R> {
    rule: R,
    profile: NoiseProfile<F>,
    /// The mean magnitude of the frame over the channels.
    magnitudes: Vec<F>,
    /// The gain of each bin.
    gains: Vec<F>,
    channels: usize,
    bins: usize,
}

impl<F: Float + FftFloat, R: GainRule> State<F, R> {
    /// One analysis frame: scale every channel's bins by the rule's gains.
    fn step(&mut self, mut spectra: GridViewMut<'_, Complex<F>, Bin>) {
        let (channels, bins) = (self.channels, self.bins);
        let bins_of = spectra.as_mut_slice();
        let finite = bins_of.iter().all(|c| c.re.is_finite() && c.im.is_finite());
        if finite {
            for (bin, magnitude) in self.magnitudes.iter_mut().enumerate() {
                let sum: f64 = (0..channels)
                    .map(|c| {
                        let value = bins_of[c * bins + bin];
                        f64::hypot(value.re.into(), value.im.into())
                    })
                    .sum();
                *magnitude = F::from_design(sum / channels as f64);
            }
        }
        let ruled = finite
            && self
                .rule
                .gains(
                    Spectrum::new(&self.magnitudes),
                    self.profile.as_spectrum(),
                    SpectrumMut::new(&mut self.gains),
                )
                .is_ok();
        if !ruled {
            // The frame passes on as it is, and nothing after it leans on it.
            self.rule.reset();
            return;
        }
        for c in 0..channels {
            for (value, &gain) in bins_of[c * bins..][..bins].iter_mut().zip(&self.gains) {
                *value = Complex::new(value.re * gain, value.im * gain);
            }
        }
    }
}

#[cfg(test)]
mod tests;
