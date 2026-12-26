use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut, StreamCounts};
use tutti_dsp_stft::{ColaGeometry, FftFloat, Stft};
use tutti_spectrum::{Bin, Complex, GridError, GridViewMut, Spectrum, SpectrumMut};
use tutti_units::{Latency, Samples, Tail};

use super::{GainRule, NoiseProfile, NoiseSource};
use crate::hpss::MaskError;

/// A spectral denoiser of `width` channels in the float `F`, by the gain rule `R` against the noise
/// of the [`NoiseSource`] `N`: each analysis frame's bins are scaled by the gain the rule gives
/// from the frame's magnitude and the source's [`NoiseProfile`]. `N` is a fixed profile (the
/// default) or a tracker such as [`MinimumStatistics`](super::MinimumStatistics), which sees every
/// frame's magnitudes before the rule does.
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
/// rule's and the noise source's state is cleared after the frame that read it: nothing latches and
/// no reset is needed.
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
///     profile,
/// )
/// .unwrap();
/// let input = vec![0.25f32; 2_048];
/// let mut output = vec![0.0f32; 2_048];
/// let counts = denoiser.process(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// assert_eq!(counts.produced.get(), 2_048);
/// ```
#[derive(Clone)]
pub struct Denoiser<F: Float + FftFloat, R: GainRule, N: NoiseSource<F> = NoiseProfile<F>> {
    stft: Stft<F>,
    state: State<F, R, N>,
}

impl<F: Float + FftFloat, R: GainRule, N: NoiseSource<F>> fmt::Debug for Denoiser<F, R, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Denoiser")
            .field("stft", &self.stft)
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat, R: GainRule, N: NoiseSource<F>> Denoiser<F, R, N> {
    /// A denoiser of `width` channels on `geometry`, by `rule`, against the noise of `noise`.
    ///
    /// # Errors
    ///
    /// [`MaskError::Shape`] when `noise` is not the bins of `geometry`.
    pub fn new(
        width: ChannelCount,
        geometry: ColaGeometry,
        rule: R,
        noise: N,
    ) -> Result<Self, MaskError> {
        let bins = geometry.geometry().bins();
        if noise.bins() != bins {
            return Err(GridError::Width {
                axis: "bin",
                expected: bins.get(),
                found: noise.bins().get(),
            }
            .into());
        }
        Ok(Self {
            stft: Stft::new(width, geometry),
            state: State {
                rule,
                noise,
                magnitudes: vec![F::ZERO; bins.get()],
                gains: vec![F::ZERO; bins.get()],
                channels: width.count(),
                bins: bins.get(),
                passed: 0,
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

    /// The gain rule, to change its settings while the stream runs: the next analysis frame is
    /// given its gains by the rule as it is then, with the state it keeps. A rule put in its place
    /// that cannot take the bins of the geometry leaves each frame as it is, counted in
    /// [`passed`](Self::passed).
    pub fn rule_mut(&mut self) -> &mut R {
        &mut self.state.rule
    }

    /// The frames from an input impulse to its output: the transform's window.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.stft.latency()
    }

    /// The ring-out: the frames the output can still sound past the frame that the last input
    /// frame comes out at, [`latency`](Self::latency) frames after it, and it is silent from then
    /// on. It is the transform's ([`Stft::tail`]), a window less one frame.
    ///
    /// The gains scale the bins of one frame and nothing else, so a frame of silence comes out as
    /// silence whatever the rule and the noise source remember of the frames before it: their
    /// smoothing moves gains and adds no length. A gain that differs from bin to bin does spread
    /// a frame's sound over its whole window, which is what the figure covers.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.stft.tail()
    }

    /// The analysis frames passed on unprocessed because the frame or the rule was refused: a
    /// sample that is not finite in the frame's window, or a magnitude the rule or the noise source
    /// cannot take. A cumulative count that saturates; neither [`reset`](Self::reset) nor
    /// [`process`](Self::process) clears it.
    #[must_use]
    pub fn passed(&self) -> u64 {
        self.state.passed
    }

    /// The noise source, with the state it keeps.
    #[must_use]
    pub fn noise(&self) -> &N {
        &self.state.noise
    }

    /// Back to silence: the stream starts again, with [`latency`](Self::latency) frames of
    /// silence ahead of it, and the rule and the noise source forget the frames before.
    pub fn reset(&mut self) {
        self.stft.reset();
        self.state.rule.reset();
        self.state.noise.reset();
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
    /// `finish_len`; what follows them is silence. Allocates nothing.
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

/// The rule, the noise source and the scratch of the denoiser: everything but the transform.
#[derive(Clone)]
struct State<F, R, N> {
    rule: R,
    noise: N,
    /// The mean magnitude of the frame over the channels.
    magnitudes: Vec<F>,
    /// The gain of each bin.
    gains: Vec<F>,
    channels: usize,
    bins: usize,
    /// The frames passed on as they were: a cumulative count, saturating.
    passed: u64,
}

impl<F: Float + FftFloat, R: GainRule, N: NoiseSource<F>> State<F, R, N> {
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
                        tutti_spectrum::magnitude(value)
                    })
                    .sum();
                *magnitude = F::from_design(sum / channels as f64);
            }
        }
        let ruled = finite
            && self.noise.observe(Spectrum::new(&self.magnitudes)).is_ok()
            && self
                .rule
                .gains(
                    Spectrum::new(&self.magnitudes),
                    self.noise.profile().as_spectrum(),
                    SpectrumMut::new(&mut self.gains),
                )
                .is_ok();
        if !ruled {
            // The frame passes on as it is, and nothing after it leans on it.
            self.rule.reset();
            self.noise.reset();
            self.passed = self.passed.saturating_add(1);
            return;
        }
        for c in 0..channels {
            for (value, &gain) in bins_of[c * bins..][..bins].iter_mut().zip(&self.gains) {
                *value = Complex::new(value.re * gain, value.im * gain);
            }
        }
    }
}

impl<F: Float + FftFloat, R: GainRule> Denoiser<F, R, NoiseProfile<F>> {
    /// Takes `profile` as the noise from the next analysis frame on. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`MaskError::Shape`] when `profile` is not the bins of the geometry. Nothing changes then.
    pub fn set_profile(&mut self, profile: &NoiseProfile<F>) -> Result<(), MaskError> {
        self.state.noise.copy_from(profile)
    }
}

#[cfg(test)]
mod tests;
