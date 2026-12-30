use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut, StreamCounts};
use tutti_dsp_stft::{ColaGeometry, FftFloat, Stft};
use tutti_spectrum::{Bin, Complex, GridError, GridViewMut, Spectrum, SpectrumMut};
use tutti_units::{Db, Latency, Samples, Tail};

use super::{GainRule, NoiseProfile, NoiseSource};
use crate::hpss::MaskError;

/// Removes noise from a stream of audio.
///
/// It transforms the input into frames, asks a [`GainRule`] for a gain per bin against a
/// [`NoiseSource`], applies the gains and turns the frames back into sound.
///
/// # Examples
///
/// A 6 kHz whine under a 1.5 kHz tone. The whine alone, recorded first, gives the noise profile:
///
/// ```
/// use std::f64::consts::TAU;
/// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spectral_mask::{
///     Denoiser, NoiseAverager, OverSubtraction, SpectralFloor, SpectralSubtraction,
/// };
/// use tutti_dsp_stft::{ColaGeometry, HopSize, StftGeometry, WindowLength, analyze};
/// use tutti_units::{SampleRate, Samples};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(1_024)).unwrap(),
///     HopSize::new(Samples::new(256)).unwrap(),
/// );
/// let wave = |hz: f64, n: usize| (TAU * hz * n as f64 / 48_000.0).sin();
///
/// let whine: Vec<f64> = (0..4_096).map(|n| wave(6_000.0, n)).collect();
/// let mut averager = NoiseAverager::new(geometry.bins());
/// for frame in analyze(geometry, &whine).as_view().rows() {
///     averager.add_spectrum(frame)?;
/// }
///
/// let rule = SpectralSubtraction::new(
///     OverSubtraction::new(1.0).unwrap(),
///     SpectralFloor::new(0.0).unwrap(),
/// );
/// let mut denoiser = Denoiser::new(
///     ChannelCount::MONO,
///     ColaGeometry::try_from(geometry)?,
///     rule,
///     averager.to_profile(),
/// )?;
/// let noisy: Vec<f64> = (0..4_096).map(|n| wave(1_500.0, n) + wave(6_000.0, n)).collect();
/// let mut clean = vec![0.0; 4_096];
/// denoiser.process(Planes::mono(&noisy), PlanesMut::mono(&mut clean))?;
///
/// // Past the start, only the tone is left, one window late.
/// for n in 2_048..4_096 {
///     assert!((clean[n] - wave(1_500.0, n - 1_024)).abs() < 1e-9);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Channels and latency
///
/// All channels share one gain, worked out from their average, so a stereo image survives. Capture
/// the profile on the same scale: for several channels, the average over their bins.
///
/// The output is [`latency`](Self::latency) frames late: one window.
///
/// # Bad input
///
/// A NaN or infinity reaches the output only for the frames that contain it. The rule and noise
/// source then forget their state, so nothing sticks. [`passed`](Self::passed) counts such frames.
///
/// # Allocation
///
/// [`new`](Self::new) allocates everything. Nothing after that allocates.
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
    /// Creates a denoiser of `width` channels that applies `rule` against `noise`.
    ///
    /// # Errors
    ///
    /// Returns [`MaskError::Shape`] when `noise` does not have the bin count of `geometry`.
    ///
    /// # Examples
    ///
    /// A profile of silence passes the signal through:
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

    /// Returns the number of channels, in and out.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.stft.width()
    }

    /// Returns the gain rule.
    #[must_use]
    pub fn rule(&self) -> &R {
        &self.state.rule
    }

    /// Returns the gain rule to change its settings while the stream runs.
    ///
    /// The next frame uses the new settings and keeps the rule's memory. A replacement rule with
    /// the wrong bin count leaves every frame unchanged, counted in [`passed`](Self::passed).
    pub fn rule_mut(&mut self) -> &mut R {
        &mut self.state.rule
    }

    /// Returns the delay from input to output: one window.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.stft.latency()
    }

    /// Returns how long output can continue after the delayed input ends: a window less one frame.
    ///
    /// A gain only scales the bins of one frame, so what a rule remembers of earlier frames adds no
    /// length. A gain that differs between bins spreads a frame's sound over its window, which the
    /// figure covers.
    ///
    /// The sound ends in exact silence, so `floor` makes no difference.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        self.stft.tail()
    }

    /// Returns how many frames were left unchanged because the frame or rule was refused.
    ///
    /// That happens for a non-finite sample, or a size the rule or noise source cannot take. The
    /// count saturates, and neither [`reset`](Self::reset) nor [`process`](Self::process) clears
    /// it.
    #[must_use]
    pub fn passed(&self) -> u64 {
        self.state.passed
    }

    /// Returns the noise source.
    #[must_use]
    pub fn noise(&self) -> &N {
        &self.state.noise
    }

    /// Forgets all that was heard, keeping the settings and the place in time.
    ///
    /// The windows go on falling on the input samples they would have fallen on, so what follows
    /// comes out as from one that had heard silence long enough for everything before to end. It
    /// is for a stream that goes on. After a finish or a discard, use
    /// [`restart`](Self::restart).
    pub fn reset(&mut self) {
        self.stft.clear_sound();
        self.state.rule.reset();
        self.state.noise.reset();
    }

    /// Starts a new stream, as one just built with these settings: the first window starts at
    /// the next sample.
    pub fn restart(&mut self) {
        self.stft.reset();
        self.state.rule.reset();
        self.state.noise.reset();
    }

    /// Returns how many more input frames the next `output` frames take. It allocates nothing.
    ///
    /// See [`Stft::input_needed`](tutti_dsp_stft::Stft::input_needed) for an example.
    #[must_use]
    pub fn input_needed(&self, output: Samples) -> Samples {
        self.stft.input_needed(output)
    }

    /// Fills `output` with the cleaned `input`, as far as the input reaches.
    ///
    /// Extra input is kept, up to about three windows. [`consumed`](StreamCounts::consumed) says
    /// how many frames to drop from the front of your input. If the input runs short, the rest of
    /// `output` is silence and [`produced`](StreamCounts::produced) says where it begins. To get
    /// the last frames of a signal, call [`finish`](Self::finish). It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] or [`BlockMismatch::Output`] when a block does not have
    /// [`width`](Self::width) channels. Nothing is processed then.
    ///
    /// See [`Denoiser`] for an example.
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
    /// The rule still sees every frame, so it is in step afterwards. The counts are those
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
        self.stft
            .discard(input, output, |_, spectra| state.step(spectra))
    }

    /// Returns how many frames [`finish`](Self::finish) would give now.
    ///
    /// After `n` input frames since the start or a [`reset`](Self::reset), it is
    /// `window + hop - n % hop`.
    #[must_use]
    pub fn finish_len(&self) -> Samples {
        self.stft.finish_len()
    }

    /// Writes the end of the stream, by feeding a window of silence.
    ///
    /// Call it after the last input frame has been taken, with `output` at least
    /// [`finish_len`](Self::finish_len) long. It returns the frames written, and the rest is
    /// silence. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] when `output` does not have [`width`](Self::width)
    /// channels. Nothing is processed then.
    ///
    /// See [`Stft::finish`](tutti_dsp_stft::Stft::finish) for an example.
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
    /// Uses `profile` as the noise from the next frame on. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`MaskError::Shape`] when `profile` does not have the bin count of the geometry.
    /// Nothing changes then.
    ///
    /// See [`NoiseProfile::from_magnitudes`] for an example.
    pub fn set_profile(&mut self, profile: &NoiseProfile<F>) -> Result<(), MaskError> {
        self.state.noise.copy_from(profile)
    }
}

/// Only a denoiser on a fixed [`NoiseProfile`] is a `StatefulProcessor`. An estimator that
/// follows what it hears learns from silence too, so no count of silent frames and no rest would
/// be true. A [`GainRule`] of your own must have nothing left to carry after one silent frame, as
/// the crate's own rules have.
impl<F, R> StatefulProcessor for Denoiser<F, R, NoiseProfile<F>>
where
    F: Float + FftFloat,
    R: GainRule + Send,
    NoiseProfile<F>: Send,
{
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
        self.stft.is_at_rest()
    }

    fn advance(&mut self, frames: Samples) {
        // The rule has nothing to carry: the last frame it saw was silent.
        self.stft.advance(frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
