use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut, StreamCounts};
use tutti_dsp_stft::{ColaGeometry, FftFloat, Stft};
use tutti_spectrum::{Bin, Complex, GridViewMut, Spectrum, SpectrumMut};
use tutti_units::{Db, Latency, Samples, Tail};

use super::{CrossSynthesisError, EnvelopeTransfer, Lifter};

/// Gives one sound the tone colour of another, such as a voice shaping a synthesizer.
///
/// The **carrier** supplies the notes or noise. The **modulator** supplies the broad shape of its
/// spectrum, called the envelope, which is what makes one vowel differ from another.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_spectral_mask::{CrossSynthesizer, Lifter};
/// use tutti_dsp_stft::{ColaGeometry, HopSize, StftGeometry, WindowLength};
/// use tutti_units::{SampleRate, Samples};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(512)).unwrap(),
///     HopSize::new(Samples::new(128)).unwrap(),
/// );
/// let mut synth = CrossSynthesizer::<f32>::new(
///     ColaGeometry::try_from(geometry).unwrap(),
///     Lifter::new(30).unwrap(),
/// )
/// .unwrap();
/// // The carrier then the modulator, one plane each.
/// let input = vec![0.25f32; 2 * 2_048];
/// let mut output = vec![0.0f32; 2 * 2_048];
/// let counts = synth
///     .process(
///         Planes::new(&input, ChannelCount::STEREO).unwrap(),
///         PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
///     )
///     .unwrap();
/// assert_eq!(counts.produced.get(), 2_048);
/// ```
///
/// # Which channel is which?
///
/// Input channel 0 is the carrier and channel 1 the modulator. Output channel 0 is the carrier with
/// the modulator's envelope, and channel 1 is silence. The output is
/// [`latency`](Self::latency) frames late: one window.
///
/// The [`Lifter`] sets how smooth the envelope is. Keep it under the period of a pitched modulator,
/// so the modulator's harmonics do not reach the carrier. The carrier keeps its own fine detail.
///
/// # How loud is the output?
///
/// The level follows the modulator, so a silent modulator gives silence. **No frame has more energy
/// than the modulator's frame** ([`EnvelopeTransfer::gains`]). The bound is on each frame's
/// spectrum. So the energy of the whole output is at most a constant of the two windows times the
/// modulator's. One output sample is not bounded by the modulator's samples near it.
///
/// # Bad input
///
/// There is no memory between frames. A frame with a non-finite sample in either channel leaves the
/// carrier as it is, and [`passed`](Self::passed) counts it.
///
/// # Allocation
///
/// [`new`](Self::new) allocates everything. Nothing after that allocates.
///
/// # Background
///
/// J. O. Smith, *Spectral Audio Signal Processing*, "Cross-Synthesis".
#[derive(Clone)]
pub struct CrossSynthesizer<F: Float + FftFloat> {
    stft: Stft<F>,
    state: State<F>,
}

impl<F: Float + FftFloat> fmt::Debug for CrossSynthesizer<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CrossSynthesizer")
            .field("stft", &self.stft)
            .field("transfer", &self.state.transfer)
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat> CrossSynthesizer<F> {
    /// Creates a cross-synthesizer with the envelope cutoff `lifter`.
    ///
    /// # Errors
    ///
    /// Returns [`CrossSynthesisError::OddWindow`] for an odd window, and the errors of
    /// [`EnvelopeTransfer::new`].
    ///
    /// See [`CrossSynthesizer`] for an example.
    pub fn new(geometry: ColaGeometry, lifter: Lifter) -> Result<Self, CrossSynthesisError> {
        let length = geometry.geometry().length().get();
        if length % 2 == 1 {
            return Err(CrossSynthesisError::OddWindow { length });
        }
        let bins = geometry.geometry().bins();
        let transfer = EnvelopeTransfer::new(bins, lifter)?;
        Ok(Self {
            stft: Stft::new(ChannelCount::STEREO, geometry),
            state: State {
                transfer,
                carrier: vec![F::ZERO; bins.get()],
                modulator: vec![F::ZERO; bins.get()],
                gains: vec![F::ZERO; bins.get()],
                bins: bins.get(),
                passed: 0,
            },
        })
    }

    /// Returns the number of channels in and out, which is 2.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.stft.width()
    }

    /// Returns how many frames left the carrier unchanged because they were refused.
    ///
    /// That happens for a non-finite sample, or magnitudes the transfer cannot take. The
    /// modulator's channel is cleared either way. The count saturates, and neither
    /// [`reset`](Self::reset) nor [`process`](Self::process) clears it.
    #[must_use]
    pub fn passed(&self) -> u64 {
        self.state.passed
    }

    /// Returns the envelope transfer.
    #[must_use]
    pub fn transfer(&self) -> &EnvelopeTransfer<F> {
        &self.state.transfer
    }

    /// Changes the envelope cutoff from the next frame on. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`CrossSynthesisError::Lifter`] when the cutoff is not under half the window.
    /// Nothing changes then.
    ///
    /// See [`EnvelopeTransfer::set_lifter`] for an example.
    pub fn set_lifter(&mut self, lifter: Lifter) -> Result<(), CrossSynthesisError> {
        self.state.transfer.set_lifter(lifter)
    }

    /// Returns the delay from input to output: one window.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.stft.latency()
    }

    /// Returns how long output can continue after the delayed input ends: a window less one frame.
    ///
    /// The gains only scale the carrier's bins and nothing is remembered between frames. A gain
    /// that differs between bins spreads a frame's sound over its window, which the figure covers.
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
        self.stft.clear_sound();
    }

    /// Starts a new stream, as one just built with these settings: the first window starts at
    /// the next sample.
    pub fn restart(&mut self) {
        self.stft.reset();
    }

    /// Returns how many more input frames the next `output` frames take. It allocates nothing.
    ///
    /// See [`Stft::input_needed`](tutti_dsp_stft::Stft::input_needed) for an example.
    #[must_use]
    pub fn input_needed(&self, output: Samples) -> Samples {
        self.stft.input_needed(output)
    }

    /// Fills `output` from `input`, as far as the input reaches.
    ///
    /// Input channel 0 is the carrier and channel 1 the modulator. Extra input is kept, up to about
    /// three windows. [`consumed`](StreamCounts::consumed) says how many frames to drop from the
    /// front of your input. If the input runs short, the rest of `output` is silence and
    /// [`produced`](StreamCounts::produced) says where it begins. To get the last frames of a
    /// signal, call [`finish`](Self::finish). It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] or [`BlockMismatch::Output`] when a block does not have two
    /// channels. Nothing is processed then.
    ///
    /// See [`CrossSynthesizer`] for an example.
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
    /// The counts and the overlap behave as in [`Stft::discard`]. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] when `input` does not have two channels. Nothing is
    /// processed then.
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
    /// It returns the frames written, at most [`finish_len`](Self::finish_len), and the rest is
    /// silence. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] when `output` does not have two channels. Nothing is
    /// processed then.
    ///
    /// See [`Stft::finish`](tutti_dsp_stft::Stft::finish) for an example.
    pub fn finish(&mut self, output: PlanesMut<'_, F>) -> Result<Samples, BlockMismatch> {
        let state = &mut self.state;
        self.stft.finish(output, |_, spectra| state.step(spectra))
    }
}

/// The transfer and the scratch of the synthesizer: everything but the transform.
#[derive(Clone)]
struct State<F: FftFloat> {
    transfer: EnvelopeTransfer<F>,
    carrier: Vec<F>,
    modulator: Vec<F>,
    gains: Vec<F>,
    bins: usize,
    /// The frames whose carrier was passed on unprocessed: a cumulative count, saturating.
    passed: u64,
}

impl<F: Float + FftFloat> State<F> {
    /// One analysis frame: the carrier's bins scaled by the transfer's gains, the modulator's
    /// bins cleared.
    fn step(&mut self, mut spectra: GridViewMut<'_, Complex<F>, Bin>) {
        let (carrier, modulator) = spectra.as_mut_slice().split_at_mut(self.bins);
        let finite = carrier
            .iter()
            .chain(modulator.iter())
            .all(|c| c.re.is_finite() && c.im.is_finite());
        let silent = Complex::new(F::ZERO, F::ZERO);
        if finite {
            for (magnitude, value) in self.carrier.iter_mut().zip(carrier.iter()) {
                *magnitude = F::from_design(tutti_spectrum::magnitude(*value));
            }
            for (magnitude, value) in self.modulator.iter_mut().zip(modulator.iter()) {
                *magnitude = F::from_design(tutti_spectrum::magnitude(*value));
            }
        }
        let ruled = finite
            && self
                .transfer
                .gains(
                    Spectrum::new(&self.carrier),
                    Spectrum::new(&self.modulator),
                    SpectrumMut::new(&mut self.gains),
                )
                .is_ok()
            && self.gains.iter().all(|g| g.is_finite());
        modulator.fill(silent);
        if !ruled {
            self.passed = self.passed.saturating_add(1);
        }
        if ruled {
            for (value, &gain) in carrier.iter_mut().zip(&self.gains) {
                *value = Complex::new(value.re * gain, value.im * gain);
            }
        }
    }
}

impl<F: Float + FftFloat> StatefulProcessor for CrossSynthesizer<F> {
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
        self.stft.advance(frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}
