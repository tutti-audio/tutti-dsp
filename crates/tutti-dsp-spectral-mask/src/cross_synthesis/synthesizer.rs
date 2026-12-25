use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut, StreamCounts};
use tutti_dsp_stft::{ColaGeometry, FftFloat, Stft};
use tutti_spectrum::{Bin, Complex, GridViewMut, Spectrum, SpectrumMut};
use tutti_units::{Latency, Samples, Tail};

use super::{CrossSynthesisError, EnvelopeTransfer, Lifter};

/// A spectral cross-synthesizer in the float `F`: the carrier's spectral envelope in each
/// analysis frame is replaced by the modulator's, by the [`EnvelopeTransfer`] of the frame's
/// magnitudes (J. O. Smith, *Spectral Audio Signal Processing*, "Cross-Synthesis").
///
/// It runs in the hook of an [`Stft`], as [`Denoiser`](crate::Denoiser) does, over a block of two
/// channels: channel 0 is the carrier and channel 1 the modulator. The output is two channels
/// too (the transform's width): channel 0 is the carrier with the modulator's envelope, and
/// channel 1 is silence. The output is the input [`latency`](Self::latency) frames late, the
/// transform's window.
///
/// The envelope's smoothness is the [`Lifter`]: under the period of a pitched modulator, so its
/// harmonics do not reach the carrier, which keeps its own fine structure (its harmonics, or its
/// noise). The output's level follows the modulator's envelope, so a quiet modulator gives a
/// quiet output and a silent one silence.
///
/// **No analysis frame has more energy than the modulator's** ([`EnvelopeTransfer::gains`]). The
/// bound is on each frame's spectrum, before the synthesis window and the overlap-add: from it,
/// the energy of the whole output is at most a constant of the two windows times the
/// modulator's. A single output sample is not bounded by the modulator's samples around it,
/// since the gains move the carrier's sound within its window.
///
/// Built on the control side: the transforms and the scratch are sized there, and nothing after
/// allocates. There is no state across frames, so nothing latches: a frame with a non-finite
/// sample in either channel leaves the carrier as it is, and the frame after it that has none is
/// as if the stream began there.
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
    /// A cross-synthesizer on `geometry` with the envelope cutoff `lifter`.
    ///
    /// # Errors
    ///
    /// [`CrossSynthesisError::OddWindow`] for an odd window, and the errors of
    /// [`EnvelopeTransfer::new`].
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

    /// The channels of every block the synthesizer takes and writes: 2.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.stft.width()
    }

    /// The analysis frames whose carrier was passed on unscaled because a sample in the frame was
    /// not finite or the transfer refused its magnitudes (the modulator's channel is cleared
    /// either way). A cumulative count that saturates; neither [`reset`](Self::reset) nor
    /// [`process`](Self::process) clears it.
    #[must_use]
    pub fn passed(&self) -> u64 {
        self.state.passed
    }

    /// The envelope transfer.
    #[must_use]
    pub fn transfer(&self) -> &EnvelopeTransfer<F> {
        &self.state.transfer
    }

    /// Takes `lifter` as the envelope cutoff from the next analysis frame on
    /// ([`EnvelopeTransfer::set_lifter`]). Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`CrossSynthesisError::Lifter`] when the cutoff is not under half the window. Nothing
    /// changes then.
    pub fn set_lifter(&mut self, lifter: Lifter) -> Result<(), CrossSynthesisError> {
        self.state.transfer.set_lifter(lifter)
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
    /// The gains scale the bins of the carrier's frame and nothing else, so a frame of silence
    /// comes out as silence whatever the modulator holds, and no state is kept across frames. A
    /// gain that differs from bin to bin does spread the carrier's sound over its whole window,
    /// which is what the figure covers.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.stft.tail()
    }

    /// Back to silence: the stream starts again, with [`latency`](Self::latency) frames of
    /// silence ahead of it.
    pub fn reset(&mut self) {
        self.stft.reset();
    }

    /// The input frames the next `output` frames take, beyond the input already given. No
    /// allocation.
    #[must_use]
    pub fn input_needed(&self, output: Samples) -> Samples {
        self.stft.input_needed(output)
    }

    /// Fills `output` from `input`, as far as the input reaches: the carrier is channel 0 of
    /// `input` and the modulator channel 1, and `output`'s channel 0 is the carrier under the
    /// modulator's envelope and its channel 1 silence.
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
    /// two channels. Nothing is processed then.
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
    /// synthesis. There is no state to keep, so it moves the cursors and the frames taken as
    /// [`Stft::discard`] does, and the overlap-add is short as there. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Input`] when `input` is not two channels. Nothing is processed then.
    pub fn discard(
        &mut self,
        input: Planes<'_, F>,
        output: Samples,
    ) -> Result<StreamCounts, BlockMismatch> {
        let state = &mut self.state;
        self.stft
            .discard(input, output, |_, spectra| state.step(spectra))
    }

    /// The output frames [`finish`](Self::finish) gives now: `window + hop - n % hop` after `n`
    /// input frames since the start or a [`reset`](Self::reset).
    #[must_use]
    pub fn finish_len(&self) -> Samples {
        self.stft.finish_len()
    }

    /// Feeds a window of silence after the last input frame and writes the output it completes
    /// into `output`, as far as `output` reaches. Returns the frames written, at most
    /// [`finish_len`](Self::finish_len); what follows them is silence. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Output`] when `output` is not two channels. Nothing is processed then.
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
