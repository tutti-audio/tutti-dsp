pub(crate) mod lock;
#[cfg(test)]
mod tests;

use std::fmt;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut, StreamCounts};
use tutti_units::{Latency, Samples, StretchFactor, Tail};

use crate::{ColaGeometry, FftFloat, Stft};
use lock::PhaseLock;

/// Makes a sound longer or shorter without changing its pitch.
///
/// Playing a recording slower also lowers it. A phase vocoder avoids that: it reads overlapping
/// frames of the input closer together or further apart than it writes them. It then adjusts each
/// bin's phase, where the wave is in its cycle, so the waves still join up.
///
/// The stretch is the output length over the input length: 2 is twice as long. You ask for output,
/// and [`input_needed`](Self::input_needed) says how much input that takes.
///
/// # Examples
///
/// At unity stretch the output is the input, one window late:
///
/// ```
/// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_stft::{ColaGeometry, HopSize, PhaseVocoder, StftGeometry, WindowLength};
/// use tutti_units::{SampleRate, Samples};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(256)).unwrap(),
///     HopSize::new(Samples::new(64)).unwrap(),
/// );
/// let mut vocoder =
///     PhaseVocoder::<f64>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry).unwrap());
/// let latency = vocoder.latency().get().get();
///
/// let input: Vec<f64> = (0..1_024).map(|n| (n as f64 * 0.05).sin()).collect();
/// let mut output = vec![0.0; 1_024];
/// let counts = vocoder.process(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// assert_eq!(counts.produced.get(), 1_024);
/// assert!((output[latency + 500] - input[500]).abs() < 1e-9);
/// ```
///
/// # What happens to stereo?
///
/// One phase correction is worked out for all channels. So a stereo image survives the stretch, and
/// identical channels stay identical, bit for bit.
///
/// # What happens to bad input?
///
/// A NaN or infinity reaches the output only for the frames that contain it. The phase history is
/// then dropped, so no [`restart`](Self::restart) is needed.
///
/// # Allocation
///
/// [`new`](Self::new) allocates everything. Nothing after that allocates.
///
/// # Background
///
/// This is time scale modification by overlap-add, as in Julius O. Smith, *Spectral Audio Signal
/// Processing*, "Time Scale Modification". Input frames are read every `hop / stretch` samples and
/// written every `hop` samples. Bins near a spectral peak keep their phase relative to it, the
/// "identity phase locking" of Laroche and Dolson (1999).
#[derive(Clone)]
pub struct PhaseVocoder<F: Float + FftFloat> {
    pub(crate) stft: Stft<F>,
    pub(crate) lock: PhaseLock<F>,
    stretch: StretchFactor,
}

impl<F: Float + FftFloat> fmt::Debug for PhaseVocoder<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhaseVocoder")
            .field("stft", &self.stft)
            .field("stretch", &self.stretch)
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat> PhaseVocoder<F> {
    /// Creates a vocoder of `width` channels at [`StretchFactor::UNITY`].
    ///
    /// The stream starts with [`latency`](Self::latency) frames of silence ahead of the input. So
    /// at unity a call given `n` input frames can give `n` output frames, at any block size.
    ///
    /// See [`PhaseVocoder`] for an example.
    #[must_use]
    pub fn new(width: ChannelCount, geometry: ColaGeometry) -> Self {
        Self::from_stft(Stft::new(width, geometry))
    }

    /// A vocoder over the engine `stft`, at unity.
    pub(crate) fn from_stft(stft: Stft<F>) -> Self {
        let bins = stft.geometry().geometry().bins().get();
        Self {
            stft,
            lock: PhaseLock::new(bins),
            stretch: StretchFactor::UNITY,
        }
    }

    /// Returns the number of channels, in and out.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.stft.width()
    }

    /// Returns the delay from an input impulse to its output at unity: one window.
    ///
    /// A stretch moves where the impulse lands, but does not change this figure.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.stft.latency()
    }

    /// Returns the stretch in use.
    #[must_use]
    pub fn stretch(&self) -> StretchFactor {
        self.stretch
    }

    /// Returns how long output can continue past an input impulse, at the current stretch.
    ///
    /// It is `window - 2 + ceil(stretch / 2)` frames, and then the output is exactly silent. It is
    /// an upper bound, never shorter than the real response. At unity it equals [`Stft::tail`].
    /// Read it again after [`retarget`](Self::retarget).
    ///
    /// The frames are counted from where the impulse lands. That is `stretch * p` for an impulse at
    /// input frame `p - latency`. The `stretch / 2` allows for each frame's start being rounded to
    /// a whole sample.
    #[must_use]
    pub fn tail(&self) -> Tail {
        let rounding = (0.5 * self.stretch.get()).ceil() as usize;
        match (self.stft.length() + rounding).saturating_sub(2) {
            0 => Tail::None,
            frames => Tail::Finite(Samples::new(frames)),
        }
    }

    /// Changes the stretch from the next output frame on, with no restart.
    ///
    /// A frame may move at most its own length through the input. Past that the phases cannot be
    /// measured, so a stretch below `hop / window` acts as that value. With Hann, Hamming or
    /// Blackman that limit is at or below 0.25, the lowest stretch there is. It allocates nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, PhaseVocoder, StftGeometry, WindowLength};
    /// use tutti_units::{SampleRate, Samples, StretchFactor};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::new(48_000.0).unwrap(),
    ///     WindowLength::new(Samples::new(1_024)).unwrap(),
    ///     HopSize::new(Samples::new(256)).unwrap(),
    /// );
    /// let mut vocoder = PhaseVocoder::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry)?);
    /// vocoder.retarget(StretchFactor::new(2.0).unwrap());
    ///
    /// // Twice as long, so 512 output frames take about half as much input.
    /// let needed = vocoder.input_needed(Samples::new(512));
    /// let source = vec![0.25f32; needed.get()];
    /// let mut out = vec![0.0f32; 512];
    /// let counts = vocoder.process(Planes::mono(&source), PlanesMut::mono(&mut out))?;
    /// assert_eq!((counts.consumed, counts.produced), (needed, Samples::new(512)));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn retarget(&mut self, stretch: StretchFactor) {
        let geometry = self.stft.geometry().geometry();
        let (length, hop) = (geometry.length().get() as f64, geometry.hop().get() as f64);
        self.stretch = stretch;
        self.stft.set_rate((1.0 / stretch.get()).min(length / hop));
    }

    /// Restarts the stream from silence, keeping the stretch: the first window starts at the next
    /// input sample.
    ///
    /// [`reset`](Self::reset) keeps the place in time instead.
    pub fn restart(&mut self) {
        self.lock.reset();
        self.stft.restart();
    }

    /// Forgets all that was heard, keeping the stretch and the place in time.
    ///
    /// The frames go on falling on the input samples they would have fallen on, as from a stream
    /// that had heard silence long enough for everything before to end. It is for a stream that
    /// goes on. After the end of one, use [`restart`](Self::restart).
    pub fn reset(&mut self) {
        self.lock.silence();
        self.stft.reset();
    }

    /// Returns how many more input frames the next `output` frames take.
    ///
    /// Ask, read exactly that many from your source, then call [`process`](Self::process). Over a
    /// long run the figure averages `output / stretch`. One call is at most that plus
    /// `min(4 * hop, window) + 1`, given a hop of at least `1 / stretch` frames. It allocates
    /// nothing.
    ///
    /// See [`retarget`](Self::retarget) for an example.
    #[must_use]
    pub fn input_needed(&self, output: Samples) -> Samples {
        self.stft.input_needed_at(output.get())
    }

    /// Fills `output` from `input`, as far as the input reaches.
    ///
    /// The call takes input as the output needs it. Extra input is kept, up to about three windows.
    /// [`consumed`](StreamCounts::consumed) says how many frames to drop from the front of your
    /// input. If the input runs short, the rest of `output` is silence and
    /// [`produced`](StreamCounts::produced) says where it begins. It allocates nothing.
    ///
    /// The last window of a stream comes out only after [`finish`](Self::finish).
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] or [`BlockMismatch::Output`] when a block does not have
    /// [`width`](Self::width) channels. Nothing is processed then.
    ///
    /// See [`PhaseVocoder`] for an example.
    pub fn process(
        &mut self,
        input: Planes<'_, F>,
        output: PlanesMut<'_, F>,
    ) -> Result<StreamCounts, BlockMismatch> {
        let lock = &mut self.lock;
        let (length, hop) = (self.stft.length(), self.stft.hop());
        self.stft
            .process_with(input, output, &mut |frame, spectra| {
                lock.rotate(&frame, spectra, length, hop);
            })
    }

    /// Restarts the stream at the first input frame given, with no silence ahead of it.
    ///
    /// It works as [`Stft::start_at_history`]: feed from one window before the place you want to
    /// hear. The first window of output ramps in.
    pub fn start_at_history(&mut self) {
        self.restart();
        self.stft.start_at_history();
    }

    /// Runs the stream on by `output` frames without producing them.
    ///
    /// Phases are worked out as if the frames had been made, so what follows is in step. The counts
    /// are those [`process`](Self::process) would return. The next window of output is missing the
    /// skipped frames' share of the overlap. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] when `input` does not have [`width`](Self::width) channels.
    /// Nothing is processed then.
    ///
    /// See [`Stft::discard`] for an example.
    pub fn discard(
        &mut self,
        input: Planes<'_, F>,
        output: Samples,
    ) -> Result<StreamCounts, BlockMismatch> {
        let lock = &mut self.lock;
        let (length, hop) = (self.stft.length(), self.stft.hop());
        self.stft
            .discard_with(input, output.get(), &mut |frame, spectra| {
                lock.rotate(&frame, spectra, length, hop);
            })
    }

    /// Returns how many frames [`finish`](Self::finish) would give now.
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
    /// See [`Stft::finish`] for an example.
    pub fn finish(&mut self, output: PlanesMut<'_, F>) -> Result<Samples, BlockMismatch> {
        let lock = &mut self.lock;
        let (length, hop) = (self.stft.length(), self.stft.hop());
        // The finish hands the hook the same frames the stream would.
        self.stft.finish_with(output, &mut |frame, spectra| {
            lock.rotate(&frame, spectra, length, hop);
        })
    }
}
