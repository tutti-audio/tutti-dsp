//! [`PhaseVocoder`]: time-scale modification of a stream: the caller asks for output frames and the
//! vocoder takes the input it needs.

pub(crate) mod lock;
#[cfg(test)]
mod tests;

use std::fmt;

use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_units::{Latency, Samples, StretchFactor, Tail};

use crate::stft::StreamCounts;
use crate::{ColaGeometry, FftFloat, Stft};
use lock::PhaseLock;

/// A phase vocoder over `width` channels in the float `F`: time-scale modification by overlap-add
/// of frames whose phases are carried forward from bin to bin.
///
/// Julius O. Smith, *Spectral Audio Signal Processing*, "Time Scale Modification" and "Overlap-Add
/// (OLA) STFT Processing". Frames of the input are windowed and transformed at a position that
/// moves `hop / stretch` per frame (the analysis hop `Ra`), each is rotated bin by bin so its
/// partials continue where the last frame's left off after the synthesis hop `Rs = hop`, and the
/// frames are inverse-transformed, windowed and added at the geometry's hop. Each output frame is
/// divided by the squared window summed over the frames that cover it. At [`StretchFactor::UNITY`]
/// the analysis and synthesis hops are equal, the rotation is the identity and the output is the
/// input, `latency` frames late (the squared window sums to a constant: [`ColaGeometry`]).
///
/// Built on the control side: every buffer is sized there, and nothing after allocates. One phase
/// solution serves every channel, so a stereo image survives the stretch and identical channels
/// stay identical, bit for bit. The stretch applies from the next output frame read, with no restart: the
/// phase history carries on across a change.
///
/// A non-finite input sample reaches the output for the frames whose windows hold it, and the
/// vocoder's phase history is forgotten after the frame that read it: nothing latches and no reset
/// is needed.
///
/// # Examples
///
/// At unity the output is the input after the latency:
///
/// ```
/// use tutti_buffers::{BlockMismatch, ChannelCount, Planes, PlanesMut};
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
/// let latency = vocoder.latency().samples().get();
///
/// let input: Vec<f64> = (0..1_024).map(|n| (n as f64 * 0.05).sin()).collect();
/// let mut output = vec![0.0; 1_024];
/// let counts = vocoder.process(Planes::mono(&input), PlanesMut::mono(&mut output)).unwrap();
/// assert_eq!(counts.produced.get(), 1_024);
/// assert!((output[latency + 500] - input[500]).abs() < 1e-9);
/// ```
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
    /// A vocoder of `width` channels on `geometry`, at [`StretchFactor::UNITY`].
    ///
    /// The stream starts with [`latency`](Self::latency) frames of silence ahead of the input, so
    /// at unity every call that is given `n` input frames can give `n` output frames, whatever the
    /// block size and wherever it falls on the hop.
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

    /// The channels of every block the vocoder takes and writes.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.stft.width()
    }

    /// The frames from an input impulse to its output at unity: one window, which a frame waits to
    /// fill. A stretch moves where the impulse lands, not this figure.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.stft.latency()
    }

    /// The stretch in force.
    #[must_use]
    pub fn stretch(&self) -> StretchFactor {
        self.stretch
    }

    /// The frames the response to an input impulse reaches past the output frame the stream's
    /// clock reaches it on: a window, then silence. A ceiling, never short of the response.
    ///
    /// An impulse at stream position `p` (the input frame plus the [`latency`](Self::latency))
    /// is reached by the clock at output frame `stretch * p`, rounded up. The clock moves
    /// `1 / stretch` input frames per output frame and a frame starts at that position rounded
    /// to a whole sample, so the last frame that holds the impulse starts under `stretch / 2`
    /// output frames past that one, and writes a window less one frame beyond its start. The
    /// figure is `window - 2 + ceil(stretch / 2)`: a window less one up to a stretch of 2, a frame
    /// more up to 4. Nothing follows it but silence, exactly: a frame that holds none of the
    /// impulse has a zero spectrum, which the phase rotation leaves zero.
    ///
    /// The figure is for the stretch in force; read it again after [`retarget`](Self::retarget).
    /// At unity it is [`Stft::tail`]'s.
    #[must_use]
    pub fn tail(&self) -> Tail {
        let rounding = (0.5 * self.stretch.get()).ceil() as usize;
        match (self.stft.length() + rounding).saturating_sub(2) {
            0 => Tail::None,
            frames => Tail::Finite(Samples::new(frames)),
        }
    }

    /// Reads `stretch` from the next output frame on; the phase history carries on. No
    /// allocation.
    ///
    /// The input position moves `1 / stretch` frames per output frame read, so a stretch that
    /// changes between calls moves it by the integral of what was in force, whatever the blocks.
    /// A frame cannot step through the input by more than its own length, or the phase advance of
    /// a bin is no longer measurable: the rate is clamped to `window / hop` input frames per output
    /// frame or below, which is the stretch's own floor of `hop / window`. A Hann, Hamming or
    /// Blackman geometry has `hop / window` of a quarter or less and so never reaches the hold; a
    /// rectangular window at a hop above a quarter of its length does, and a stretch under
    /// `hop / window` then reads as that figure.
    pub fn retarget(&mut self, stretch: StretchFactor) {
        let geometry = self.stft.geometry().geometry();
        let (length, hop) = (geometry.length().get() as f64, geometry.hop().get() as f64);
        self.stretch = stretch;
        self.stft.set_rate((1.0 / stretch.get()).min(length / hop));
    }

    /// Back to silence at the stretch in force: the stream starts again, with
    /// [`latency`](Self::latency) frames of silence ahead of it.
    pub fn reset(&mut self) {
        self.lock.reset();
        self.stft.reset();
    }

    /// The input frames the next `output` frames take under the stretch in force, beyond the input
    /// already given. Allocates nothing.
    ///
    /// A source whose stretch varies asks, reads exactly that many frames from wherever its
    /// cursor is, and calls [`process`](Self::process). The figure is at most `output / stretch`
    /// plus `min(4 * hop, window) + 1` frames: the frames already given cover the frame in flight,
    /// which sits up to a hop of output behind the position the output has reached (a hop of
    /// output is at most `4 * hop` frames of input, at the stretch of 0.25, and a window at most),
    /// and the position is rounded to a whole sample. The bound is stated in frames and holds at
    /// any stretch, and across a change of stretch between calls, for a hop of at least `1 /
    /// stretch` frames. Over a long run the figure is `output / stretch`.
    #[must_use]
    pub fn input_needed(&self, output: Samples) -> Samples {
        self.stft.input_needed_at(output.get())
    }

    /// Fills `output` from `input`, as far as the input reaches.
    ///
    /// Frames are taken from `input` as the output needs them; what the output does not need is
    /// kept up to the ring's room (about three windows) and counted in
    /// [`consumed`](StreamCounts::consumed), so the caller drops that many frames from the front of
    /// the input and no more. When the input is short of what `output` needs, the output is
    /// written as far as it reaches, the rest is silence, and [`produced`](StreamCounts::produced)
    /// says how far. Allocates nothing.
    ///
    /// The stream ends at the last input frame: the last window of it comes out only after
    /// [`finish`](Self::finish), as an offline bounce needs.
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
        let lock = &mut self.lock;
        let (length, hop) = (self.stft.length(), self.stft.hop());
        self.stft
            .process_with(input, output, &mut |frame, spectra| {
                lock.rotate(&frame, spectra, length, hop);
            })
    }

    /// Back to silence like [`reset`](Self::reset), with the stream starting at the first input
    /// frame given: no silence leads it. A caller that holds the signal's own history starts a
    /// stream on it, feeding the history from `window` frames before the place it wants to hear.
    ///
    /// Frame `k` of the output is then the input's frame `k` at unity (the window's lookahead is
    /// the caller's to read ahead of), and the output over the first `window` frames is a ramp: the
    /// analysis frames that overlap it began before the history did. From frame `window` on it is
    /// steady, as a stream that had run all along. The frames whose output lies wholly inside the
    /// ramp need no synthesis ([`discard`](Self::discard)).
    pub fn start_at_history(&mut self) {
        self.reset();
        self.stft.start_at_history();
    }

    /// Runs the stream `output` frames on as [`process`](Self::process) would, without the
    /// synthesis: each frame is analysed and its phases solved, and nothing is inverse-transformed,
    /// windowed, overlap-added or read out.
    ///
    /// After `discard` the cursors, the phase history and the frames taken are those `process`
    /// over the same input and the same `output` leaves, wherever in a stream it is called: the
    /// phases are as if the frames had been synthesised. What differs is the overlap-add: the
    /// frames run here added nothing to it, and the hops they would have finished are cleared (so
    /// nothing from earlier frames wraps into a later hop), so the output of the next window of
    /// frames is short of the frames that would have overlapped it, and from there on it is
    /// `process`'s. The counts are `process`'s: `produced` is the output frames discarded. No
    /// allocation.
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
        let lock = &mut self.lock;
        let (length, hop) = (self.stft.length(), self.stft.hop());
        self.stft
            .discard_with(input, output.get(), &mut |frame, spectra| {
                lock.rotate(&frame, spectra, length, hop);
            })
    }

    /// The output frames [`finish`](Self::finish) gives now.
    #[must_use]
    pub fn finish_len(&self) -> Samples {
        self.stft.finish_len()
    }

    /// Feeds a window of silence after the last input frame and writes the output it completes
    /// into `output`, as far as `output` reaches: the last window of the input comes out.
    ///
    /// Call it once the last input frame has been taken (every frame the caller has is counted in
    /// [`consumed`](StreamCounts::consumed)), with `output` of at least
    /// [`finish_len`](Self::finish_len) frames. Returns the frames written; what follows them is
    /// silence. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Output`] when `output` is not [`width`](Self::width) channels. Nothing is
    /// processed then.
    pub fn finish(&mut self, output: PlanesMut<'_, F>) -> Result<Samples, BlockMismatch> {
        let lock = &mut self.lock;
        let (length, hop) = (self.stft.length(), self.stft.hop());
        // The finish hands the hook the same frames the stream would.
        self.stft.finish_with(output, &mut |frame, spectra| {
            lock.rotate(&frame, spectra, length, hop);
        })
    }
}
