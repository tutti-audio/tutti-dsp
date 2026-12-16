//! [`PhaseVocoder`]: time-scale modification of a stream, pulled by its output.

mod lock;
#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::FftNum;
use tutti_buffers::{ChannelCount, Float, Planes, PlanesMut};
use tutti_spectrum::Complex;
use tutti_units::{Latency, Samples};

use crate::{ColaGeometry, StftGeometry, StretchFactor};
use lock::PhaseLock;

/// What one [`process`](PhaseVocoder::process) call moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamCounts {
    /// The input frames taken: the first this many of the input view.
    pub consumed: Samples,
    /// The output frames written: the first this many of the output view. The rest is silence,
    /// written when the input ran out first.
    pub produced: Samples,
}

/// Where the stream stands, in the timeline of the input (which starts with the
/// [`latency`](PhaseVocoder::latency) frames of silence fed ahead) and of the output.
#[derive(Clone, Copy, Debug)]
struct Cursor {
    /// The input frames fed so far, the silence included.
    fed: usize,
    /// Where the next frame's window starts in the input, fractional.
    position: f64,
    /// The whole-sample start of the last frame, once there is one.
    last_start: Option<usize>,
    /// The output frames finished: the first output frame the next frame adds to.
    finished: usize,
    /// The output frames read out so far, never past `finished`.
    read: usize,
}

impl Cursor {
    /// The whole-sample start of the next frame: the position rounded, and past the last frame's
    /// start (a step under one sample steps one sample).
    fn next_start(&self) -> usize {
        let start = libm::round(self.position) as usize;
        self.last_start.map_or(start, |last| start.max(last + 1))
    }

    /// Advances over a frame that started at `start`: the position moves `step` through the input.
    fn frame_done(&mut self, start: usize, hop: usize, step: f64) {
        self.position += step;
        self.last_start = Some(start);
        self.finished += hop;
    }
}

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
/// input, `latency` frames late (Smith, "Constant Overlap-Add (COLA) Constraint").
///
/// Built on the control side: every buffer is sized there, and nothing after allocates. One phase
/// solution serves every channel, so a stereo image survives the stretch and identical channels
/// stay identical, bit for bit. The stretch applies at the next frame, with no flush: the phase
/// history carries on across a change.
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
/// let latency = vocoder.latency().samples().get();
///
/// let input: Vec<f64> = (0..1_024).map(|n| (n as f64 * 0.05).sin()).collect();
/// let mut output = vec![0.0; 1_024];
/// let counts = vocoder.process(Planes::mono(&input), PlanesMut::mono(&mut output));
/// assert_eq!(counts.produced.get(), 1_024);
/// assert!((output[latency + 500] - input[500]).abs() < 1e-9);
/// ```
pub struct PhaseVocoder<F: Float + FftNum> {
    geometry: StftGeometry,
    /// The analysis and synthesis window.
    window: Vec<F>,
    forward: Arc<dyn RealToComplex<F>>,
    inverse: Arc<dyn ComplexToReal<F>>,
    scratch: Vec<Complex<F>>,
    /// One frame in the time domain.
    frame: Vec<F>,
    /// One spectrum per channel.
    spectra: Vec<Vec<Complex<F>>>,
    lock: PhaseLock<F>,
    /// The input, one ring per channel, indexed by timeline sample modulo its length.
    input: Vec<Vec<F>>,
    /// The overlap-add sum, one ring per channel, and the squared window summed beside it.
    sum: Vec<Vec<F>>,
    energy: Vec<F>,
    /// The finished output, one ring per channel.
    finished: Vec<Vec<F>>,
    /// The summed squared window under which an output frame is silence rather than a quotient.
    energy_floor: F,
    cursor: Cursor,
    stretch: StretchFactor,
    /// How far a frame's window moves through the input per frame: `hop / stretch`, at most the
    /// window length.
    step: f64,
}

impl<F: Float + FftNum> fmt::Debug for PhaseVocoder<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhaseVocoder")
            .field("geometry", &self.geometry)
            .field("channels", &self.input.len())
            .field("stretch", &self.stretch)
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftNum> PhaseVocoder<F> {
    /// A vocoder of `width` channels on `geometry`, at [`StretchFactor::UNITY`].
    ///
    /// The stream starts with [`latency`](Self::latency) frames of silence ahead of the input, so
    /// at unity every call that is given `n` input frames can give `n` output frames, whatever the
    /// block size and wherever it falls on the hop.
    #[must_use]
    pub fn new(width: ChannelCount, geometry: ColaGeometry) -> Self {
        let geometry = StftGeometry::from(geometry);
        let (length, hop) = (geometry.length().get(), geometry.hop().get());
        let width = width.count();
        let mut planner = RealFftPlanner::<F>::new();
        let forward = planner.plan_fft_forward(length);
        let inverse = planner.plan_fft_inverse(length);
        let scratch = vec![
            Complex::new(F::ZERO, F::ZERO);
            forward.get_scratch_len().max(inverse.get_scratch_len())
        ];
        let window = geometry.window_coefficients::<F>();
        // The squared window summed over the frames that cover one output frame: constant, since
        // the geometry is constant-overlap-add, so read at the first sample of a hop.
        let full: f64 = (0..length / hop)
            .map(|m| {
                let w: f64 = window[m * hop].into();
                w * w
            })
            .sum();
        let zero = Complex::new(F::ZERO, F::ZERO);
        let bins = geometry.bins().get();
        let mut vocoder = Self {
            geometry,
            forward,
            inverse,
            scratch,
            frame: vec![F::ZERO; length],
            spectra: vec![vec![zero; bins]; width],
            lock: PhaseLock::new(bins),
            input: vec![vec![F::ZERO; (3 * length + 2 * hop + 8).next_power_of_two()]; width],
            sum: vec![vec![F::ZERO; length.next_power_of_two()]; width],
            energy: vec![F::ZERO; length.next_power_of_two()],
            finished: vec![vec![F::ZERO; hop.next_power_of_two()]; width],
            energy_floor: F::from_design(1e-3 * full),
            window,
            cursor: Cursor {
                fed: 0,
                position: 0.0,
                last_start: None,
                finished: 0,
                read: 0,
            },
            stretch: StretchFactor::UNITY,
            step: hop as f64,
        };
        vocoder.reset();
        vocoder
    }

    /// The frames from an input impulse to its output at unity: one window, which a frame waits to
    /// fill. A stretch moves where the impulse lands, not this figure.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.geometry.latency()
    }

    /// The stretch in force.
    #[must_use]
    pub fn stretch(&self) -> StretchFactor {
        self.stretch
    }

    /// Reads `stretch` from the next frame on; the phase history carries on. No allocation.
    ///
    /// A frame cannot step through the input by more than its own length, or the phase advance of
    /// a bin is no longer measurable: `hop / stretch` is held at the window length or below, which
    /// matters only to a hop that is a large part of the window (a rectangular window at a hop of
    /// its length).
    pub fn retarget(&mut self, stretch: StretchFactor) {
        let (length, hop) = (
            self.geometry.length().get() as f64,
            self.geometry.hop().get() as f64,
        );
        self.stretch = stretch;
        self.step = (hop / stretch.get()).min(length);
    }

    /// Back to silence at the stretch in force: the stream starts again, with
    /// [`latency`](Self::latency) frames of silence ahead of it.
    pub fn reset(&mut self) {
        for ring in self
            .input
            .iter_mut()
            .chain(&mut self.sum)
            .chain(&mut self.finished)
        {
            ring.fill(F::ZERO);
        }
        self.energy.fill(F::ZERO);
        self.lock.reset();
        self.cursor = Cursor {
            fed: self.latency().samples().get(),
            position: 0.0,
            last_start: None,
            finished: 0,
            read: 0,
        };
    }

    /// The input frames the next `output` frames take under the stretch in force, beyond the input
    /// already held. No allocation.
    ///
    /// A source whose stretch varies asks, reads exactly that many frames from wherever its
    /// cursor is, and calls [`process`](Self::process). Over a long run the figure is `output /
    /// stretch`; over a short one it differs by up to a window, since frames already held and a
    /// frame in flight count.
    #[must_use]
    pub fn input_needed(&self, output: Samples) -> Samples {
        let (length, hop) = (self.geometry.length().get(), self.geometry.hop().get());
        let mut cursor = self.cursor;
        let mut required = 0;
        let mut left = output.get();
        while left > 0 {
            if cursor.read == cursor.finished {
                let start = cursor.next_start();
                required = start + length;
                cursor.frame_done(start, hop, self.step);
            }
            let n = (cursor.finished - cursor.read).min(left);
            cursor.read += n;
            left -= n;
        }
        Samples::new(required.saturating_sub(self.cursor.fed))
    }

    /// Fills `output` from `input`, as far as the input reaches.
    ///
    /// Frames are taken from `input` as the output needs them; what the output does not need is
    /// kept up to the ring's room (about three windows) and counted in
    /// [`consumed`](StreamCounts::consumed), so the caller drops that many frames from the front of
    /// the input and no more. When the input is short of what `output` needs, the output is
    /// written as far as it reaches, the rest is silence, and [`produced`](StreamCounts::produced)
    /// says how far. The channels of `input` beyond the vocoder's width are ignored and those
    /// short of it read silence; the channels of `output` beyond it are silent. No allocation.
    pub fn process(&mut self, input: Planes<'_, F>, mut output: PlanesMut<'_, F>) -> StreamCounts {
        let wanted = output.frames().get();
        let supplied = input.frames().get();
        let (length, hop) = (self.geometry.length().get(), self.geometry.hop().get());
        let (mut consumed, mut produced) = (0, 0);
        while produced < wanted {
            if self.cursor.read == self.cursor.finished {
                let start = self.cursor.next_start();
                let required = start + length;
                if self.cursor.fed < required {
                    let take = (required - self.cursor.fed).min(supplied - consumed);
                    self.feed(&input, consumed, take);
                    consumed += take;
                    if self.cursor.fed < required {
                        break;
                    }
                }
                self.run_frame(start, hop);
            }
            let n = (self.cursor.finished - self.cursor.read).min(wanted - produced);
            self.read_out(&mut output, produced, n);
            produced += n;
        }
        let width = self.input.len();
        for c in 0..output.channels().count() {
            let silent = if c < width { produced } else { 0 };
            output.plane_mut(c)[silent..].fill(F::ZERO);
        }
        // What the output did not need, up to the ring's room.
        let room = self.input[0].len() - self.cursor.fed.saturating_sub(self.cursor.next_start());
        let keep = room.min(supplied - consumed);
        self.feed(&input, consumed, keep);
        StreamCounts {
            consumed: Samples::new(consumed + keep),
            produced: Samples::new(produced),
        }
    }

    /// Appends `count` frames of `input`, from `from`, to the input rings.
    fn feed(&mut self, input: &Planes<'_, F>, from: usize, count: usize) {
        for (c, ring) in self.input.iter_mut().enumerate() {
            let mask = ring.len() - 1;
            let plane = input.get_plane(c);
            for i in 0..count {
                ring[(self.cursor.fed + i) & mask] = plane.map_or(F::ZERO, |p| p[from + i]);
            }
        }
        self.cursor.fed += count;
    }

    /// Analyses the frame at `start`, solves its phases, rotates its spectrum and overlap-adds it,
    /// finishing one hop of output.
    fn run_frame(&mut self, start: usize, hop: usize) {
        let length = self.geometry.length().get();
        for (ring, spectrum) in self.input.iter().zip(&mut self.spectra) {
            let mask = ring.len() - 1;
            for (i, (x, &w)) in self.frame.iter_mut().zip(&self.window).enumerate() {
                *x = ring[(start + i) & mask] * w;
            }
            // The lengths are fixed at `new`, so the transform cannot refuse them.
            if self
                .forward
                .process_with_scratch(&mut self.frame, spectrum, &mut self.scratch)
                .is_err()
            {
                spectrum.fill(Complex::new(F::ZERO, F::ZERO));
            }
        }
        let hops = self.cursor.last_start.map(|last| (start - last, hop));
        let rotation = self.lock.solve(&self.spectra, hops, length);
        let norm = F::from_design(1.0 / length as f64);
        let mask = self.energy.len() - 1;
        for (c, spectrum) in self.spectra.iter_mut().enumerate() {
            for (bin, &rotate) in spectrum.iter_mut().zip(rotation) {
                *bin = *bin * rotate;
            }
            // A real signal's DC and Nyquist bins are real: the rotation makes them complex, and
            // the inverse takes their real part.
            spectrum[0].im = F::ZERO;
            if length.is_multiple_of(2) {
                spectrum[length / 2].im = F::ZERO;
            }
            if self
                .inverse
                .process_with_scratch(spectrum, &mut self.frame, &mut self.scratch)
                .is_err()
            {
                self.frame.fill(F::ZERO);
            }
            for (i, (&x, &w)) in self.frame.iter().zip(&self.window).enumerate() {
                self.sum[c][(self.cursor.finished + i) & mask] += x * norm * w;
            }
        }
        for (i, &w) in self.window.iter().enumerate() {
            self.energy[(self.cursor.finished + i) & mask] += w * w;
        }
        self.finish_hop(hop);
        self.cursor.frame_done(start, hop, self.step);
    }

    /// Finishes the hop of output at the cursor: each sum divided by the squared window beside it,
    /// written to the finished rings, and the slots cleared for the hop a window on.
    fn finish_hop(&mut self, hop: usize) {
        let mask = self.energy.len() - 1;
        let out_mask = self.finished[0].len() - 1;
        for t in self.cursor.finished..self.cursor.finished + hop {
            let energy = self.energy[t & mask];
            for (sum, finished) in self.sum.iter_mut().zip(&mut self.finished) {
                finished[t & out_mask] = if energy > self.energy_floor {
                    sum[t & mask] / energy
                } else {
                    F::ZERO
                };
                sum[t & mask] = F::ZERO;
            }
            self.energy[t & mask] = F::ZERO;
        }
    }

    /// Writes `count` finished output frames from the read cursor to `output` at `at`.
    fn read_out(&mut self, output: &mut PlanesMut<'_, F>, at: usize, count: usize) {
        let mask = self.finished[0].len() - 1;
        for (c, ring) in self
            .finished
            .iter()
            .enumerate()
            .take(output.channels().count())
        {
            let out = &mut output.plane_mut(c)[at..at + count];
            for (i, y) in out.iter_mut().enumerate() {
                *y = ring[(self.cursor.read + i) & mask];
            }
        }
        self.cursor.read += count;
    }
}
