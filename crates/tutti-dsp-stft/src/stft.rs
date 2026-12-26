#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use tutti_buffers::{BlockMismatch, ChannelCount, Float, Planes, PlanesMut, StreamCounts};
use tutti_spectrum::{Bin, Complex, FrameCount, FrameIndex, Grid, GridViewMut};
use tutti_units::{Latency, Real, Samples, Tail};

use crate::{ColaGeometry, FftFloat, StftGeometry};

/// What the engine tells a hook about the frame in hand, beyond its index.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameContext {
    /// The frame's position in the stream, counted from the last reset.
    pub index: FrameIndex,
    /// The whole samples the frame's window moved from the last frame's, once there is one.
    pub analysis_hop: Option<usize>,
}

/// The input position of the next frame: `anchor + (since + extra) * rate`, one product, so a
/// position depends on the frames read and not on how the reads were split into calls. A change
/// of `rate` folds what was read at the old rate into `anchor`.
#[derive(Clone, Copy, Debug)]
struct Clock {
    /// The input frames the position has fallen behind the integral of the rate, which a frame
    /// that would step past its window leaves.
    slip: f64,
    anchor: f64,
    /// The output frames read since `anchor`.
    since: usize,
    /// The input frames one output frame takes.
    rate: f64,
}

impl Clock {
    const START: Self = Self {
        slip: 0.0,
        anchor: 0.0,
        since: 0,
        rate: 1.0,
    };

    /// The position `ahead` whole output frames and `extra` fractional ones past the frames read.
    fn position_at(&self, ahead: usize, extra: f64) -> f64 {
        self.anchor + ((self.since + ahead) as f64 + extra) * self.rate
    }

    fn set_rate(&mut self, rate: f64) {
        if rate != self.rate {
            self.anchor += self.since as f64 * self.rate;
            self.since = 0;
            self.rate = rate;
        }
    }
}

/// Where the stream stands, in the timeline of the input (which starts with the
/// [`latency`](Stft::latency) frames of silence fed ahead) and of the output.
#[derive(Clone, Copy, Debug)]
struct Cursor {
    /// The input frames fed so far, the silence included.
    fed: usize,
    /// The whole-sample start of the last frame, once there is one.
    last_start: Option<usize>,
    /// The output frames finished: the first output frame the next frame adds to.
    finished: usize,
    /// The frames run since the last reset.
    frames: usize,
    /// The output frames read out so far by [`Stft::process`], never past `finished`.
    read: usize,
}

impl Cursor {
    /// The whole-sample start of a frame at input position `position`: the position rounded, and
    /// past the last frame's start (a step under one sample steps one sample).
    fn next_start(&self, position: f64) -> usize {
        let start = Real::round(position.max(0.0)) as usize;
        self.last_start.map_or(start, |last| start.max(last + 1))
    }
}

/// Where a frame's input comes from: a view, or silence.
pub(crate) struct Feed<'a, 'b, F: Float + FftFloat> {
    planes: Option<&'a Planes<'b, F>>,
    taken: usize,
    limit: usize,
}

impl<'a, 'b, F: Float + FftFloat> Feed<'a, 'b, F> {
    /// The frames of `planes`.
    pub(crate) fn planes(planes: &'a Planes<'b, F>) -> Self {
        Self {
            planes: Some(planes),
            taken: 0,
            limit: planes.frames().get(),
        }
    }

    /// `frames` frames of silence.
    pub(crate) fn silence(frames: usize) -> Self {
        Self {
            planes: None,
            taken: 0,
            limit: frames,
        }
    }

    /// The frames not taken yet.
    pub(crate) fn left(&self) -> usize {
        self.limit - self.taken
    }

    /// The frames taken so far.
    pub(crate) fn taken(&self) -> usize {
        self.taken
    }
}

/// The streaming short-time Fourier transform over `width` channels in the float `F`: the
/// analysis, a hook over the bins of each frame, and the synthesis, as one pass.
///
/// Julius O. Smith, *Spectral Audio Signal Processing*, "Overlap-Add (OLA) STFT Processing": each
/// frame of the input is windowed, transformed, handed to a hook, inverse-transformed, windowed
/// again and added at the geometry's hop; each output frame is divided by the squared window summed
/// over the frames that cover it. The analysis hop equals the synthesis hop, so a hook that leaves
/// the bins alone returns the input, [`latency`](Self::latency) frames late (the squared window
/// sums to a constant: [`ColaGeometry`]); a hook that changes them is a spectral effect (a filter,
/// a gate, a freeze, a denoiser) whose figures are the bins'.
///
/// The hook sees each frame once, as a [`GridViewMut`] whose rows are the channels (each row a
/// [`SpectrumMut`](tutti_spectrum::SpectrumMut) of [`bins`](StftGeometry::bins) bins), between
/// the forward and the inverse transform. The bins are the transform of the windowed frame as it
/// is, not scaled: a sinusoid of amplitude `A` on a bin centre reads `A / 2` times the
/// geometry's [`magnitude_gain`](StftGeometry::magnitude_gain). A real signal's DC and Nyquist
/// bins are real: the imaginary part a hook leaves on them is dropped.
///
/// Everything is allocated by [`new`](Self::new); processing allocates nothing unless the hook
/// does.
///
/// # Examples
///
/// A hook that removes every bin above a cutoff:
///
/// ```
/// use tutti_buffers::{BlockMismatch, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_stft::{ColaGeometry, HopSize, Stft, StftGeometry, WindowLength};
/// use tutti_spectrum::Complex;
/// use tutti_units::{SampleRate, Samples};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(256)).unwrap(),
///     HopSize::new(Samples::new(64)).unwrap(),
/// );
/// let mut stft = Stft::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry).unwrap());
///
/// let input = vec![0.5f32; 512];
/// let mut output = vec![0.0f32; 512];
/// let counts = stft.process(
///     Planes::mono(&input),
///     PlanesMut::mono(&mut output),
///     |_, mut spectra| {
///         for mut row in spectra.rows_mut() {
///             row.as_mut_slice()[32..].fill(Complex::new(0.0, 0.0));
///         }
///     },
/// ).unwrap();
/// assert_eq!(counts.produced.get(), 512);
/// ```
#[derive(Clone)]
pub struct Stft<F: Float + FftFloat> {
    cola: ColaGeometry,
    geometry: StftGeometry,
    /// The analysis and synthesis window.
    window: Vec<F>,
    forward: Arc<dyn RealToComplex<F>>,
    inverse: Arc<dyn ComplexToReal<F>>,
    scratch: Vec<Complex<F>>,
    /// One frame in the time domain.
    frame: Vec<F>,
    /// One spectrum per channel of the wider side: the frames of the grid are the channels.
    spectra: Grid<Complex<F>, Bin>,
    /// The input, one ring per channel, indexed by timeline sample modulo its length.
    input: Vec<Vec<F>>,
    /// The overlap-add sum, one ring per channel, and the squared window summed beside it.
    sum: Vec<Vec<F>>,
    energy: Vec<F>,
    /// The finished output, one ring per channel.
    finished: Vec<Vec<F>>,
    /// The summed squared window under which an output frame is silence rather than a quotient.
    energy_floor: F,
    /// The silence the stream is led with beyond the window's.
    lead: usize,
    /// Whether the frames run are analysed and handed to the hook but not synthesised.
    discarding: bool,
    cursor: Cursor,
    clock: Clock,
}

impl<F: Float + FftFloat> fmt::Debug for Stft<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Stft")
            .field("geometry", &self.geometry)
            .field("channels", &self.input.len())
            .field("outputs", &self.sum.len())
            .finish_non_exhaustive()
    }
}

impl<F: Float + FftFloat> Stft<F> {
    /// A transform of `width` channels on `geometry`.
    ///
    /// The stream starts with [`latency`](Self::latency) frames of silence ahead of the input, so
    /// every call that is given `n` input frames can give `n` output frames, whatever the block
    /// size and wherever it falls on the hop.
    #[must_use]
    pub fn new(width: ChannelCount, geometry: ColaGeometry) -> Self {
        Self::with_outputs(width, width, geometry)
    }

    /// A transform that reads `inputs` channels and writes `outputs` on `geometry`, so a hook can
    /// make several signals from one analysis of its input, or one from several.
    ///
    /// The hook's `spectra` has one row per channel of the wider side. The first `inputs` rows
    /// hold the input's spectra and those past them are zero, and the first `outputs` rows are
    /// what the inverse transform makes the output from. With `inputs` equal to `outputs` this is
    /// [`new`](Self::new).
    #[must_use]
    pub fn with_outputs(
        inputs: ChannelCount,
        outputs: ChannelCount,
        geometry: ColaGeometry,
    ) -> Self {
        Self::build(inputs, outputs, geometry, geometry.hop().get(), 0)
    }

    /// A transform whose finished-output ring holds `finished_len` frames (rounded up to a power
    /// of two) and whose stream is led with `lead` frames of silence beyond the window's.
    pub(crate) fn with_finished_len(
        width: ChannelCount,
        geometry: ColaGeometry,
        finished_len: usize,
        lead: usize,
    ) -> Self {
        Self::build(width, width, geometry, finished_len, lead)
    }

    /// A transform given each frame's window by [`run_window`](Self::run_window), which keeps no
    /// input.
    pub(crate) fn windowed(width: ChannelCount, geometry: ColaGeometry) -> Self {
        let mut stft = Self::new(width, geometry);
        stft.input.iter_mut().for_each(|ring| *ring = Vec::new());
        stft
    }

    /// Back to no frame run: the overlap-add and the finished output are cleared.
    pub(crate) fn clear(&mut self) {
        self.reset();
    }

    /// The finished output frames not read yet.
    pub(crate) fn unread(&self) -> usize {
        self.cursor.finished.saturating_sub(self.cursor.read)
    }

    /// Passes over `frames` output frames from the first: they are never read.
    pub(crate) fn skip_output(&mut self, frames: usize) {
        self.cursor.read = frames;
    }

    /// Reads up to the finished output into `output`, and returns the frames written.
    pub(crate) fn read_finished(&mut self, output: &mut PlanesMut<'_, F>) -> usize {
        let count = self.unread().min(output.frames().get());
        self.read_out(output, 0, count);
        count
    }

    fn build(
        inputs: ChannelCount,
        outputs: ChannelCount,
        geometry: ColaGeometry,
        finished_len: usize,
        lead: usize,
    ) -> Self {
        let cola = geometry;
        let geometry = geometry.geometry();
        let (length, hop) = (geometry.length().get(), geometry.hop().get());
        let (inputs, outputs) = (inputs.count(), outputs.count());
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
        let mut stft = Self {
            cola,
            geometry,
            forward,
            inverse,
            scratch,
            frame: vec![F::ZERO; length],
            spectra: Grid::filled(zero, FrameCount::new(inputs.max(outputs)), geometry.bins()),
            input: vec![
                vec![F::ZERO; (3 * length + 2 * hop + 8 + lead).next_power_of_two()];
                inputs
            ],
            sum: vec![vec![F::ZERO; length.next_power_of_two()]; outputs],
            energy: vec![F::ZERO; length.next_power_of_two()],
            finished: vec![vec![F::ZERO; finished_len.max(hop).next_power_of_two()]; outputs],
            energy_floor: F::from_design(1e-3 * full),
            window,
            lead,
            discarding: false,
            cursor: Cursor {
                fed: 0,
                last_start: None,
                finished: 0,
                frames: 0,
                read: 0,
            },
            clock: Clock::START,
        };
        stft.reset();
        stft
    }

    /// The geometry the transform runs on.
    #[must_use]
    pub fn geometry(&self) -> ColaGeometry {
        self.cola
    }

    /// The frames from an input impulse to its output: one window, which a frame waits to fill.
    ///
    /// # Panics
    ///
    /// If the window and its lead are longer than a [`Latency`] holds, `2^32 - 1` frames, a length
    /// whose transform no memory fits.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::new(Samples::new(self.geometry.length().get() + self.lead))
            .expect("a window and its lead are far under 2^32 frames, as the window's FFT must fit in memory")
    }

    /// The frames the response to an input impulse reaches past the frame it lands on, beyond
    /// [`latency`](Self::latency): a window less one, then silence.
    ///
    /// An impulse at stream position `p` (the input frame plus the latency) is in the frames
    /// that start at or before `p` and a window before it, on the hop grid. The last of them
    /// writes its output up to `p + window - 1`, and a hook that moves what it finds in a frame
    /// to the frame's end (a delay of `window - 1`) reaches it. From the next frame on every
    /// frame it sees is zero, and a zero spectrum gives zero output, exactly. A hook that
    /// leaves the bins or scales them returns the impulse at `p` alone; the figure is the
    /// ceiling over every hook, the response a hook with no memory of its own can give.
    ///
    /// A hook with a state of its own (a smoothing, a frozen spectrum) rings as that state does,
    /// which this figure does not cover. A single-sample window has no tail.
    #[must_use]
    pub fn tail(&self) -> Tail {
        match self.geometry.length().get() - 1 {
            0 => Tail::None,
            frames => Tail::Finite(Samples::new(frames)),
        }
    }

    /// Back to silence: the stream starts again, with [`latency`](Self::latency) frames of
    /// silence ahead of it.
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
        self.cursor = Cursor {
            fed: self.latency().get().get(),
            last_start: None,
            finished: 0,
            frames: 0,
            read: 0,
        };
        self.clock.anchor = 0.0;
        self.clock.since = 0;
        self.clock.slip = 0.0;
    }

    /// Back to silence like [`reset`](Self::reset), with the stream starting at the first input
    /// frame given: no silence leads it. A caller that holds the signal's own history starts a
    /// stream on it, feeding the history from `window` frames before the place it wants to hear.
    ///
    /// Frame `k` of the output is then the input's frame `k` (the window's lookahead is the
    /// caller's to read ahead of), and the output over the first `window` frames is a ramp: the
    /// analysis frames that overlap it began before the history did. From frame `window` on it is
    /// steady, as a stream that had run all along. The frames whose output lies wholly inside the
    /// ramp need no synthesis: [`discard`](Self::discard) runs them without it.
    pub fn start_at_history(&mut self) {
        self.reset();
        self.cursor.fed = 0;
    }

    /// The input frames the next `output` frames take, beyond the input already given. No
    /// allocation.
    ///
    /// The analysis hop is the synthesis hop, so over a long run the figure is `output`; over a
    /// short one it differs by up to a window, since frames already given and a frame in flight
    /// count.
    #[must_use]
    pub fn input_needed(&self, output: Samples) -> Samples {
        self.input_needed_at(output.get())
    }

    /// The input frames the next `output` frames take at the input rate in force.
    pub(crate) fn input_needed_at(&self, output: usize) -> Samples {
        let (length, hop) = (self.geometry.length().get(), self.geometry.hop().get());
        let (mut finished, mut read, mut last_start) = (
            self.cursor.finished,
            self.cursor.read,
            self.cursor.last_start,
        );
        let mut required = 0;
        let mut slip = self.clock.slip;
        let mut left = output;
        while left > 0 {
            if read == finished {
                let start = self.place(last_start, read - self.cursor.read, 0.0, &mut slip);
                required = start + length;
                last_start = Some(start);
                finished += hop;
            }
            let n = (finished - read).min(left);
            read += n;
            left -= n;
        }
        Samples::new(required.saturating_sub(self.cursor.fed))
    }

    /// Sets the input frames one output frame takes: the next frame's position moves by that
    /// per output frame read. Applies from the frames read from now on.
    pub(crate) fn set_rate(&mut self, rate: f64) {
        self.clock.set_rate(rate);
    }

    /// Reads `input`, writes `output`, and calls `hook(frame, spectra)` once for every analysis
    /// frame, between the forward and the inverse transform, as far as the input reaches. `frame`
    /// counts the frames since the last [`reset`](Self::reset); `spectra` has one row per channel
    /// ([`with_outputs`](Self::with_outputs) says which when the two sides differ), and the edits
    /// the hook makes to it are what the inverse transform sees.
    ///
    /// Frames are taken from `input` as the output needs them; what the output does not need is
    /// kept up to the ring's room (about three windows) and counted in
    /// [`consumed`](StreamCounts::consumed), so the caller advances the input by `consumed` frames
    /// before the next call, and by no more. When the input is short of what `output` needs, the
    /// output is written as far as it reaches, the rest is silence, and
    /// [`produced`](StreamCounts::produced) says how far.
    ///
    /// The hook runs once per frame, with the frame's index counted from the last
    /// [`reset`](Self::reset), as many times as the output needs frames. The stream ends at
    /// the last input frame: the last window of it comes out only after
    /// [`finish`](Self::finish).
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Input`] when `input` is not [`width`](Self::width) channels and
    /// [`BlockMismatch::Output`] when `output` is not [`output_width`](Self::output_width).
    /// Nothing is processed then.
    pub fn process<H>(
        &mut self,
        input: Planes<'_, F>,
        output: PlanesMut<'_, F>,
        mut hook: H,
    ) -> Result<StreamCounts, BlockMismatch>
    where
        H: FnMut(FrameIndex, GridViewMut<'_, Complex<F>, Bin>),
    {
        self.process_with(input, output, &mut |frame, spectra| {
            hook(frame.index, spectra);
        })
    }

    /// [`process`](Self::process) with the frame's whole context.
    pub(crate) fn process_with<H>(
        &mut self,
        input: Planes<'_, F>,
        mut output: PlanesMut<'_, F>,
        hook: &mut H,
    ) -> Result<StreamCounts, BlockMismatch>
    where
        H: FnMut(FrameContext, GridViewMut<'_, Complex<F>, Bin>),
    {
        self.check_input(&input)?;
        self.check_output(&output)?;
        let mut feed = Feed::planes(&input);
        let produced = self.pump(&mut feed, &mut output, hook);
        // What the output did not need, up to the ring's room.
        let keep = self.keep_room().min(feed.left());
        self.feed(&mut feed, keep);
        Ok(StreamCounts {
            consumed: Samples::new(feed.taken()),
            produced: Samples::new(produced),
        })
    }

    /// Fills `output` from `feed` as far as it reaches; the frames written.
    fn pump<H>(
        &mut self,
        feed: &mut Feed<'_, '_, F>,
        output: &mut PlanesMut<'_, F>,
        hook: &mut H,
    ) -> usize
    where
        H: FnMut(FrameContext, GridViewMut<'_, Complex<F>, Bin>),
    {
        let wanted = output.frames().get();
        let mut produced = 0;
        while produced < wanted {
            if self.cursor.read == self.cursor.finished && !self.run_next(feed, hook, 0.0) {
                break;
            }
            let n = (self.cursor.finished - self.cursor.read).min(wanted - produced);
            self.read_out(output, produced, n);
            produced += n;
        }
        let width = self.sum.len();
        for c in 0..output.channels().count() {
            let silent = if c < width { produced } else { 0 };
            output.plane_mut(c)[silent..].fill(F::ZERO);
        }
        produced
    }

    /// Runs the stream `output` frames on as [`process`](Self::process) would, calling `hook` on
    /// each frame, without the synthesis: nothing is inverse-transformed, windowed, overlap-added
    /// or read out. As far as the input reaches, as `process`.
    ///
    /// After `discard` the cursors, the clock and the hook's frames are those `process` over the
    /// same input leaves, wherever in a stream it is called. What differs is the overlap-add: the
    /// frames run here added nothing to it, and the hops they would have finished are cleared (so
    /// nothing from earlier frames wraps into a later hop), so the output of the next
    /// [`window`](StftGeometry::length) frames is short of the frames that would have overlapped
    /// it, and from there on it is `process`'s. A caller that [starts](Self::start_at_history) a
    /// stream on history discards the frames whose output lies wholly inside the ramp, and a hook
    /// with a state of its own (a phase history) has been through them as if they had been
    /// synthesised. The counts are `process`'s: `produced` is the output frames discarded.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Input`] when `input` is not [`width`](Self::width) channels. Nothing is
    /// processed then.
    pub fn discard<H>(
        &mut self,
        input: Planes<'_, F>,
        output: Samples,
        mut hook: H,
    ) -> Result<StreamCounts, BlockMismatch>
    where
        H: FnMut(FrameIndex, GridViewMut<'_, Complex<F>, Bin>),
    {
        self.discard_with(input, output.get(), &mut |frame, spectra| {
            hook(frame.index, spectra);
        })
    }

    /// [`discard`](Self::discard) with the frame's whole context.
    pub(crate) fn discard_with<H>(
        &mut self,
        input: Planes<'_, F>,
        output: usize,
        hook: &mut H,
    ) -> Result<StreamCounts, BlockMismatch>
    where
        H: FnMut(FrameContext, GridViewMut<'_, Complex<F>, Bin>),
    {
        self.check_input(&input)?;
        let mut feed = Feed::planes(&input);
        self.discarding = true;
        let mut produced = 0;
        while produced < output {
            if self.cursor.read == self.cursor.finished && !self.run_next(&mut feed, hook, 0.0) {
                break;
            }
            let n = (self.cursor.finished - self.cursor.read).min(output - produced);
            self.cursor.read += n;
            self.clock.since += n;
            produced += n;
        }
        self.discarding = false;
        let keep = self.keep_room().min(feed.left());
        self.feed(&mut feed, keep);
        Ok(StreamCounts {
            consumed: Samples::new(feed.taken()),
            produced: Samples::new(produced),
        })
    }

    /// Whether the frames run from now on are discarded.
    pub(crate) fn set_discarding(&mut self, discarding: bool) {
        self.discarding = discarding;
    }

    /// The output frames [`finish`](Self::finish) gives now: the frames a window of silence
    /// completes.
    #[must_use]
    pub fn finish_len(&self) -> Samples {
        let (length, hop) = (self.geometry.length().get(), self.geometry.hop().get());
        let budget = self.cursor.fed + length;
        let (mut finished, mut last_start) = (self.cursor.finished, self.cursor.last_start);
        let mut slip = self.clock.slip;
        loop {
            let start = self.place(last_start, finished - self.cursor.read, 0.0, &mut slip);
            if start + length > budget {
                break;
            }
            last_start = Some(start);
            finished += hop;
        }
        Samples::new(finished - self.cursor.read)
    }

    /// Feeds a window of silence after the last input frame and writes the output it completes
    /// into `output`, as far as `output` reaches: the last window of the input comes out.
    ///
    /// Call it once the last input frame has been taken ([`consumed`](StreamCounts::consumed) has
    /// counted every frame the caller has), with `output` of at least
    /// [`finish_len`](Self::finish_len) frames. The hook runs for the frames the silence completes.
    /// Returns the frames written, at most `finish_len`; what follows them is silence.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch::Output`] when `output` is not [`output_width`](Self::output_width)
    /// channels. Nothing is processed then.
    pub fn finish<H>(
        &mut self,
        output: PlanesMut<'_, F>,
        mut hook: H,
    ) -> Result<Samples, BlockMismatch>
    where
        H: FnMut(FrameIndex, GridViewMut<'_, Complex<F>, Bin>),
    {
        self.finish_with(output, &mut |frame, spectra| hook(frame.index, spectra))
    }

    /// [`finish`](Self::finish) with the frame's whole context.
    pub(crate) fn finish_with<H>(
        &mut self,
        mut output: PlanesMut<'_, F>,
        hook: &mut H,
    ) -> Result<Samples, BlockMismatch>
    where
        H: FnMut(FrameContext, GridViewMut<'_, Complex<F>, Bin>),
    {
        self.check_output(&output)?;
        let mut feed = Feed::silence(self.geometry.length().get());
        Ok(Samples::new(self.pump(&mut feed, &mut output, hook)))
    }

    /// Appends `count` frames of `feed` to the input rings.
    pub(crate) fn feed(&mut self, feed: &mut Feed<'_, '_, F>, count: usize) {
        for (c, ring) in self.input.iter_mut().enumerate() {
            let mask = ring.len() - 1;
            let plane = feed
                .planes
                .and_then(|planes| planes.get_plane(c))
                .map(|plane| &plane[feed.taken..feed.taken + count]);
            for i in 0..count {
                ring[(self.cursor.fed + i) & mask] = plane.map_or(F::ZERO, |p| p[i]);
            }
        }
        self.cursor.fed += count;
        feed.taken += count;
    }

    /// The whole-sample start of the frame placed `ahead` whole output frames and `extra`
    /// fractional ones past the frames read, after the frame that started at `last_start`.
    ///
    /// The input position of the clock rounded, and past the last start (a step under one sample
    /// steps one sample). A frame steps through the input by at most its window, or the phase
    /// advance of a bin is no longer measurable: a position further on is clamped to the window
    /// from the last start, and `slip` takes up the difference, so the positions that follow
    /// continue from where the frame landed.
    pub(crate) fn place(
        &self,
        last_start: Option<usize>,
        ahead: usize,
        extra: f64,
        slip: &mut f64,
    ) -> usize {
        let position = self.clock.position_at(ahead, extra) - *slip;
        let start = Cursor {
            last_start,
            ..self.cursor
        }
        .next_start(position);
        match last_start {
            Some(last) if start > last + self.length() => {
                let limit = last + self.length();
                *slip += position - limit as f64;
                limit
            }
            _ => start,
        }
    }

    /// Runs the next frame if `feed` reaches its window; the frame is placed `extra` fractional
    /// output frames past the frames read. Whether it ran.
    pub(crate) fn run_next<H>(
        &mut self,
        feed: &mut Feed<'_, '_, F>,
        hook: &mut H,
        extra: f64,
    ) -> bool
    where
        H: FnMut(FrameContext, GridViewMut<'_, Complex<F>, Bin>),
    {
        let length = self.geometry.length().get();
        let mut slip = self.clock.slip;
        let start = self.place(self.cursor.last_start, 0, extra, &mut slip);
        let required = start + length;
        if self.cursor.fed < required {
            let take = (required - self.cursor.fed).min(feed.left());
            self.feed(feed, take);
            if self.cursor.fed < required {
                return false;
            }
        }
        self.clock.slip = slip;
        self.run_frame(start, hook);
        true
    }

    /// Analyses the frame at `start`, hands its spectra to `hook`, and overlap-adds the result,
    /// finishing one hop of output.
    /// The next frame of a silent stream: the cursors and the overlap-add's squared windows move
    /// as [`run_next`](Self::run_next) over zeros moves them.
    pub(crate) fn skip_silent_frame(&mut self, extra: f64) {
        let mut slip = self.clock.slip;
        let start = self.place(self.cursor.last_start, 0, extra, &mut slip);
        self.clock.slip = slip;
        let hop = self.hop();
        let mask = self.energy.len() - 1;
        for (i, &w) in self.window.iter().enumerate() {
            self.energy[(self.cursor.finished + i) & mask] += w * w;
        }
        for t in self.cursor.finished..self.cursor.finished + hop {
            self.energy[t & mask] = F::ZERO;
        }
        self.cursor.last_start = Some(start);
        self.cursor.finished += hop;
        self.cursor.frames += 1;
    }

    /// Takes `frames` frames of silent input into a stream that holds nothing but silence.
    pub(crate) fn skip_silent_input(&mut self, frames: usize) {
        for ring in self
            .input
            .iter_mut()
            .chain(&mut self.sum)
            .chain(&mut self.finished)
        {
            ring.fill(F::ZERO);
        }
        self.cursor.fed += frames;
    }

    fn run_frame<H>(&mut self, start: usize, hook: &mut H)
    where
        H: FnMut(FrameContext, GridViewMut<'_, Complex<F>, Bin>),
    {
        let inputs = self.input.len();
        for c in 0..inputs {
            let ring = &self.input[c];
            let mask = ring.len() - 1;
            for (i, (x, &w)) in self.frame.iter_mut().zip(&self.window).enumerate() {
                *x = ring[(start + i) & mask] * w;
            }
            self.transform(c);
        }
        let analysis_hop = self.cursor.last_start.map(|last| start - last);
        self.shape_frame(analysis_hop, hook);
        self.cursor.last_start = Some(start);
    }

    /// Runs the frame whose channels are the rows of `window`, each a window long, `analysis_hop`
    /// input frames on from the last one: the analysis, the hook and the synthesis of one hop of
    /// output, with no input ring.
    pub(crate) fn run_window<H>(
        &mut self,
        window: &Planes<'_, F>,
        analysis_hop: Option<usize>,
        hook: &mut H,
    ) where
        H: FnMut(FrameContext, GridViewMut<'_, Complex<F>, Bin>),
    {
        for c in 0..self.input.len() {
            for ((x, &w), &s) in self.frame.iter_mut().zip(&self.window).zip(window.plane(c)) {
                *x = s * w;
            }
            self.transform(c);
        }
        self.shape_frame(analysis_hop, hook);
    }

    /// The spectrum of channel `c` from the windowed frame in hand.
    fn transform(&mut self, c: usize) {
        let bins = self.geometry.bins().get();
        let spectrum = &mut self.spectra.as_mut_slice()[c * bins..(c + 1) * bins];
        // The lengths are fixed at `new`, so the transform cannot refuse them.
        if self
            .forward
            .process_with_scratch(&mut self.frame, spectrum, &mut self.scratch)
            .is_err()
        {
            spectrum.fill(Complex::new(F::ZERO, F::ZERO));
        }
    }

    /// Hands the spectra in hand to `hook` and overlap-adds the result, finishing one hop of
    /// output.
    fn shape_frame<H>(&mut self, analysis_hop: Option<usize>, hook: &mut H)
    where
        H: FnMut(FrameContext, GridViewMut<'_, Complex<F>, Bin>),
    {
        let (length, hop) = (self.geometry.length().get(), self.geometry.hop().get());
        let bins = self.geometry.bins().get();
        // The rows past the input's were left as the last inverse transform used them.
        self.spectra.as_mut_slice()[self.input.len() * bins..].fill(Complex::new(F::ZERO, F::ZERO));
        hook(
            FrameContext {
                index: FrameIndex::new(self.cursor.frames),
                analysis_hop,
            },
            self.spectra.as_view_mut(),
        );
        if self.discarding {
            self.clear_hop(hop);
        } else {
            self.synthesize(length, hop);
        }
        self.cursor.finished += hop;
        self.cursor.frames += 1;
    }

    /// Inverse-transforms the spectra in hand, windows them and adds them at the cursor,
    /// finishing one hop of output.
    fn synthesize(&mut self, length: usize, hop: usize) {
        let bins = self.geometry.bins().get();
        let norm = F::from_design(1.0 / length as f64);
        let mask = self.energy.len() - 1;
        for (spectrum, sum) in self
            .spectra
            .as_mut_slice()
            .chunks_exact_mut(bins)
            .zip(&mut self.sum)
        {
            // A real signal's DC and Nyquist bins are real: a hook may leave them complex, and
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
                sum[(self.cursor.finished + i) & mask] += x * norm * w;
            }
        }
        for (i, &w) in self.window.iter().enumerate() {
            self.energy[(self.cursor.finished + i) & mask] += w * w;
        }
        self.finish_hop(hop);
    }

    /// Clears the slots of the hop at the cursor, which no frame finished: the overlap-add of the
    /// hop a window on starts empty.
    fn clear_hop(&mut self, hop: usize) {
        let mask = self.energy.len() - 1;
        for t in self.cursor.finished..self.cursor.finished + hop {
            for sum in &mut self.sum {
                sum[t & mask] = F::ZERO;
            }
            self.energy[t & mask] = F::ZERO;
        }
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
        self.clock.since += count;
    }

    /// The finished output of channel `c` at output frame `t`, which is silence before the first
    /// frame. `t` must lie in the last frames of the ring: not past `finished`, and not older
    /// than the ring holds.
    pub(crate) fn finished_at(&self, c: usize, t: isize) -> F {
        match usize::try_from(t) {
            Ok(t) => {
                let ring = &self.finished[c];
                ring[t & (ring.len() - 1)]
            }
            Err(_) => F::ZERO,
        }
    }

    /// The output frames finished so far.
    pub(crate) fn finished_frames(&self) -> usize {
        self.cursor.finished
    }

    /// The frames run since the last reset.
    pub(crate) fn frames_run(&self) -> usize {
        self.cursor.frames
    }

    /// The input frames fed so far, the leading silence included.
    pub(crate) fn fed(&self) -> usize {
        self.cursor.fed
    }

    /// Counts `frames` output frames read by a caller that reads the finished rings itself.
    pub(crate) fn tick(&mut self, frames: usize) {
        self.clock.since += frames;
    }

    /// The input frames the position has fallen behind the integral of the rate.
    pub(crate) fn slip(&self) -> f64 {
        self.clock.slip
    }

    /// The last frame's whole-sample start.
    pub(crate) fn last_start(&self) -> Option<usize> {
        self.cursor.last_start
    }

    /// The input frames the ring has room for beyond the next frame's start.
    pub(crate) fn keep_room(&self) -> usize {
        let mut slip = self.clock.slip;
        let next = self.place(self.cursor.last_start, 0, 0.0, &mut slip);
        self.input[0].len() - self.cursor.fed.saturating_sub(next)
    }

    /// The channels of every block this stream takes, and writes unless it was built by
    /// [`with_outputs`](Self::with_outputs).
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.input.len())
    }

    /// The channels of every block this stream writes.
    #[must_use]
    pub fn output_width(&self) -> ChannelCount {
        ChannelCount::clamped(self.sum.len())
    }

    /// Refuses a block read of other channels than the stream's.
    pub(crate) fn check_input(&self, input: &Planes<'_, F>) -> Result<(), BlockMismatch> {
        match input.channels() {
            found if found == self.width() => Ok(()),
            found => Err(BlockMismatch::Input {
                expected: self.width(),
                found,
            }),
        }
    }

    /// Refuses a block written of other channels than the stream's.
    pub(crate) fn check_output(&self, output: &PlanesMut<'_, F>) -> Result<(), BlockMismatch> {
        match output.channels() {
            found if found == self.output_width() => Ok(()),
            found => Err(BlockMismatch::Output {
                expected: self.output_width(),
                found,
            }),
        }
    }

    /// The window length, in frames.
    pub(crate) fn length(&self) -> usize {
        self.geometry.length().get()
    }

    /// The hop, in frames.
    pub(crate) fn hop(&self) -> usize {
        self.geometry.hop().get()
    }
}

/// The transform of every frame of `signal` under `geometry`: a [`Grid`] with one row per frame
/// ([`StftGeometry::frames_for`] of them, the first at sample 0) and
/// [`bins`](StftGeometry::bins) columns.
///
/// Smith, "Time-Frequency Displays": the short-time Fourier transform of a signal. The bins are
/// the transform of the windowed frame as it is, the same figures [`Stft`]'s hook sees. A signal
/// shorter than a window has no frames. A control-side call: it allocates the grid.
///
/// # Examples
///
/// ```
/// use tutti_dsp_stft::{HopSize, StftGeometry, WindowLength, analyze};
/// use tutti_spectrum::FrameCount;
/// use tutti_units::{SampleRate, Samples};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(256)).unwrap(),
///     HopSize::new(Samples::new(128)).unwrap(),
/// );
/// let grid = analyze(geometry, &vec![0.25f64; 1_024]);
/// assert_eq!(grid.frames(), FrameCount::new(7));
/// assert_eq!(grid.columns(), geometry.bins());
/// ```
#[must_use]
pub fn analyze<F: Float + FftFloat>(geometry: StftGeometry, signal: &[F]) -> Grid<Complex<F>, Bin> {
    let (length, hop) = (geometry.length().get(), geometry.hop().get());
    let frames = geometry.frames_for(Samples::new(signal.len()));
    let zero = Complex::new(F::ZERO, F::ZERO);
    let mut grid = Grid::filled(zero, frames, geometry.bins());
    let forward = RealFftPlanner::<F>::new().plan_fft_forward(length);
    let mut scratch = vec![zero; forward.get_scratch_len()];
    let window = geometry.window_coefficients::<F>();
    let mut frame = vec![F::ZERO; length];
    let bins = geometry.bins().get();
    for (n, spectrum) in grid.as_mut_slice().chunks_exact_mut(bins).enumerate() {
        for ((x, &w), &s) in frame.iter_mut().zip(&window).zip(&signal[n * hop..]) {
            *x = s * w;
        }
        // The lengths are fixed above, so the transform cannot refuse them.
        if forward
            .process_with_scratch(&mut frame, spectrum, &mut scratch)
            .is_err()
        {
            spectrum.fill(zero);
        }
    }
    grid
}
