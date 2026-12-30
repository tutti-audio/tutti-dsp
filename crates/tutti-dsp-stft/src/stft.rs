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
    /// The frame's position in the stream, counted from the last restart.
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
    /// The frames run since the last restart.
    frames: usize,
    /// The output frames read out so far by [`Stft::process`], never past `finished`.
    read: usize,
    /// The input position just past the last sample that is not zero, or 0 if there is none since
    /// the stream was last silenced.
    sound_end: usize,
    /// The output position just past the last frame that took a sample that is not zero.
    heard_end: usize,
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

/// A streaming transform that lets you edit a sound frequency by frequency.
///
/// It cuts the input into overlapping frames and transforms each into bins. Your function, the
/// hook, may change the bins, and the frames are turned back into a signal. A hook that changes
/// nothing returns the input, [`latency`](Self::latency) frames late. A hook that scales or clears
/// bins is a filter, a gate or a denoiser.
///
/// # Examples
///
/// A 1.5 kHz tone and a 6 kHz tone go in, and a mask removes everything from bin 100 up. A mask is
/// one gain per bin. At 48 kHz with a 1024-sample window, the two tones are on bins 32 and 128:
///
/// ```
/// use std::f64::consts::TAU;
/// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_stft::{ColaGeometry, HopSize, Stft, StftGeometry, WindowLength};
/// use tutti_units::{SampleRate, Samples};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(1_024)).unwrap(),
///     HopSize::new(Samples::new(256)).unwrap(),
/// );
/// let mut stft = Stft::<f64>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry)?);
///
/// let tone = |hz: f64, n: usize| (TAU * hz * n as f64 / 48_000.0).sin();
/// let input: Vec<f64> = (0..4_096).map(|n| tone(1_500.0, n) + tone(6_000.0, n)).collect();
/// let mask: Vec<f64> = (0..513).map(|bin| if bin < 100 { 1.0 } else { 0.0 }).collect();
/// let mut output = vec![0.0; 4_096];
/// stft.process(Planes::mono(&input), PlanesMut::mono(&mut output), |_, mut spectra| {
///     for mut row in spectra.rows_mut() {
///         for (value, gain) in row.as_mut_slice().iter_mut().zip(&mask) {
///             *value *= *gain;
///         }
///     }
/// })?;
///
/// // Past the start, the output is the 1.5 kHz tone alone, one window late.
/// for n in 2_048..4_096 {
///     assert!((output[n] - tone(1_500.0, n - 1_024)).abs() < 1e-9);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # What does the hook see?
///
/// It is called once per frame with the frame's number and a [`GridViewMut`]. Each row is one
/// channel of [`bins`](StftGeometry::bins) complex numbers. The size of a number says how strong
/// that frequency is, and its angle says where the wave is in its cycle.
///
/// The numbers are not scaled. A sine of amplitude `A` on a bin centre reads `A / 2` times
/// [`magnitude_gain`](StftGeometry::magnitude_gain). The 0 Hz bin is real. So is the bin at half
/// the sample rate, which an even window length has. An imaginary part you leave on either is
/// dropped.
///
/// # Allocation
///
/// [`new`](Self::new) allocates everything. Processing allocates nothing unless your hook does.
///
/// # Background
///
/// This is weighted overlap-add, as in Julius O. Smith, *Spectral Audio Signal Processing*,
/// "Overlap-Add (OLA) STFT Processing". The window is applied before the transform and again after
/// the inverse. Each output sample is divided by the squared window summed over the frames that
/// cover it.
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
    /// Creates a transform of `width` channels on `geometry`.
    ///
    /// The stream starts with [`latency`](Self::latency) frames of silence ahead of the input. So a
    /// call given `n` input frames can give `n` output frames, at any block size.
    ///
    /// See [`Stft`] for an example.
    #[must_use]
    pub fn new(width: ChannelCount, geometry: ColaGeometry) -> Self {
        Self::with_outputs(width, width, geometry)
    }

    /// Creates a transform that reads `inputs` channels and writes `outputs`.
    ///
    /// Use it to make several signals from one analysis, or one from several. The hook gets as many
    /// rows as the larger count. The first `inputs` rows hold the input, and any past them are
    /// zero. The first `outputs` rows become the output.
    ///
    /// # Examples
    ///
    /// One channel in, two out, with the second a copy of the first:
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, Stft, StftGeometry, WindowLength};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::new(48_000.0).unwrap(),
    ///     WindowLength::new(Samples::new(256)).unwrap(),
    ///     HopSize::new(Samples::new(64)).unwrap(),
    /// );
    /// let mut stft = Stft::<f32>::with_outputs(
    ///     ChannelCount::MONO,
    ///     ChannelCount::STEREO,
    ///     ColaGeometry::try_from(geometry)?,
    /// );
    ///
    /// let input = vec![0.5f32; 512];
    /// // Both output channels in one buffer, one after the other.
    /// let mut output = vec![0.0f32; 1_024];
    /// stft.process(
    ///     Planes::mono(&input),
    ///     PlanesMut::new(&mut output, ChannelCount::STEREO)?,
    ///     |_, mut spectra| {
    ///         let mut rows = spectra.rows_mut();
    ///         let (Some(first), Some(mut second)) = (rows.next(), rows.next()) else {
    ///             return;
    ///         };
    ///         second.as_mut_slice().copy_from_slice(first.as_spectrum().as_slice());
    ///     },
    /// )?;
    /// assert_eq!(output[..512], output[512..]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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
        self.restart();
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
                sound_end: 0,
                heard_end: 0,
            },
            clock: Clock::START,
        };
        stft.restart();
        stft
    }

    /// Returns the geometry the transform runs on.
    #[must_use]
    pub fn geometry(&self) -> ColaGeometry {
        self.cola
    }

    /// Returns the delay from input to output: one window.
    ///
    /// A frame cannot be transformed before its last sample arrives.
    ///
    /// # Panics
    ///
    /// Panics if the window is longer than `u32::MAX` samples, far past what an FFT can allocate.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::new(Samples::new(self.geometry.length().get() + self.lead))
            .expect("a window and its lead are far under 2^32 frames, as the window's FFT must fit in memory")
    }

    /// Returns how long output can continue past an input impulse's delayed position.
    ///
    /// It is a window less one frame, and then the output is exactly silent. That is the most any
    /// hook without memory can produce. A hook that moves what it finds to the end of a frame
    /// reaches it.
    ///
    /// A hook that only scales bins puts the impulse out once. A hook with state of its own, such
    /// as smoothing or a frozen spectrum, can ring longer than this. A one-sample window has no
    /// tail.
    #[must_use]
    pub fn tail(&self) -> Tail {
        match self.geometry.length().get() - 1 {
            0 => Tail::None,
            frames => Tail::Finite(Samples::new(frames)),
        }
    }

    /// Restarts the stream from silence: the first window starts at the next sample.
    ///
    /// [`reset`](Self::reset) keeps the place in time instead.
    pub fn restart(&mut self) {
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
            sound_end: 0,
            heard_end: 0,
        };
        self.clock.anchor = 0.0;
        self.clock.since = 0;
        self.clock.slip = 0.0;
    }

    /// Forgets the signal inside, keeping its place in time.
    ///
    /// The frames go on falling on the input samples they would have fallen on, so what follows
    /// comes out as from a stream that had heard silence long enough for everything before to end.
    /// [`restart`](Self::restart) starts the frames again from the next sample instead. A hook with
    /// state of its own has to forget it too. It costs what `restart` does.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, Stft, StftGeometry, WindowLength};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::HZ_48000,
    ///     WindowLength::new(Samples::new(256)).unwrap(),
    ///     HopSize::new(Samples::new(64)).unwrap(),
    /// );
    /// let mut stft = Stft::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry)?);
    /// stft.reset();
    /// assert!(stft.is_at_rest());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn reset(&mut self) {
        self.skip_silent_input(0);
        self.cursor.sound_end = 0;
        self.cursor.heard_end = 0;
    }

    /// Returns `true` if silent input gives silent output from here on.
    ///
    /// It says `false` until a frame has run that took none of the last sound and all the output
    /// of those that did has been read, by [`process`](Self::process). A hook with state of its
    /// own has its own answer besides.
    ///
    /// See [`reset`](Self::reset) for an example.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.heard_end().is_some_and(|end| self.cursor.read >= end)
    }

    /// Moves a silent stream on by `frames` frames, in and out, without the transforms, and
    /// returns how many windows went by.
    ///
    /// The stream is left bit for bit as [`process`](Self::process) would leave it after that
    /// much silence. Call it only when [`is_at_rest`](Self::is_at_rest) is `true`: sound still
    /// inside is lost otherwise. The hook is not called, so a hook with state of its own has to
    /// move that on when the count is not 0. It allocates nothing and takes time proportional to
    /// `frames`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, Stft, StftGeometry, WindowLength};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::HZ_48000,
    ///     WindowLength::new(Samples::new(256)).unwrap(),
    ///     HopSize::new(Samples::new(64)).unwrap(),
    /// );
    /// let mut stft = Stft::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry)?);
    /// // A second goes by: 750 hops of 64 frames.
    /// assert_eq!(stft.advance(Samples::new(48_000)), 750);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn advance(&mut self, frames: Samples) -> usize {
        let mut left = frames.get();
        let mut windows = 0;
        while left > 0 {
            if self.cursor.read == self.cursor.finished {
                self.skip_silent_frame(0.0);
                windows += 1;
            }
            let n = (self.cursor.finished - self.cursor.read).min(left);
            self.cursor.read += n;
            self.clock.since += n;
            left -= n;
        }
        self.skip_silent_input(frames.get());
        windows
    }

    /// The output position from which the finished rings hold nothing of the last sound and no
    /// later frame takes it, once there is such a position.
    pub(crate) fn heard_end(&self) -> Option<usize> {
        let done = self.cursor.sound_end == 0
            || self
                .cursor
                .last_start
                .is_some_and(|start| start >= self.cursor.sound_end);
        done.then_some(self.cursor.heard_end)
    }

    /// Restarts the stream at the first input frame given, with no silence ahead of it.
    ///
    /// Use it when you have the signal before the place you want to hear. Feed from one window
    /// before that place. Output frame `k` is then input frame `k`, so you read one window of input
    /// ahead.
    ///
    /// The first window of output ramps in, because earlier frames do not exist. From there on it
    /// is the same as a stream that had run all along. [`discard`](Self::discard) skips the ramp
    /// cheaply, and has an example.
    pub fn start_at_history(&mut self) {
        self.restart();
        self.cursor.fed = 0;
    }

    /// Returns how many more input frames the next `output` frames take.
    ///
    /// Over a long run this averages to `output`. One call may differ by up to a window, depending
    /// on the input already given. It allocates nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, Stft, StftGeometry, WindowLength};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::new(48_000.0).unwrap(),
    ///     WindowLength::new(Samples::new(256)).unwrap(),
    ///     HopSize::new(Samples::new(64)).unwrap(),
    /// );
    /// let mut stft = Stft::<f32>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry)?);
    ///
    /// let needed = stft.input_needed(Samples::new(512));
    /// let input = vec![0.5f32; needed.get()];
    /// let mut output = vec![0.0f32; 512];
    /// let counts = stft.process(Planes::mono(&input), PlanesMut::mono(&mut output), |_, _| {})?;
    /// assert_eq!((counts.consumed, counts.produced), (needed, Samples::new(512)));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Fills `output` from `input`, calling `hook` on each frame it needs.
    ///
    /// The hook gets the frame's number, counted from the last [`restart`](Self::restart), and one
    /// row of bins per channel. What it changes is what comes out.
    ///
    /// The call takes input as the output needs it. Extra input is kept, up to about three windows.
    /// [`consumed`](StreamCounts::consumed) says how far to move the input before the next call. If
    /// the input runs short, the rest of `output` is silence and
    /// [`produced`](StreamCounts::produced) says where it begins.
    ///
    /// The last window of a stream comes out only after [`finish`](Self::finish).
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] when `input` does not have [`width`](Self::width) channels,
    /// or [`BlockMismatch::Output`] when `output` does not have
    /// [`output_width`](Self::output_width). Nothing is processed then.
    ///
    /// See [`Stft`] for an example.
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

    /// Runs the stream on by `output` frames without producing them.
    ///
    /// Each frame is still analysed and passed to `hook`, so a hook with its own state stays in
    /// step. The inverse transforms are skipped. The counts are those [`process`](Self::process)
    /// would return.
    ///
    /// The skipped frames add nothing to later output. So the next window of output is missing
    /// their share, and from there on it is the same as after `process`.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Input`] when `input` does not have [`width`](Self::width) channels.
    /// Nothing is processed then.
    ///
    /// # Examples
    ///
    /// Skipping the ramp at the start of a signal's own history:
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, Stft, StftGeometry, WindowLength};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::new(48_000.0).unwrap(),
    ///     WindowLength::new(Samples::new(256)).unwrap(),
    ///     HopSize::new(Samples::new(64)).unwrap(),
    /// );
    /// let mut stft = Stft::<f64>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry)?);
    /// let input = vec![1.0; 1_024];
    ///
    /// stft.start_at_history();
    /// let skipped = stft.discard(Planes::mono(&input), Samples::new(256), |_, _| {})?;
    /// assert_eq!(skipped.produced, Samples::new(256));
    ///
    /// let mut output = vec![0.0; 512];
    /// let rest = &input[skipped.consumed.get()..];
    /// stft.process(Planes::mono(rest), PlanesMut::mono(&mut output), |_, _| {})?;
    /// // Output frames 512 and up are whole again.
    /// assert!(output[256..].iter().all(|x| (x - 1.0).abs() < 1e-9));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Returns how many frames [`finish`](Self::finish) would give now.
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

    /// Writes the end of the stream, by feeding a window of silence.
    ///
    /// Call it after the last input frame has been taken, with `output` at least
    /// [`finish_len`](Self::finish_len) long. It returns the frames written, and the rest of
    /// `output` is silence. The hook runs on the frames completed. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] when `output` does not have
    /// [`output_width`](Self::output_width) channels. Nothing is processed then.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::{ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, Stft, StftGeometry, WindowLength};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::new(48_000.0).unwrap(),
    ///     WindowLength::new(Samples::new(256)).unwrap(),
    ///     HopSize::new(Samples::new(64)).unwrap(),
    /// );
    /// let mut stft = Stft::<f64>::new(ChannelCount::MONO, ColaGeometry::try_from(geometry)?);
    ///
    /// let input = vec![1.0; 512];
    /// let mut output = vec![0.0; 512];
    /// stft.process(Planes::mono(&input), PlanesMut::mono(&mut output), |_, _| {})?;
    ///
    /// let mut end = vec![0.0; stft.finish_len().get()];
    /// stft.finish(PlanesMut::mono(&mut end), |_, _| {})?;
    /// // The last input frame comes out one window later, at output frame 767.
    /// assert!((end[767 - 512] - 1.0).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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
            if let Some(last) = plane.and_then(|p| p.iter().rposition(|&x| x != F::ZERO)) {
                let end = self.cursor.fed + last + 1;
                self.cursor.sound_end = self.cursor.sound_end.max(end);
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
        if start < self.cursor.sound_end {
            self.cursor.heard_end = self.cursor.finished + self.geometry.length().get();
        }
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

    /// The frames run since the last restart.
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

    /// Returns the number of input channels.
    ///
    /// It is also the number of output channels unless [`with_outputs`](Self::with_outputs) set
    /// them apart.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.input.len())
    }

    /// Returns the number of output channels.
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

/// Transforms every frame of a whole signal at once.
///
/// The result is a [`Grid`] with one row per frame and [`bins`](StftGeometry::bins) columns, the
/// first frame at sample 0. The numbers are those [`Stft`]'s hook sees. A signal shorter than a
/// window has no frames. It allocates.
///
/// Use it to look at a recording, for example to draw a spectrogram. To change a signal, use
/// [`Stft`].
///
/// # Examples
///
/// A 1.5 kHz sine of amplitude 1 reads strongest on bin 32, at half the window's gain:
///
/// ```
/// use std::f64::consts::TAU;
/// use tutti_dsp_stft::{HopSize, StftGeometry, WindowLength, analyze};
/// use tutti_spectrum::FrameCount;
/// use tutti_units::{SampleRate, Samples};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(1_024)).unwrap(),
///     HopSize::new(Samples::new(512)).unwrap(),
/// );
/// let sine: Vec<f64> = (0..4_096).map(|n| (TAU * 1_500.0 * n as f64 / 48_000.0).sin()).collect();
/// let grid = analyze(geometry, &sine);
/// assert_eq!(grid.frames(), FrameCount::new(7));
/// assert_eq!(grid.columns(), geometry.bins());
/// let first = &grid.as_slice()[..513];
/// assert!((first[32].norm() - geometry.magnitude_gain() / 2.0).abs() < 1e-6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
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
