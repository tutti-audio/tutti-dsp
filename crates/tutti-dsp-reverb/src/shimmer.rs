use alloc::boxed::Box;
use alloc::vec;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_stft::{ColaGeometry, FftFloat, PitchShift, PitchShifter};
use tutti_units::{Db, Latency, Mix, Real, SampleRate, Samples, StretchFactor, Tail};

use crate::chunk::{CHUNK, ramp_chunks};
use crate::fdn_reverb::chunks_left;
use crate::{FdnControlError, FdnControls, FdnError, FdnLayout, FdnReverb};

/// The most the four weights of a cubic Hermite read add to in absolute value, at the half frame.
const CUBIC_ROW: f64 = 1.25;

/// The points at which a sum over the phase of a read or of an analysis frame is searched.
const PHASES: usize = 1024;

/// The margin over the largest sum found on the grid of phases, for what lies between two of its
/// points.
const BETWEEN_PHASES: f64 = 1.02;

// A shimmer reverb: an [`FdnReverb`] in whose feedback part of the signal goes through a
// [`PitchShifter`], so that each trip round the lines adds the interval again and the decay climbs
// (or falls) by it.
//
// Every frame, the feedback of the lines (after their absorption and the matrix) is delayed by
// [`loop_delay`](Self::loop_delay) frames, and in its place goes `(1 - amount) d + amount s / G`:
// `d` the delayed feedback, `s` the same feedback through the shifter, aligned with it, and `G`
// the most the shifter can gain in energy ([`shifter_gain_bound`](Self::shifter_gain_bound)). So
// the path never gains, whatever the signal, and the loop decays at least as the reverb's lines
// do. The shifter is fed in chunks of 32 frames, the reverb's own chunks, so the output does not
// depend on how the stream is cut into blocks; the delay of the feedback is one chunk and the
// shifter's latency, and it is in the reverb's [loop delay](FdnReverb::set_loop_delay).
//
// **The bound.** A frame of the phase vocoder keeps the magnitude of every bin, the synthesis
// divides by the squared windows that cover each output frame, and the read is a cubic through four
// frames. So the energy of the output is at most that of the input times
// `A / C * R`: `A` the most the squared windows of the analysis frames add to at one input frame
// (the frames step `hop / ratio`), `C` the constant they add to at the synthesis hop, and `R`
// the Schur bound of the read (1 where the frequency ratio is a whole number). `G` is its square
// root; at an octave up with a window of four hops it is `sqrt(2)`, so the shifted part loses 3 dB
// a trip to the bound.
//
// **The interval** is fixed when the shimmer is built, since `G` and the latest the shifter
// delays follow from it. A frame cannot step past its window, so an interval far down is moved up
// as [`PitchShifter::shift`] says.
//
// **Rest.** A shimmer comes to an exact rest: once [`is_at_rest`](Self::is_at_rest), silent input
// gives exactly zero out for ever, and [`advance`](Self::advance) stands for the silence. It gets
// there under flush-to-zero, as the reverb does, for any decay but a lossless or frozen one. With
// an input of peak 1 it is at rest no later than the [`tail`](Self::tail) to the lines'
// [`negligible`](tutti_dsp_section::negligible) word (a floor of -380 dB in `f32`, -3000 dB in
// `f64`), plus twice the longest line, the shelves' fall from that word to the smallest float (a
// few thousand frames at a low crossover of 100 Hz or more) and
// [`rest_frames`](Self::rest_frames) after the input stops.
//
// After a [`reset`](Self::reset) (and at the start) the shifted part is silent for the first
// window of the shifter's output, the frames that analysis frames from before the stream would
// have covered.
//
// A NaN or an infinity in the input, or one that reaches the feedback, is passed on in the block
// that wrote it, and the whole shimmer is reset after that block.
/// A shimmer reverb: a reverb whose tail keeps climbing in pitch, often by an octave.
///
/// It is an [`FdnReverb`] with a [`PitchShifter`] in its feedback, so each trip round the lines
/// moves the echoes by the interval again. Choose it for pads and ambient sounds.
///
/// It needs the `fft` feature.
///
/// # Examples
///
/// An octave up, at a window of 1,024 frames and a hop of 256:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_lti::TAIL_FLOOR;
/// use tutti_dsp_reverb::{FdnLayout, Shimmer};
/// use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShift, StftGeometry, WindowLength};
/// use tutti_units::{SampleRate, Samples};
///
/// let rate = SampleRate::HZ_48000;
/// let window = StftGeometry::new(
///     rate,
///     WindowLength::new(Samples::new(1_024)).unwrap(),
///     HopSize::new(Samples::new(256)).unwrap(),
/// );
/// let octave = PitchShift::new(1_200.0).unwrap(); // 1,200 cents
/// let geometry = ColaGeometry::try_from(window).unwrap();
/// let mut shimmer =
///     Shimmer::<f32>::new(&FdnLayout::tuned(rate, 8), rate, octave, geometry).unwrap();
///
/// let mut input = [0.0f32; 4_800];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 2 * 4_800];
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// shimmer.process(&mut block).unwrap();
/// assert!(shimmer.tail(TAIL_FLOOR).samples().is_some());
/// ```
///
/// # The tail never grows
///
/// The shifted part is turned down by the most the shifter can gain, so the loop never gets louder.
/// An octave up with four hops to a window loses 3 dB a trip for it. See
/// [`shifter_gain_bound`](Self::shifter_gain_bound).
///
/// # The interval
///
/// It is chosen when the shimmer is built. An interval far down is moved up if a frame cannot step
/// past its window, as [`PitchShifter::shift`] says.
///
/// # Rest
///
/// Once [`is_at_rest`](Self::is_at_rest), silent input gives exactly zero for ever, and
/// [`advance`](Self::advance) stands for the silence. With flush-to-zero on, it gets there for any
/// decay but an endless or frozen one.
///
/// With input of peak 1, it is at rest no later than the [`tail`](Self::tail) to the smallest
/// stored value (-380 dB in `f32`, -3000 dB in `f64`) after the input stops. Add twice the longest
/// line, a few thousand frames for the filters, and [`rest_frames`](Self::rest_frames).
///
/// # After a reset
///
/// The shifted part is silent for the first window of the shifter's output. A NaN or an infinity
/// resets the whole shimmer after the block that has it.
#[derive(Clone, Debug)]
pub struct Shimmer<F: Float + FftFloat> {
    reverb: FdnReverb<F>,
    width: ChannelCount,
    feedback: Feedback<F>,
}

/// What the shimmer puts in the reverb's feedback.
#[derive(Clone, Debug)]
struct Feedback<F: Float + FftFloat> {
    shifter: PitchShifter<F>,
    /// The share of the shifted part, stepped once a chunk.
    amount: Ramp<F>,
    /// The share of this chunk.
    share: F,
    /// Whether the share has changed since the shimmer was last found silent.
    moved: bool,
    /// `1 / G`.
    scale: F,
    /// The lines' feedback of the chunk in hand, a plane of 32 frames a line.
    taken: Box<[F]>,
    /// The shifter's output for the chunk before, planes as `taken`.
    shifted: Box<[F]>,
    /// The feedback of the last `delay` frames, the lines of a frame together.
    delayed: Box<[F]>,
    /// The frame of `delayed` the next frame reads and writes.
    at: usize,
    /// The frames of the shifter's output still to be silenced after a reset.
    mute: usize,
    /// Whether a NaN or an infinity has been in the feedback since the last reset.
    poisoned: bool,
    /// The frames of exactly zero feedback in a row, counted up to `rest_after`.
    silent: usize,
    /// The frames of zero feedback after which the delayed feedback and the shifter are silent:
    /// `delay` and the shifter's tail.
    rest_after: usize,
}

/// The delay, in frames, and the bounds of a shifter at the frequency ratio `ratio`.
struct Bounds {
    /// The most the shifter gains, in amplitude, for any signal.
    gain: f64,
    /// The latest an input frame reaches the output past the shifter's latency.
    spread: usize,
    /// The first output frames after a reset, which partial windows cover.
    lead_in: usize,
}

/// The cubic Hermite (Catmull-Rom) weight of a frame `d` frames from the point read.
fn cubic_weight(d: f64) -> f64 {
    let d = d.abs();
    if d < 1.0 {
        (1.5 * d - 2.5) * d * d + 1.0
    } else if d < 2.0 {
        ((-0.5 * d + 2.5) * d - 4.0) * d + 2.0
    } else {
        0.0
    }
}

/// The bounds of [`Shimmer`]'s shifter on `geometry` at `ratio`.
fn bounds(geometry: ColaGeometry, ratio: f64) -> Bounds {
    let geometry = geometry.geometry();
    let (length, hop) = (geometry.length().get(), geometry.hop().get());
    let squares: alloc::vec::Vec<f64> = geometry
        .window_coefficients::<f64>()
        .into_iter()
        .map(|w| w * w)
        .collect();
    let at = |j: isize| {
        usize::try_from(j)
            .ok()
            .and_then(|j| squares.get(j))
            .copied()
            .unwrap_or(0.0)
    };
    // The synthesis: the squared windows of the frames a synthesis hop apart.
    let synthesis: f64 = (0..length / hop).map(|m| at((m * hop) as isize)).sum();
    // The analysis: frames start within a frame of `m * step`. The most their squared windows
    // add to at one input frame, over the phases of that frame against the step.
    let step = hop as f64 / ratio;
    let frames = <f64 as Real>::ceil((length as f64 + 4.0) / step) as usize + 2;
    let mut analysis = 0.0f64;
    for phase in 0..PHASES {
        let q = phase as f64 / PHASES as f64 * step;
        let sum: f64 = (0..frames)
            .map(|m| {
                let offset = <f64 as Real>::floor(q + m as f64 * step - 2.0) as isize;
                (offset - 1..=offset + 2).map(at).fold(0.0, f64::max)
            })
            .sum();
        analysis = analysis.max(sum);
    }
    // The read: where the ratio is whole every read falls on a frame, a selection of frames.
    let read = if <f64 as Real>::floor(ratio) == ratio {
        1.0
    } else {
        let mut column = 0.0f64;
        let reads = <f64 as Real>::ceil(4.0 / ratio) as usize + 1;
        for phase in 0..PHASES {
            let x = phase as f64 / PHASES as f64 * ratio;
            let sum: f64 = (0..reads)
                .map(|k| cubic_weight(x + k as f64 * ratio - 2.0).abs())
                .sum();
            column = column.max(sum);
        }
        CUBIC_ROW * column * BETWEEN_PHASES
    };
    Bounds {
        gain: <f64 as Real>::sqrt(analysis / synthesis * read),
        spread: <f64 as Real>::ceil((length as f64 + 2.0) / ratio) as usize + 2,
        lead_in: <f64 as Real>::ceil((length - hop.min(length)) as f64 / ratio) as usize + 2,
    }
}

impl<F: Float + FftFloat> Shimmer<F> {
    /// Creates a silent shimmer from `layout` at `rate`, moving the pitch by `interval` each trip.
    ///
    /// `geometry` sets the shifter's window and hop; 1,024 and 256 frames suit 48 kHz. It starts on
    /// [`FdnControls::DEFAULT`] with half the feedback shifted.
    ///
    /// It allocates and plans the transforms, so call it while setting up.
    ///
    /// # Errors
    ///
    /// Returns [`FdnError`] as [`FdnReverb::new`] does.
    ///
    /// See [`Shimmer`](Self#examples) for an example.
    pub fn new(
        layout: &FdnLayout,
        rate: SampleRate,
        interval: PitchShift,
        geometry: ColaGeometry,
    ) -> Result<Self, FdnError> {
        let mut reverb = FdnReverb::new(layout, rate)?;
        let lines = layout.lengths().len();
        let mut shifter = PitchShifter::new(ChannelCount::clamped(lines), geometry);
        shifter.retarget(StretchFactor::UNITY, interval);
        shifter.reset();
        let window = geometry.geometry();
        let ratio = interval
            .ratio()
            .max(window.hop().get() as f64 / window.length().get() as f64);
        let bounds = bounds(geometry, ratio);
        let delay = CHUNK + shifter.latency().get().get();
        reverb.set_loop_delay(Samples::new(delay + bounds.spread));
        reverb.bound_by_energy();
        // Past the latency and the tail of the shifter, all it was given has come out.
        let rest_after = delay
            + shifter
                .tail(tutti_dsp_lti::TAIL_FLOOR)
                .samples()
                .map_or(0, Samples::get);
        let half = F::from_design(0.5);
        Ok(Self {
            reverb,
            width: layout.width(),
            feedback: Feedback {
                shifter,
                amount: Ramp::new(half).with_steps(Samples::new(ramp_chunks(rate))),
                share: half,
                moved: false,
                scale: F::from_design(1.0 / bounds.gain),
                taken: vec![F::ZERO; lines * CHUNK].into_boxed_slice(),
                shifted: vec![F::ZERO; lines * CHUNK].into_boxed_slice(),
                delayed: vec![F::ZERO; lines * delay].into_boxed_slice(),
                at: 0,
                mute: bounds.lead_in,
                poisoned: false,
                silent: rest_after,
                rest_after,
            },
        })
    }

    /// Returns the reverb inside, to ask about its settings.
    ///
    /// Its [loop delay](FdnReverb::loop_delay) is the latest a shifted echo arrives, past
    /// [`loop_delay`](Self::loop_delay).
    #[must_use]
    pub fn reverb(&self) -> &FdnReverb<F> {
        &self.reverb
    }

    /// Returns the number of output channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns the frames the feedback is delayed by: 32 plus the shifter's latency.
    #[must_use]
    pub fn loop_delay(&self) -> Samples {
        Samples::new(self.feedback.delayed.len() / self.lines())
    }

    /// Returns the interval in use, which is moved up if a frame could not step it.
    #[must_use]
    pub fn interval(&self) -> PitchShift {
        self.feedback.shifter.shift()
    }

    /// Returns the most the shifter can gain in level, which the shifted part is divided by.
    #[must_use]
    pub fn shifter_gain_bound(&self) -> f64 {
        let scale: f64 = self.feedback.scale.into();
        1.0 / scale
    }

    /// Returns how much of the feedback goes through the shifter, as last set.
    #[must_use]
    pub fn amount(&self) -> Mix {
        Mix::new(self.feedback.amount.target().into()).unwrap_or(Mix::WET)
    }

    /// Sets how much of the feedback goes through the shifter, from 0 to 1, over 20 ms.
    ///
    /// At 0 it is the plain reverb with a delayed feedback; at 1 all of it climbs.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_dsp_reverb::{FdnLayout, Shimmer};
    /// # use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShift, StftGeometry, WindowLength};
    /// # use tutti_units::{SampleRate, Samples};
    /// # let rate = SampleRate::HZ_48000;
    /// # let window = StftGeometry::new(
    /// #     rate,
    /// #     WindowLength::new(Samples::new(1_024)).unwrap(),
    /// #     HopSize::new(Samples::new(256)).unwrap(),
    /// # );
    /// # let octave = PitchShift::new(1_200.0).unwrap();
    /// # let geometry = ColaGeometry::try_from(window).unwrap();
    /// # let mut shimmer = Shimmer::<f32>::new(&FdnLayout::tuned(rate, 8), rate, octave, geometry).unwrap();
    /// use tutti_units::Mix;
    ///
    /// shimmer.set_amount(Mix::new(0.25).unwrap());
    /// assert_eq!(shimmer.amount(), Mix::new(0.25).unwrap());
    /// ```
    pub fn set_amount(&mut self, amount: Mix) {
        self.feedback.amount.retarget(F::from_design(amount.get()));
    }

    /// Sets the reverb's decay, size, diffusion and modulation, as [`FdnReverb::retarget`] does.
    ///
    /// # Errors
    ///
    /// Returns [`FdnControlError`], and leaves the settings as they were.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_dsp_reverb::{FdnLayout, Shimmer};
    /// # use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShift, StftGeometry, WindowLength};
    /// # use tutti_units::{SampleRate, Samples};
    /// # let rate = SampleRate::HZ_48000;
    /// # let window = StftGeometry::new(
    /// #     rate,
    /// #     WindowLength::new(Samples::new(1_024)).unwrap(),
    /// #     HopSize::new(Samples::new(256)).unwrap(),
    /// # );
    /// # let octave = PitchShift::new(1_200.0).unwrap();
    /// # let geometry = ColaGeometry::try_from(window).unwrap();
    /// # let mut shimmer = Shimmer::<f32>::new(&FdnLayout::tuned(rate, 8), rate, octave, geometry).unwrap();
    /// use tutti_dsp_reverb::FdnControls;
    ///
    /// assert!(shimmer.retarget(&FdnControls::DEFAULT).is_ok());
    /// ```
    pub fn retarget(&mut self, controls: &FdnControls) -> Result<(), FdnControlError> {
        self.reverb.retarget(controls)
    }

    /// Sets the reverb's settings, moving bad ones into range, as [`FdnReverb::retarget_clamped`]
    /// does.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_dsp_reverb::{FdnLayout, Shimmer};
    /// # use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShift, StftGeometry, WindowLength};
    /// # use tutti_units::{SampleRate, Samples};
    /// # let rate = SampleRate::HZ_48000;
    /// # let window = StftGeometry::new(
    /// #     rate,
    /// #     WindowLength::new(Samples::new(1_024)).unwrap(),
    /// #     HopSize::new(Samples::new(256)).unwrap(),
    /// # );
    /// # let octave = PitchShift::new(1_200.0).unwrap();
    /// # let geometry = ColaGeometry::try_from(window).unwrap();
    /// # let mut shimmer = Shimmer::<f32>::new(&FdnLayout::tuned(rate, 8), rate, octave, geometry).unwrap();
    /// use tutti_dsp_reverb::FdnControls;
    ///
    /// shimmer.retarget_clamped(&FdnControls::DEFAULT);
    /// ```
    pub fn retarget_clamped(&mut self, controls: &FdnControls) {
        self.reverb.retarget_clamped(controls);
    }

    /// Freezes the reverb, as [`FdnReverb::set_frozen`] does.
    ///
    /// The shifted part still loses level, so only an [amount](Self::set_amount) of 0 goes round
    /// for ever.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_dsp_reverb::{FdnLayout, Shimmer};
    /// # use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShift, StftGeometry, WindowLength};
    /// # use tutti_units::{SampleRate, Samples};
    /// # let rate = SampleRate::HZ_48000;
    /// # let window = StftGeometry::new(
    /// #     rate,
    /// #     WindowLength::new(Samples::new(1_024)).unwrap(),
    /// #     HopSize::new(Samples::new(256)).unwrap(),
    /// # );
    /// # let octave = PitchShift::new(1_200.0).unwrap();
    /// # let geometry = ColaGeometry::try_from(window).unwrap();
    /// # let mut shimmer = Shimmer::<f32>::new(&FdnLayout::tuned(rate, 8), rate, octave, geometry).unwrap();
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::Tail;
    ///
    /// shimmer.set_frozen(true);
    /// assert_eq!(shimmer.tail(TAIL_FLOOR), Tail::Unbounded);
    /// ```
    pub fn set_frozen(&mut self, frozen: bool) {
        self.reverb.set_frozen(frozen);
    }

    /// Returns how many frames of processing are left until
    /// [`is_ramping`](StatefulProcessor::is_ramping) is `false`, if the settings stay: that of
    /// [`FdnReverb::ramp_frames_left`], or of the amount's ramp if that is longer.
    #[must_use]
    pub fn ramp_frames_left(&self) -> Samples {
        let chunks = self
            .reverb
            .ramp_chunks_left()
            .max(chunks_left(&self.feedback.amount));
        Samples::new(self.reverb.frames_until_chunk(chunks))
    }

    /// Makes every setting take effect at once, skipping the glide.
    pub fn jump_to_target(&mut self) {
        self.reverb.jump_to_target();
        self.feedback.amount.jump_to_target();
        self.feedback.share = self.feedback.amount.target();
    }

    /// Silences the reverb, the delayed feedback and the shifter. Glides end at their targets, and
    /// the settings are kept.
    pub fn reset(&mut self) {
        self.jump_to_target();
        self.reverb.reset();
        self.feedback.reset();
    }

    // Whether every state the next frame reads is exactly 0: the reverb's lines and shelves
    // ([`FdnReverb::is_at_rest`]), the delayed feedback and what the shifter has still to give.
    // Silent input then gives exactly 0 out for ever, and [`advance`](Self::advance) is the same
    // as running the silence, bit for bit. A comparison a line and two more.
    /// Returns `true` if silent input would give exactly silent output from now on.
    ///
    /// See [Rest](Self#rest) for how long it takes to get there.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.feedback.silent >= self.feedback.rest_after && self.reverb.is_at_rest()
    }

    /// Returns how many frames of silent feedback it takes to empty the delayed feedback and
    /// shifter.
    ///
    /// That is [`loop_delay`](Self::loop_delay) plus the shifter's [tail](PitchShifter::tail).
    #[must_use]
    pub fn rest_frames(&self) -> Samples {
        Samples::new(self.feedback.rest_after)
    }

    // At rest, this leaves the shimmer where `frames` frames of silent input through
    // [`process`](Self::process) would, bit for bit: [`FdnReverb::advance`], the amount's ramp and
    // the shifter's stream. No transform is run; the time taken is linear in `frames`, a few
    // operations a frame. What is still delayed or in the shifter is emptied.
    /// Skips `frames` frames of silent input, for a shimmer that is done with its input.
    ///
    /// For a shimmer [at rest](Self::is_at_rest) the result is exactly that of processing the
    /// silence. Whatever it holds, nothing from before the skip sounds again. It runs no transform,
    /// but takes time linear in `frames`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_dsp_reverb::{FdnLayout, Shimmer};
    /// # use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShift, StftGeometry, WindowLength};
    /// # use tutti_units::{SampleRate, Samples};
    /// # let rate = SampleRate::HZ_48000;
    /// # let window = StftGeometry::new(
    /// #     rate,
    /// #     WindowLength::new(Samples::new(1_024)).unwrap(),
    /// #     HopSize::new(Samples::new(256)).unwrap(),
    /// # );
    /// # let octave = PitchShift::new(1_200.0).unwrap();
    /// # let geometry = ColaGeometry::try_from(window).unwrap();
    /// # let mut shimmer = Shimmer::<f32>::new(&FdnLayout::tuned(rate, 8), rate, octave, geometry).unwrap();
    /// use tutti_units::Samples as Frames;
    ///
    /// assert!(shimmer.is_at_rest());
    /// shimmer.advance(Frames::new(48_000));
    /// assert!(shimmer.is_at_rest());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        let into = self.reverb.chunk_into();
        let starts = self.reverb.advance_counting(frames);
        let lines = self.lines();
        self.feedback.advance(frames.get(), into, starts, lines);
        // The count of silent feedback did not go on with the skipped frames. Once, at the first
        // of them, what is delayed and what the shifter holds is emptied.
        if frames != Samples::ZERO && self.feedback.silent < self.feedback.rest_after {
            self.feedback.reset();
        }
    }

    /// Returns zero: the feedback's delay is inside the loop.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    // How long the shimmer rings after its input stops, until it is `floor` below the input's
    // peak; it may be longer than the true ring-out, never shorter. It is the reverb's figure for
    // a loop that never gains and whose trips are a line, the [`loop_delay`](Self::loop_delay) and
    // the latest the shifter delays, bounded by the energy of the whole loop.
    // [`Tail::Unknown`] while the [amount](Self::amount) moves, and after it has moved until the
    // shimmer is [at rest](Self::is_at_rest) or [reset](Self::reset) (a share that changes mixes
    // the two paths' energies, so the loop's bound does not cover what went round meanwhile),
    // [`Tail::Unbounded`] for a lossless or frozen reverb. Until then the reverb's figure also
    // counts what earlier frames fed the lines ([`FdnReverb::tail`]).
    /// Returns how long the shimmer rings after its input stops, until it is `floor` down.
    ///
    /// It may be longer than the truth, never shorter.
    ///
    /// - [`Tail::Unbounded`] for an endless or frozen reverb.
    /// - [`Tail::Unknown`] while the amount moves, and after it has moved until the shimmer is
    ///   [at rest](Self::is_at_rest) or [reset](Self::reset). A changing mix has no provable
    ///   length.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_dsp_reverb::{FdnLayout, Shimmer};
    /// # use tutti_dsp_stft::{ColaGeometry, HopSize, PitchShift, StftGeometry, WindowLength};
    /// # use tutti_units::{SampleRate, Samples};
    /// # let rate = SampleRate::HZ_48000;
    /// # let window = StftGeometry::new(
    /// #     rate,
    /// #     WindowLength::new(Samples::new(1_024)).unwrap(),
    /// #     HopSize::new(Samples::new(256)).unwrap(),
    /// # );
    /// # let octave = PitchShift::new(1_200.0).unwrap();
    /// # let geometry = ColaGeometry::try_from(window).unwrap();
    /// # let mut shimmer = Shimmer::<f32>::new(&FdnLayout::tuned(rate, 8), rate, octave, geometry).unwrap();
    /// use tutti_dsp_lti::TAIL_FLOOR;
    ///
    /// assert!(shimmer.tail(TAIL_FLOOR).samples().is_some());
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.feedback.amount.is_moving() {
            return Tail::Unknown;
        }
        let silent = self.is_at_rest();
        let tail = self.reverb.tail_after(floor, silent);
        if self.feedback.moved && !silent && tail != Tail::Unbounded {
            return Tail::Unknown;
        }
        tail
    }

    fn lines(&self) -> usize {
        self.feedback.taken.len() / CHUNK
    }

    /// Processes a block, as [`FdnReverb::process`] does, with the shifter in the feedback.
    ///
    /// It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] if the block's output is not the layout's width. Nothing
    /// is processed then.
    ///
    /// See [`Shimmer`](Self#examples) for an example.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        block.check_output(self.width())?;
        let bad_input = block
            .input()
            .iter()
            .any(|plane| plane.iter().any(|x| !x.is_finite()));
        // A silent shimmer carries nothing of what fed it.
        if self.is_at_rest() {
            self.reverb.forget();
            self.feedback.moved = false;
        }
        let Self {
            reverb, feedback, ..
        } = self;
        reverb.process_with(block, |into, f| feedback.frame(into, f))?;
        if bad_input || self.feedback.poisoned {
            self.reset();
        }
        Ok(())
    }
}

impl<F: Float + FftFloat> Feedback<F> {
    fn reset(&mut self) {
        // The shifter's frames stay where they are, as under silence; so does what is left of
        // the lead-in.
        self.shifter.reset();
        self.taken.fill(F::ZERO);
        self.shifted.fill(F::ZERO);
        self.delayed.fill(F::ZERO);
        self.poisoned = false;
        self.silent = self.rest_after;
        self.moved = false;
    }

    /// The silent stretch of `frames` frames, from `into` frames into a chunk with `starts` chunk
    /// starts in it.
    fn advance(&mut self, frames: usize, into: usize, starts: usize, lines: usize) {
        if starts > 0 {
            self.amount.advance(Samples::new(starts));
            self.share = self.amount.now();
        }
        self.at = (self.at + frames % (self.delayed.len() / lines)) % (self.delayed.len() / lines);
        // The shifter takes a chunk at each chunk's end.
        let shifted = (into + frames) / CHUNK * CHUNK;
        if shifted > 0 {
            self.shifter.advance(Samples::new(shifted));
            self.shifted.fill(F::ZERO);
            self.mute -= self.mute.min(shifted);
        }
    }

    /// One frame of the reverb's feedback `f`, one word a line, `into` frames into its chunk.
    fn frame(&mut self, into: usize, f: &mut [F]) {
        if into == 0 {
            self.amount.advance(Samples::new(1));
            self.moved |= self.amount.now() != self.share;
            self.share = self.amount.now();
        }
        let lines = f.len();
        let dry_share = F::ONE - self.share;
        let dry = &mut self.delayed[self.at * lines..][..lines];
        self.silent = if f.iter().all(|&f| f == F::ZERO) {
            (self.silent + 1).min(self.rest_after)
        } else {
            0
        };
        for (i, (f, dry)) in f.iter_mut().zip(dry).enumerate() {
            self.taken[i * CHUNK + into] = *f;
            let out = dry_share * *dry + self.share * self.scale * self.shifted[i * CHUNK + into];
            self.poisoned |= !f.is_finite() || !out.is_finite();
            *dry = *f;
            *f = out;
        }
        self.at += 1;
        if self.at * lines == self.delayed.len() {
            self.at = 0;
        }
        if into + 1 == CHUNK {
            self.shift(lines);
        }
    }

    /// The chunk in hand through the shifter, for the next chunk to read.
    fn shift(&mut self, lines: usize) {
        let channels = ChannelCount::clamped(lines);
        let (Ok(input), Ok(output)) = (
            Planes::new(&self.taken, channels),
            PlanesMut::new(&mut self.shifted, channels),
        ) else {
            // The buffers hold 32 frames of each line.
            return;
        };
        let ran = self.shifter.process(input, output);
        debug_assert!(ran.is_ok_and(|counts| counts.produced.get() == CHUNK));
        let muted = self.mute.min(CHUNK);
        for plane in self.shifted.as_chunks_mut::<CHUNK>().0 {
            plane[..muted].fill(F::ZERO);
        }
        self.mute -= muted;
    }
}

impl<F: Float + FftFloat> StatefulProcessor for Shimmer<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.reverb.is_ramping() || self.feedback.amount.is_moving()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        Self::is_at_rest(self)
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
