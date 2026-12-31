use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cell::Cell;
use core::f64::consts::TAU;
use core::num::NonZeroUsize;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
use tutti_dsp_interpolation::Ramp;
use tutti_dsp_section::{FirstOrder, FirstOrderState};
use tutti_units::{
    Db, Gain, Hz, Latency, Mix, ReadPosition, Real, RunningPhase, SampleRate, SampleSpan, Samples,
    Seconds, Tail,
};

use crate::absorption::{MAX_STEP, check_decay, clamp_decay, clamp_or, decay_rate};
use crate::chunk::{CHUNK, Chunks, mix_down, ramp_chunks, sweep_phase};
use crate::loop_bound::{Trip, loop_tail, moving_read, unproven};
use crate::{
    Absorption, AbsorptionError, Fdn, Line, Matrix, MatrixError, MaxDecay, Network, Stage,
};

/// The most delay lines a network can have, 64.
pub const MAX_LINES: usize = 64;

/// The line lengths at 44.1 kHz of [`FdnLayout::tuned`], values near primes so that the delays
/// share few factors.
const LENGTHS: [usize; 16] = [
    1031, 1327, 1523, 1801, 2053, 2287, 2621, 2999, 3331, 3571, 3911, 4241, 4549, 4793, 5099, 5393,
];

/// The lengths of a layout are those at a size of one half: a size `s` scales them by `0.5 + s`,
/// from half to one and a half times.
const SIZE_OFFSET: f64 = 0.5;

/// The longest scale a size makes, which the lines have room for.
const LONGEST_SCALE: f64 = 1.5;

/// The most a line's length moves in a chunk while the size changes: half a frame, a pitch bend of
/// 27 cents at the 32-frame chunk, so a size sweep has no audible pitch artefact. The longest line
/// going from the shortest size to the longest takes seconds.
const SLEW: f64 = 0.5;

/// The deepest modulation, in frames at 44.1 kHz and scaled to the rate, at a depth of one.
const MAX_MODULATION: f64 = 8.0;

/// The rates of the modulation, in hertz.
const MODULATION_RATES: (Hz, Hz) = (Hz::new(0.05), Hz::new(5.0));

/// Why an [`FdnReverb`] cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum FdnError {
    /// The number of lines is not from 1 to [`MAX_LINES`].
    #[error("a network has 1 to {MAX_LINES} lines, not {0}")]
    Lines(usize),
    /// The output has no channel.
    #[error("the output has no channel")]
    Width,
    /// The matrix cannot mix this many lines.
    #[error(transparent)]
    Matrix(#[from] MatrixError),
    /// The crossovers are not two frequencies below Nyquist (half the sample rate), the lower
    /// first.
    #[error(
        "the crossovers ({low:?}, {high:?}) are not two frequencies below Nyquist, the first below the second"
    )]
    Crossover {
        /// The frequency between the low and middle bands.
        low: Hz,
        /// The frequency between the middle and high bands.
        high: Hz,
    },
}

/// Why an [`FdnReverb`] refused new settings.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum FdnControlError {
    /// A decay time is not finite and above zero, or the three bands are not in falling order.
    #[error(transparent)]
    Decay(#[from] AbsorptionError),
    /// The modulation rate is not finite.
    #[error("the modulation rate {0:?} is not finite")]
    Rate(Hz),
}

/// What an [`FdnReverb`] is built from: its delay lines, how they mix, and its output.
///
/// These are chosen once. What you change while it plays is in [`FdnControls`].
///
/// # Examples
///
/// A mono reverb of four lines, mixed by a Hadamard matrix:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_buffers::ChannelCount;
/// use tutti_dsp_reverb::{FdnLayout, FdnReverb, Matrix, MaxDecay};
/// use tutti_units::{Hz, SampleRate, Seconds};
///
/// let lengths = [1031, 1327, 1523, 1801].map(|n| NonZeroUsize::new(n).unwrap());
/// let layout = FdnLayout::new(lengths.to_vec())
///     .with_matrix(Matrix::Hadamard)
///     .with_width(ChannelCount::MONO)
///     .with_max_decay(MaxDecay::new(Seconds::new(20.0)).unwrap())
///     .with_crossover([Hz::new(400.0), Hz::new(5_000.0)]);
/// assert_eq!(layout.width(), ChannelCount::MONO);
/// assert_eq!(layout.max_decay().get(), Seconds::new(20.0));
///
/// assert!(FdnReverb::<f32>::new(&layout, SampleRate::HZ_48000).is_ok());
/// ```
///
/// With the `serde` feature a layout saves as its fields. Its limits are checked by
/// [`FdnReverb::new`], as for a layout made in code.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FdnLayout {
    lengths: Vec<NonZeroUsize>,
    matrix: Matrix,
    width: ChannelCount,
    max_decay: MaxDecay,
    crossover: [Hz; 2],
}

impl FdnLayout {
    /// The default crossovers, between the low, middle and high bands: 300 Hz and 4 kHz.
    pub const CROSSOVER: [Hz; 2] = [Hz::new(300.0), Hz::new(4_000.0)];

    /// Creates a layout with delay lines of the given `lengths`, in frames.
    ///
    /// Pick lengths with few common factors, so that echoes do not pile up on each other. The
    /// lengths are those at a size of one half.
    ///
    /// It has a [`Matrix::Householder`], two output channels, a longest decay of
    /// [`MaxDecay::DEFAULT`] and the crossovers [`CROSSOVER`](Self::CROSSOVER).
    ///
    /// See [`FdnLayout`](Self#examples) for an example.
    #[must_use]
    pub fn new(lengths: Vec<NonZeroUsize>) -> Self {
        Self {
            lengths,
            matrix: Matrix::Householder,
            width: ChannelCount::STEREO,
            max_decay: MaxDecay::DEFAULT,
            crossover: Self::CROSSOVER,
        }
    }

    /// Creates a layout with up to 16 ready-made line lengths, scaled to `rate`.
    ///
    /// This is the easy way to start. The lengths run from 1,031 to 5,393 frames at 44.1 kHz; the
    /// other settings are those of [`new`](Self::new).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::FdnLayout;
    /// use tutti_units::SampleRate;
    ///
    /// let layout = FdnLayout::tuned(SampleRate::HZ_44100, 8);
    /// assert_eq!(layout.lengths().len(), 8);
    /// assert_eq!(layout.lengths()[0].get(), 1_031);
    /// ```
    #[must_use]
    pub fn tuned(rate: SampleRate, lines: usize) -> Self {
        let lengths = LENGTHS
            .iter()
            .take(lines)
            .map(|&m| {
                let frames = <f64 as Real>::round(rate.get() / 44_100.0 * m as f64) as usize;
                NonZeroUsize::new(frames.min(1 << 20)).unwrap_or(NonZeroUsize::MIN)
            })
            .collect();
        Self::new(lengths)
    }

    /// Returns the layout with `matrix` mixing the lines.
    ///
    /// Only a [`Matrix::Householder`] lets [`FdnControls::diffusion`] change the mixing.
    ///
    /// See [`FdnLayout`](Self#examples) for an example.
    #[must_use]
    pub fn with_matrix(mut self, matrix: Matrix) -> Self {
        self.matrix = matrix;
        self
    }

    /// Returns the layout with `width` output channels.
    ///
    /// Line `i` goes to channel `i mod width`, scaled by `sqrt(width / lines)` so that the output
    /// keeps the energy of the lines.
    ///
    /// See [`FdnLayout`](Self#examples) for an example.
    #[must_use]
    pub fn with_width(mut self, width: ChannelCount) -> Self {
        self.width = width;
        self
    }

    /// Returns the layout with `max_decay` as the longest reverberation time the settings may ask
    /// for.
    ///
    /// See [`FdnLayout`](Self#examples) for an example.
    #[must_use]
    pub fn with_max_decay(mut self, max_decay: MaxDecay) -> Self {
        self.max_decay = max_decay;
        self
    }

    /// Returns the layout with the two frequencies that divide the low, middle and high bands.
    ///
    /// The first is below the second, and both below Nyquist (half the sample rate). At each, the
    /// decay is halfway, in decibels, between the two bands.
    ///
    /// See [`FdnLayout`](Self#examples) for an example.
    #[must_use]
    pub fn with_crossover(mut self, crossover: [Hz; 2]) -> Self {
        self.crossover = crossover;
        self
    }

    /// Returns the length of each line in frames, at a size of one half.
    #[must_use]
    pub fn lengths(&self) -> &[NonZeroUsize] {
        &self.lengths
    }

    /// Returns the matrix that mixes the lines.
    #[must_use]
    pub fn matrix(&self) -> &Matrix {
        &self.matrix
    }

    /// Returns the number of output channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.width
    }

    /// Returns the longest reverberation time the settings may ask for.
    #[must_use]
    pub fn max_decay(&self) -> MaxDecay {
        self.max_decay
    }

    /// Returns the two frequencies that divide the decay bands.
    #[must_use]
    pub fn crossover(&self) -> [Hz; 2] {
        self.crossover
    }
}

// The decay times are Jot's design (see [`Absorption::from_band_rt60`]): every line's loop filter is
// a gain and two shelves that give the reverb `low` at DC and below the layout's first crossover,
// `mid` between the crossovers and `high` at Nyquist and above the second, so all the lines decay
// alike whatever their length.
//
// **The bands fall in order**, `low >= mid >= high`, and [`retarget`](FdnReverb::retarget) refuses
// others ([`retarget_clamped`](FdnReverb::retarget_clamped) shortens a band to the one below it). With the bands in order the loop filter's gain at no frequency passes its DC gain, so the
// loop is stable by that order alone; with a band out of order the filter that gives each band its
// gain is a sum of three, which peaks up to 5% over its largest gain (measured for first-order
// splits at 300 Hz and 4 kHz), and a long decay cannot take that. If you expose the three decays as
// independent controls, sort them before calling `retarget`.
/// The settings of an [`FdnReverb`] that can change while it runs.
///
/// The *reverberation time* here is per band: how long the low, middle and high frequencies take to
/// fall by 60 dB. High frequencies usually die first, as in a real room.
///
/// # Examples
///
/// A hall: long in the lows, shorter in the highs.
///
/// ```
/// use tutti_dsp_reverb::FdnControls;
/// use tutti_units::Seconds;
///
/// let hall = FdnControls {
///     low: Some(Seconds::new(3.0)),
///     mid: Some(Seconds::new(2.2)),
///     high: Some(Seconds::new(0.9)),
///     ..FdnControls::DEFAULT
/// };
/// assert!(hall.low > hall.mid && hall.mid > hall.high);
/// ```
///
/// # The bands fall in order
///
/// `low >= mid >= high` is required. [`retarget`](FdnReverb::retarget) refuses other orders, and
/// [`retarget_clamped`](FdnReverb::retarget_clamped) shortens a band to the one below it. The order
/// is what keeps the echoes from growing, so sort three independent knobs before sending them.
///
/// A time of `None` has no limit: that band never dies, and `None` counts as longer than any time.
///
/// # Saving
///
/// With the `serde` feature the settings save as their fields, `None` as `null`. A missing field is
/// an error. A value is kept as written, and `retarget` or `retarget_clamped` judges it later.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FdnControls {
    /// The reverberation time of the low frequencies, or `None` for echoes that never die.
    ///
    /// It is clamped to between 50 ms and the layout's [`MaxDecay`].
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub low: Option<Seconds>,
    /// The reverberation time of the middle frequencies, no longer than `low`.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub mid: Option<Seconds>,
    /// The reverberation time of the high frequencies, no longer than `mid`.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub high: Option<Seconds>,
    // The size: `0` to `1` scales every line from half to one and a half times the layout's
    // lengths (rounded to whole frames). **A move lands over seconds, by design**: a line's length
    // moves half a frame a chunk, a pitch bend of 27 cents, so the longest line going from one end to the
    // other takes seconds.
    /// The size of the room, from 0 to 1: it scales every line from half to one and a half times.
    ///
    /// A change arrives slowly, over seconds, because a line that changes length bends the pitch.
    /// It moves half a frame every 32 frames, a bend of 27 cents (hundredths of a semitone).
    pub size: Mix,
    // How much the lines mix, `0` to `1`, for a [`Matrix::Householder`] layout: the matrix is the
    // reflection `I - 2 v v^T` of the unit vector `v` that goes from one axis (no line feeds
    // another: parallel combs, the sparse end) at `0` to `1 / sqrt(N)` on every line (the Householder
    // matrix, the smooth end) at `1`. It is orthogonal at every setting, so the loop never gains. A
    // Hadamard or an identity layout has no diffusion to move.
    /// How thoroughly the lines mix, from 0 to 1.
    ///
    /// At 0 each line feeds only itself, which gives sparse, separate echoes. At 1 every line feeds
    /// every other, which gives a smooth wash. It works with a [`Matrix::Householder`] layout only.
    pub diffusion: Mix,
    /// The *modulation depth*: how far the line lengths waver, from 0 (still) to 1.
    ///
    /// A little wavering breaks up metallic ringing. At 1 a line moves 8 frames either way at 44.1
    /// kHz, scaled to your rate. While it is above 0 the lines are read between frames.
    pub depth: Mix,
    /// How fast the line lengths waver, clamped to between 0.05 and 5 Hz.
    pub rate: Hz,
}

impl FdnControls {
    /// Decay times of 2.4, 2 and 1.2 s (low to high), a size of one half, full diffusion, no
    /// wavering.
    ///
    /// The rate of 0.5 Hz does nothing until `depth` is above zero.
    pub const DEFAULT: Self = Self {
        low: Some(Seconds::new(2.4)),
        mid: Some(Seconds::new(2.0)),
        high: Some(Seconds::new(1.2)),
        size: Mix::new(0.5).unwrap(),
        diffusion: Mix::WET,
        depth: Mix::DRY,
        rate: Hz::new(0.5),
    };

    /// Echoes that never die: every decay is `None`, the rest as [`DEFAULT`](Self::DEFAULT).
    pub const LOSSLESS: Self = Self {
        low: None,
        mid: None,
        high: None,
        ..Self::DEFAULT
    };
}

impl Default for FdnControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The controls clamped to their ranges: what [`FdnReverb::retarget`] takes.
#[derive(Clone, Copy, Debug)]
struct Design {
    /// The decay rates of the bands in decades (60 dB over three) a second: `3 / T60`, zero for a
    /// time of `None`.
    rates: [f64; 3],
    /// The scale of the lengths, `0.5 + size`.
    scale: f64,
    diffusion: f64,
    depth: f64,
    rate: f64,
}

/// One line's coefficients: the mid gain and the two shelves its [`Absorption`] makes.
#[derive(Clone, Copy, Debug)]
struct Coefficients<F> {
    gain: F,
    low: FirstOrder<F>,
    high: FirstOrder<F>,
}

// It is a feedback delay network reverberator (Julius O. Smith, *Physical Audio Signal
// Processing*, "Feedback Delay Networks"; Jot and Chaigne 1991).
//
// The network of `N` lines is `s[n + M_i] = A G(s[n]) + b x[n]`, the output the sum of the lines' own
// outputs (before their absorption, so nothing sounds before the shortest line has gone round and
// the loop gain is the network's).
//
// Each line's output goes through its [`Absorption`] `G_i`, the matrix mixes the `N` of them and the
// input is added back in. Lines of a mixing [`Matrix`] with absorption at gain one are lossless: the
// energy in the lines is kept for ever. The decay times of the three bands are the controls
// ([`FdnControls`]): they become every line's gain and two shelves, designed for that line's
// length, so all the lines decay at one rate and the reverb at the times asked for (so that a
// signal falls 60 dB in the decay time; PASP: `g_i = 10^(-3 M_i T / T60)`). The input is the mean of the input's channels and `b` has gain
// `1 / sqrt(N)` on every line and the opposite sign on the last, which is not an eigenvector of the
// Householder matrix, so a mixing matrix spreads it.
//
// **Size, diffusion and modulation.** The lines are read with linear interpolation. A line's length is
// the layout's scaled by the size (`0.5` to `1.5`) and moves half a frame a chunk toward it; the
// modulation adds a sine of the depth and rate, a quarter of a turn per line apart, to every
// line's length, linearly across each chunk; the diffusion makes the matrix the reflection of
// [`FdnControls::diffusion`]. The loop's gain is none of their business: the matrix stays
// orthogonal and the reads are of two frames, so a loop with its gain at one keeps its energy
// (with the modulation off) or loses it only to the interpolation (with it on).
//
// The controls move on ramps the reverb owns, 20 ms in chunks of 32 frames. A NaN or an infinity
// that reaches a line resets the whole network after the block that wrote it (the lines are
// coupled).
//
// **Tail.** [`tail`](Self::tail) and [`tail_at`](Self::tail_at) are the tail of the low band, the
// slowest, with the longest group delay the shelves can have for the same low band, so they do
// not fall as a decay moves toward its longest; the mid and the high decays do not change them.
// The tail with the controls of [`network`](Self::network) is no longer than these.
//
// **Processing the feedback.** [`process_with`](Self::process_with) runs a closure over the
// feedback every frame, and [`set_loop_delay`](Self::set_loop_delay) says the frames it adds to a
// trip. A pitch shifter there is a shimmer reverb, which is `Shimmer` with the `fft` feature.
/// A reverb whose reverberation time you set in seconds, separately for lows, mids and highs.
///
/// Choose it for rooms and halls when you want to say how long they ring. For two knobs and nothing
/// else, use [`Freeverb`](crate::Freeverb).
///
/// It is a *feedback delay network*: several delay lines whose outputs are mixed by a matrix and
/// fed back into their inputs, each losing a little level on every trip. It takes the mean of the
/// input's channels and gives only the echoes.
///
/// # Examples
///
/// A reverb of eight lines, told how long to ring:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_reverb::{FdnControls, FdnLayout, FdnReverb};
/// use tutti_units::{SampleRate, Seconds};
///
/// let rate = SampleRate::HZ_44100;
/// let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 8), rate).unwrap();
/// reverb
///     .retarget(&FdnControls {
///         low: Some(Seconds::new(3.0)),
///         mid: Some(Seconds::new(1.5)),
///         high: Some(Seconds::new(0.6)),
///         ..FdnControls::DEFAULT
///     })
///     .unwrap();
/// reverb.jump_to_target(); // start on these settings
///
/// let mut input = [0.0f32; 2_048];
/// input[0] = 1.0;
/// let mut output = [0.0f32; 2 * 2_048];
/// let mut block = Block::new(
///     Planes::mono(&input),
///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
/// )
/// .unwrap();
/// reverb.process(&mut block).unwrap();
/// // Nothing sounds before the shortest line, 1,031 frames, has gone round.
/// assert!(output[..1_031].iter().all(|&y| y == 0.0));
/// assert!(output[1_031] != 0.0);
/// ```
///
/// # Frozen and endless rooms
///
/// [`FdnControls::LOSSLESS`] or [`set_frozen`](Self::set_frozen) keep the echoes going for ever.
///
/// # Processing the echoes on their way back
///
/// [`process_with`](Self::process_with) runs your code on the fed-back signal every frame. A pitch
/// shifter there makes a *shimmer* reverb, which `Shimmer` (feature `fft`) is.
///
/// # Changing settings while it plays
///
/// Settings glide over 20 ms in steps of 32 frames; size moves more slowly, over seconds for long
/// lines. [`is_ramping`](StatefulProcessor::is_ramping) is `true` until all have arrived, and
/// [`ramp_frames_left`](Self::ramp_frames_left) says how long that takes. A NaN or an infinity that
/// reaches a line resets the whole network after that block.
///
/// # Background
///
/// Julius O. Smith, *Physical Audio Signal Processing*, "Feedback Delay Networks"; Jot and Chaigne
/// 1991. Each line's loop filter is a gain and two shelf filters designed for its length (see
/// [`Absorption`]), so a signal falls 60 dB in the decay time whichever line it is in.
#[derive(Clone, Debug)]
pub struct FdnReverb<F> {
    rate: SampleRate,
    matrix: Matrix,
    width: ChannelCount,
    max_decay: MaxDecay,
    crossover: [Hz; 2],
    /// The layout's lengths: those of a size of one half.
    nominal: Box<[usize]>,
    lines: Box<[DelayLine<F>]>,
    /// The two shelves' delayed words of every line.
    stores: Box<[[FirstOrderState<F>; 2]]>,
    coefficients: Box<[Coefficients<F>]>,
    /// The input gains `b`.
    input: Box<[F]>,
    /// The scale of a channel's sum of lines, `sqrt(width / N)`.
    output: F,
    /// The decay rates of the low, mid and high bands in decades a second, stepped once a chunk.
    decay: [Ramp<F>; 3],
    diffusion: Ramp<F>,
    depth: Ramp<F>,
    /// The controls last taken, clamped to their ranges.
    taken: Design,
    /// Whether the reverb is frozen: the loop at gain one and the input muted.
    frozen: bool,
    /// The gain of the input, one, or zero while frozen, stepped once a chunk.
    gate: Ramp<F>,
    /// The length of each line in frames, moving toward the size's.
    base: Box<[f64]>,
    /// Where each line is read at the start and at the end of the chunk, in frames: the length and
    /// the modulation. A frame of the chunk reads between them.
    start: Box<[f64]>,
    end: Box<[f64]>,
    /// The modulation's phase at the end of the last chunk begun.
    phase: RunningPhase,
    /// The unit vector of the reflection, `N` words.
    reflection: Box<[F]>,
    chunks: Chunks,
    /// The line outputs and the mixed feedback of a frame.
    outs: Box<[F]>,
    mixed: Box<[F]>,
    /// The frames a processor in the feedback adds to a trip.
    loop_delay: Samples,
    /// Whether a processor in the feedback is one the figure cannot take as a gain on each line:
    /// the tail is then bounded by the energy of the whole loop, mixed lines or not.
    bounded_by_energy: bool,
    /// The last [`tail`](Self::tail) asked, so a repeated question costs a comparison.
    memo: Cell<Option<TailMemo>>,
    fed: Fed,
}

/// What the frames run since the lines were last found silent did: what they carry comes of them.
#[derive(Clone, Copy, Debug)]
struct Fed {
    /// The slowest rate of each band a frame ran that was not zero; infinite for none.
    rates: [f64; 3],
    /// Whether a frame ran a band that loses nothing, or ran frozen: what the lines carry then has
    /// no figure from the controls, only from the peak written.
    lossless: bool,
    /// The deepest and the fastest modulation.
    depth: f64,
    sweep: f64,
    /// Whether a frame ran with the lines mixed, and whether one ran with each on its own.
    mixed: bool,
    unmixed: bool,
    /// The largest input the lines have taken and the largest value written to them.
    input: f64,
    peak: f64,
    /// The shortest and the longest each line has been, the first `lines` of each; 0 for none.
    lengths: [[usize; MAX_LINES]; 2],
}

impl Fed {
    const NOTHING: Self = Self {
        rates: [f64::INFINITY; 3],
        lossless: false,
        input: 0.0,
        peak: 0.0,
        depth: 0.0,
        sweep: 0.0,
        mixed: false,
        unmixed: false,
        lengths: [[0; MAX_LINES]; 2],
    };
}

/// The controls a figure is asked for.
#[derive(Clone, Copy, Debug)]
struct Ask {
    rates: [f64; 3],
    depth: f64,
    sweep: f64,
    mixing: bool,
    /// The lines' lengths now and where they are going.
    lengths: [[usize; MAX_LINES]; 2],
}

/// What a [`FdnReverb::tail`] answer was worked out from, and the answer.
#[derive(Clone, Copy, Debug)]
struct TailMemo {
    rates: [f64; 3],
    depth: f64,
    sweep: f64,
    /// Whether a figure is worked out with the lines mixed, and whether one is with each on its
    /// own.
    mixing: [bool; 2],
    floor: Db,
    /// The lengths of the lines a figure is worked out for: now, where they are going, and the
    /// shortest and longest they were fed at. The first `lines` of each.
    lengths: [[usize; MAX_LINES]; 4],
    tail: Tail,
}

impl<F: Float> FdnReverb<F> {
    /// Creates a silent reverb from `layout` at `rate`, on the default settings.
    ///
    /// It allocates the delay lines, with room for the largest size and the deepest wavering.
    ///
    /// # Errors
    ///
    /// - [`FdnError::Lines`] if there are no lines or more than [`MAX_LINES`].
    /// - [`FdnError::Width`] if there is no output channel.
    /// - [`FdnError::Matrix`] if the matrix cannot mix that many lines, such as a Hadamard matrix
    ///   of a number that is not a power of two.
    /// - [`FdnError::Crossover`] if the crossovers are not below Nyquist, the lower first.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{FdnError, FdnLayout, FdnReverb, Matrix, MatrixError};
    /// use tutti_units::SampleRate;
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let six = FdnLayout::tuned(rate, 6).with_matrix(Matrix::Hadamard);
    /// let refused = FdnReverb::<f32>::new(&six, rate).unwrap_err();
    /// assert_eq!(refused, FdnError::Matrix(MatrixError::NotPowerOfTwo(6)));
    /// ```
    pub fn new(layout: &FdnLayout, rate: SampleRate) -> Result<Self, FdnError> {
        let n = layout.lengths().len();
        if n == 0 || n > MAX_LINES {
            return Err(FdnError::Lines(n));
        }
        if layout.width() == ChannelCount::EMPTY {
            return Err(FdnError::Width);
        }
        layout.matrix().validate(n)?;
        if Absorption::from_band_decades([0.0; 3], layout.crossover(), rate).is_none() {
            return Err(FdnError::Crossover {
                low: layout.crossover()[0],
                high: layout.crossover()[1],
            });
        }
        let sign = |i: usize| if n > 2 && i + 1 == n { -1.0 } else { 1.0 };
        let steps = Samples::new(ramp_chunks(rate));
        let room = <f64 as Real>::ceil(MAX_MODULATION * rate.get() / 44_100.0) as usize + 2;
        let nominal: Box<[usize]> = layout.lengths().iter().map(|m| m.get()).collect();
        let identity = Coefficients {
            gain: F::ONE,
            low: FirstOrder::IDENTITY,
            high: FirstOrder::IDENTITY,
        };
        let start = FdnControls::DEFAULT;
        let lines: Box<[DelayLine<F>]> = nominal
            .iter()
            .map(|&m| {
                let longest = <f64 as Real>::ceil(LONGEST_SCALE * m as f64) as usize;
                DelayLine::new(Samples::new(longest + room))
            })
            .collect();
        let mut reverb = Self {
            rate,
            matrix: layout.matrix().clone(),
            width: layout.width(),
            max_decay: layout.max_decay(),
            crossover: layout.crossover(),
            // The delay `M` of a line is read before the push that writes it, one nearer.
            lines,
            nominal,
            stores: (0..n).map(|_| [FirstOrderState::default(); 2]).collect(),
            coefficients: (0..n).map(|_| identity).collect(),
            input: (0..n)
                .map(|i| F::from_design(sign(i) / <f64 as Real>::sqrt(n as f64)))
                .collect(),
            output: F::from_design(<f64 as Real>::sqrt(
                layout.width().count() as f64 / n as f64,
            )),
            decay: [(); 3].map(|()| Ramp::new(F::ZERO).with_steps(steps)),
            diffusion: Ramp::new(F::ONE).with_steps(steps),
            depth: Ramp::new(F::ZERO).with_steps(steps),
            frozen: false,
            gate: Ramp::new(F::ONE).with_steps(steps),
            taken: Design {
                rates: [0.0; 3],
                scale: 1.0,
                diffusion: 1.0,
                depth: 0.0,
                rate: start.rate.get(),
            },
            base: (0..n).map(|_| 1.0).collect(),
            start: (0..n).map(|_| 1.0).collect(),
            end: (0..n).map(|_| 1.0).collect(),
            phase: RunningPhase::ZERO,
            reflection: (0..n).map(|_| F::ZERO).collect(),
            chunks: Chunks::new(),
            outs: (0..n).map(|_| F::ZERO).collect(),
            mixed: (0..n).map(|_| F::ZERO).collect(),
            loop_delay: Samples::ZERO,
            bounded_by_energy: false,
            memo: Cell::new(None),
            fed: Fed::NOTHING,
        };
        // The default controls are in range, so they are never refused.
        reverb.retarget(&start).ok();
        reverb.jump_to_target();
        Ok(reverb)
    }

    /// The controls refused as [`retarget`](Self::retarget) refuses them, then clamped to their
    /// ranges.
    fn clamp_controls(&self, controls: &FdnControls) -> Result<Design, FdnControlError> {
        let [low, mid, high] = [controls.low, controls.mid, controls.high];
        for t in [low, mid, high] {
            check_decay(t)?;
        }
        let [low_rate, mid_rate, high_rate] = [low, mid, high].map(decay_rate);
        if mid_rate < low_rate || high_rate < mid_rate {
            return Err(AbsorptionError::Bands { low, mid, high }.into());
        }
        if !controls.rate.get().is_finite() {
            return Err(FdnControlError::Rate(controls.rate));
        }
        Ok(self.design(controls))
    }

    /// The controls moved into their ranges, whatever they are: the decays from 50 ms to the
    /// layout's [`MaxDecay`] unless `None` (a NaN is 50 ms), each band no longer than the one below
    /// it, the rate from 0.05 Hz to 5 Hz (a NaN is 0.05 Hz). Controls that
    /// [`clamp_controls`](Self::clamp_controls) takes come out as they are.
    fn design(&self, controls: &FdnControls) -> Design {
        // A time of `None` is the rate zero, a loop of gain one; a time is clamped as the layout says.
        let rate_of = |t: Option<Seconds>| {
            t.map_or(0.0, |t| 3.0 / clamp_decay(t, self.max_decay.get()).get())
        };
        let low = rate_of(controls.low);
        // A faster rate is a shorter time: each band falls at least as fast as the one below it.
        let mid = rate_of(controls.mid).max(low);
        let high = rate_of(controls.high).max(mid);
        Design {
            rates: [low, mid, high],
            scale: SIZE_OFFSET + controls.size.get(),
            diffusion: controls.diffusion.get(),
            depth: controls.depth.get(),
            rate: clamp_or(
                controls.rate.get(),
                MODULATION_RATES.0.get(),
                MODULATION_RATES.1.get(),
                MODULATION_RATES.0.get(),
            ),
        }
    }

    /// Sets new settings, which the reverb glides to.
    ///
    /// Decay times are clamped to between 50 ms and the layout's [`MaxDecay`], and the rate to
    /// between 0.05 and 5 Hz. A value already at its target is left alone, so sending it every
    /// block is harmless.
    ///
    /// # Errors
    ///
    /// Returns [`FdnControlError`], and leaves the reverb as it was, if a time is not finite and
    /// above zero, the bands are not in falling order, or the rate is not finite.
    ///
    /// # Examples
    ///
    /// A longer low band than high is fine; the other way round is refused:
    ///
    /// ```
    /// use tutti_dsp_reverb::{FdnControlError, FdnControls, FdnLayout, FdnReverb};
    /// use tutti_units::{SampleRate, Seconds};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 8), rate).unwrap();
    /// assert!(reverb.retarget(&FdnControls::DEFAULT).is_ok());
    ///
    /// let upside_down = FdnControls {
    ///     high: Some(Seconds::new(9.0)),
    ///     ..FdnControls::DEFAULT
    /// };
    /// assert!(matches!(reverb.retarget(&upside_down), Err(FdnControlError::Decay(_))));
    /// ```
    pub fn retarget(&mut self, controls: &FdnControls) -> Result<(), FdnControlError> {
        self.taken = self.clamp_controls(controls)?;
        self.aim();
        Ok(())
    }

    /// Sets new settings, moving any that [`retarget`](Self::retarget) would refuse into range.
    ///
    /// - A decay of zero or less, `-inf` or NaN becomes 50 ms; above [`MaxDecay`] or `+inf`, that.
    /// - A band longer than the one below it is shortened to it, `None` being the longest.
    /// - A rate that is not finite is clamped like any other; NaN becomes 0.05 Hz.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{FdnControls, FdnLayout, FdnReverb};
    /// use tutti_units::{SampleRate, Seconds};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 8), rate).unwrap();
    /// reverb.retarget_clamped(&FdnControls {
    ///     low: Some(Seconds::new(-1.0)),
    ///     ..FdnControls::DEFAULT
    /// });
    /// reverb.jump_to_target();
    /// let [low, _] = reverb.network().rt60().map(Option::unwrap);
    /// assert!((low.get() - 0.05).abs() < 1e-9);
    /// ```
    pub fn retarget_clamped(&mut self, controls: &FdnControls) {
        self.taken = self.design(controls);
        self.aim();
    }

    // Freezes the reverb or thaws it: a frozen reverb has the loop at gain one (every band's decay
    // `None`, as [`FdnControls::LOSSLESS`]) and the input muted, so what is in the lines goes round
    // for ever (the freeze mode of Jezar's Freeverb: room size 1, damping 0 and the input gain 0, as its
    // `revmodel.cpp` sets them). The controls [`retarget`](Self::retarget) takes while frozen are kept and apply when it thaws.
    // The decay rates and the input's gain move on 20 ms ramps; [`jump_to_target`](Self::jump_to_target)
    // rests them now. A frozen reverb's [`tail`](Self::tail) is [`Tail::Unbounded`].
    //
    // The loop keeps its energy exactly when the modulation depth is zero: a modulated read
    // interpolates and loses a little (see [`FdnControls::depth`]).
    /// Freezes the reverb, so that what is in it rings for ever, or thaws it again.
    ///
    /// While frozen the input is muted and nothing decays. Settings you send meanwhile apply when
    /// it thaws.
    ///
    /// The change glides over 20 ms. A wavering line (a [`depth`](FdnControls::depth) above 0)
    /// loses a little energy each trip, so it is only exactly endless without it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::{FdnLayout, FdnReverb};
    /// use tutti_units::{SampleRate, Tail};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 4), rate).unwrap();
    /// reverb.set_frozen(true);
    /// assert!(reverb.is_frozen());
    /// assert_eq!(reverb.tail(TAIL_FLOOR), Tail::Unbounded);
    /// ```
    pub fn set_frozen(&mut self, frozen: bool) {
        self.frozen = frozen;
        self.aim();
    }

    /// Returns `true` if [`set_frozen`](Self::set_frozen) was last given `true`.
    #[must_use]
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// The decay rates in force: the controls', or zero (the loop of gain one) while frozen.
    fn rates(&self) -> [f64; 3] {
        if self.frozen {
            [0.0; 3]
        } else {
            self.taken.rates
        }
    }

    /// Aims every ramp at the controls last taken, or at the frozen loop and the muted input.
    fn aim(&mut self) {
        let rates = self.rates();
        for (ramp, to) in self.decay.iter_mut().zip(rates) {
            ramp.retarget(F::from_design(to));
        }
        for (ramp, to) in [
            (&mut self.diffusion, self.taken.diffusion),
            (&mut self.depth, self.taken.depth),
            (&mut self.gate, if self.frozen { 0.0 } else { 1.0 }),
        ] {
            ramp.retarget(F::from_design(to));
        }
    }

    /// Whether a ramp of the decay, the diffusion, the depth or the freeze is under way, or a line
    /// is on its way to the size's length.
    pub(crate) fn is_ramping(&self) -> bool {
        self.ramp_chunks_left() > 0
    }

    /// The chunks still to begin until every ramp has ended and every line has its length.
    pub(crate) fn ramp_chunks_left(&self) -> usize {
        let ramps = self
            .decay
            .iter()
            .chain([&self.diffusion, &self.depth, &self.gate])
            .map(chunks_left);
        let lines = self.base.iter().enumerate().map(|(i, &base)| {
            let to = self.length_at(i, self.taken.scale) as f64;
            // Whole steps: a length is a whole number of half frames.
            <f64 as Real>::ceil((to - base).abs() / SLEW) as usize
        });
        ramps.chain(lines).max().unwrap_or(0)
    }

    /// Returns how many frames of processing are left until
    /// [`is_ramping`](StatefulProcessor::is_ramping) is `false`, if the settings stay.
    ///
    /// Most settings arrive within 20 ms. A new [`size`](FdnControls::size) takes far longer: every
    /// line's length moves to it by half a frame each 32 frames. [`advance`](Self::advance) counts
    /// as processing.
    ///
    /// The count ends as the last step of a size begins: over the 32 frames that follow, the lines
    /// are still read on their way through that last half frame. Processing and
    /// [`advance`](Self::advance) carry this through; only [`jump_to_target`](Self::jump_to_target)
    /// and [`reset`](Self::reset) cut it short.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_processor::StatefulProcessor;
    /// use tutti_dsp_reverb::{FdnControls, FdnLayout, FdnReverb};
    /// use tutti_units::{Mix, SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 8), rate).unwrap();
    /// let larger = FdnControls {
    ///     size: Mix::new(1.0).unwrap(),
    ///     ..FdnControls::DEFAULT
    /// };
    /// reverb.retarget(&larger).unwrap();
    /// let left = reverb.ramp_frames_left();
    /// assert!(left.get() > 48_000); // more than a second
    /// reverb.advance(left);
    /// assert!(!reverb.is_ramping());
    /// ```
    #[must_use]
    pub fn ramp_frames_left(&self) -> Samples {
        Samples::new(self.chunks.frames_until_start(self.ramp_chunks_left()))
    }

    /// Makes the settings and the size take effect at once, skipping the glide.
    pub fn jump_to_target(&mut self) {
        for ramp in &mut self.decay {
            ramp.jump_to_target();
        }
        self.diffusion.jump_to_target();
        self.depth.jump_to_target();
        self.gate.jump_to_target();
        self.begin_chunk(true);
    }

    /// The length of line `i` at `scale`, in whole frames, at least one.
    fn length_at(&self, i: usize, scale: f64) -> usize {
        (<f64 as Real>::round(self.nominal[i] as f64 * scale) as usize).max(1)
    }

    /// Takes the chunk's constants from the ramps: every line's length a step nearer the size's
    /// (all the way when `jump`), the modulation a chunk on, the line's absorption for that length
    /// and the reflection of the diffusion.
    fn begin_chunk(&mut self, jump: bool) {
        let n = self.lines.len();
        let rates: [f64; 3] = [0, 1, 2].map(|b| self.decay[b].now().into());
        let depth: f64 = self.depth.now().into();
        let depth_frames = depth * MAX_MODULATION * self.rate.get() / 44_100.0;
        if jump {
            for i in 0..n {
                self.base[i] = self.length_at(i, self.taken.scale) as f64;
            }
        } else {
            self.drift(1);
        }
        let phase = <f64 as Real>::from_phase(self.phase);
        for i in 0..n {
            let per_trip = rates.map(|r| r * self.base[i] / self.rate.get());
            let sections = Absorption::from_band_decades(per_trip, self.crossover, self.rate)
                .and_then(|a| a.sections::<F>());
            if let Some((gain, low, high)) = sections {
                self.coefficients[i] = Coefficients { gain, low, high };
            }
            let turns = phase + i as f64 / n as f64;
            let at = (self.base[i] + depth_frames * <f64 as Real>::sin(TAU * turns)).max(1.0);
            self.start[i] = if jump { at } else { self.end[i] };
            self.end[i] = at;
        }
        self.set_reflection();
    }

    /// Moves what `chunks` chunks change by themselves: the modulation's phase on and every line's
    /// length a step a chunk nearer the size's. In constant time, with the bits of as many calls
    /// for one chunk: a length is a whole number of steps of half a frame, so its sums are exact.
    fn drift(&mut self, chunks: usize) {
        self.phase = sweep_phase(self.phase, Hz::new(self.taken.rate), self.rate, chunks);
        let reach = SLEW * chunks as f64;
        for i in 0..self.base.len() {
            let target = self.length_at(i, self.taken.scale) as f64;
            self.base[i] += (target - self.base[i]).clamp(-reach, reach);
        }
    }

    /// The reflection's unit vector `v` for the diffusion now: `(1 - d) e_0 + d u` over its length,
    /// for the flat vector `u`.
    fn set_reflection(&mut self) {
        let d: f64 = self.diffusion.now().into();
        let n = self.reflection.len();
        let flat = d / <f64 as Real>::sqrt(n as f64);
        let first = (1.0 - d) + flat;
        let norm = <f64 as Real>::sqrt(first * first + (n - 1) as f64 * flat * flat);
        for (i, v) in self.reflection.iter_mut().enumerate() {
            *v = F::from_design(if i == 0 { first } else { flat } / norm);
        }
    }

    /// Silences the reverb. Glides end at their targets, and the settings and the wavering carry
    /// on.
    pub fn reset(&mut self) {
        self.jump_to_target();
        for line in &mut self.lines {
            line.reset();
        }
        self.stores.fill([FirstOrderState::default(); 2]);
        self.forget();
    }

    /// Forgets what the lines were fed at, for lines found silent.
    pub(crate) fn forget(&mut self) {
        self.fed = Fed::NOTHING;
    }

    /// Whether the reverb can tell for itself that nothing is left of what it was fed: its lines
    /// and shelves are at rest and no processor in the feedback holds a copy.
    fn is_silent(&self) -> bool {
        self.loop_delay == Samples::ZERO && !self.bounded_by_energy && self.is_at_rest()
    }

    /// Records what the chunk in hand runs.
    fn record(&mut self) {
        let rates: [f64; 3] = [0, 1, 2].map(|b| self.decay[b].now().into());
        self.fed.lossless |= self.frozen || rates.contains(&0.0);
        for (fed, rate) in self.fed.rates.iter_mut().zip(rates) {
            if rate > 0.0 {
                *fed = fed.min(rate);
            }
        }
        self.fed.depth = self.fed.depth.max(self.depth.now().into());
        self.fed.sweep = self.fed.sweep.max(self.taken.rate);
        if self.is_mixing(self.diffusion.now().into()) {
            self.fed.mixed = true;
        } else {
            self.fed.unmixed = true;
        }
        let [shortest, longest] = &mut self.fed.lengths;
        for ((short, long), &base) in shortest.iter_mut().zip(longest).zip(&self.base) {
            let length = (<f64 as Real>::ceil(base) as usize).max(1);
            *short = if *short == 0 {
                length
            } else {
                (*short).min(length)
            };
            *long = (*long).max(length);
        }
    }

    // Moves the reverb on by `frames` frames without running them: the modulation's phase, the
    // count of chunks, the ramps and the lines' lengths are where `frames` frames of silent input
    // through [`process`](Self::process) would leave them, bit for bit. The lines and the shelves
    // are emptied, without writing to the lines: a line holds sound from longer ago than its
    // length, which a larger size would play. Constant time: the chunks are counted, only the last
    // two are designed, and a line is forgotten in a few steps.
    //
    // The modulation's phase is a fixed-point count of `2^-64` cycles, a whole step a chunk: it is
    // within `1e-5` cycles of the exact phase after `2^40` chunks, at a rate of up to 5 Hz and a
    // sample rate of 8 kHz or more.
    /// Moves the settings on by `frames` frames of silence without processing any audio.
    ///
    /// Use it to skip silent input once the tail has run out. Nothing heard before sounds again,
    /// whatever settings follow: processed silence would leave older sound in the lines for a
    /// larger size to play. On a reverb that is [reset](Self::reset) or
    /// [at rest](Self::is_at_rest), the result is exactly that of processing the silence. It takes
    /// constant time.
    ///
    /// The wavering's position is kept to within `1e-5` of a cycle for `2^40` steps of 32 frames,
    /// at up to 5 Hz and at 8 kHz or more.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{FdnLayout, FdnReverb};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 4), rate).unwrap();
    /// reverb.advance(Samples::new(48_000));
    /// assert!(reverb.is_at_rest());
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        self.advance_counting(frames);
    }

    /// The frames of the current chunk already run.
    #[cfg(feature = "fft")]
    pub(crate) fn chunk_into(&self) -> usize {
        self.chunks.frames_run_of_chunk()
    }

    /// The frames to run until `chunks` more chunks have begun.
    #[cfg(feature = "fft")]
    pub(crate) fn frames_until_chunk(&self, chunks: usize) -> usize {
        self.chunks.frames_until_start(chunks)
    }

    /// [`advance`](Self::advance), returning the chunk starts crossed.
    pub(crate) fn advance_counting(&mut self, frames: Samples) -> usize {
        let starts = self.chunks.advance(frames.get());
        // The chunks before the last two only move what drifts by itself; those two are begun as `process`
        // begins them, for the coefficients and for the span the next chunk's first frames read across.
        let drift = starts.saturating_sub(2);
        for ramp in &mut self.decay {
            ramp.advance(Samples::new(drift));
        }
        for ramp in [&mut self.diffusion, &mut self.depth, &mut self.gate] {
            ramp.advance(Samples::new(drift));
        }
        self.drift(drift);
        for _ in drift..starts {
            for ramp in &mut self.decay {
                ramp.advance(Samples::new(1));
            }
            for ramp in [&mut self.diffusion, &mut self.depth, &mut self.gate] {
                ramp.advance(Samples::new(1));
            }
            self.begin_chunk(false);
        }
        if frames != Samples::ZERO {
            for line in &mut self.lines {
                line.forget();
            }
            self.stores.fill([FirstOrderState::default(); 2]);
            self.forget();
        }
        starts
    }

    // Whether every state the next frame reads is exactly 0: the lines' contents and the shelves.
    // Silence in then gives exactly 0 out for ever, and [`advance`](Self::advance) is the same as running
    // the silence, bit for bit. The modulation's phase and the chunk count are not state, they move by
    // `advance`; the ramps are controls.
    //
    // A line stores a word under [`negligible()`](tutti_dsp_section::negligible) as 0 and counts its
    // consecutive exact-zero writes ([`DelayLine::is_at_rest`]): the reverb is at rest when every line
    // is at rest and every shelf is 0. The work is a comparison a line, and nothing of a buffer
    // is read. Under flush-to-zero (the renderer's) a ring comes to rest at 1e-19 in `f32`, 1e-150 in
    // `f64`: the figure [`tail`](Self::tail) gives to that floor, and the longest line, bound the
    // frames after the sound stops.
    /// Returns `true` if silent input would give exactly silent output from now on.
    ///
    /// With flush-to-zero on, a fading reverb gets there by itself: at about `1e-19` in `f32` and
    /// `1e-150` in `f64`. [`tail`](Self::tail) to that floor, plus the longest line, bounds how
    /// long it takes.
    ///
    /// The check is cheap: it does not read the buffers.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{FdnLayout, FdnReverb};
    /// use tutti_units::SampleRate;
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 4), rate).unwrap();
    /// assert!(reverb.is_at_rest());
    /// ```
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.lines.iter().all(DelayLine::is_at_rest)
            && self
                .stores
                .iter()
                .all(|s| s.iter().all(|&s| s == FirstOrderState::default()))
    }

    /// Returns zero: the reverb adds no processing delay.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Tells the reverb that your feedback processing adds `delay` frames to every trip.
    ///
    /// Use it with [`process_with`](Self::process_with), so that the reverberation time and
    /// [`tail`](Self::tail) count it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{FdnLayout, FdnReverb};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 4), rate).unwrap();
    /// reverb.set_loop_delay(Samples::new(32));
    /// assert_eq!(reverb.loop_delay(), Samples::new(32));
    /// ```
    pub fn set_loop_delay(&mut self, delay: Samples) {
        self.loop_delay = delay;
        self.memo.set(None);
    }

    /// Returns the frames set by [`set_loop_delay`](Self::set_loop_delay).
    #[must_use]
    pub fn loop_delay(&self) -> Samples {
        self.loop_delay
    }

    /// Bounds the tail by the energy of the whole loop from here on: the figure of a processor in
    /// the feedback that is known only by the most it gains in energy and the latest it delays
    /// (the [loop delay](Self::set_loop_delay)), and not as a gain on each line.
    #[cfg(feature = "fft")]
    pub(crate) fn bound_by_energy(&mut self) {
        self.bounded_by_energy = true;
        self.memo.set(None);
    }

    /// The frames the reverb rings at the controls of the low band `rates`, with lines of
    /// `length(i)` frames, modulated by up to `depth` and mixed (`mixing`) or not; it may be longer
    /// than the true ring-out, never shorter.
    ///
    /// The bound is the one of [`Fdn::tail`](crate::Fdn::tail) for this reverb's own lines: every
    /// line `1 / sqrt(N)` in and `sqrt(width / N)` out of its channel, the matrix orthogonal, and
    /// each line's filter the longest-delayed design its band can have, so that the figure does not
    /// fall as the mid or the high decay does: the shelves' steps are the largest ones
    /// (`min(2, 60 L / fs - dl)` decades each, where `dl` is the decades the low band loses a trip
    /// and `60 L / fs` those of 50 ms), whose response on the circle of radius `1 / s` is the
    /// largest (it rises with a shelf's step: the section's response over its DC gain rises with
    /// its gain ratio at a fixed `s` and pole inside the circle). The low band is the one that
    /// falls slowest (the loop's gain at no frequency passes its DC gain). A trip of line `i` is
    /// its length, the modulation's excursion with the read a frame beyond it and the loop delay.
    /// All the bands `None` is the loop that never decays.
    fn figure(
        &self,
        rates: [f64; 3],
        length: impl Fn(usize) -> usize,
        depth: f64,
        sweep: f64,
        mixing: bool,
        floor: Db,
    ) -> Tail {
        #[cfg(test)]
        FIGURES.with(|runs| runs.set(runs.get() + 1));
        if rates == [0.0; 3] {
            return Tail::Unbounded;
        }
        let mixing = mixing || self.bounded_by_energy;
        let excursion =
            <f64 as Real>::ceil(depth * MAX_MODULATION * self.rate.get() / 44_100.0) as usize;
        // The fastest a read moves against the frame: the modulation's sine.
        let slope = excursion as f64 * TAU * sweep / self.rate.get();
        let read = if slope > 0.0 {
            let Some(read) = moving_read(slope) else {
                return Tail::Unknown;
            };
            read
        } else {
            [1.0; 2]
        };
        let extra = if excursion > 0 { excursion + 1 } else { 0 };
        let n = self.lines.len();
        let width = self.width.count();
        let mut trips = [Trip {
            reach: 0.0,
            tap: 0.0,
            read: [1.0; 2],
            input: 0.0,
            output: 0.0,
            channel: 0,
            absorption: Absorption::LOSSLESS,
        }; MAX_LINES];
        for (i, trip) in trips.iter_mut().enumerate().take(n) {
            let length = length(i);
            let per_trip = length as f64 / self.rate.get();
            // `rates` are decades a second, `3 / T60`: a zero rate is a T60 of infinity.
            let low = rates[0] * per_trip;
            let step = MAX_STEP
                .min(3.0 / MaxDecay::MIN.get() * per_trip - low)
                .max(0.0);
            let Some(absorption) = Absorption::from_band_decades(
                [low, low + step, low + 2.0 * step],
                self.crossover,
                self.rate,
            ) else {
                return Tail::Unknown;
            };
            *trip = Trip {
                reach: (length + extra) as f64 + self.loop_delay.get() as f64,
                tap: (length + extra) as f64,
                read,
                input: 1.0 / <f64 as Real>::sqrt(n as f64),
                output: <f64 as Real>::sqrt(width as f64 / n as f64),
                channel: i % width,
                absorption,
            };
        }
        loop_tail(mixing, 1.0, &trips[..n], floor).map_or_else(
            || unproven(mixing, &trips[..n]),
            |frames| Tail::Finite(Samples::new(frames)),
        )
    }

    /// Whether the matrix mixes at this diffusion.
    fn is_mixing(&self, diffusion: f64) -> bool {
        match &self.matrix {
            Matrix::Householder => diffusion > 0.0,
            Matrix::Identity => false,
            _ => true,
        }
    }

    // At rest it is [`tail_at`](Self::tail_at) for the current controls; while a decay or a line
    // length is still moving it is the longer of the figures for the controls it is leaving and the
    // controls it is going to. Until the lines are silent ([at rest](Self::is_at_rest) with no
    // [loop delay](Self::set_loop_delay), or [reset](Self::reset)) they also carry what earlier
    // frames fed them, so the figure is at the slowest decay of each band, the deepest and fastest
    // modulation, the shortest and longest lines and the mixing that frames have run. A frame that
    // ran frozen, or a band that loses nothing, piled up or mixed what no figure from the controls
    // bounds: from then until silence the figure is at the present controls, with the floor counted
    // from the largest value written to a line over the peak of the input, and [`Tail::Unknown`]
    // with a processor in the feedback. A reverb with a loop delay cannot see what its processor
    // holds, and keeps what it was fed at until reset.
    // [`Tail::Unbounded`] for a lossless loop, and [`Tail::Unknown`] where the
    // modulation costs more a trip than the decay takes away.
    //
    // The figure designs the shelves of every line, which takes a few microseconds a line; the
    // reverb keeps the last answer with what it was worked out from, so asking again once a block
    // at rest is a comparison of the lines' lengths.
    /// Returns how long the reverb keeps ringing after its input stops, until it is `floor` down.
    ///
    /// The result may be longer than the true ring-out, never shorter.
    ///
    /// - [`Tail::Unbounded`] for echoes that never die, such as a frozen reverb.
    /// - [`Tail::Unknown`] if no length can be proven: the wavering costs more than the decay takes
    ///   away, or the reverb was frozen and still holds that sound while feedback processing is in
    ///   use.
    ///
    /// While settings glide, the longer of the figures is used. Until the reverb is silent, it also
    /// counts the slower settings that earlier audio went through.
    ///
    /// The answer takes a few microseconds a line the first time, and is remembered until a setting
    /// changes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::{FdnControls, FdnLayout, FdnReverb};
    /// use tutti_units::{SampleRate, Tail};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 8), rate).unwrap();
    /// // The defaults ring for a few seconds; a lossless room rings for ever.
    /// assert!(reverb.tail(TAIL_FLOOR).samples().unwrap().get() > 2 * 48_000);
    /// reverb.retarget(&FdnControls::LOSSLESS).unwrap();
    /// reverb.jump_to_target();
    /// assert_eq!(reverb.tail(TAIL_FLOOR), Tail::Unbounded);
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        self.tail_after(floor, self.is_silent())
    }

    /// [`tail`](Self::tail), `silent` whether nothing is left of what the lines were fed.
    pub(crate) fn tail_after(&self, floor: Db, silent: bool) -> Tail {
        let rates = [0, 1, 2].map(|b| {
            let (now, target): (f64, f64) =
                (self.decay[b].now().into(), self.decay[b].target().into());
            now.min(target)
        });
        let larger = |ramp: &Ramp<F>| -> f64 {
            let (now, target): (f64, f64) = (ramp.now().into(), ramp.target().into());
            now.max(target)
        };
        // A line moving toward the size's length: the figure is the longer of those of the lines
        // where they are and where they go (not a bound for the move itself).
        let mut now = [0; MAX_LINES];
        let mut to = [0; MAX_LINES];
        for i in 0..self.lines.len() {
            now[i] = (<f64 as Real>::ceil(self.base[i]) as usize).max(1);
            to[i] = self.length_at(i, self.taken.scale);
        }
        let ask = Ask {
            rates,
            depth: larger(&self.depth),
            sweep: self.taken.rate,
            mixing: self.is_mixing(larger(&self.diffusion)),
            lengths: [now, to],
        };
        if !silent && self.fed.lossless {
            self.figure_from_peak(ask, floor)
        } else {
            self.figure_with_fed(ask, silent, floor)
        }
    }

    /// The tail for the controls of `ask`, each at what the lines were fed at where that is slower
    /// and the lines are not silent.
    fn figure_with_fed(&self, ask: Ask, silent: bool, floor: Db) -> Tail {
        let fed = if silent { Fed::NOTHING } else { self.fed };
        let [now, to] = ask.lengths;
        let mut mixing = [ask.mixing, !ask.mixing];
        mixing[0] |= fed.mixed;
        mixing[1] |= fed.unmixed;
        let lengths = [
            now,
            to,
            if fed.lengths[0][0] == 0 {
                now
            } else {
                fed.lengths[0]
            },
            if fed.lengths[1][0] == 0 {
                now
            } else {
                fed.lengths[1]
            },
        ];
        let key = TailMemo {
            rates: core::array::from_fn(|b| ask.rates[b].min(fed.rates[b])),
            depth: ask.depth.max(fed.depth),
            sweep: ask.sweep.max(fed.sweep),
            mixing,
            floor,
            lengths,
            tail: Tail::None,
        };
        match self.memo.get() {
            Some(memo)
                if memo.rates == key.rates
                    && memo.depth == key.depth
                    && memo.sweep == key.sweep
                    && memo.mixing == key.mixing
                    && memo.floor == floor
                    && memo.lengths == key.lengths =>
            {
                memo.tail
            }
            _ => {
                let mut tail = Tail::None;
                for (i, lengths) in key.lengths.iter().enumerate() {
                    if key.lengths[..i].contains(lengths) {
                        continue;
                    }
                    for (mixed, wanted) in [true, false].into_iter().zip(key.mixing) {
                        if wanted {
                            let one = self.figure(
                                key.rates,
                                |i| lengths[i],
                                key.depth,
                                key.sweep,
                                mixed,
                                floor,
                            );
                            tail = tail.max(one);
                        }
                    }
                }
                self.memo.set(Some(TailMemo { tail, ..key }));
                tail
            }
        }
    }

    /// The figure for lines a lossless loop wrote, at the controls of `ask`: every line holds at
    /// most the peak written, which is what an input of that peak on each line's own gain of one
    /// puts there, so it is the figure with the floor that much further down. A processor in the
    /// feedback holds what this cannot see.
    fn figure_from_peak(&self, ask: Ask, floor: Db) -> Tail {
        // A loop that never decays says so.
        let tail = self.figure_with_fed(ask, true, floor);
        if tail == Tail::Unbounded {
            return tail;
        }
        let holds = <f64 as Real>::sqrt(self.lines.len() as f64) * self.fed.peak / self.fed.input;
        if self.loop_delay != Samples::ZERO || self.bounded_by_energy || !holds.is_finite() {
            return Tail::Unknown;
        }
        // In whole decibels, so a peak that creeps does not work the figure out afresh each time.
        let over = <f64 as Real>::ceil(20.0 * <f64 as Real>::log10(holds.max(1.0)));
        self.figure_with_fed(ask, true, Db::new(floor.get() - over))
    }

    /// Returns the [`tail`](Self::tail) the reverb would have after gliding to `controls`.
    ///
    /// It changes nothing. Settings that `retarget` would refuse give
    /// [`tail_ceiling`](Self::tail_ceiling). It does not fall as a decay time rises.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::{FdnControls, FdnLayout, FdnReverb};
    /// use tutti_units::{SampleRate, Seconds};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 8), rate).unwrap();
    /// let long = FdnControls { low: Some(Seconds::new(6.0)), mid: Some(Seconds::new(4.0)), ..FdnControls::DEFAULT };
    /// let asked = reverb.tail_at(&long, TAIL_FLOOR);
    /// reverb.retarget(&long).unwrap();
    /// reverb.jump_to_target();
    /// assert_eq!(reverb.tail(TAIL_FLOOR), asked);
    /// ```
    #[must_use]
    pub fn tail_at(&self, controls: &FdnControls, floor: Db) -> Tail {
        let Ok(d) = self.clamp_controls(controls) else {
            return self.tail_ceiling();
        };
        if self.frozen {
            return Tail::Unbounded;
        }
        // The figure the reverb gives after the ramps finish: the values as the ramps hold them.
        let through = |x: f64| -> f64 { F::from_design(x).into() };
        let mut lengths = [0; MAX_LINES];
        for (i, length) in lengths.iter_mut().enumerate().take(self.lines.len()) {
            *length = self.length_at(i, d.scale);
        }
        let ask = Ask {
            rates: d.rates.map(through),
            depth: through(d.depth),
            sweep: through(d.rate),
            mixing: self.is_mixing(through(d.diffusion)),
            lengths: [lengths; 2],
        };
        // With nothing to remember the lines where they are now are not asked about.
        let silent = self.is_silent() || self.fed.lengths[0][0] == 0;
        if !silent && self.fed.lossless {
            self.figure_from_peak(ask, floor)
        } else {
            self.figure_with_fed(ask, silent, floor)
        }
    }

    /// Returns the longest [`tail`](Self::tail) any settings can give: [`Tail::Unbounded`].
    ///
    /// That is because [`FdnControls::LOSSLESS`] is allowed. If your decays are never `None`, use
    /// [`finite_tail_ceiling`](Self::finite_tail_ceiling).
    #[must_use]
    pub fn tail_ceiling(&self) -> Tail {
        Tail::Unbounded
    }

    // Returns the longest [`tail`](Self::tail) to `floor` any finite controls make: the layout's
    // [`MaxDecay`] in the low band, the longest size and the deepest modulation, with the longest
    // group delay the shelves have, mixed or not; [`Tail::Unknown`] where one of them has a modulation
    // that costs more a trip than its decay takes away (see [`tail`](Self::tail)). Use it to report a worst case if your decays are
    // clamped to [`MaxDecay`] and never `None`. It designs the shelves of every line at each of 51
    // sizes (hundreds of microseconds), so it is for the control thread and not for a block.
    /// Returns the longest [`tail`](Self::tail) any settings with finite decay times can give.
    ///
    /// It uses the layout's [`MaxDecay`], the largest size and the deepest wavering. It gives
    /// [`Tail::Unknown`] if one of these has no provable length.
    ///
    /// It takes hundreds of microseconds, so call it from a control thread, not for every block.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::{FdnLayout, FdnReverb};
    /// use tutti_units::{SampleRate, Tail};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 4), rate).unwrap();
    /// assert_ne!(reverb.finite_tail_ceiling(TAIL_FLOOR), Tail::Unbounded);
    /// ```
    #[must_use]
    pub fn finite_tail_ceiling(&self, floor: Db) -> Tail {
        let rate = 3.0 / self.max_decay.get().get();
        let rates = [rate, 3.0 / MaxDecay::MIN.get(), 3.0 / MaxDecay::MIN.get()];
        let mut longest = Samples::ZERO;
        // The lengths' scale moves the figure both ways (the bound's trips are longer and its
        // loop falls more per trip), and the lengths are whole frames, so a grid over the scale
        // covers it, and a trip of the longest line is added for what lies between two points of the
        // grid.
        for step in 0..=50 {
            let scale = SIZE_OFFSET + f64::from(step) / 50.0;
            for mixing in [false, true] {
                let possible = match &self.matrix {
                    Matrix::Householder => true,
                    Matrix::Identity => !mixing,
                    _ => mixing,
                };
                if !possible {
                    continue;
                }
                match self.figure(
                    rates,
                    |i| self.length_at(i, scale),
                    1.0,
                    MODULATION_RATES.1.get(),
                    mixing,
                    floor,
                ) {
                    Tail::Finite(t) => longest = longest.max(t),
                    other => return other,
                }
            }
        }
        let trip = (0..self.lines.len())
            .map(|i| self.length_at(i, LONGEST_SCALE))
            .max()
            .unwrap_or(0);
        Tail::Finite(longest + Samples::new(trip))
    }

    /// Returns the reverb as a [`Network`], at the settings it was last given.
    ///
    /// Use it to ask how fast it decays. It allocates, so it is not for an audio callback.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{FdnControls, FdnLayout, FdnReverb};
    /// use tutti_units::{SampleRate, Seconds};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 8), rate).unwrap();
    /// reverb.retarget(&FdnControls { low: Some(Seconds::new(3.0)), ..FdnControls::DEFAULT }).unwrap();
    /// reverb.jump_to_target();
    /// let [low, high] = reverb.network().rt60().map(Option::unwrap);
    /// assert!((low.get() - 3.0).abs() < 1e-6 && (high.get() - 1.2).abs() < 1e-6);
    /// ```
    #[must_use]
    pub fn network(&self) -> Network {
        let excursion =
            <f64 as Real>::ceil(self.taken.depth * MAX_MODULATION * self.rate.get() / 44_100.0)
                as usize;
        let lines = (0..self.lines.len())
            .map(|i| {
                let l = self.length_at(i, self.taken.scale);
                let per_trip = self.rates().map(|r| r * l as f64 / self.rate.get());
                let absorption = Absorption::from_band_decades(per_trip, self.crossover, self.rate)
                    .unwrap_or(Absorption::LOSSLESS);
                let n = self.lines.len() as f64;
                let sign = if self.lines.len() > 2 && i + 1 == self.lines.len() {
                    -1.0
                } else {
                    1.0
                };
                // The output of the network is the first channel's: the lines `0, w, 2 w ..`.
                let heard = i % self.width.count() == 0;
                Line::new(
                    NonZeroUsize::new(l).unwrap_or(NonZeroUsize::MIN),
                    absorption,
                )
                .with_excursion(Samples::new(excursion))
                .with_sweep(Hz::new(self.taken.rate))
                .with_input(Gain::new(sign / <f64 as Real>::sqrt(n)))
                .with_output(Gain::new(if heard {
                    <f64 as Real>::sqrt(self.width.count() as f64 / n)
                } else {
                    0.0
                }))
            })
            .collect();
        let matrix = if self.is_mixing(self.taken.diffusion) {
            self.matrix.clone()
        } else {
            Matrix::Identity
        };
        Network {
            sample_rate: self.rate,
            stages: alloc::vec![Stage::Fdn(
                Fdn::new(lines, matrix).with_loop_delay(self.loop_delay)
            )],
        }
    }

    /// Processes a block: reads the input and writes the echoes.
    ///
    /// The input's channels are averaged. Line `i` goes to output channel `i mod width`.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] if the block's output is not the layout's width. Nothing
    /// is processed then.
    ///
    /// # Examples
    ///
    /// A mono output does not fit a stereo reverb:
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_reverb::{FdnLayout, FdnReverb};
    /// use tutti_units::SampleRate;
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 4), rate).unwrap();
    /// let input = [0.0f32; 64];
    /// let mut mono = [0.0f32; 64];
    /// let mut block = Block::new(
    ///     Planes::mono(&input),
    ///     PlanesMut::new(&mut mono, ChannelCount::MONO).unwrap(),
    /// )
    /// .unwrap();
    /// assert!(reverb.process(&mut block).is_err());
    /// ```
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        self.process_with(block, |_, _| {})
    }

    // [`process`](Self::process) with `feedback` run on the feedback of every frame: after the lines'
    // outputs have gone through their absorption and the matrix, `f = A G(d)`, and before the input is added
    // and the lines are written. `feedback(into, f)` is given `into`, the frame's place in its chunk of
    // 32 frames counted from the build over the frames processed and [advanced](Self::advance), and `f`, one word a
    // line, to read and to change. A closure that works a chunk at a time collects `f` and acts
    // at `into == 31`, and the delay of that is the [loop delay](Self::set_loop_delay).
    // Nothing the closure does may allocate or wait.
    /// Processes a block like [`process`](Self::process), running `feedback` on the fed-back
    /// signal.
    ///
    /// Once a frame, `feedback(into, values)` gets one value for each line, after its filter and
    /// the matrix and before the input is added. It may change them.
    ///
    /// `into` is the frame's place, 0 to 31, in a fixed chunk of 32 frames counted from the start,
    /// [`advance`](Self::advance) included. To work a chunk at a time, collect the values and act
    /// at 31, then report the delay with [`set_loop_delay`](Self::set_loop_delay).
    ///
    /// Your closure must not allocate or wait. Scaling the values by `k` scales the loop's gain by
    /// `k`.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch::Output`] if the block's output is not the layout's width. Nothing
    /// is processed then.
    ///
    /// # Examples
    ///
    /// Muting the feedback leaves a single pass through the lines:
    ///
    /// ```
    /// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
    /// use tutti_dsp_reverb::{FdnLayout, FdnReverb};
    /// use tutti_units::SampleRate;
    ///
    /// let rate = SampleRate::HZ_44100;
    /// let mut reverb = FdnReverb::<f32>::new(&FdnLayout::tuned(rate, 4), rate).unwrap();
    /// let mut input = [0.0f32; 4_000];
    /// input[0] = 1.0;
    /// let mut output = [0.0f32; 2 * 4_000];
    /// let mut block = Block::new(
    ///     Planes::mono(&input),
    ///     PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
    /// )
    /// .unwrap();
    /// reverb.process_with(&mut block, |_, values| values.fill(0.0)).unwrap();
    /// // The four lines are under 1,802 frames: after that nothing is left.
    /// assert!(output[1_802..4_000].iter().all(|&y| y == 0.0));
    /// ```
    pub fn process_with(
        &mut self,
        block: &mut Block<'_, F>,
        mut feedback: impl FnMut(usize, &mut [F]),
    ) -> Result<(), BlockMismatch> {
        block.check_output(self.width)?;
        let scale = F::from_design(1.0 / block.input().channels().count().max(1) as f64);
        let width = self.width.count();
        // Silent lines carry nothing of what fed them.
        if self.is_silent() {
            self.forget();
        }
        let mut chunks = self.chunks;
        chunks.each(block, |starts, into, part| {
            if starts {
                for ramp in &mut self.decay {
                    ramp.advance(Samples::new(1));
                }
                self.diffusion.advance(Samples::new(1));
                self.depth.advance(Samples::new(1));
                self.gate.advance(Samples::new(1));
                self.begin_chunk(false);
            }
            self.record();
            let frames = part.frames().get();
            let (input, mut output) = part.split();
            let mut x = [F::ZERO; CHUNK];
            mix_down(&input, scale, &mut x[..frames]);
            let gate = self.gate.now();
            for v in &mut x[..frames] {
                *v *= gate;
            }
            // The peaks of the chunk, recorded once. Each line keeps its own, so no frame waits on
            // one line's comparison to make the next.
            let larger = |peak: F, v: F| if v.abs() > peak { v.abs() } else { peak };
            let input_peak = x[..frames].iter().copied().fold(F::ZERO, larger);
            self.fed.input = self.fed.input.max(input_peak.into());
            let mut peaks = [F::ZERO; MAX_LINES];
            let diffusion: f64 = self.diffusion.now().into();
            for (k, &x) in x[..frames].iter().enumerate() {
                let place = into + k;
                let across = (place + 1) as f64 / CHUNK as f64;
                for (i, line) in self.lines.iter().enumerate() {
                    let at = self.start[i] + (self.end[i] - self.start[i]) * across;
                    let y = line.loop_tap(
                        ReadPosition::from_span(SampleSpan::clamped(at)),
                        InterpolationMode::Linear,
                    );
                    self.outs[i] = y;
                    let c = &self.coefficients[i];
                    let [low, high] = &mut self.stores[i];
                    self.mixed[i] = c.gain * c.high.tick(high, c.low.tick(low, y));
                }
                match self.matrix {
                    Matrix::Householder if diffusion <= 0.0 => {}
                    Matrix::Householder if diffusion < 1.0 => {
                        let dot = self
                            .reflection
                            .iter()
                            .zip(&self.mixed)
                            .fold(F::ZERO, |s, (&v, &f)| s + v * f);
                        let twice = dot + dot;
                        for (f, &v) in self.mixed.iter_mut().zip(&self.reflection) {
                            *f -= twice * v;
                        }
                    }
                    _ => self.matrix.apply(&mut self.mixed),
                }
                feedback(place, &mut self.mixed);
                for (i, (line, peak)) in self.lines.iter_mut().zip(&mut peaks).enumerate() {
                    let written = self.input[i] * x + self.mixed[i];
                    *peak = larger(*peak, written);
                    line.push(written);
                }
                for c in 0..width {
                    let sum = self
                        .outs
                        .iter()
                        .skip(c)
                        .step_by(width)
                        .fold(F::ZERO, |s, &y| s + y);
                    output.plane_mut(c)[k] = sum * self.output;
                }
            }
            let peak = peaks.into_iter().fold(F::ZERO, larger);
            self.fed.peak = self.fed.peak.max(peak.into());
        });
        self.chunks = chunks;
        if self.lines.iter().any(|l| !l.is_finite()) {
            self.reset();
        }
        Ok(())
    }
}

/// The steps a ramp that is stepped once a chunk has still to take.
pub(crate) fn chunks_left<F: Float>(ramp: &Ramp<F>) -> usize {
    if ramp.is_moving() {
        // A ramp that ends where it began has one step to take.
        ramp.frames_left().get().max(1)
    } else {
        0
    }
}

// How many times the figure was worked out on this thread.
#[cfg(test)]
thread_local! {
    static FIGURES: Cell<usize> = const { Cell::new(0) };
}

impl<F: Float> StatefulProcessor for FdnReverb<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        Self::is_ramping(self)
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
