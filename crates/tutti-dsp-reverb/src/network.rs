use alloc::vec::Vec;
use core::num::NonZeroUsize;

use tutti_buffers::ChannelIndex;
use tutti_dsp_section::ring_summed;
use tutti_units::{
    AllPassCoefficient, Db, Gain, Hz, Real, SampleRate, SampleSpan, Samples, Seconds, Tail,
};

use crate::absorption::longer;
use crate::loop_bound::{Trip, loop_sum, loop_tail, moving_read, unproven};
use crate::{Absorption, Matrix, MatrixError};

/// The rate of the sine a modulated [`Line`] is taken to move at unless told: the fastest
/// modulation an [`FdnReverb`](crate::FdnReverb) has.
const MAX_MODULATION_RATE: Hz = Hz::new(5.0);

/// One delayed, scaled copy of the input, sent to an output channel: an echo.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Tap {
    /// The delay in frames; a fraction is read between two frames. Under one frame is the direct
    /// sound.
    pub delay: SampleSpan,
    /// The level, which may be negative (a reflection can flip the sign).
    pub gain: Gain,
    /// The output channel it goes to.
    pub channel: ChannelIndex,
}

// A Schroeder all-pass of `D` frames and coefficient `g` (PASP, "Allpass Filters"). Its echoes fall by
// `g` every `D` frames after the first, whichever of its [forms](tutti_dsp_delay_line::AllPassForm)
// it is run in, which is all a decay question asks.
//
// Both forms have a response of `h[0]` and `h[k D]` for `k >= 1`, with `|h[0]| <= 1` and
// `|h[k D]| <= |g|^(k - 1)`: the lattice has `-g` and `(1 - g^2) g^(k - 1)`, the Freeverb form `-1`
// and `g^(k - 1)`. The absolute sum is then at most `1 + 1 / (1 - |g|)` and the echoes past the
// `n`th sum to at most `|g|^n / (1 - |g|)`, which is the bound a stage of this type has: one
// that holds for an input of one sign, whose sign adds every echo.
/// A Schroeder all-pass: a delay with a feedback, which blurs echoes without changing the tone.
///
/// It is one stage of a diffuser. Its echoes fall by `gain` every `delay` frames (*PASP*, "Allpass
/// Filters").
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AllPass {
    /// The delay in frames.
    pub delay: NonZeroUsize,
    /// The coefficient: how strongly each echo is fed back.
    pub gain: AllPassCoefficient,
}

/// One delay line of a [`Fdn`], with the filter it applies on each trip.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Line {
    /// The length in frames.
    pub length: NonZeroUsize,
    /// The filter after the line.
    pub absorption: Absorption,
    /// The furthest a wavering line reads from its length, either way, in frames; zero for a still
    /// line.
    pub excursion: Samples,
    /// How fast the line wavers, in hertz; 5 Hz unless set.
    pub sweep: Hz,
    /// The level at which the input enters the line.
    pub input: Gain,
    /// The level at which the line reaches the output.
    pub output: Gain,
}

impl Line {
    /// Creates a still line of `length` frames that loses level as `absorption` says.
    ///
    /// Its input and output gains are 1.
    ///
    /// # Examples
    ///
    /// A wavering line that is fed but not heard directly:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_reverb::{Absorption, Line};
    /// use tutti_units::{Gain, Hz, Samples};
    ///
    /// let line = Line::new(NonZeroUsize::new(1_000).unwrap(), Absorption::LOSSLESS)
    ///     .with_excursion(Samples::new(8))
    ///     .with_sweep(Hz::new(0.5))
    ///     .with_input(Gain::new(0.5))
    ///     .with_output(Gain::new(0.0));
    /// assert_eq!(line.excursion, Samples::new(8));
    /// assert_eq!(line.output, Gain::new(0.0));
    /// ```
    #[must_use]
    pub fn new(length: NonZeroUsize, absorption: Absorption) -> Self {
        Self {
            length,
            absorption,
            excursion: Samples::ZERO,
            sweep: MAX_MODULATION_RATE,
            input: Gain::UNITY,
            output: Gain::UNITY,
        }
    }

    /// Returns the line wavering at `sweep` hertz.
    ///
    /// See [`new`](Self::new) for an example.
    #[must_use]
    pub fn with_sweep(self, sweep: Hz) -> Self {
        Self { sweep, ..self }
    }

    /// Returns the line fed by the input at `gain`.
    ///
    /// See [`new`](Self::new) for an example.
    #[must_use]
    pub fn with_input(self, gain: Gain) -> Self {
        Self {
            input: gain,
            ..self
        }
    }

    /// Returns the line heard at the output at `gain`; 0 hides it, though it still carries echoes.
    ///
    /// See [`new`](Self::new) for an example.
    #[must_use]
    pub fn with_output(self, gain: Gain) -> Self {
        Self {
            output: gain,
            ..self
        }
    }

    /// Returns the line wavering up to `excursion` frames either way.
    ///
    /// See [`new`](Self::new) for an example.
    #[must_use]
    pub fn with_excursion(self, excursion: Samples) -> Self {
        Self { excursion, ..self }
    }
}

/// A feedback delay network: delay lines whose outputs a [`Matrix`] mixes and feeds back.
///
/// It is the structure behind [`FdnReverb`](crate::FdnReverb). Build it with [`Fdn::new`]; it
/// cannot be built with a struct literal.
///
/// # Examples
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_reverb::{Absorption, Fdn, Line, Matrix};
///
/// let lines = [1031, 1327]
///     .map(|m| Line::new(NonZeroUsize::new(m).unwrap(), Absorption::LOSSLESS));
/// let network = Fdn::new(lines.to_vec(), Matrix::Hadamard);
/// assert_eq!(network.validate(), Ok(()));
/// assert!(network.is_lossless());
/// ```
///
/// In formulas, each line is `s[n + M] = A G(s[n]) + b x[n]` (*PASP*, "Feedback Delay Networks").
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Fdn {
    /// The lines.
    pub lines: Vec<Line>,
    /// The matrix that mixes them.
    pub matrix: Matrix,
    /// Frames that processing in the feedback adds to every trip, such as a pitch shifter's; zero
    /// usually.
    pub loop_delay: Samples,
}

impl Fdn {
    /// Creates a network of `lines` mixed by `matrix`, with nothing in its feedback.
    ///
    /// See [`Fdn`](Self#examples) for an example.
    #[must_use]
    pub fn new(lines: Vec<Line>, matrix: Matrix) -> Self {
        Self {
            lines,
            matrix,
            loop_delay: Samples::ZERO,
        }
    }

    /// Returns the network with `delay` frames of processing in its feedback.
    ///
    /// # Examples
    ///
    /// A longer trip means the same loss takes longer:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_reverb::{Absorption, Fdn, Line, Matrix};
    /// use tutti_dsp_section::Pole;
    /// use tutti_units::{PerTripDecay, SampleRate, Samples};
    ///
    /// let filter = Absorption::new(PerTripDecay::new(0.5).unwrap(), Pole::ZERO);
    /// let line = Line::new(NonZeroUsize::new(1_000).unwrap(), filter);
    /// let network = Fdn::new(vec![line], Matrix::Identity);
    /// let slower = network.clone().with_loop_delay(Samples::new(1_000));
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let [short, long] = [network, slower].map(|n| n.rt60(rate)[0].unwrap().get());
    /// assert!((long - 2.0 * short).abs() < 1e-9);
    /// ```
    #[must_use]
    pub fn with_loop_delay(self, delay: Samples) -> Self {
        Self {
            loop_delay: delay,
            ..self
        }
    }

    /// Checks that the matrix can mix this many lines.
    ///
    /// # Errors
    ///
    /// Those of [`Matrix::validate`].
    ///
    /// See [`Fdn`](Self#examples) for an example.
    pub fn validate(&self) -> Result<(), MatrixError> {
        self.matrix.validate(self.lines.len())
    }

    // The decay times of the network at DC and at Nyquist: those of its slowest line, with
    // each line's `-3 (M + loop_delay) / (fs log10 |H|)` ([`Absorption::rt60`]). A time of `None`
    // is a loop that never decays at that frequency; a network of no line has times of zero.
    //
    // Through the identity the lines are independent combs and the network falls as its slowest one does.
    // Through a mixing matrix a mode is carried by every line in turn, so it falls at a rate between
    // the fastest line's and the slowest's; the slowest gives the longer figure, which is the one reported. For lines
    // designed to one decay time ([`Absorption::from_rt60`]) they are one figure and it is exact.
    /// Returns the decay times, at the lowest frequency and at Nyquist, of the slowest line.
    ///
    /// With lines designed for one decay time, as by [`Absorption::from_rt60`], it is exact. Mixed
    /// lines of different decays fall somewhere between the fastest and slowest, and the slowest is
    /// reported.
    ///
    /// `None` means never dies. A network of no lines gives times of zero.
    ///
    /// See [`with_loop_delay`](Self::with_loop_delay) for an example.
    #[must_use]
    pub fn rt60(&self, rate: SampleRate) -> [Option<Seconds>; 2] {
        self.lines
            .iter()
            .map(|l| {
                let trip = NonZeroUsize::new(l.length.get().saturating_add(self.loop_delay.get()))
                    .unwrap_or(NonZeroUsize::MIN);
                l.absorption.rt60(trip, rate)
            })
            .fold([Some(Seconds::ZERO); 2], |slowest, t| {
                [0, 1].map(|i| longer(slowest[i], t[i]))
            })
    }

    /// Returns `true` if no line loses anything, so an orthogonal matrix keeps the energy for ever.
    #[must_use]
    pub fn is_lossless(&self) -> bool {
        !self.lines.is_empty() && self.lines.iter().all(|l| l.absorption.is_lossless())
    }

    // The frames the network rings after its input stops, until it is `floor` of the input's peak
    // ([`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) is the usual one) at `rate`, for an input of any
    // signs; it may be longer than the true ring-out, never shorter. [`Tail::Unbounded`] for a
    // loop that never falls (every line of a mixed loop, or any line of an unmixed one, loses nothing),
    // and [`Tail::Unknown`] for one that falls but loses so little a trip that no bound resolves it,
    // or whose read moves so fast that its cost a trip is more than the decay takes away.
    //
    // The figure is a bound and not a count of echoes: the loop is `s = b x + A L s`, with every
    // line's read and [`Absorption`] one `L_i`, and it holds for the `A` and the filters as they are, not as
    // a unit gain. Under the weight `s^n` at frame `n` (`s > 1`) a line of `M` frames has norm `s^M` and its
    // filter has the supremum of its response on the circle `|z| = 1 / s`, which is its gain at DC and
    // the group delay's first-order rise, `A` has its [norm](Matrix) (1 for the matrices that are
    // orthogonal) and a modulated read has `sqrt(1 + 2 sigma)` more, `sigma` its fastest
    // movement. When the loop's norm `q` is under one, the response's weighted energy is at most
    // `|c| |b| / (1 - q)` (`|b|` and `|c|` the [input](Line::input) and [output](Line::output) gains over the
    // lines), and Cauchy-Schwarz makes the sum of the response past `tau` frames at most that over
    // `sqrt(1 - s^-2)` times `s^-tau`. The figure is the least `tau` for any `s` of a grid; the
    // lemma is stated in full in the crate's `loop_bound` module. Through the identity the lines are combs, each
    // with its own `s` and a share of the floor, since an input of one sign adds every comb's echoes.
    // Each trip is as long as the line, its [excursion](Line::excursion) and a frame more for a read
    // that moves, and the network's [loop delay](Self::loop_delay).
    /// Returns how long the network rings after its input stops, until it is `floor` down.
    ///
    /// It holds for any input, and may be longer than the truth, never shorter.
    ///
    /// - [`Tail::Unbounded`] for a loop that never dies.
    /// - [`Tail::Unknown`] if it dies too slowly for a length to be proven, or wavers too fast.
    ///
    /// # Examples
    ///
    /// A loop that loses half its level every 1,000 frames is 60 dB down only after about 10 trips:
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_reverb::{Absorption, Fdn, Line, Matrix};
    /// use tutti_dsp_section::Pole;
    /// use tutti_units::{PerTripDecay, SampleRate};
    ///
    /// let filter = Absorption::new(PerTripDecay::new(0.5).unwrap(), Pole::ZERO);
    /// let line = Line::new(NonZeroUsize::new(1_000).unwrap(), filter);
    /// let network = Fdn::new(vec![line], Matrix::Identity);
    /// let frames = network.tail(SampleRate::HZ_48000, TAIL_FLOOR).samples().unwrap();
    /// assert!(frames.get() >= 9_000);
    /// ```
    #[must_use]
    pub fn tail(&self, rate: SampleRate, floor: Db) -> Tail {
        if self.is_lossless() {
            return Tail::Unbounded;
        }
        let trips: Vec<Trip> = match self.lines.iter().map(|l| self.trip(l, rate)).collect() {
            Some(trips) => trips,
            None => return Tail::Unknown,
        };
        loop_tail(
            self.matrix != Matrix::Identity,
            self.matrix.norm(),
            &trips,
            floor,
        )
        .map_or_else(
            || unproven(self.matrix != Matrix::Identity, &trips),
            |frames| Tail::Finite(Samples::new(frames)),
        )
    }

    /// The most the network's response adds up to in absolute value, by the same bound as
    /// [`tail`](Self::tail) without its distance; `None` where there is no bound.
    fn absolute_sum(&self, rate: SampleRate) -> Option<f64> {
        let trips: Vec<Trip> = self
            .lines
            .iter()
            .map(|l| self.trip(l, rate))
            .collect::<Option<_>>()?;
        loop_sum(self.matrix != Matrix::Identity, self.matrix.norm(), &trips)
    }

    /// `line` as the bound sees it, or `None` for a read that moves faster than a bound holds for.
    fn trip(&self, line: &Line, rate: SampleRate) -> Option<Trip> {
        let moving = line.excursion.get() > 0;
        // A read between two frames of a moving line reaches one frame further.
        let length = (line.length.get() + line.excursion.get() + usize::from(moving)) as f64;
        let slope =
            line.excursion.get() as f64 * core::f64::consts::TAU * line.sweep.get() / rate.get();
        Some(Trip {
            reach: length + self.loop_delay.get() as f64,
            tap: length,
            read: if moving {
                moving_read(slope)?
            } else {
                [1.0; 2]
            },
            input: line.input.get(),
            output: line.output.get(),
            channel: 0,
            absorption: line.absorption,
        })
    }
}

/// The floor `floor` takes of `parts` things that add: `floor` over `parts`.
pub(crate) fn share_of(floor: Db, parts: f64) -> Db {
    Db::new(floor.get() - 20.0 * <f64 as Real>::log10(parts.max(1.0)))
}

/// The most an all-pass's response adds up to in absolute value:
/// `|h[0]| + sum |h[k D]| <= 1 + 1 / (1 - |g|)`.
pub(crate) fn all_pass_sum(gain: f64) -> f64 {
    1.0 + 1.0 / (1.0 - gain.abs())
}

/// The frames the all-passes `(delay, gain)` in series ring until what an input of peak 1 can still
/// add is `floor` down: each takes its share of the floor over the absolute sums of the others, and
/// rings the trips of its own delay at which its echoes' remainder is at that share.
pub(crate) fn all_pass_chain_tail(
    chain: impl Iterator<Item = (usize, f64)> + Clone,
    floor: Db,
) -> Tail {
    let count = chain.clone().count() as f64;
    let all: f64 = chain.clone().map(|(_, g)| all_pass_sum(g)).product();
    chain
        .map(|(delay, gain)| {
            let level = share_of(floor, count * all / all_pass_sum(gain));
            Tail::Finite(Samples::new(
                all_pass_trips(gain, level).saturating_mul(delay),
            ))
        })
        .fold(Tail::None, Tail::then)
}

/// The trips of a loop's or an all-pass's echoes after which what follows sums to `level` of the
/// input's peak: the echoes past the `n`th sum to at most `|g|^n / (1 - |g|)` ([`AllPass`]), so the
/// least `n` where that is at `level`. A coefficient of 0 has one echo at the delay, which is past
/// the zeroth trip.
pub(crate) fn all_pass_trips(gain: f64, level: Db) -> usize {
    let g = gain.abs();
    let to = level.to_amplitude().get();
    if g >= 1.0 {
        return usize::MAX;
    }
    if to >= 1.0 / (1.0 - g) {
        return 0;
    }
    if g <= 0.0 {
        return 1;
    }
    // `as` saturates.
    <f64 as Real>::ceil(ring_summed(g, level).get()) as usize
}

/// One stage of a [`Network`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Stage {
    /// Separate echoes, with no feedback: early reflections.
    Taps(Vec<Tap>),
    /// All-passes one after another: a diffuser.
    AllPass(Vec<AllPass>),
    /// Delay lines with feedback.
    Fdn(Fdn),
}

impl Stage {
    /// The most the stage's response adds up to in absolute value, per unit of the input's peak, at
    /// `rate`: the taps' gains, an all-pass's `1 + 1 / (1 - |g|)` for each, and a feedback stage's
    /// bound ([`Fdn`]). `None` where there is no bound.
    fn absolute_sum(&self, rate: SampleRate) -> Option<f64> {
        match self {
            Self::Taps(taps) => Some(taps.iter().map(|t| t.gain.get().abs()).sum()),
            Self::AllPass(chain) => {
                Some(chain.iter().map(|a| all_pass_sum(a.gain.get())).product())
            }
            Self::Fdn(fdn) => fdn.absolute_sum(rate),
        }
    }

    /// The frames the stage rings until what an input of peak 1 can still add is `floor` down.
    fn tail(&self, rate: SampleRate, floor: Db) -> Tail {
        match self {
            Self::Taps(taps) => taps
                .iter()
                .map(|t| t.delay.to_samples_ceil())
                .max()
                // A fractional read spreads the last echo over one more frame.
                .map_or(Tail::None, |last| Tail::Finite(last + Samples::new(1))),
            Self::AllPass(chain) => {
                all_pass_chain_tail(chain.iter().map(|a| (a.delay.get(), a.gain.get())), floor)
            }
            Self::Fdn(fdn) => fdn.tail(rate, floor),
        }
    }
}

/// A description of how a reverb is built, from which its decay time and ring-out can be found.
///
/// It processes no audio. Each reverb here gives its own with `network()`, so you can ask how long
/// it rings without running it. A wavering line is taken at its average length.
///
/// # Examples
///
/// Four lines that lose nothing never fall silent:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_lti::TAIL_FLOOR;
/// use tutti_dsp_reverb::{Absorption, Fdn, Line, Matrix, Network, Stage};
/// use tutti_units::{SampleRate, Tail};
///
/// let lines = [1031, 1327, 1523, 1801]
///     .map(|m| Line::new(NonZeroUsize::new(m).unwrap(), Absorption::LOSSLESS));
/// let mut network = Network::new(SampleRate::HZ_48000);
/// network.stages.push(Stage::Fdn(Fdn::new(lines.to_vec(), Matrix::Householder)));
/// assert!(network.is_lossless());
/// assert_eq!(network.tail(TAIL_FLOOR), Tail::Unbounded);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    /// The sample rate the frame counts are in.
    pub sample_rate: SampleRate,
    /// The stages, input to output.
    pub stages: Vec<Stage>,
}

impl Network {
    /// Creates a network with no stages at `rate`.
    ///
    /// See [`Network`](Self#examples) for an example.
    #[must_use]
    pub fn new(rate: SampleRate) -> Self {
        Self {
            sample_rate: rate,
            stages: Vec::new(),
        }
    }

    /// Returns `true` if there are feedback stages and none loses anything.
    ///
    /// Once excited, such a network never falls silent.
    #[must_use]
    pub fn is_lossless(&self) -> bool {
        let mut loops = self.fdns().peekable();
        loops.peek().is_some() && loops.all(Fdn::is_lossless)
    }

    /// Returns the decay times, low and at Nyquist, of the slowest feedback stage.
    ///
    /// `None` means never dies; a network with no feedback gives zero.
    #[must_use]
    pub fn rt60(&self) -> [Option<Seconds>; 2] {
        self.fdns()
            .map(|f| f.rt60(self.sample_rate))
            .fold([Some(Seconds::ZERO); 2], |slowest, t| {
                [0, 1].map(|i| longer(slowest[i], t[i]))
            })
    }

    // How long the network rings after its input stops, until it is `floor` down ([`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) is
    // the usual one), which may be longer than the true ring-out, never shorter: the tails of its stages, which run in series, added. [`Tail::Unbounded`] for a lossless
    // loop.
    /// Returns how long the network rings after its input stops, until it is `floor` down.
    ///
    /// The stages' tails add up. It may be longer than the truth, never shorter, and is
    /// [`Tail::Unbounded`] for a loop that never dies.
    ///
    /// See [`Network`](Self#examples) for an example.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        // A response `h_1 * h_2` past `T_1 + T_2` frames has an absolute sum of at most `|h_2|_1` times
        // that of `h_1` past `T_1` plus `|h_1|_1` times that of `h_2` past `T_2` (for a row of the
        // matrix of an operator that changes in time as well): each stage takes its share of the floor,
        // divided by the absolute sums of the others.
        let Some(sums) = self
            .stages
            .iter()
            .map(|s| s.absolute_sum(self.sample_rate))
            .collect::<Option<Vec<f64>>>()
        else {
            // A loop that never falls is unbounded; any other the bound cannot resolve is unknown.
            return if self.fdns().any(|f| f.is_lossless()) {
                Tail::Unbounded
            } else {
                Tail::Unknown
            };
        };
        let count = self.stages.len() as f64;
        self.stages
            .iter()
            .enumerate()
            .fold(Tail::None, |tail, (i, s)| {
                let others: f64 = sums
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != i)
                    .map(|(_, x)| x)
                    .product();
                tail.then(s.tail(self.sample_rate, share_of(floor, count * others)))
            })
    }

    fn fdns(&self) -> impl Iterator<Item = &Fdn> {
        self.stages.iter().filter_map(|s| match s {
            Stage::Fdn(f) => Some(f),
            _ => None,
        })
    }
}

#[cfg(test)]
mod tests;
