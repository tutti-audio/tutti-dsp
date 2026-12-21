use alloc::vec::Vec;
use core::num::NonZeroUsize;

use tutti_buffers::ChannelIndex;
use tutti_dsp_delay_line::{echo_train_to, echo_train_to_input};
use tutti_dsp_section::ring_summed;
use tutti_units::{
    AllPassCoefficient, Db, Gain, Real, SampleRate, SampleSpan, Samples, Seconds, Tail,
};

use crate::absorption::longer;
use crate::{Absorption, Matrix, MatrixError};

/// One tap of a tapped delay line: a delayed, scaled copy of the input on an output channel. A
/// reflection is a tap.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Tap {
    /// The delay in frames; a fraction is read between two frames. A tap under a frame is the
    /// direct path.
    pub delay: SampleSpan,
    /// The gain: signed, since a reflection can invert.
    pub gain: Gain,
    /// The output channel it feeds.
    pub channel: ChannelIndex,
}

/// A Schroeder all-pass of `D` frames and coefficient `g` (PASP, "Allpass Filters"). Its echoes fall by
/// `g` every `D` frames after the first, whichever of its [forms](tutti_dsp_delay_line::AllPassForm)
/// it is run in, which is all a decay question asks.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AllPass {
    /// The delay in frames.
    pub delay: NonZeroUsize,
    /// The coefficient.
    pub gain: AllPassCoefficient,
}

/// One delay line of a feedback delay network, with the filter (its absorption) that it applies on
/// each trip round the loop.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Line {
    /// The length in frames.
    pub length: NonZeroUsize,
    /// The filter after the line.
    pub absorption: Absorption,
    /// The most frames a modulated line's read moves from its length, either way; zero for a line that
    /// does not move. A trip takes this many frames longer at most.
    pub excursion: Samples,
}

impl Line {
    /// A line of `length` frames that absorbs as `absorption` says and does not move.
    #[must_use]
    pub fn new(length: NonZeroUsize, absorption: Absorption) -> Self {
        Self {
            length,
            absorption,
            excursion: Samples::ZERO,
        }
    }

    /// The same line modulated by up to `excursion` frames either way.
    #[must_use]
    pub fn with_excursion(self, excursion: Samples) -> Self {
        Self { excursion, ..self }
    }
}

/// Delay lines whose outputs a [`Matrix`] mixes and feeds back (PASP, "Feedback Delay Networks"):
/// `s[n + M_i] = A G(s[n]) + b x[n]`.
///
/// Use [`Fdn::new`]: the struct is `#[non_exhaustive]`, so it cannot be built with a struct literal.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Fdn {
    /// The lines.
    pub lines: Vec<Line>,
    /// The feedback matrix `A`.
    pub matrix: Matrix,
    /// The frames a processor in the feedback adds to the trip of a line (a pitch shifter's latency,
    /// for a shimmer): [`rt60`](Self::rt60) and [`tail`](Self::tail) count every trip that long.
    /// Zero for a plain network.
    pub loop_delay: Samples,
}

impl Fdn {
    /// A network of `lines` through `matrix`, with nothing in its feedback.
    #[must_use]
    pub fn new(lines: Vec<Line>, matrix: Matrix) -> Self {
        Self {
            lines,
            matrix,
            loop_delay: Samples::ZERO,
        }
    }

    /// The same network with `delay` frames of processing in its feedback.
    #[must_use]
    pub fn with_loop_delay(self, delay: Samples) -> Self {
        Self {
            loop_delay: delay,
            ..self
        }
    }

    /// Whether the matrix mixes this many lines.
    ///
    /// # Errors
    ///
    /// As [`Matrix::validate`].
    pub fn validate(&self) -> Result<(), MatrixError> {
        self.matrix.validate(self.lines.len())
    }

    /// The decay times of the network at DC and at Nyquist: those of its slowest line, with
    /// each line's `-3 (M + loop_delay) / (fs log10 |H|)` ([`Absorption::rt60`]). A time of `None`
    /// is a loop that never decays at that frequency; a network of no line has times of zero.
    ///
    /// Through the identity the lines are independent combs and the network falls as its slowest one does.
    /// Through a mixing matrix a mode is carried by every line in turn, so it falls at a rate between
    /// the fastest line's and the slowest's; the slowest gives the longer figure, which is the one reported. For lines
    /// designed to one decay time ([`Absorption::from_rt60`]) they are one figure and it is exact.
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

    /// Whether no line absorbs anything: a loop through an orthogonal matrix then keeps its energy
    /// for ever.
    #[must_use]
    pub fn is_lossless(&self) -> bool {
        !self.lines.is_empty() && self.lines.iter().all(|l| l.absorption.is_lossless())
    }

    /// The frames the network rings after its input stops, until it is `floor` down ([`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR)
    /// is the usual one); it may be longer than the true ring-out, never shorter. A loop of the identity is a set of combs, each an echo train; a mixing matrix falls at
    /// the slowest line's decay, from a peak that the input has built within the longest line.
    /// Each trip is as long as the line, its [excursion](Line::excursion), the network's
    /// [loop delay](Self::loop_delay), the two frames a read spreads an echo over and the
    /// longest group delay of the line's filter ([`Absorption::peak_group_delay`]).
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.is_lossless() {
            return Tail::Unbounded;
        }
        feedback_tail(
            self.matrix != Matrix::Identity,
            false,
            self.lines.iter().map(|l| {
                let trip = l.length.get() + l.excursion.get() + self.loop_delay.get();
                (
                    trip + <f64 as Real>::ceil(l.absorption.peak_group_delay().get()) as usize,
                    l.absorption.gain().get(),
                )
            }),
            floor,
        )
    }
}

/// The floor `floor` takes of `parts` things that add: `floor` over `parts`.
pub(crate) fn share_of(floor: Db, parts: f64) -> Db {
    Db::new(floor.get() - 20.0 * <f64 as Real>::log10(parts.max(1.0)))
}

/// The frames `trip + 2` long echoes of a loop take to fall to `floor` when each trip's gain follows
/// its length, so that the count of trips `x = ln floor / ln g` is not rounded up: `(1 + x)(trip + 2)`,
/// up to a whole frame. The count saturates for a gain of one.
pub(crate) fn echo_train_smooth_to(trip: f64, gain: f64, floor: Db) -> Samples {
    let x = ring_summed(gain.abs(), floor).get();
    // `as` saturates.
    Samples::new(<f64 as Real>::ceil((1.0 + x) * (trip + 2.0)) as usize)
}

/// The tail of lines of `(trip, gain)`: a trip is the frames round the line at the longest, and the gain
/// is the most it keeps of a signal at any frequency. Through the identity the lines are combs and the
/// tail is the longest echo train. Through a mixing matrix it is the slowest line's trips to the floor, each
/// as long as its own, from a peak built within the longest trip, and the two frames a read spreads an
/// echo over.
///
/// A loop whose gain follows its trip (a design that makes every trip fall 60 dB in the same time)
/// asks for the `smooth` figure: the echoes of a comb are `x = ln floor / ln g` trips and `echo_train`
/// rounds that up, which steps by a trip where `x` crosses a whole number, so the figure
/// falls as the trip grows there. The smooth one is `(1 + x)(trip + 2)` with `x` as it is.
///
/// `floor` is how far below the input's peak the ring counts as gone: a floor twice as deep takes
/// twice the trips.
pub(crate) fn feedback_tail(
    mixing: bool,
    smooth: bool,
    lines: impl Iterator<Item = (usize, f64)> + Clone,
    floor: Db,
) -> Tail {
    if !mixing {
        // The lines are combs side by side and an input of one sign adds all their echoes, so each
        // comb's share of the floor is the floor over their count.
        let share = share_of(floor, lines.clone().count() as f64);
        return lines
            .map(|(trip, gain)| {
                if smooth {
                    echo_train_smooth_to(trip as f64, gain, share)
                } else {
                    echo_train_to_input(trip as f64, 2, 2, gain, share)
                }
            })
            .max()
            .map_or(Tail::None, Tail::Finite);
    }
    let Some(longest) = lines.clone().map(|(trip, _)| trip).max() else {
        return Tail::None;
    };
    let slowest = lines
        .map(|(trip, gain)| ring_summed(gain, floor).get() * trip as f64)
        .fold(0.0, f64::max);
    // `as` saturates, so a line that keeps all but the last bit gives the longest count.
    Tail::Finite(Samples::new(
        (<f64 as Real>::ceil(slowest) as usize)
            .saturating_add(longest)
            .saturating_add(2),
    ))
}

/// One stage of a [`Network`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Stage {
    /// Taps: early reflections. No feedback.
    Taps(Vec<Tap>),
    /// All-passes in series: the diffusers of a Schroeder reverberator.
    AllPass(Vec<AllPass>),
    /// Delay lines with feedback.
    Fdn(Fdn),
}

impl Stage {
    /// The most the stage's response adds up to in absolute value: the taps' gains, an all-pass's
    /// `1 + 2 g` for each, and a feedback stage's lines each through their echoes' sum
    /// `1 / (1 - g)`. A bound of a stage that sums every echo of an input of one sign.
    fn absolute_sum(&self) -> f64 {
        match self {
            Self::Taps(taps) => taps.iter().map(|t| t.gain.get().abs()).sum(),
            Self::AllPass(chain) => chain
                .iter()
                .map(|a| 1.0 + 2.0 * a.gain.get().abs())
                .product(),
            Self::Fdn(fdn) => fdn
                .lines
                .iter()
                .map(|l| 1.0 / (1.0 - l.absorption.gain().get().min(1.0 - f64::EPSILON)))
                .sum(),
        }
    }

    /// The frames the stage rings until what an input of peak 1 can still add is `floor` down.
    fn tail(&self, floor: Db) -> Tail {
        match self {
            Self::Taps(taps) => taps
                .iter()
                .map(|t| t.delay.to_samples_ceil())
                .max()
                // A fractional read spreads the last echo over one more frame.
                .map_or(Tail::None, |last| Tail::Finite(last + Samples::new(1))),
            Self::AllPass(chain) => {
                // The all-passes run in series: each takes its share of the floor, divided by the
                // absolute sums of the others, and an all-pass's echoes past the `n`th sum to
                // `(1 + g) g^n`.
                let sums: Vec<f64> = chain
                    .iter()
                    .map(|a| 1.0 + 2.0 * a.gain.get().abs())
                    .collect();
                let all: f64 = sums.iter().product();
                chain
                    .iter()
                    .zip(&sums)
                    .map(|(a, sum)| {
                        let g = a.gain.get().abs();
                        let level = share_of(floor, chain.len() as f64 * all / sum * (1.0 + g));
                        echo_train_to(a.delay.get() as f64, 2, g, level)
                    })
                    .fold(Tail::None, |tail, t| tail.then(Tail::Finite(t)))
            }
            Self::Fdn(fdn) => fdn.tail(floor),
        }
    }
}

/// A description of a reverb's structure, from which its decay time and tail can be computed.
///
/// A [`Network`] only describes a reverb: it does not process audio. Its stages run in series, input
/// to output. Use it to ask how long a reverb rings and how fast it decays (a modulated line is taken
/// at its average length). Each reverb here has its own processing code and can describe itself as a
/// [`Network`] with its `network()` method.
///
/// # Examples
///
/// A feedback delay network of four lines through a Householder matrix, with no absorption, never decays:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_reverb::{Absorption, Fdn, Line, Matrix, Network, Stage};
/// use tutti_dsp_lti::TAIL_FLOOR;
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
    /// The rate the frame counts are in.
    pub rate: SampleRate,
    /// The stages, in series.
    pub stages: Vec<Stage>,
}

impl Network {
    /// A network of no stages at `rate`.
    #[must_use]
    pub fn new(rate: SampleRate) -> Self {
        Self {
            rate,
            stages: Vec::new(),
        }
    }

    /// Whether the network has a feedback stage and every one of them is lossless
    /// ([`Fdn::is_lossless`]): a network that, once excited, never falls silent.
    #[must_use]
    pub fn is_lossless(&self) -> bool {
        let mut loops = self.fdns().peekable();
        loops.peek().is_some() && loops.all(Fdn::is_lossless)
    }

    /// The decay times at DC and at Nyquist of the slowest feedback stage ([`Fdn::rt60`]), `None`
    /// for a loop that never decays; zero for a network with no feedback stage.
    #[must_use]
    pub fn rt60(&self) -> [Option<Seconds>; 2] {
        self.fdns()
            .map(|f| f.rt60(self.rate))
            .fold([Some(Seconds::ZERO); 2], |slowest, t| {
                [0, 1].map(|i| longer(slowest[i], t[i]))
            })
    }

    /// How long the network rings after its input stops, until it is `floor` down ([`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) is
    /// the usual one), which may be longer than the true ring-out, never shorter: the tails of its stages, which run in series, added. [`Tail::Unbounded`] for a lossless
    /// loop.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        // A response `h_1 * h_2` past `T_1 + T_2` frames has an absolute sum of at most `|h_2|_1` times
        // that of `h_1` past `T_1` plus `|h_1|_1` times that of `h_2` past `T_2`: each stage takes
        // its share of the floor, divided by the absolute sums of the others.
        let sums: Vec<f64> = self.stages.iter().map(Stage::absolute_sum).collect();
        let all: f64 = sums.iter().product();
        self.stages
            .iter()
            .zip(&sums)
            .fold(Tail::None, |tail, (s, sum)| {
                let others = if *sum > 0.0 { all / sum } else { 1.0 };
                tail.then(s.tail(share_of(floor, self.stages.len() as f64 * others)))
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
