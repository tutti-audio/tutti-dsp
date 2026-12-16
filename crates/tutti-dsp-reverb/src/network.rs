//! [`Network`]: a reverb as a value, and what can be said of it without running it.

use alloc::vec::Vec;
use core::num::NonZeroUsize;

use tutti_buffers::ChannelIndex;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{AllPassCoefficient, Gain, SampleRate, SampleSpan, Samples, Seconds, Tail};

use crate::ring_out::echo_train;
use crate::{Absorption, Matrix, MatrixError};

/// One tap of a tapped delay line (Julius O. Smith, *Physical Audio Signal Processing*, "Tapped Delay
/// Line"): a delayed, scaled copy of the input on an output channel. A reflection is a tap.
#[derive(Clone, Copy, Debug, PartialEq)]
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
pub struct AllPass {
    /// The delay in frames.
    pub delay: NonZeroUsize,
    /// The coefficient.
    pub gain: AllPassCoefficient,
}

/// One delay line of a feedback delay network and what it absorbs each trip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    /// The length in frames.
    pub length: NonZeroUsize,
    /// The filter after the line.
    pub absorption: Absorption,
}

/// Delay lines whose outputs a [`Matrix`] mixes and feeds back (PASP, "Feedback Delay Networks"):
/// `s[n + M_i] = A G(s[n]) + b x[n]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Fdn {
    /// The lines.
    pub lines: Vec<Line>,
    /// The feedback matrix `A`.
    pub matrix: Matrix,
}

impl Fdn {
    /// Whether the matrix mixes this many lines.
    ///
    /// # Errors
    ///
    /// As [`Matrix::check`].
    pub fn check(&self) -> Result<(), MatrixError> {
        self.matrix.check(self.lines.len())
    }

    /// The decay times of the network at DC and at Nyquist: those of its slowest line, with
    /// each line's `-3 M / (fs log10 |H|)` ([`Absorption::rt60`]).
    ///
    /// Through the identity the lines are independent combs and the network falls as its slowest one does.
    /// Through a mixing matrix a mode is carried by every line in turn, so it falls at a rate between
    /// the fastest line's and the slowest's; the slowest is the figure that errs long. For lines
    /// designed to one decay time ([`Absorption::from_rt60`]) they are one figure and it is exact.
    #[must_use]
    pub fn rt60(&self, rate: SampleRate) -> [Seconds; 2] {
        self.lines
            .iter()
            .map(|l| l.absorption.rt60(l.length, rate))
            .fold([Seconds::ZERO; 2], |slowest, t| {
                [0, 1].map(|i| if t[i] > slowest[i] { t[i] } else { slowest[i] })
            })
    }

    /// Whether no line absorbs anything: a loop through an orthogonal matrix then keeps its energy
    /// for ever.
    #[must_use]
    pub fn is_lossless(&self) -> bool {
        !self.lines.is_empty()
            && self
                .lines
                .iter()
                .all(|l| l.absorption == Absorption::LOSSLESS)
    }

    /// The frames the network rings after its input stops, until it is [`TAIL_FLOOR`] down, erring
    /// long. A loop of the identity is a set of combs, each an echo train; a mixing matrix falls at
    /// the slowest line's decay, from a peak that the input has built within the longest line.
    /// Each trip is as long as the line, the two frames a read spreads an echo over and the
    /// filter's group delay at DC ([`Absorption::dc_group_delay`]).
    #[must_use]
    pub fn tail(&self) -> Tail {
        if self.is_lossless() {
            return Tail::Unbounded;
        }
        let trip = |l: &Line| l.length.get() + libm::ceil(l.absorption.dc_group_delay()) as usize;
        match self.matrix {
            Matrix::Diagonal => self
                .lines
                .iter()
                .map(|l| echo_train(trip(l), l.absorption.gain().get()))
                .max()
                .map_or(Tail::None, Tail::Finite),
            _ => {
                let Some(longest) = self.lines.iter().map(trip).max() else {
                    return Tail::None;
                };
                let slowest = self
                    .lines
                    .iter()
                    .map(|l| {
                        let g = l.absorption.gain().get();
                        let trips = tutti_dsp_section::ring(g, TAIL_FLOOR).get();
                        trips * trip(l) as f64
                    })
                    .fold(0.0, f64::max);
                // `as` saturates, so a line that keeps all but the last bit gives the longest count.
                Tail::Finite(Samples::new(
                    (libm::ceil(slowest) as usize)
                        .saturating_add(longest)
                        .saturating_add(2),
                ))
            }
        }
    }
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
    fn tail(&self) -> Tail {
        match self {
            Self::Taps(taps) => taps
                .iter()
                .map(|t| t.delay.to_samples_ceil())
                .max()
                // A fractional read spreads the last echo over one more frame.
                .map_or(Tail::None, |last| Tail::Finite(last + Samples::new(1))),
            Self::AllPass(chain) => chain
                .iter()
                .map(|a| echo_train(a.delay.get(), a.gain.get()))
                .fold(Tail::None, |tail, t| tail.then(Tail::Finite(t))),
            Self::Fdn(fdn) => fdn.tail(),
        }
    }
}

/// A reverb as a value: its stages run in series, input to output, and it says how it decays
/// without being run (PASP, chapter 3).
///
/// A network is a description and not an instruction stream: no code interprets every
/// network, and each reverb of this crate runs its own structure. The queries read centre lengths.
///
/// # Examples
///
/// A feedback delay network of four lines through a Householder matrix, with no absorption, never decays:
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_reverb::{Absorption, Fdn, Line, Matrix, Network, Stage};
/// use tutti_units::{SampleRate, Tail};
///
/// let lines = [1031, 1327, 1523, 1801].map(|m| Line {
///     length: NonZeroUsize::new(m).unwrap(),
///     absorption: Absorption::LOSSLESS,
/// });
/// let mut network = Network::new(SampleRate::HZ_48000);
/// network.stages.push(Stage::Fdn(Fdn { lines: lines.to_vec(), matrix: Matrix::Householder }));
/// assert!(network.is_lossless());
/// assert_eq!(network.tail(), Tail::Unbounded);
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

    /// The decay times at DC and at Nyquist of the slowest feedback stage ([`Fdn::rt60`]); zero for a
    /// network with none.
    #[must_use]
    pub fn rt60(&self) -> [Seconds; 2] {
        self.fdns()
            .map(|f| f.rt60(self.rate))
            .fold([Seconds::ZERO; 2], |slowest, t| {
                [0, 1].map(|i| if t[i] > slowest[i] { t[i] } else { slowest[i] })
            })
    }

    /// How long the network rings after its input stops, until it is [`TAIL_FLOOR`] down, erring
    /// long: the tails of its stages, which run in series, added. [`Tail::Unbounded`] for a lossless
    /// loop.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.stages
            .iter()
            .fold(Tail::None, |tail, s| tail.then(s.tail()))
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
