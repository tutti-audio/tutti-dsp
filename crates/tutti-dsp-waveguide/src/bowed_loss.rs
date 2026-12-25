//! What a bowed string loses of its upper partials, stated in seconds and hertz, and the kernel
//! that takes it out of each wave that reaches an end.

use core::f64::consts::TAU;

use tutti_dsp_delay_line::DelayLine;
use tutti_units::{Hz, Real, Samples, Seconds};

use crate::string_loss::DecayPoint;

/// `ln 1000`, the nepers of the 60 dB a T60 is of.
const NEPERS: f64 = 3.0 * core::f64::consts::LN_10;

/// The largest `D` of a [`BowedLoss`], in seconds: a partial at 1 kHz falls 60 dB in 0.17 s.
pub(crate) const MOST_D: f64 = 1e-6;

/// How a [`BowedString`](crate::BowedString) loses its upper partials: the time these losses alone
/// take to bring a partial at one frequency down 60 dB. The time goes as `1 / f^2` at every other
/// frequency, and is the same at every note and every sample rate. The controls' `decay` is lost
/// beside it, alike at all frequencies.
///
/// As a rate it is `D (2 pi f)^2` nepers a second, with `D = ln 1000 / (T60 (2 pi f)^2)`. A string
/// of fundamental `f0` passes its ends once a period, so each period takes it: the two ends
/// together smooth the wave by a kernel of the variance `2 D / f0` seconds squared, shared between
/// them by the length of string on each side of the bow.
///
/// The `1 / f^2` shape is an approximation. Valette and Cuesta's law of a string's loss (as
/// J. Woodhouse, *Euphonics*, 5.4, gives it) has a part that goes with `f` and one near `f^3`
/// besides.
///
/// ```
/// use tutti_dsp_waveguide::{BowedLoss, DecayPoint};
/// use tutti_units::{Hz, Seconds};
///
/// assert_eq!(BowedLoss::default(), BowedLoss::CELLO);
/// let point = DecayPoint { frequency: Hz::new(2_000.0), time: Seconds::new(1.0) };
/// assert_eq!(BowedLoss::new(point).map(BowedLoss::get), Some(point));
/// // Faster than the kernels are sized for.
/// let fast = DecayPoint { frequency: Hz::new(1_000.0), time: Seconds::new(0.1) };
/// assert_eq!(BowedLoss::new(fast), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "DecayPoint", into = "DecayPoint"))]
pub struct BowedLoss(DecayPoint);

impl BowedLoss {
    /// A cello's string: 3.5 s at 1 kHz. H. Mansour, J. Woodhouse and G. P. Scavone, "Enhanced
    /// wave-based modelling of musical strings, part 1" (Acta Acustica united with Acustica 102,
    /// 2016), Table I, give the measured losses of cello strings; stopped, the A string asks for
    /// `D` near 4.6e-8 and the D string for near 7.7e-8. The figure here, `D = 5.0e-8`, is this
    /// crate's choice between them.
    pub const CELLO: Self = Self(DecayPoint {
        frequency: Hz::new(1_000.0),
        time: Seconds::new(3.5),
    });

    /// A violin's string: 0.67 s at 1 kHz. M. Demoucron, "On the control of virtual violins"
    /// (thesis, KTH and Universite Pierre et Marie Curie, 2008), Figure 2.3, plots the measured
    /// decay times of a violin's D string, open and stopped, which ask for `D` near 1.8e-7 and
    /// 3.7e-7. The figure here is near their geometric mean, this crate's choice from one string
    /// read off a plot.
    pub const VIOLIN: Self = Self(DecayPoint {
        frequency: Hz::new(1_000.0),
        time: Seconds::new(0.67),
    });

    /// The loss that takes a partial at `point.frequency` down 60 dB in `point.time`. `None` for a
    /// frequency or a time that is not finite and above zero, and for a loss faster than the
    /// kernels are sized for (`D` above 1e-6 s: 0.17 s at 1 kHz).
    #[must_use]
    pub fn new(point: DecayPoint) -> Option<Self> {
        let loss = Self(point);
        let (f, t) = (point.frequency.get(), point.time.get());
        let within = f > 0.0 && f.is_finite() && t > 0.0 && t.is_finite() && loss.d() <= MOST_D;
        within.then_some(loss)
    }

    /// The point the loss was made from.
    #[must_use]
    pub fn get(self) -> DecayPoint {
        self.0
    }

    /// `D`, in seconds.
    pub(crate) fn d(self) -> f64 {
        let w = TAU * self.0.frequency.get();
        NEPERS / (self.0.time.get() * w * w)
    }
}

impl Default for BowedLoss {
    /// [`BowedLoss::CELLO`].
    fn default() -> Self {
        Self::CELLO
    }
}

impl From<BowedLoss> for DecayPoint {
    fn from(loss: BowedLoss) -> Self {
        loss.get()
    }
}

impl TryFrom<DecayPoint> for BowedLoss {
    type Error = BowedLossError;

    fn try_from(point: DecayPoint) -> Result<Self, BowedLossError> {
        Self::new(point).ok_or(BowedLossError(point))
    }
}

/// A [`DecayPoint`] that is no [`BowedLoss`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BowedLossError(DecayPoint);

impl core::fmt::Display for BowedLossError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "no bowed string loses 60 dB in {} s at {} Hz",
            self.0.time.get(),
            self.0.frequency.get()
        )
    }
}

impl core::error::Error for BowedLossError {}

/// A symmetric kernel of weights that are not negative and sum to 1: a box of an odd number of
/// frames with a fraction of a weight either side of it. It delays by nothing at any frequency.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Kernel<F> {
    /// The frames of the box either side of its centre.
    half: usize,
    /// The weight of a frame of the box.
    core: F,
    /// The weight of the frame past each end of it.
    edge: F,
}

impl<F: Real> Kernel<F> {
    /// The kernel that gives the wave back as it is.
    pub(crate) const IDENTITY: Self = Self {
        half: 0,
        core: F::ONE,
        edge: F::ZERO,
    };

    /// The kernel of the variance `variance` frames squared, for a side of the string of `side`
    /// frames: it reaches at most `side - 1` frames from its centre, so that no frame it reads is
    /// one the bow has yet to act on, and a shorter side takes what variance that reach gives.
    pub(crate) fn new(variance: f64, side: usize) -> Self {
        if side < 2 {
            return Self::IDENTITY;
        }
        // A box of `m` frames has the variance `(m^2 - 1) / 12`.
        let widest = (2 * side - 3) as f64;
        let variance = variance.clamp(0.0, (widest * widest - 1.0) / 12.0);
        let mut m = <f64 as Real>::floor(<f64 as Real>::sqrt(1.0 + 12.0 * variance)) as usize;
        if m.is_multiple_of(2) {
            m -= 1;
        }
        let n = m as f64;
        let next = 0.5 * (n + 1.0);
        // The weight of each frame past the box, beside 1 for each frame in it, that makes up
        // the rest of the variance.
        let edge = (variance * n - n * (n * n - 1.0) / 12.0) / (2.0 * next * next - 2.0 * variance);
        let sum = n + 2.0 * edge;
        Self {
            half: m / 2,
            core: F::from_design(1.0 / sum),
            edge: F::from_design(edge / sum),
        }
    }

    /// The frames from the centre it reads.
    pub(crate) fn reach(&self) -> usize {
        self.half + 1
    }

    /// The kernel centred `centre` frames back in `line`; `centre` is at least
    /// [`reach`](Self::reach) but for the identity.
    #[inline]
    pub(crate) fn read(&self, line: &DelayLine<F>, centre: usize) -> F {
        if self.edge == F::ZERO && self.half == 0 {
            return line.read_whole(Samples::new(centre));
        }
        let mut sum = F::ZERO;
        for at in centre - self.half..=centre + self.half {
            sum += line.read_whole(Samples::new(at));
        }
        let past = line.read_whole(Samples::new(centre - self.half - 1))
            + line.read_whole(Samples::new(centre + self.half + 1));
        self.core * sum + self.edge * past
    }
}

/// The largest reach of the kernels of a string whose rails are `rail` frames, at `rate` frames a
/// second and a lowest pitch of `lowest` Hz: the room its lines have past a rail.
pub(crate) fn most_reach(rail: usize, rate: f64, lowest: f64) -> usize {
    let variance = 2.0 * MOST_D * rate * rate / lowest;
    let m = <f64 as Real>::ceil(<f64 as Real>::sqrt(1.0 + 12.0 * variance)) as usize;
    (m / 2 + 2).min(rail)
}

#[cfg(test)]
mod tests;
