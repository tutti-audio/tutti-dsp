use core::f64::consts::TAU;

use tutti_units::{Hz, Real, Seconds};

use crate::string_loss::DecayPoint;

/// How long a [`StruckString`](crate::StruckString)'s strings ring: what their loss filters are
/// designed to ([`StringLoss::Fitted`](crate::StringLoss::Fitted)).
///
/// # A piano's figures
///
/// [`Piano`](Self::Piano), the default, takes the times of a piano at the note's pitch `f0`.
///
/// **At the fundamental**, the T60 H.-M. Lehtonen, H. Penttinen, J. Rauhala and V. Valimaki
/// measured on a Yamaha concert grand without the sustain pedal ("Analysis and modeling of piano
/// sustain-pedal effects", JASA 122, 2007, Table III): 9.3 s at C2, 10.0 at C3, 10.3 at C4, 14.2 at
/// D5 and 9.0 at C6, taken in a straight line in the key between them and as 9.3 s under C2. The
/// table ends at C6, and a treble string's loss goes on rising, so above C6 the time is 9.0 s times
/// `b1(C6) / b1(f0)`, `b1 = 4.4e-3 f0 - 4e-2` the fit of a grand's frequency-independent loss by
/// J. Bensa, S. Bilbao, R. Kronland-Martinet and J. O. Smith ("The simulation of piano string
/// vibration", JASA 114, 2003, eq. 37a).
///
/// **At `max(4 kHz, 2 f0)`**, the rate of the fundamental plus `b3 (w^2 - w0^2)`: the loss that
/// rises with frequency. Bensa et al. give a mode of wave number `beta` the rate `b1 + b2 beta^2`
/// (equation 8); with `beta = w / c`, the stiffness's part of the wave number left out, that is
/// `b3 = b2 / c^2`. `b2` and the wave speed `c` are those of the strings C2, C4 and C7 in their
/// Table I (`b3` = 2.9e-9, 2.5e-9 and 1.2e-8 s), its logarithm taken in a straight line in the key
/// and flat outside C2 to C7.
///
/// ```
/// use tutti_dsp_waveguide::StringDecay;
/// use tutti_units::Hz;
///
/// let StringDecay::Times { fundamental, high } = StringDecay::piano_at(Hz::new(261.63)) else {
///     unreachable!()
/// };
/// assert!((fundamental.get() - 10.3).abs() < 1e-3);
/// assert_eq!(high.frequency, Hz::new(4_000.0));
/// assert!(high.time < fundamental);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StringDecay {
    /// A piano's times at the note's pitch: [`piano_at`](Self::piano_at) it.
    #[default]
    Piano,
    /// The times given.
    Times {
        /// The T60 at the fundamental.
        fundamental: Seconds,
        /// The T60 at a higher frequency.
        high: DecayPoint,
    },
    /// The strings lose nothing of their own; the bridge takes what it takes.
    Unbounded,
}

/// The keys of Lehtonen's Table III, their pitches in equal temperament from A4 at 440 Hz, and
/// the T60 of each fundamental.
const MEASURED: [(f64, f64); 5] = [
    (65.406, 9.3),
    (130.813, 10.0),
    (261.626, 10.3),
    (587.330, 14.2),
    (1_046.502, 9.0),
];

/// The strings of Bensa et al.'s Table I: pitch, `b2` in m^2/s and wave speed in m/s.
const STRINGS: [(f64, f64, f64); 3] = [
    (65.406, 7.5e-5, 160.9),
    (261.626, 2.7e-4, 329.6),
    (2_093.005, 2.1e-3, 418.6),
];

/// The frequency of the second time, unless twice the fundamental is higher.
const HIGH: f64 = 4_000.0;

/// The value at `f` of the line in `log f` through the points around it, the end's value outside.
fn over_keys(points: &[(f64, f64)], f: f64) -> f64 {
    let at = points.partition_point(|p| p.0 < f);
    if at == 0 {
        points[0].1
    } else if at == points.len() {
        points[at - 1].1
    } else {
        let ((f0, v0), (f1, v1)) = (points[at - 1], points[at]);
        v0 + (v1 - v0) * <f64 as Real>::ln(f / f0) / <f64 as Real>::ln(f1 / f0)
    }
}

/// `b1` of Bensa et al.'s eq. 37a.
fn frequency_independent_loss(f: f64) -> f64 {
    4.4e-3 * f - 4e-2
}

impl StringDecay {
    /// The times of a piano's note at `frequency`, as [`Times`](Self::Times): what
    /// [`Piano`](Self::Piano) takes there. A frequency that is not finite and above zero reads as
    /// the lowest measured key's.
    #[must_use]
    pub fn piano_at(frequency: Hz) -> Self {
        let f = frequency.get();
        let f = if f.is_finite() && f > 0.0 {
            f
        } else {
            MEASURED[0].0
        };
        let (top, time) = MEASURED[MEASURED.len() - 1];
        let t60 = if f > top {
            time * frequency_independent_loss(top) / frequency_independent_loss(f)
        } else {
            over_keys(&MEASURED, f)
        };
        let ln_b3 = STRINGS.map(|(f, b2, c)| (f, <f64 as Real>::ln(b2 / (c * c))));
        let b3 = <f64 as Real>::exp(over_keys(&ln_b3, f));
        let high = HIGH.max(2.0 * f);
        // `ln 1000`, the nepers of 60 dB.
        let nepers = 3.0 * core::f64::consts::LN_10;
        let rate = nepers / t60 + b3 * TAU * TAU * (high * high - f * f);
        Self::Times {
            fundamental: Seconds::new(t60),
            high: DecayPoint {
                frequency: Hz::new(high),
                time: Seconds::new(nepers / rate),
            },
        }
    }
}

#[cfg(test)]
mod tests;
