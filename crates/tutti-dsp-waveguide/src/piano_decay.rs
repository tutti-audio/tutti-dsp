use core::f64::consts::TAU;

use tutti_units::{Hz, Real, Seconds};

use crate::string_loss::DecayPoint;

/// How long a [`StruckString`](crate::StruckString)'s strings ring of themselves: what their loss
/// filters are designed to ([`StringLoss::Fitted`](crate::StringLoss::Fitted)). What the bridge
/// takes of their vertical motion ([`Bridge`](crate::Bridge)) comes beside it, so what the strings
/// of a note do together there dies sooner than this, and what they do against each other, and
/// their horizontal motion, dies by it.
///
/// # A piano's figures
///
/// [`Piano`](Self::Piano), the default, takes the times of a piano at the note's pitch `f0`.
///
/// **At the fundamental**, the rate of the *aftersound*, the second and slower stage of a unison's
/// decay, in which the strings move against each other and hardly move the bridge (G. Weinreich,
/// "The coupled motion of piano strings", in *Five Lectures on the Acoustics of the Piano*, 1990).
/// The rates are those of a Steinway model B in the University of Iowa Musical Instrument Samples,
/// read from the fundamental at mf and ff: 1.27 dB/s at C2, 2.05 at C4 and 6.1 at C6 (ff). The
/// rate lies on a straight line in the key between them and is C2's under C2. A treble string's
/// loss goes on rising, so above C6 the rate is C6's times `b1(f0) / b1(C6)`,
/// `b1 = 4.4e-3 f0 - 4e-2` the fit of a grand's frequency-independent loss by J. Bensa, S. Bilbao,
/// R. Kronland-Martinet and J. O. Smith ("The simulation of piano string vibration", JASA 114,
/// 2003, eq. 37a).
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
/// let StringDecay::Times { fundamental, high } = StringDecay::piano_at(Hz::new(261.626)) else {
///     unreachable!()
/// };
/// assert!((fundamental.get() - 60.0 / 2.05).abs() < 1e-3);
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

/// One measured key of a piano: its pitch, the rates of the two stages of its fundamental's decay
/// in dB/s, its strings, and the wave impedance of one of them in kg/s.
struct Measured {
    frequency: f64,
    prompt: f64,
    aftersound: f64,
    strings: f64,
    impedance: f64,
}

/// C2, C4 and C6 of the Iowa Steinway, equal temperament from A4 at 440 Hz. The strings and
/// impedances are those of a grand at these keys.
const MEASURED: [Measured; 3] = [
    Measured {
        frequency: 65.406,
        prompt: 3.1,
        aftersound: 1.27,
        strings: 2.0,
        impedance: 3.7,
    },
    Measured {
        frequency: 261.626,
        prompt: 29.75,
        aftersound: 2.05,
        strings: 3.0,
        impedance: 2.06,
    },
    Measured {
        frequency: 1_046.502,
        prompt: 18.3,
        aftersound: 6.1,
        strings: 3.0,
        impedance: 1.7,
    },
];

/// The decibels of a neper, `20 log10 e`.
const DB_PER_NEPER: f64 = 20.0 * core::f64::consts::LOG10_E;

/// The real part of the bridge's admittance at `f`, s/kg, from the measured keys.
///
/// A string of impedance `Z` on a bridge of admittance `Y` loses `2 f0 Z Re Y` nepers a second at
/// its fundamental (J. Woodhouse, "A necessary condition for double-decay envelopes in stringed
/// instruments", JASA 150, 2021, eq. 1), and `n` strings that move together `n` times that. So the
/// prompt rate over the aftersound's gives `Re Y` at each key; its logarithm lies on a straight
/// line in the key between them and is flat outside.
pub(crate) fn admittance(f: f64) -> f64 {
    let points = MEASURED.map(|key| {
        let bridge = (key.prompt - key.aftersound) / DB_PER_NEPER / key.strings;
        let y = bridge / (2.0 * key.frequency * key.impedance);
        (key.frequency, <f64 as Real>::ln(y))
    });
    <f64 as Real>::exp(over_keys(&points, readable(f)))
}

/// `f`, or the lowest measured key's where it is not finite and above zero.
fn readable(f: f64) -> f64 {
    if f.is_finite() && f > 0.0 {
        f
    } else {
        MEASURED[0].frequency
    }
}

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
        let f = readable(frequency.get());
        let rates = MEASURED.map(|key| (key.frequency, key.aftersound));
        let (top, rate) = rates[rates.len() - 1];
        let rate = if f > top {
            rate * frequency_independent_loss(f) / frequency_independent_loss(top)
        } else {
            over_keys(&rates, f)
        };
        let t60 = 60.0 / rate;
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
