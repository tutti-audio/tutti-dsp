use core::f64::consts::PI;

use tutti_units::Real;

/// The strings of a guitar whose measured losses [`StringLoss::Guitar`](crate::StringLoss::Guitar)
/// takes.
///
/// Both sets are those of J. Woodhouse, E. K. Y. Manuel, L. A. Smith, A. J. C. Wheble and C. Fritz,
/// "Perceptual thresholds for acoustical guitar models", Acta Acustica united with Acustica 98
/// (2012), Table I, each a fit by hand to the measured decays of the six open strings, 82.4 to
/// 329.6 Hz, of one guitar. The nylon figures are also those of Table I (as corrected) of
/// J. Woodhouse, "Plucked guitar transients: comparison of measurements and synthesis", the same
/// journal, 90 (2004).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GuitarStrings {
    /// The nylon strings of a classical guitar: D'Addario Pro Arté "Composites, hard tension",
    /// three plain and three wound.
    #[default]
    Nylon,
    /// The strings of a steel-strung guitar, new: Martin "80/20 bronze".
    Bronze,
}

/// One open string of Table I.
#[derive(Clone, Copy, Debug)]
struct Open {
    /// The pitch `f_s`, Hz.
    frequency: f64,
    /// The inharmonicity `B = EI pi^2 / (T L^2)`, dimensionless.
    inharmonicity: f64,
    /// `eta_F`, the loss factor's part that goes with no frequency, dimensionless.
    steady: f64,
    /// `eta_B`, the loss factor of the bending stiffness, dimensionless.
    bending: f64,
    /// `eta_A`, the air's part, 1/s: `eta_A / omega` of the loss factor.
    air: f64,
}

const fn open(frequency: f64, inharmonicity: f64, steady: f64, bending: f64, air: f64) -> Open {
    Open {
        frequency,
        inharmonicity,
        steady,
        bending,
        air,
    }
}

/// Table I, row (a), from the low E to the high one.
const NYLON: [Open; 6] = [
    open(82.4, 19e-6, 2e-5, 2.0e-2, 1.2),
    open(110.0, 13e-6, 7e-5, 2.5e-2, 0.9),
    open(146.8, 17e-6, 5e-5, 2.0e-2, 1.2),
    open(196.0, 124e-6, 14e-5, 2.0e-2, 1.7),
    open(246.9, 70e-6, 40e-5, 2.0e-2, 1.2),
    open(329.6, 43e-6, 40e-5, 2.4e-2, 1.5),
];

/// Table I, rows (b), from the low E to the high one.
const BRONZE: [Open; 6] = [
    open(82.4, 106e-6, 5e-5, 0.3e-2, 1.7),
    open(110.0, 45e-6, 11e-5, 0.4e-2, 1.2),
    open(146.8, 32e-6, 9e-5, 1.1e-2, 1.3),
    open(196.0, 30e-6, 11e-5, 1.8e-2, 1.2),
    open(246.9, 58e-6, 6e-5, 1.1e-2, 1.0),
    open(329.6, 21e-6, 7e-5, 0.7e-2, 2.5),
];

impl GuitarStrings {
    /// The rate at which a partial at `f` Hz of the note at `note` Hz dies, in nepers a second.
    ///
    /// Valette's loss factor as the tables' paper gives it (equation 4),
    /// `eta = (T (eta_F + eta_A / omega) + EI eta_B k^2) / (T + EI k^2)` at the wave number `k`,
    /// and the rate `omega eta / 2`. With `EI k^2 / T = B (f / f_s)^2` for a string of open pitch
    /// `f_s`, stopped or not, since stopping it changes neither `T` nor `EI`: the loss is the
    /// string's, a function of the frequency and not of the note.
    ///
    /// The note takes its string's figures from its pitch: at an open string's pitch that string's,
    /// between two open strings their `eta_F`, `eta_B`, `eta_A` and `B / f_s^2` each on a straight
    /// line in `log note`, and under the low E or over the high E those of that string.
    pub(crate) fn decay_rate(self, note: f64, f: f64) -> f64 {
        let strings = match self {
            Self::Nylon => &NYLON,
            Self::Bronze => &BRONZE,
        };
        let above = strings.partition_point(|s| s.frequency < note);
        let low = strings[above.saturating_sub(1).min(strings.len() - 1)];
        let high = strings[above.min(strings.len() - 1)];
        let t = if low.frequency < high.frequency {
            <f64 as Real>::ln(note / low.frequency)
                / <f64 as Real>::ln(high.frequency / low.frequency)
        } else {
            0.0
        };
        let between = |a: f64, b: f64| a + (b - a) * t;
        let bend = |s: Open| s.inharmonicity / (s.frequency * s.frequency);
        let steady = between(low.steady, high.steady);
        let bending = between(low.bending, high.bending);
        let air = between(low.air, high.air);
        // `B (f / f_s)^2`.
        let stiff = between(bend(low), bend(high)) * f * f;
        PI * f * (steady + bending * stiff) / (1.0 + stiff) + 0.5 * air / (1.0 + stiff)
    }
}

#[cfg(test)]
mod tests;
