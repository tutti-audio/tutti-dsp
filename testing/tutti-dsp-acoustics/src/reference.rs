//! Measured figures of pianos, numbers only, each with its source. A figure read off a graph says
//! so and gives how well it can be read. Keys are MIDI note numbers: 36 is C2, 60 middle C (C4),
//! 84 C6.
//!
//! Sources:
//!
//! - **A&J**: A. Askenfelt and E. Jansson, "From touch to string vibrations", in *Five Lectures on
//!   the Acoustics of the Piano*, Royal Swedish Academy of Music, 1990 (after their JASA 88, 1990,
//!   "From touch to string vibrations. I").
//! - **Lehtonen**: H.-M. Lehtonen, H. Penttinen, J. Rauhala and V. Valimaki, "Analysis and
//!   modeling of piano sustain-pedal effects", JASA 122, 2007, Tables II and III: a Yamaha
//!   concert grand.
//! - **Iowa**: the University of Iowa Musical Instrument Samples of a Steinway model B, a grand,
//!   recorded in a room with a Neumann KM84: C2, C4 and C6 at pp, mf and ff. The figures are read
//!   from them by this crate: the louder channel, the first six seconds from the onset.
//! - **Rigaud**: F. Rigaud, *Models of music signals informed by physics*, PhD thesis, Télécom
//!   ParisTech, 2013 (HAL tel-01078150), chapter 4: the model of F. Rigaud, B. David and
//!   L. Daudet, JASA 133, 2013, which was not read. Its six pianos are four grands (of the Iowa
//!   and RWC databases), an upright (MAPS ENSTDkCl) and a synthesizer of a sampled grand (MAPS
//!   SptkBGCl) (section 4.4).
//! - **Weinreich**: G. Weinreich, "The coupled motion of piano strings", in *Five Lectures*, 1990
//!   (after his "Coupled piano strings", JASA 62, 1977).
//!
//! The decay figures are all of grands. The one figure here that takes in an upright is
//! [`treble_inharmonicity`]. The sources of the contact times and of Weinreich's two stages do not
//! name the instrument.
//!
//! Not here, because no figure of them was found in a source that could be read: a table of `B`
//! for the bass bridge's strings (H. A. Conklin, JASA 100, 1996) and the felt's largest force
//! against the hammer's speed.

/// The hammer's contact with the string at one key, in ms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactRange {
    /// The key.
    pub key: u8,
    /// At fortissimo.
    pub fortissimo: f64,
    /// At mezzo forte.
    pub mezzo_forte: f64,
    /// At pianissimo.
    pub pianissimo: f64,
}

const fn contact(key: u8, fortissimo: f64, mezzo_forte: f64, pianissimo: f64) -> ContactRange {
    ContactRange {
        key,
        fortissimo,
        mezzo_forte,
        pianissimo,
    }
}

/// The contact times of C1 to C8 (A&J, "String contact duration and dynamic level", Fig. 7),
/// read off the figure to about [`CONTACT_READING`].
pub const CONTACT_TIMES: [ContactRange; 8] = [
    contact(24, 2.3, 3.7, 4.6),
    contact(36, 2.8, 3.0, 4.0),
    contact(48, 2.5, 2.8, 4.0),
    contact(60, 2.0, 2.15, 2.8),
    contact(72, 1.2, 1.4, 2.3),
    contact(84, 0.8, 1.1, 2.5),
    contact(96, 0.5, 0.6, 0.9),
    contact(108, 0.4, 0.5, 1.2),
];

/// How well a contact time is read off A&J's figures, in ms.
pub const CONTACT_READING: f64 = 0.1;

/// The contact times of one C4 against the hammer's speed, as (m/s, ms) (A&J, Fig. 6), read off
/// the figure to about 0.3 m/s and [`CONTACT_READING`].
pub const CONTACT_AT_C4: [(f64, f64); 12] = [
    (0.15, 4.0),
    (0.65, 3.0),
    (0.85, 2.8),
    (1.3, 2.5),
    (2.1, 2.3),
    (3.2, 2.2),
    (3.9, 2.15),
    (5.0, 2.0),
    (6.7, 1.9),
    (7.5, 1.8),
    (8.1, 1.7),
    (9.3, 1.65),
];

/// A decay time of one key, in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecayTime {
    /// The key.
    pub key: u8,
    /// The time.
    pub seconds: f64,
}

const fn time(key: u8, seconds: f64) -> DecayTime {
    DecayTime { key, seconds }
}

/// The T60 of the fundamental without the sustain pedal (Lehtonen, Table III): a straight line
/// fitted to the first six seconds of its level.
pub const T60_FUNDAMENTAL_GRAND: [DecayTime; 5] = [
    time(36, 9.3),
    time(48, 10.0),
    time(60, 10.3),
    time(74, 14.2),
    time(84, 9.0),
];

/// The T60 of the whole note without the sustain pedal (Lehtonen, Table II).
pub const T60_NOTE_GRAND: [DecayTime; 5] = [
    time(36, 20.3),
    time(48, 12.5),
    time(60, 9.5),
    time(74, 14.7),
    time(84, 12.0),
];

/// The least and the most of a figure over the blows it can be read at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spread {
    /// The least.
    pub least: f64,
    /// The most.
    pub most: f64,
}

const fn spread(least: f64, most: f64) -> Spread {
    Spread { least, most }
}

/// The decay of one key of a grand (Iowa). A blow whose recording reads no figure, for its noise,
/// is left out of that figure's [`Spread`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrandDecay {
    /// The key.
    pub key: u8,
    /// `T20` of the whole note ([`t20`](fn@crate::t20)), in seconds.
    pub t20: Spread,
    /// The T60 of the fundamental over six seconds ([`Partial::t60_over`](crate::Partial::t60_over)),
    /// in seconds.
    pub t60: Spread,
    /// The rate of the fundamental before its knee, the prompt sound, in dB/s.
    pub prompt: Spread,
    /// Where the fundamental's two lines meet, in seconds.
    pub knee: Spread,
    /// The rate after the knee, the aftersound, in dB/s.
    pub aftersound: Spread,
}

/// C2, C4 and C6 (Iowa). C6 shows two stages at ff alone.
pub const DECAY_GRAND: [GrandDecay; 3] = [
    GrandDecay {
        key: 36,
        t20: spread(4.47, 4.67),
        t60: spread(27.5, 32.55),
        prompt: spread(1.84, 3.15),
        knee: spread(2.95, 3.0),
        aftersound: spread(1.17, 1.37),
    },
    GrandDecay {
        key: 60,
        t20: spread(0.77, 1.10),
        t60: spread(11.29, 14.71),
        prompt: spread(28.61, 30.86),
        knee: spread(1.20, 1.29),
        aftersound: spread(1.63, 2.48),
    },
    GrandDecay {
        key: 84,
        t20: spread(0.22, 0.73),
        t60: spread(7.83, 8.36),
        prompt: spread(7.17, 18.26),
        knee: spread(1.37, 1.37),
        aftersound: spread(6.08, 6.08),
    },
];

/// The two stages of the fundamental of one string of E flat 4 (311 Hz), its two others damped,
/// in dB/s (Weinreich, "Vertical and horizontal motion", Fig. 1): the prompt sound, and the most
/// the aftersound falls ("less than one-quarter that rate").
pub const WEINREICH_PROMPT_DB_PER_SECOND: f64 = 8.0;

/// See [`WEINREICH_PROMPT_DB_PER_SECOND`].
pub const WEINREICH_AFTERSOUND_DB_PER_SECOND: f64 = 2.0;

/// `B` of the strings of the treble bridge at `key`, from C4 (60) to C8 (108): `exp(s key + y)`
/// with `s = 9.26e-2` and `y = -13.64`, fitted to six pianos (Rigaud, equations 4.3 and 4.4 and
/// section 4.3). `None`
/// outside that range: the bass bridge's `B` differs from piano to piano.
#[must_use]
pub fn treble_inharmonicity(key: u8) -> Option<f64> {
    (60..=108)
        .contains(&key)
        .then(|| (9.26e-2 * f64::from(key) - 13.64).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The figures say what their sources say of them: the contact is shorter the harder the
    /// blow and the higher the key from C2 up, and the treble's `B` doubles about every seven and
    /// a half keys.
    #[test]
    fn the_tables_show_their_sources_trends() {
        for d in DECAY_GRAND {
            for s in [d.t20, d.t60, d.prompt, d.knee, d.aftersound] {
                assert!(s.least > 0.0 && s.least <= s.most, "{d:?}");
            }
            // The prompt sound falls faster than the aftersound.
            assert!(d.prompt.least > d.aftersound.most, "{d:?}");
        }
        for c in CONTACT_TIMES {
            assert!(c.fortissimo <= c.mezzo_forte && c.mezzo_forte <= c.pianissimo);
        }
        for pair in CONTACT_TIMES[1..].windows(2) {
            assert!(pair[1].mezzo_forte <= pair[0].mezzo_forte);
        }
        for pair in CONTACT_AT_C4.windows(2) {
            assert!(pair[1].0 > pair[0].0 && pair[1].1 < pair[0].1);
        }
        let ratio = treble_inharmonicity(84).unwrap() / treble_inharmonicity(60).unwrap();
        assert!((ratio - (9.26e-2f64 * 24.0).exp()).abs() < 1e-9);
        assert_eq!(treble_inharmonicity(36), None);
    }
}
