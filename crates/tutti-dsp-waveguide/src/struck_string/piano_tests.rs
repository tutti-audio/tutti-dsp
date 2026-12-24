//! The struck strings against measured pianos (`tutti_dsp_acoustics::reference`, which gives each
//! figure's source): C2, C4 and C6 with the crate's default loss, detuning and bridge.

use tutti_dsp_acoustics::reference::{self, CONTACT_READING, CONTACT_TIMES};
use tutti_dsp_acoustics::{Partial, contact_time, inharmonicity, partials, spectral_centroid};

use super::*;
use crate::hammer::tests::force;
use crate::hammer::{FeltExponent, FeltStiffness, HammerMass};

/// One key of a piano: its pitch, strings and hammer. The hammer and impedance of C4 are the
/// crate's defaults; those of C2 and C6 are of the sizes a grand has there. `B` of C4 and C6 is
/// the measured treble bridge's, that of C2 a bass string's.
struct Key {
    frequency: f64,
    b: f64,
    strings: StringCount,
    impedance: f64,
    mass: f64,
    stiffness: f64,
    exponent: f64,
}

fn key(midi: u8) -> Key {
    let (frequency, strings, impedance, mass, stiffness, exponent) = match midi {
        36 => (65.406, StringCount::Two, 3.7, 9.8e-3, 8e8, 2.3),
        60 => (261.626, StringCount::Three, 2.06, 8.9e-3, 1.35e10, 2.5),
        _ => (1_046.502, StringCount::Three, 1.7, 7.4e-3, 5e11, 2.8),
    };
    Key {
        frequency,
        b: reference::treble_inharmonicity(midi).unwrap_or(1e-4),
        strings,
        impedance,
        mass,
        stiffness,
        exponent,
    }
}

const KEYS: [u8; 3] = [36, 60, 84];

/// `seconds` of a blow of `speed` m/s on `key`: the force on the bridge and the hammer's.
fn play(key: &Key, speed: f64, seconds: f64) -> (Vec<f64>, Vec<f64>) {
    let highest = HighestPitch::new(Hz::new(key.frequency * 1.2)).unwrap();
    let mut s = StruckString::<f64>::new(
        LowestPitch::DEFAULT,
        highest,
        key.strings,
        SampleRate::HZ_48000,
    );
    s.retarget(&StruckControls {
        frequency: Hz::new(key.frequency),
        inharmonicity: Inharmonicity::new(key.b).unwrap(),
        impedance: StringImpedance::new(key.impedance).unwrap(),
        ..StruckControls::DEFAULT
    });
    let mut hammer = HammerControls::DEFAULT;
    hammer.mass = HammerMass::new(key.mass).unwrap();
    hammer.felt.stiffness = FeltStiffness::new(key.stiffness).unwrap();
    hammer.felt.exponent = FeltExponent::new(key.exponent).unwrap();
    s.strike(&hammer, StrikeSpeed::new(speed).unwrap());
    let frames = (seconds * 48_000.0) as usize;
    let mut on_hammer = Vec::with_capacity(frames);
    let out = (0..frames)
        .map(|_| {
            let y = s.tick();
            on_hammer.push(force(&s.hammer));
            y
        })
        .collect();
    (out, on_hammer)
}

fn found(y: &[f64], key: &Key, count: usize) -> Vec<Partial> {
    partials(y, SampleRate::HZ_48000, Hz::new(key.frequency), count)
}

/// The speeds of piano, mezzo forte and fortissimo, m/s (the scale of A&J, Fig. 6).
const BLOWS: [f64; 3] = [1.3, 3.0, 8.0];

/// The frequencies of a note show the `B` it was given: the stiff string's law fitted to them is
/// within 5 cents of the configured one at a high partial, about the finest difference of pitch
/// the ear hears under 4 kHz (B. C. J. Moore, "Frequency difference limens for short-duration
/// tones", JASA 54, 1973). The partial is the sixteenth at C2, the eighth at C4 (the last the
/// dispersion is fitted to) and the third at C6 (the last under 4 kHz).
#[test]
fn the_partials_of_a_note_show_its_stiffness() {
    for (midi, last) in [(36, 16), (60, 8), (84, 3)] {
        let k = key(midi);
        let (y, _) = play(&k, BLOWS[1], 1.5);
        let p = found(&y, &k, last);
        assert!(p.len() + 2 >= last, "{midi}: {} partials", p.len());
        let fit = inharmonicity(&p).unwrap();
        let n2 = (last * last) as f64;
        let cents = 600.0 * ((1.0 + fit.b * n2) / (1.0 + k.b * n2)).log2();
        assert!(cents.abs() < 5.0, "{midi}: {fit:?}, {cents:.1} cents");
    }
}

/// The hammer leaves sooner the harder the blow, and at each key and blow its contact is within
/// what A. Askenfelt and E. Jansson measured from fortissimo to pianissimo (Fig. 7), at C4 down
/// to the fortissimo of their Fig. 6, which is shorter than Fig. 7's.
#[test]
fn a_hammers_contact_falls_with_its_speed_within_the_measured_range() {
    for midi in KEYS {
        let k = key(midi);
        let range = CONTACT_TIMES.iter().find(|c| c.key == midi).unwrap();
        let (_, fig_6) = reference::CONTACT_AT_C4[10];
        let least = if midi == 60 {
            range.fortissimo.min(fig_6)
        } else {
            range.fortissimo
        };
        let mut last = f64::INFINITY;
        for v in BLOWS {
            let (_, hammer) = play(&k, v, 0.02);
            let ms = 1e3 * contact_time(&hammer, SampleRate::HZ_48000).unwrap().get();
            assert!(
                ms > least - CONTACT_READING && ms < range.pianissimo + CONTACT_READING,
                "{midi} at {v} m/s: {ms} ms"
            );
            assert!(ms < last, "{midi} at {v} m/s: {ms} ms after {last}");
            last = ms;
        }
    }
}

/// The centroid of the partials rises with the hammer's speed (A&J; D. E. Hall, "The hammer and
/// the string"), by a percent a step at the least.
#[test]
fn a_harder_blow_raises_the_centroid_at_every_key() {
    for midi in KEYS {
        let k = key(midi);
        let mut last = 0.0;
        for v in BLOWS {
            let (y, _) = play(&k, v, 0.6);
            let centroid = spectral_centroid(&found(&y, &k, 24)).unwrap().get();
            assert!(
                centroid > 1.01 * last,
                "{midi} at {v} m/s: {centroid} Hz after {last}"
            );
            last = centroid;
        }
    }
}

/// One string's partials die the sooner the higher they are, and by what its loss asks: the
/// bridge takes the same of each a second, and the one-pole low-pass, whose T60 is `decay` at
/// 0 Hz and `high_decay` at 4 kHz, adds a rate that goes as `sin^2(pi f / fs)` for a pole as
/// small as these. The highest partial here dies faster than the first by that, within a factor
/// of two: the rails' fractional delay and dispersion lose a little of their own. This is one
/// string alone; strings side by side also decouple on their bridge partial by partial, which
/// this does not check.
#[test]
fn a_strings_higher_partials_die_sooner() {
    let c = StruckControls::DEFAULT;
    let (low, high) = (c.decay.unwrap().get(), c.high_decay.unwrap().get());
    let shape = |f: f64| (core::f64::consts::PI * f / 48_000.0).sin().powi(2);
    for (midi, count) in [(36, 10), (60, 8), (84, 4)] {
        let k = Key {
            strings: StringCount::One,
            ..key(midi)
        };
        let (y, _) = play(&k, BLOWS[1], 3.0);
        let p = found(&y, &k, count);
        assert!(p.len() + 1 >= count, "{midi}: {} partials", p.len());
        let rates: Vec<f64> = p
            .iter()
            .map(|p| 60.0 / p.t60_over(Seconds::new(3.0)).unwrap().get())
            .collect();
        assert!(rates.is_sorted_by(|a, b| a < b), "{midi}: {rates:?}");
        let ends = [&p[0], &p[p.len() - 1]].map(|p| shape(p.frequency.get()));
        let law = 60.0 * (1.0 / high - 1.0 / low) * (ends[1] - ends[0]) / shape(4_000.0);
        let more = rates[rates.len() - 1] - rates[0];
        assert!(
            more > 0.5 * law && more < 2.0 * law,
            "{midi}: {more} dB/s more, of {law}: {rates:?}"
        );
    }
}
