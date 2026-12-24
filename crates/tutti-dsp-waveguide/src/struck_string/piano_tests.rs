//! The struck strings against measured pianos (`tutti_dsp_acoustics::reference`, which gives each
//! figure's source): C2, C4 and C6 with the crate's default decay, detuning and bridge, but where a test
//! says otherwise.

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
    play_on(key, Bridge::Piano, speed, seconds)
}

/// As [`play`], on `bridge`.
fn play_on(key: &Key, bridge: Bridge, speed: f64, seconds: f64) -> (Vec<f64>, Vec<f64>) {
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
        bridge,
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

/// `b2 / c^2` of the strings C2, C4 and C7 of J. Bensa et al., "The simulation of piano string
/// vibration", JASA 114, 2003, Table I, in s: the law `rate = c1 + b3 w^2` of the loss a second.
fn b3(f: f64) -> f64 {
    let at = |b2: f64, c: f64| (b2 / (c * c)).ln();
    let (c2, c4, c7) = (at(7.5e-5, 160.9), at(2.7e-4, 329.6), at(2.1e-3, 418.6));
    let (f2, f4, f7) = (65.406_f64, 261.626_f64, 2_093.005_f64);
    let between = |a: f64, b: f64, fa: f64, fb: f64| a + (b - a) * (f / fa).ln() / (fb / fa).ln();
    if f <= f4 {
        between(c2, c4, f2, f4).exp()
    } else {
        between(c4, c7, f4, f7).exp()
    }
}

/// One string's fundamental on a rigid bridge, read as Lehtonen et al. read it, falls 60 dB in its
/// own time ([`StringDecay::piano_at`]), and its partials the sooner the higher they are, by the
/// stiff string's loss: their rate is the fundamental's plus `b3 (w^2 - w0^2)` (Bensa et al.).
#[test]
fn a_strings_partials_die_by_their_own_times() {
    let rigid = Bridge::Admittance(BridgeAdmittance::new(0.0).unwrap());
    for (midi, count) in [(36, 10), (60, 8), (84, 4)] {
        let k = Key {
            strings: StringCount::One,
            ..key(midi)
        };
        let (y, _) = play_on(&k, rigid, BLOWS[1], 6.5);
        let StringDecay::Times {
            fundamental: own, ..
        } = StringDecay::piano_at(Hz::new(k.frequency))
        else {
            unreachable!("a piano's decay is times");
        };
        let own = own.get();
        let fundamental = &found(&y, &k, 1)[0];
        let got = fundamental.t60_over(Seconds::new(6.0)).unwrap().get();
        assert!(
            (got / own - 1.0).abs() < 0.01,
            "{midi}: {got} s against {own}"
        );

        let p = found(&y[..144_000], &k, count);
        assert!(p.len() + 1 >= count, "{midi}: {} partials", p.len());
        let square = |f: f64| (core::f64::consts::TAU * f).powi(2);
        let first = square(p[0].frequency.get());
        let mut last = 0.0;
        for partial in &p {
            let rate = 60.0 / partial.t60_over(Seconds::new(3.0)).unwrap().get();
            let f = partial.frequency.get();
            let more = 20.0 * core::f64::consts::E.log10() * b3(k.frequency) * (square(f) - first);
            let law = 60.0 / own + more;
            assert!(
                (rate / law - 1.0).abs() < 0.03,
                "{midi} partial {}: {rate} dB/s against {law}",
                partial.number
            );
            assert!(
                rate > last,
                "{midi} partial {}: {rate} dB/s",
                partial.number
            );
            last = rate;
        }
    }
}
