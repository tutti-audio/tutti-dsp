use tutti_dsp_acoustics::reference::T60_FUNDAMENTAL_GRAND;
use tutti_units::{Hz, Seconds};

use super::*;

fn times(f: f64) -> (f64, f64, f64) {
    match StringDecay::piano_at(Hz::new(f)) {
        StringDecay::Times { fundamental, high } => {
            (fundamental.get(), high.frequency.get(), high.time.get())
        }
        other => panic!("{other:?}"),
    }
}

/// The pitch of MIDI note `key` in equal temperament from A4 at 440 Hz.
fn pitch(key: u8) -> f64 {
    440.0 * 2f64.powf((f64::from(key) - 69.0) / 12.0)
}

/// At the measured keys the fundamental's time is Lehtonen's; between two it lies on the line in
/// the key; under C2 it is C2's, and over C6 it falls as Bensa's `b1 = 4.4e-3 f0 - 4e-2` rises.
#[test]
fn the_fundamentals_time_is_the_measured_one() {
    for t in T60_FUNDAMENTAL_GRAND {
        let got = times(pitch(t.key)).0;
        assert!((got - t.seconds).abs() < 1e-3, "{}: {got}", t.key);
    }
    // F#4 is six of the fourteen semitones from C4 to D5.
    let got = times(pitch(66)).0;
    assert!((got - (10.3 + 3.9 * 6.0 / 14.0)).abs() < 1e-3, "{got}");
    assert!((times(pitch(24)).0 - 9.3).abs() < 1e-12);
    let b1 = |f: f64| 4.4e-3 * f - 4e-2;
    let got = times(pitch(96)).0;
    let want = 9.0 * b1(pitch(84)) / b1(pitch(96));
    assert!((got / want - 1.0).abs() < 1e-4, "{got} {want}");
}

/// The higher time is the fundamental's rate plus `b3 (w^2 - w0^2)` at 4 kHz, or at twice the
/// fundamental where that is higher, with `b3 = b2 / c^2` of Bensa's string at its own keys.
#[test]
fn the_higher_time_rises_in_rate_with_frequency_squared() {
    for (f0, at, b2, c) in [
        (65.406, 4_000.0, 7.5e-5, 160.9),
        (261.626, 4_000.0, 2.7e-4, 329.6),
        (2_093.005, 4_186.01, 2.1e-3, 418.6),
    ] {
        let (low, frequency, high) = times(f0);
        assert!((frequency - at).abs() < 1e-9, "{f0}: {frequency}");
        let w = core::f64::consts::TAU;
        let rate = 1000f64.ln() / low + b2 / (c * c) * w * w * (at * at - f0 * f0);
        assert!(
            (high * rate / 1000f64.ln() - 1.0).abs() < 1e-9,
            "{f0}: {high}"
        );
    }
}

/// The default is the piano's, and what is not a pitch reads as the lowest measured key's.
#[test]
fn what_is_not_a_pitch_reads_as_the_lowest_key() {
    assert_eq!(StringDecay::default(), StringDecay::Piano);
    for f in [f64::NAN, -3.0, 0.0, f64::INFINITY] {
        assert_eq!(times(f), times(65.406), "{f}");
    }
    assert!(Seconds::new(times(440.0).0).get() > 10.0);
}
