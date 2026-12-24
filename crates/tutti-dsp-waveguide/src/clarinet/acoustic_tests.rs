//! The clarinet against published acoustics. J. Woodhouse, *Euphonics*
//! (<https://euphonics.org>), section 11.3, "Reed instruments", and section 11.3.1; J. Wolfe,
//! Music Acoustics, University of New South Wales, the spectrum of a clarinet's E3 played
//! mezzo-piano (<https://newt.phys.unsw.edu.au/music/clarinet/E3.html>).
//!
//! # Findings
//!
//! Figures outside the published ones, with the default reed and reflection pole. No test pins
//! them.
//!
//! - **Oscillation threshold:** the note starts at a mouth pressure of 0.46 of the closing
//!   pressure at 147 and 220 Hz, 0.47 at 440 Hz and 0.51 at 880 Hz, against 1/3 for a reed whose
//!   flow follows Bernoulli's law with no losses (11.3.1, eq. 12), which losses raise a little.
//!   The piecewise-linear reed table has its largest steady flow at 0.46 of its closing pressure.
//! - **Even harmonics:** against H1, H8 is near -27 dB where H7 is near -9 at E3; in the
//!   measured spectrum the contrast of odd and even harmonics dies out as they rise (11.3, Fig.
//!   37). The model has no row of open tone holes.
//! - **High notes:** at a mouth pressure of 0.6 the note of 1568 Hz does not speak, at 0.7 that
//!   of 2000 Hz is all but silent, and 2500 Hz asks for 0.9.
//! - **Register:** the controls have no register hole, so the second register, the twelfth,
//!   is never asked of the instrument.

use core::f64::consts::TAU;

use tutti_units::{Hz, SampleRate};

use super::*;
use crate::testing::{amplitude, cents, peak_near};

/// The mouth pressure that holds the default reed shut: the table reflects all from `h = hc`,
/// where the pressure across the reed is `h (1 + rho) = 2 hc`, `hc` 0.5.
const CLOSING: f64 = 1.0;

/// The note of `f0` after 2 s of a steady blow at `pressure`: its last 16384 frames.
fn blow(f0: f64, pressure: f64) -> Vec<f64> {
    let mut c = Clarinet::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    c.retarget(&ClarinetControls {
        frequency: Hz::new(f0),
        ..ClarinetControls::DEFAULT
    });
    let mut x = vec![pressure; 96_000];
    c.process(&mut x);
    x.split_off(x.len() - 16_384)
}

/// Harmonics 1 to `count` of `y` at the pitch `f0`, in dB against the first.
fn harmonics(y: &[f64], f0: f64, count: usize) -> Vec<f64> {
    let w0 = TAU * f0 / 48_000.0;
    let first = amplitude(y, w0);
    (1..=count)
        .map(|n| 20.0 * (amplitude(y, w0 * n as f64) / first).log10())
        .collect()
}

/// E3 mezzo-piano has its second harmonic near 28 dB under its first, and its fourth and sixth
/// under the odd ones beside them (Wolfe). The model's is that low and as odd, up to the sixth.
#[test]
fn a_low_note_is_odd_harmonics() {
    let db = harmonics(&blow(146.83, 0.5), 146.83, 7);
    assert!(db[1] < -20.0, "{db:?}");
    for even in [2usize, 4, 6] {
        let (below, at, above) = (db[even - 2], db[even - 1], db[even]);
        assert!(at < below - 5.0 && at < above - 5.0, "H{even}: {db:?}");
    }
}

/// Just over the threshold the waveform is round, and it sharpens as the blow rises (11.3, Fig.
/// 10): the centroid of the harmonics rises with the mouth pressure.
#[test]
fn a_harder_blow_is_brighter() {
    let mut last = 0.0;
    for pressure in [0.5, 0.55, 0.65] {
        let y = blow(146.83, pressure);
        let levels: Vec<f64> = (1..=40)
            .map(|n| amplitude(&y, TAU * 146.83 * f64::from(n) / 48_000.0))
            .collect();
        let moment: f64 = levels.iter().zip(1..).map(|(a, n)| a * f64::from(n)).sum();
        let centroid = moment / levels.iter().sum::<f64>();
        assert!(centroid > 1.1 * last, "{pressure}: {centroid} after {last}");
        last = centroid;
    }
}

/// A mouth pressure past the closing pressure holds the reed shut from a gentle start, and no note
/// comes (11.3, the "inverse oscillation threshold" of J.-P. Dalmont et al.); under it the note
/// is there.
#[test]
fn a_mouth_pressure_past_the_closing_pressure_is_silent() {
    let loudest = |p: f64| blow(220.0, p).iter().fold(0.0f64, |m, y| m.max(y.abs()));
    assert!(loudest(0.9 * CLOSING) > 0.02);
    assert!(loudest(1.05 * CLOSING) < 1e-6);
}

/// Blown at 0.7 of the closing pressure, the notes from E3 to G6 speak within 5 cents of their
/// pitch.
#[test]
fn the_notes_from_e3_to_g6_speak_in_tune() {
    for f0 in [
        146.83, 220.0, 329.63, 440.0, 659.25, 880.0, 1_174.66, 1_568.0,
    ] {
        let y = blow(f0, 0.7 * CLOSING);
        let w0 = TAU * f0 / 48_000.0;
        let got = peak_near(&y, w0);
        assert!(amplitude(&y, got) > 0.01, "{f0} Hz");
        assert!(cents(got, w0).abs() < 5.0, "{f0} Hz: {}", cents(got, w0));
    }
}
