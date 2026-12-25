//! The flute against published acoustics. J. Wolfe, "Flute acoustics", Music Acoustics,
//! University of New South Wales (<https://www.phys.unsw.edu.au/jw/fluteacoustics.html>), and the
//! recordings of a modern flute's C4 played pianissimo, mezzo-piano and forte
//! (<https://newt.phys.unsw.edu.au/music/flute/modernB/C4.html>); N. H. Fletcher and L. M. Douglas,
//! "Harmonic generation in organ pipes, recorders, and flutes", JASA 68, 1980; J. Woodhouse,
//! *Euphonics* (<https://euphonics.org>), sections 11.8, "Air-jet instruments", and 11.8.1.
//!
//! The harmonics of Wolfe's recordings, in dB re the first, from a Fourier transform of the middle
//! 0.7 s of each page's WAV file under a Hann window: pianissimo H2 -20.7, H3 -25.0; mezzo-piano
//! H2 -12.8, H3 +1.3; forte H2 +0.7, H3 +7.4.
//!
//! # Findings
//!
//! Figures outside the published ones. No test pins them.
//!
//! - **Third harmonic:** at a pressure of 1 it is 9.6 dB under the first, where the mezzo-piano
//!   recording has it 1.3 dB over.
//! - **Brightness with the breath:** from 0.6 to 1.75 the second harmonic rises by 7 dB and the
//!   third by 3, against 21 and 32 dB from pianissimo to forte.
//! - **The soft end:** under a pressure of 0.55 the flute sounds its third mode, where a player
//!   plays the note softer still.

use core::f64::consts::TAU;

use tutti_units::{Hz, SampleRate};

use super::*;
use crate::testing::{amplitude, cents, peak_near};

const C4: f64 = 261.625_565;

/// The flute at C4 with the edge `offset` off the jet's middle, blown at `pressure` from a 30 ms
/// rise: the last 16 384 frames of a second.
fn blown(offset: f64, pressure: f64) -> Vec<f64> {
    let mut f = Flute::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    f.retarget(&FluteControls {
        frequency: Hz::new(C4),
        offset: JetOffset::new(offset).unwrap(),
        ..FluteControls::DEFAULT
    });
    let mut x: Vec<f64> = (0..48_000)
        .map(|n| pressure * (f64::from(n) / 1_440.0).min(1.0))
        .collect();
    f.process(&mut x);
    x.split_off(48_000 - 16_384)
}

/// The frequency near C4 `y` sounds, radians a frame, and the level of its harmonic `n` in dB re
/// the first.
fn harmonic(y: &[f64], n: u32) -> (f64, f64) {
    let w = peak_near(y, TAU * C4 / 48_000.0);
    let level = amplitude(y, peak_near(y, w * f64::from(n))) / amplitude(y, w);
    (w, 20.0 * level.log10())
}

/// An open pipe has its even harmonics: at a pressure of 1 the second harmonic of C4 is within 6
/// dB of the mezzo-piano recording's. The recordings' own second harmonic moves by 8 dB from
/// pianissimo to mezzo-piano and 13 from there to forte, and a pressure of 1 is matched to a
/// dynamic no closer than that.
#[test]
fn the_second_harmonic_is_a_flutes() {
    let (_, h2) = harmonic(&blown(0.25, 1.0), 2);
    assert!((h2 - -12.8).abs() < 6.0, "{h2} dB");
}

/// The even harmonics come of the edge standing off the jet's middle (Fletcher and Douglas): the
/// second grows with the offset, by at least 10 dB from the least offset to 0.25, where the
/// source's own second harmonic, proportional to the offset when it is small, grows by 14.
#[test]
fn the_second_harmonic_grows_with_the_jets_offset() {
    let [least, usual, wide] = [0.05, 0.25, 0.5].map(|offset| harmonic(&blown(offset, 1.0), 2).1);
    assert!(usual - least > 10.0, "{least} {usual}");
    assert!(wide - usual > 3.0, "{usual} {wide}");
}

/// The tone grows richer as it is blown harder, as Wolfe's recordings do from pianissimo to forte:
/// the second and third harmonics both rise from 0.6 to 1 and from 1 to 1.75.
#[test]
fn blowing_harder_brightens_the_tone() {
    for n in [2, 3] {
        let [soft, usual, hard] = [0.6, 1.0, 1.75].map(|p| harmonic(&blown(0.25, p), n).1);
        assert!(
            usual > soft + 0.5 && hard > usual + 1.5,
            "H{n}: {soft} {usual} {hard}"
        );
    }
}

/// Blowing harder sharpens the note and then overblows it to the octave (Wolfe; 11.8, Fig. 13),
/// since the jet crosses the mouth sooner.
#[test]
fn blowing_harder_sharpens_and_then_overblows() {
    let w0 = TAU * C4 / 48_000.0;
    let [soft, usual, hard] = [0.6, 1.0, 1.75].map(|p| cents(peak_near(&blown(0.25, p), w0), w0));
    assert!(
        soft < -5.0 && usual > soft + 5.0 && hard > usual + 5.0,
        "{soft} {usual} {hard}"
    );

    let mut f = Flute::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    f.retarget(&FluteControls {
        frequency: Hz::new(C4),
        ..FluteControls::DEFAULT
    });
    // A crescendo from 1 to 8 over three seconds, then 8 to the end.
    let mut x: Vec<f64> = (0..192_000)
        .map(|n| {
            (1.0 + 7.0 * f64::from(n) / 144_000.0).min(8.0) * (f64::from(n) / 1_440.0).min(1.0)
        })
        .collect();
    f.process(&mut x);
    let y = &x[x.len() - 16_384..];
    let octave = peak_near(y, 2.0 * w0);
    assert!(cents(octave, 2.0 * w0).abs() < 50.0, "{octave}");
    assert!(amplitude(y, peak_near(y, w0)) < 0.1 * amplitude(y, octave));
}
