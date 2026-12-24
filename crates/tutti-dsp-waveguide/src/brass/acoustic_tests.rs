//! The brass against published acoustics. J. Woodhouse, *Euphonics* (<https://euphonics.org>),
//! section 11.5, "Brass instruments"; J. Wolfe, "Brass instrument (lip reed) acoustics", Music
//! Acoustics, University of New South Wales
//! (<https://www.phys.unsw.edu.au/jw/brassacoustics.html>).
//!
//! A player's lips pick a resonance of the bore and play close to it (Wolfe). Lips modelled as one
//! outward-striking mass sound above their own resonance, and as that resonance is raised the note
//! stays near a tube resonance and then turns upward (11.5, Figs. 17 to 19).
//!
//! # Findings
//!
//! Figures outside the published ones. No test pins them.
//!
//! - **Threshold against register:** on a 116.5 Hz bore the least mouth pressure falls from 0.068
//!   at the first harmonic to 0.058 at the eighth; in 11.5, Fig. 16, each higher register asks
//!   more. The bore has no mouthpiece and one bell filter, so its upper resonances are as strong
//!   as the lower.
//! - **Soft playing:** at a pressure of 0.2 harmonics 2 to 8 of the fourth note are already 3 to
//!   11 dB under the first, and from 0.5 to 16 the spectrum changes by a few dB: a real brass
//!   instrument's "depends strongly on how loudly you play" (Wolfe).
//! - **Brassiness:** the bore is linear, so no wave steepens along it (11.5).
//! - **Lipping down:** players bend a note under its resonance as easily as over it; this lip
//!   cannot (11.5).
//! - **The bore's series:** the resonances of a trumpet are harmonic but for the lowest (Wolfe);
//!   here the lowest is too.

use core::f64::consts::TAU;

use tutti_units::{Hz, SampleRate};

use super::*;
use crate::testing::{cents, peak_near};

/// The fundamental of a B flat bore.
const BORE: f64 = 116.54;

/// The frequency sounding on the bore under lips tuned to `lip` times its fundamental, near
/// harmonic `n`, in cents from that harmonic.
fn sounding(lip: f64, n: f64) -> f64 {
    let highest = HighestPitch::new(Hz::new(1_200.0)).unwrap();
    let mut b = Brass::<f64>::new(LowestPitch::DEFAULT, highest, SampleRate::HZ_48000);
    b.retarget(&BrassControls {
        frequency: Hz::new(BORE),
        lip: Hz::new(lip * BORE),
        ..BrassControls::DEFAULT
    });
    let mut x = vec![0.5; 72_000];
    b.process(&mut x);
    let w = TAU * n * BORE / 48_000.0;
    cents(peak_near(&x[x.len() - 16_384..], w), w)
}

/// Lips tuned under a harmonic sound it, above their own resonance, over a band of tunings.
#[test]
fn the_note_keeps_to_a_bore_resonance_above_the_lips() {
    for (lip, n) in [
        (2.8, 3.0),
        (3.4, 4.0),
        (3.6, 4.0),
        (3.8, 4.0),
        (4.4, 5.0),
        (4.6, 5.0),
        (5.3, 6.0),
        (5.6, 6.0),
    ] {
        let off = sounding(lip, n);
        assert!(off.abs() < 5.0, "{lip}: {off} cents from harmonic {n}");
        assert!(n * 2f64.powf(off / 1_200.0) > lip, "{lip}");
    }
}

/// Raised to the harmonic itself, the lips carry the note upward off the resonance.
#[test]
fn lips_raised_to_a_resonance_carry_the_note_up() {
    for n in [3.0, 4.0, 5.0] {
        let off = sounding(n, n);
        assert!(off > 20.0, "harmonic {n}: {off} cents");
        assert!(off > sounding(n - 0.2, n) + 20.0, "harmonic {n}");
    }
}
