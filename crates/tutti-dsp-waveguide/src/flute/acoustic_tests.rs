//! The flute against published acoustics. J. Wolfe, "Flute acoustics", Music Acoustics,
//! University of New South Wales (<https://www.phys.unsw.edu.au/jw/fluteacoustics.html>), and the
//! spectrum of a flute's C4 played mezzo-piano
//! (<https://newt.phys.unsw.edu.au/music/flute/modernB/C4.html>); J. Woodhouse, *Euphonics*
//! (<https://euphonics.org>), sections 11.8, "Air-jet instruments", and 11.8.1.
//!
//! A faster jet, whose waves cross to the edge sooner, sounds a higher resonance of the pipe
//! (Wolfe; 11.8, Figs. 13 and 14).
//!
//! # Findings
//!
//! Figures outside the published ones. No test pins them.
//!
//! - **Even harmonics:** at C4 the second harmonic is 36 to 67 dB under the first, falling as the
//!   breath rises from 0.2 to 5, against 14 dB in the measured spectrum. A jet half a period late
//!   in a symmetric `tanh` feeds the odd harmonics; the offset of 0.2 gives too little of the even.
//! - **Blowing harder:** the jet's delay is a control of its own, so the breath's pressure changes
//!   neither register nor pitch (C4 stays within 0.3 cents from 0.1 to 5). A player's jet
//!   speeds with the pressure: the note sharpens a little and then overblows (11.8; Wolfe).

use core::f64::consts::TAU;

use tutti_units::{Hz, SampleRate};

use super::*;
use crate::testing::{amplitude, cents, peak_near};

/// The jet's delay shortened to a half, a quarter, a sixth and an eighth of the period sounds the
/// first four resonances of the open pipe in turn, each within 5 cents of its harmonic.
#[test]
fn a_shorter_jet_delay_climbs_the_registers_in_turn() {
    let f0 = 440.0;
    for (jet, register) in [(0.5, 1), (0.25, 2), (0.17, 3), (0.125, 4)] {
        let mut f = Flute::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
        f.retarget(&FluteControls {
            frequency: Hz::new(f0),
            jet: JetRatio::new(jet).unwrap(),
            ..FluteControls::DEFAULT
        });
        let mut x = vec![0.7; 48_000];
        f.process(&mut x);
        let y = &x[x.len() - 16_384..];
        let w0 = TAU * f0 / 48_000.0;
        let level = |n: usize| amplitude(y, peak_near(y, w0 * n as f64));
        let sounding = level(register);
        assert!(sounding > 0.05, "{jet}: {sounding}");
        for other in (1..=4).filter(|&n| n != register) {
            assert!(level(other) < 0.8 * sounding, "{jet}: {other}");
        }
        let got = peak_near(y, w0 * register as f64);
        assert!(cents(got, w0 * register as f64).abs() < 5.0, "{jet}");
    }
}
