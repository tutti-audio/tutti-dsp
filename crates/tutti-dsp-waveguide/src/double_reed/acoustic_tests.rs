//! The double reed against published acoustics. A. Almeida, C. Vergez and R. Causse,
//! "Quasi-static non-linear characteristics of double-reed instruments", JASA 121, 2007
//! (<https://arxiv.org/abs/physics/0607011>); J. Woodhouse, *Euphonics*
//! (<https://euphonics.org>), section 11.3, "Reed instruments".
//!
//! A single reed passes its largest flow at a pressure drop of a third of its closing pressure;
//! measured double reeds do so at a quarter to a fifth of theirs (Almeida et al., sections III.B
//! and IV.A, Fig. 13). Under that drop the reed resists, and no oscillation starts; losses raise
//! the threshold above it. A conical bore has the full series of harmonics (11.3).
//!
//! # Findings
//!
//! - **Largest flow:** at the default recovery of 0.5 it is at 0.26 of the closing pressure, at the
//!   quarter end of the measured 1/4 to 1/5.
//! - **Threshold:** 0.34, 0.35 and 0.39 of the closing pressure at 233, 440 and 880 Hz. No
//!   measured figure was read to set against it.
//! - **Spectrum:** the second harmonic is 2 to 6 dB under the first at a soft or middling blow,
//!   the third 14 to 36 dB under it: the bore radiates through a low-pass and nothing gives the
//!   formants of an oboe or a bassoon.

use tutti_units::{Hz, SampleRate};

use super::*;

/// The loudest output of the last second of 2 s of a blow at `pressure` on a note of `f0`.
fn loudest(f0: f64, pressure: f64) -> f64 {
    let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
    let mut r = DoubleReed::<f64>::new(LowestPitch::DEFAULT, highest, SampleRate::HZ_48000);
    r.retarget(&DoubleReedControls {
        frequency: Hz::new(f0),
        ..DoubleReedControls::DEFAULT
    });
    let mut x = vec![pressure; 96_000];
    r.process(&mut x);
    x[48_000..].iter().fold(0.0f64, |m, y| m.max(y.abs()))
}

/// The drop from the mouth to the bore at which `reed` passes most, over the closing pressure.
fn drop_of_most_flow(reed: DoubleReedFlow) -> f64 {
    (1..1_000)
        .map(|i| f64::from(i) / 1_000.0)
        .max_by(|&a, &b| reed.flow(a).total_cmp(&reed.flow(b)))
        .unwrap()
}

/// The largest flow is nearer a quarter of the closing pressure, a double reed's, than the third of
/// a single reed or the fifth at the other end of the measurements.
#[test]
fn the_largest_flow_is_near_a_quarter_of_the_closing_pressure() {
    let at = drop_of_most_flow(DoubleReedFlow::DEFAULT);
    assert!((at - 0.25).abs() < (at - 1.0 / 3.0).abs(), "{at}");
    assert!((at - 0.25).abs() < (at - 0.2).abs(), "{at}");
}

/// No note starts under the drop of the largest flow, and one does by half the closing pressure.
#[test]
fn the_threshold_is_above_the_drop_of_the_largest_flow() {
    let under = drop_of_most_flow(DoubleReedFlow::DEFAULT);
    for f0 in [233.08, 440.0, 880.0] {
        assert!(loudest(f0, under) < 1e-3, "{f0} Hz at {under}");
        assert!(loudest(f0, 0.5) > 0.05, "{f0} Hz");
    }
}
