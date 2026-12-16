use core::num::NonZeroUsize;

use tutti_dsp_fixtures::dtft_magnitude;
use tutti_units::{PerTripDecay, SampleRate, Seconds};

use super::*;

fn frames(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

/// The two decay times asked for are the two the filter gives, at lengths from a millisecond to
/// two seconds, rates from 8 kHz to 192 kHz and ratios of Nyquist to DC from 1 to 1/50: the
/// formulas of `-3 M / (fs log10 |H|)` at DC and at Nyquist, solved exactly for `g` and `p`.
#[test]
fn the_decay_times_asked_for_are_the_decay_times_given() {
    for (hz, m) in [
        (8_000.0, 17),
        (44_100.0, 1_031),
        (48_000.0, 5_393),
        (192_000.0, 90_001),
    ] {
        let rate = SampleRate::new(hz).unwrap();
        for (low, ratio) in [(0.3, 1.0), (2.0, 0.5), (2.0, 0.1), (8.0, 0.1), (60.0, 0.3)] {
            let a = Absorption::from_rt60(
                frames(m),
                Seconds::new(low),
                Seconds::new(low * ratio),
                rate,
            )
            .unwrap();
            let [dc, nyquist] = a.rt60(frames(m), rate);
            // The gain of a loop that falls 60 dB in 8 s over 17 frames at 8 kHz is within 1e-5 of
            // one: `PerTripDecay` and `f64` carry it to better than 1e-9 of the time.
            assert!(
                (dc.get() / low - 1.0).abs() < 1e-9,
                "{hz} Hz, M {m}, T60 {low}: DC {dc:?}"
            );
            assert!(
                (nyquist.get() / (low * ratio) - 1.0).abs() < 1e-8,
                "{hz} Hz, M {m}, T60 {low}, ratio {ratio}: Nyquist {nyquist:?}"
            );
        }
    }
}

/// `H(z) = g (1 - p) / (1 - p z^-1)` has the impulse response `g (1 - p) p^n`, and its DTFT has the
/// magnitude `magnitude` states, at every frequency.
#[test]
fn the_magnitude_is_that_of_the_impulse_response() {
    let a = Absorption::new(PerTripDecay::new(0.93).unwrap(), 0.42).unwrap();
    let h: Vec<f64> = (0..400)
        .map(|n| 0.93 * (1.0 - 0.42) * 0.42f64.powi(n))
        .collect();
    for k in 0..=16 {
        let w = core::f64::consts::PI * f64::from(k) / 16.0;
        let got = a.magnitude(w);
        let want = dtft_magnitude(&h, w);
        assert!((got - want).abs() < 1e-12, "w = {w}: {got} against {want}");
    }
    assert!((a.magnitude(0.0) - 0.93).abs() < 1e-15);
    assert!((a.magnitude(core::f64::consts::PI) - 0.93 * 0.58 / 1.42).abs() < 1e-15);
}

/// A decay at Nyquist as long as at DC is no damping, and a decay of infinity is the loop that keeps
/// all it carries.
#[test]
fn equal_decays_are_no_damping_and_an_infinite_one_never_decays() {
    let rate = SampleRate::HZ_48000;
    let a =
        Absorption::from_rt60(frames(1_000), Seconds::new(3.0), Seconds::new(3.0), rate).unwrap();
    assert_eq!(a.pole(), 0.0);
    let forever = Absorption::from_rt60(
        frames(1_000),
        Seconds::new(f64::INFINITY),
        Seconds::new(f64::INFINITY),
        rate,
    )
    .unwrap();
    assert_eq!(forever, Absorption::LOSSLESS);
    assert_eq!(
        forever.rt60(frames(1_000), rate),
        [Seconds::new(f64::INFINITY); 2]
    );
}

/// The refusals are named and nothing is clamped.
#[test]
fn a_design_that_cannot_exist_is_refused() {
    let rate = SampleRate::HZ_48000;
    let ok = Seconds::new(1.0);
    for bad in [0.0, -1.0, f64::NAN] {
        let bad = Seconds::new(bad);
        assert!(matches!(
            Absorption::from_rt60(frames(10), bad, ok, rate),
            Err(AbsorptionError::Decay(_))
        ));
        assert!(matches!(
            Absorption::from_rt60(frames(10), ok, bad, rate),
            Err(AbsorptionError::Decay(_))
        ));
    }
    assert_eq!(
        Absorption::from_rt60(frames(10), Seconds::new(1.0), Seconds::new(2.0), rate),
        Err(AbsorptionError::HighLongerThanLow {
            low: Seconds::new(1.0),
            high: Seconds::new(2.0)
        })
    );
    let g = PerTripDecay::new(0.5).unwrap();
    for pole in [1.0, -0.01, 1.5, f64::NAN, f64::INFINITY] {
        assert_eq!(Absorption::new(g, pole), None, "{pole}");
    }
    assert!(Absorption::new(g, 0.0).is_some());
}

/// A decay at Nyquist too short for a pole an `f32` holds gets the largest pole under one, and still
/// decays far faster at Nyquist than at DC (longer than the 0.05 s asked: the clamp).
#[test]
fn a_pole_never_passes_the_largest_f32_below_one() {
    let rate = SampleRate::HZ_48000;
    let a = Absorption::from_rt60(frames(20_000), Seconds::new(10.0), Seconds::new(0.05), rate)
        .unwrap();
    assert_eq!(a.pole(), 1.0 - 2.0f64.powi(-24));
    assert_eq!(a.pole() as f32 as f64, a.pole());
    let [dc, nyquist] = a.rt60(frames(20_000), rate);
    assert!((dc.get() / 10.0 - 1.0).abs() < 1e-9 && nyquist.get() > 0.05 && nyquist.get() < 0.5);
}
