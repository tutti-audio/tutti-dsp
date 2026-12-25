use super::*;
use crate::testing::PLAIN_KARPLUS;
use crate::{KarplusStrong, KarplusStrongControls};
use core::f64::consts::{PI, TAU};
use tutti_dsp_fixtures::{dtft_magnitude, impulse};
use tutti_units::Seconds;

fn comb(position: f64, frequency: f64, rate: f64) -> PickComb<f64> {
    let mut c = PickComb::new(LowestPitch::DEFAULT, SampleRate::new(rate).unwrap());
    c.retarget(Normalized::new(position).unwrap(), Hz::new(frequency));
    c
}

/// The delay is `floor(beta N + 1/2)` at least one frame, `N = fs / f0`: the PASP figure.
#[test]
fn the_delay_is_beta_times_the_period_rounded_half_up() {
    for (beta, f0, rate, want) in [
        (0.25, 500.0, 48_000.0, 24),
        (0.2, 220.0, 48_000.0, 44),            // 43.6
        (0.5, 48_000.0 / 101.0, 48_000.0, 51), // 50.5 rounds up
        (0.33, 1_000.0, 48_000.0, 16),         // 15.84
        (0.0, 440.0, 48_000.0, 1),
        (1.0, 440.0, 48_000.0, 109), // 109.09
    ] {
        assert_eq!(
            comb(beta, f0, rate).delay().get(),
            want,
            "beta {beta}, {f0} Hz"
        );
    }
}

/// With `beta N` whole the comb has its nulls at the harmonics `k / beta` and scales harmonic `h`
/// by `2 |sin(pi h beta)|`: the impulse response is `1 - z^-m`, so its transform is that, to
/// rounding.
#[test]
fn the_comb_has_nulls_at_the_harmonics_k_over_beta() {
    let (rate, period) = (48_000.0, 96.0);
    let f0 = rate / period;
    for beta in [0.25, 0.5, 1.0 / 3.0, 0.125, 0.75] {
        let mut c = comb(beta, f0, rate);
        assert_eq!(c.delay().get() as f64, beta * period);
        let mut h = impulse(400);
        c.process(&mut h);
        for harmonic in 1..=24 {
            let w = TAU * f64::from(harmonic) / period;
            let want = 2.0 * (PI * f64::from(harmonic) * beta).sin().abs();
            let got = dtft_magnitude(&h, w);
            assert!(
                (got - want).abs() < 1e-12,
                "beta {beta}, harmonic {harmonic}: {got} against {want}"
            );
            let whole = (f64::from(harmonic) * beta).fract();
            if whole < 1e-12 || whole > 1.0 - 1e-12 {
                assert!(
                    got < 1e-12,
                    "beta {beta}: harmonic {harmonic} is not a null"
                );
            }
        }
    }
}

/// A string plucked through the comb has none of the harmonics `k / beta`: its response at those
/// harmonics is the comb's zero times the string's gain, to the truncation of the ring.
#[test]
fn a_string_plucked_through_the_comb_lacks_the_harmonics_k_over_beta() {
    let (rate, period) = (48_000.0, 96.0);
    let f0 = rate / period;
    let mut c = comb(0.25, f0, rate);
    let mut s = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, SampleRate::new(rate).unwrap());
    s.retarget(&KarplusStrongControls {
        frequency: Hz::new(f0),
        decay: Some(Seconds::new(0.1)),
        ..PLAIN_KARPLUS
    });
    let mut y = impulse(24_000);
    c.process(&mut y);
    s.process(&mut y);
    let level = dtft_magnitude(&y, TAU / period);
    assert!(level > 1.0, "the fundamental sounds: {level}");
    for harmonic in [4.0, 8.0, 12.0] {
        let got = dtft_magnitude(&y, TAU * harmonic / period);
        assert!(
            got < 1e-9 * level,
            "harmonic {harmonic}: {got} against {level}"
        );
    }
    // The neighbours are not nulls.
    assert!(dtft_magnitude(&y, TAU * 5.0 / period) > 1e-3 * level);
}

/// A non-finite frame in the comb is passed on in its block and gone from the next one.
#[test]
fn a_non_finite_frame_does_not_latch_in_the_comb() {
    let mut c = comb(0.3, 440.0, 48_000.0);
    let mut fresh = c.clone();
    let mut bad = impulse(200);
    bad[3] = f64::NAN;
    c.process(&mut bad);
    assert!(c.is_finite());
    let (mut a, mut b) = (impulse(200), impulse(200));
    c.process(&mut a);
    fresh.process(&mut b);
    assert_eq!(a, b);
}

/// A delay the line cannot hold is the line's length: a pick at the bridge of the lowest pitch.
#[test]
fn the_delay_is_limited_to_the_lowest_periods_line() {
    let mut c = PickComb::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    c.retarget(Normalized::new(1.0).unwrap(), Hz::ZERO);
    assert_eq!(c.delay().get(), 2_400);
    c.retarget(Normalized::new(1.0).unwrap(), Hz::new(f64::NAN));
    assert_eq!(c.delay().get(), 2_400);
}
