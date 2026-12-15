use tutti_buffers::Float;
use tutti_units::{SampleRate, Seconds};

use super::*;

// The tests other than the `f64` ones pin the `f32` instantiation, the session's audio format, so
// their tolerances are `f32`'s.

const RATE: f64 = 48_000.0;

const ATTACK: f64 = 0.01;
const RELEASE: f64 = 0.1;

/// The one-pole coefficient `1 - exp(-1 / (tau * rate))` in `f64`.
fn closed(tau: f64) -> f64 {
    1.0 - (-1.0 / (tau * RATE)).exp()
}

fn follower<F: Float>() -> Follower<F> {
    Follower::of(
        Seconds::new(ATTACK),
        Seconds::new(RELEASE),
        SampleRate::new(RATE).unwrap(),
    )
}

/// From 0 toward a target, one step is `attack * target` with the closed-form `f64` attack
/// coefficient, to `1e-12` relative: an `f32` coefficient is off by about `1e-8`.
#[test]
fn an_f64_attack_step_from_zero_is_the_coefficient_times_the_target() {
    let follower = follower::<f64>();
    let targets = wide_signal(64);
    let got: Vec<f64> = targets
        .iter()
        .map(|&t| follower.step(&mut Smoothed::at(0.0), t))
        .collect();
    let want: Vec<f64> = targets.iter().map(|&t| closed(ATTACK) * t).collect();
    assert_close(&got, &want, 1e-12);
}

/// From a target down to 0, one step keeps `1 - release` of the state, with the closed-form `f64`
/// coefficient, to `1e-12`.
#[test]
fn an_f64_release_step_to_zero_keeps_one_minus_the_coefficient() {
    let follower = follower::<f64>();
    let states = wide_signal(64);
    let got: Vec<f64> = states
        .iter()
        .map(|&s| follower.step(&mut Smoothed::at(s), 0.0))
        .collect();
    let want: Vec<f64> = states
        .iter()
        .map(|&s| s * (1.0 - closed(RELEASE)))
        .collect();
    assert_close(&got, &want, 1e-12);
}

/// The neutral follower closes none of the gap, so a wide state stays exactly where it is.
#[test]
fn an_f64_neutral_follower_holds_a_wide_state_exactly() {
    let held = wide_signal(16);
    let got: Vec<f64> = held
        .iter()
        .map(|&s| Follower::<f64>::NEUTRAL.step(&mut Smoothed::at(s), 0.0))
        .collect();
    assert_close(&got, &held, 0.0);
}

/// The same steps in `f32` are `attack * target` exactly and `state * (1 - release)` to `f32`
/// rounding (`1 - release` rounds before the product).
#[test]
fn the_f32_follower_takes_the_same_one_step_values() {
    let follower = follower::<f32>();
    let (attack, release) = (closed(ATTACK) as f32, closed(RELEASE) as f32);
    let up = follower.step(&mut Smoothed::at(0.0), 0.5);
    assert_eq!(up, attack * 0.5);
    let down = follower.step(&mut Smoothed::at(0.5), 0.0);
    assert!(
        (down - 0.5 * (1.0 - release)).abs() <= 0.5 * 2f32.powi(-24),
        "{down}"
    );
}

/// The attack's pole is the one taken while the target is above the value, and the release's
/// otherwise, equal included: a state at its target is released, so a held level decays.
#[test]
fn a_target_above_the_value_attacks_and_any_other_releases() {
    let follower = Follower::<f64>::of(
        Seconds::ZERO,
        Seconds::new(f64::INFINITY),
        SampleRate::HZ_48000,
    );
    assert_eq!(
        follower.step(&mut Smoothed::at(0.5), 0.75),
        0.75,
        "instant attack"
    );
    assert_eq!(
        follower.step(&mut Smoothed::at(0.5), 0.25),
        0.5,
        "held release"
    );
    assert_eq!(follower.step(&mut Smoothed::at(0.5), 0.5), 0.5);
}

/// A hostile control reads as the pole's edges: a NaN or negative attack is instant and an
/// infinite release holds, at every rate.
#[test]
fn hostile_times_are_brought_into_range() {
    for rate in [44_100.0, 48_000.0, 96_000.0, 0.5] {
        let rate = SampleRate::new(rate).unwrap();
        for instant in [f64::NAN, -1.0, f64::NEG_INFINITY, -0.0, 0.0] {
            for hold in [f64::INFINITY, f64::MAX] {
                let follower = Follower::<f64>::of(Seconds::new(instant), Seconds::new(hold), rate);
                assert_eq!(
                    follower,
                    Follower {
                        attack: Pole::INSTANT,
                        release: Pole::HOLD
                    },
                    "{instant} {hold} at {rate:?}"
                );
            }
        }
    }
}

/// `frames` of an `f64` signal that needs more than 24 significant bits: frame `k` is
/// `(0x2000_0001 + 3k) / 2^31`, an odd 29-bit integer over a power of two, so an `f32` cannot hold
/// it and a processor that narrows to `f32` anywhere returns a different value.
fn wide_signal(frames: usize) -> Vec<f64> {
    const BASE: i64 = 0x2000_0001;
    const SCALE: f64 = 2_147_483_648.0;
    (0..frames as i64)
        .map(|k| (BASE + 3 * k) as f64 / SCALE)
        .collect()
}

/// Asserts `got` and `want` have one length and agree to `tolerance` at every frame; the failure
/// names the first frame that does not (a NaN never agrees), with both values.
#[track_caller]
fn assert_close<F: Float>(got: &[F], want: &[F], tolerance: f64) {
    assert_eq!(got.len(), want.len(), "block lengths differ");
    let diff = |i: usize| (Into::<f64>::into(got[i]) - Into::<f64>::into(want[i])).abs();
    if let Some(i) = (0..got.len()).find(|&i| diff(i).is_nan() || diff(i) > tolerance) {
        panic!(
            "frame {i}: got {} want {} (|diff| {:e} over tolerance {tolerance:e})",
            got[i],
            want[i],
            diff(i)
        );
    }
}
