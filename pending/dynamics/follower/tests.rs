use tutti_units::Real;
use tutti_units::{SampleRate, Seconds};

use super::*;
use crate::testing::{assert_close, wide_signal};
use tutti_units::Ballistics;

// The tests other than the `f64` ones pin the `f32` instantiation, the session's audio format, so
// their tolerances are `f32`'s.

const RATE: f64 = 48_000.0;

const ATTACK: f64 = 0.01;
const RELEASE: f64 = 0.1;

/// The one-pole coefficient `1 - exp(-1 / (tau * rate))` in `f64`.
fn closed(tau: f64) -> f64 {
    1.0 - (-1.0 / (tau * RATE)).exp()
}

fn follower<F: Real>() -> Follower<F> {
    Follower::new(
        Ballistics::new(Seconds::new(ATTACK), Seconds::new(RELEASE)).unwrap(),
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
        .map(|&t| follower.step(&mut OnePoleState::at(0.0), t))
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
        .map(|&s| follower.step(&mut OnePoleState::at(s), 0.0))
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
        .map(|&s| Follower::<f64>::HOLD.step(&mut OnePoleState::at(s), 0.0))
        .collect();
    assert_close(&got, &held, 0.0);
}

/// The same steps in `f32` are `attack * target` exactly and `state * (1 - release)` to `f32`
/// rounding (`1 - release` rounds before the product).
#[test]
fn the_f32_follower_takes_the_same_one_step_values() {
    let follower = follower::<f32>();
    let (attack, release) = (closed(ATTACK) as f32, closed(RELEASE) as f32);
    let up = follower.step(&mut OnePoleState::at(0.0), 0.5);
    assert_eq!(up, attack * 0.5);
    let down = follower.step(&mut OnePoleState::at(0.5), 0.0);
    assert!(
        (down - 0.5 * (1.0 - release)).abs() <= 0.5 * 2f32.powi(-24),
        "{down}"
    );
}

/// The attack's pole is the one taken while the target is above the value, and the release's
/// otherwise, equal included: a state at its target is released, so a constant level decays.
#[test]
fn a_target_above_the_value_attacks_and_any_other_releases() {
    let times = Ballistics::new(Seconds::ZERO, Seconds::new(f64::MAX)).unwrap();
    let follower = Follower::<f64>::new(times, SampleRate::HZ_48000);
    assert_eq!(
        follower.step(&mut OnePoleState::at(0.5), 0.75),
        0.75,
        "instant attack"
    );
    assert_eq!(
        follower.step(&mut OnePoleState::at(0.5), 0.25),
        0.5,
        "release that does not move"
    );
    assert_eq!(follower.step(&mut OnePoleState::at(0.5), 0.5), 0.5);
}

/// The edges of the pair: a time of zero is the instant pole, and the largest time is the pole that
/// holds, at every rate above 1 Hz. Below 1 Hz that time is `1.8e308 * rate` frames, a finite
/// figure, and the release moves the value by a coefficient of `1e-308` a step, no more.
#[test]
fn the_edges_of_the_pair_are_the_instant_and_the_holding_pole() {
    let times = Ballistics::new(Seconds::ZERO, Seconds::new(f64::MAX)).unwrap();
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        let follower = Follower::<f64>::new(times, SampleRate::new(rate).unwrap());
        assert_eq!(
            follower,
            Follower {
                attack: OnePole::INSTANT,
                release: OnePole::HOLD
            },
            "at {rate}"
        );
    }
    let slow = Follower::<f64>::new(times, SampleRate::new(0.5).unwrap());
    assert_eq!(slow.attack, OnePole::INSTANT);
    assert!(slow.release.coefficient() < 1e-300);
}

/// The coefficients `(attack, release)` of the poles of `times` at `rate`.
fn coefficients(times: Ballistics, rate: SampleRate) -> (f64, f64) {
    (
        OnePole::<f64>::from_time_constant(times.attack(), rate).coefficient(),
        OnePole::<f64>::from_time_constant(times.release(), rate).coefficient(),
    )
}

/// The coefficient of the pole of `tau` stepped every `step` seconds.
fn over(tau: Seconds, step: Seconds) -> f64 {
    OnePole::<f64>::from_time_constant_over(tau, step).coefficient()
}

fn pair(attack: f64, release: f64) -> Ballistics {
    Ballistics::new(Seconds::new(attack), Seconds::new(release)).expect("a valid pair")
}

/// The coefficients are `-expm1(-1 / (t * rate))`, the one-pole step that closes `1 - 1/e`
/// of the gap in `t` seconds, pinned against the closed form to `1e-15` relative; narrowed
/// once they are the closed form's `f32`.
#[test]
fn coeffs_are_one_minus_exp_of_minus_one_over_time_times_rate() {
    let (attack, release) = coefficients(pair(0.01, 0.1), SampleRate::new(RATE).unwrap());
    let closed = |t: f64| -(-1.0 / (t * RATE)).exp_m1();
    assert!(((attack - closed(0.01)) / attack).abs() < 1e-15, "{attack}");
    assert!(
        ((release - closed(0.1)) / release).abs() < 1e-15,
        "{release}"
    );
    assert_eq!(attack as f32, closed(0.01) as f32);
    assert_eq!(release as f32, closed(0.1) as f32);
}

/// A step of one sample of audio time is the per-sample coefficient.
#[test]
fn the_over_form_of_one_sample_is_the_coefficient_at_that_rate() {
    let b = pair(0.01, 0.1);
    let (attack, release) = coefficients(b, SampleRate::new(RATE).unwrap());
    let dt = Seconds::new(1.0 / RATE);
    assert!((over(b.attack(), dt) - attack).abs() < 1e-9);
    assert!((over(b.release(), dt) - release).abs() < 1e-9);
}

/// Over a step of one time constant a one-pole closes `1 - 1/e` of the gap, the attack's for
/// a rising quantity and the release's for a falling one.
#[test]
fn the_over_form_of_one_time_constant_closes_one_minus_inverse_e() {
    let b = pair(0.01, 0.1);
    let want = 1.0 - (-1.0f64).exp();
    assert!((over(b.attack(), Seconds::new(0.01)) - want).abs() < 1e-6);
    assert!((over(b.release(), Seconds::new(0.1)) - want).abs() < 1e-6);
}

/// The convention: an instant (zero) time is coefficient 1, closing the whole gap, and a
/// positive time over a step that is not above zero holds: 0.
#[test]
fn a_zero_time_is_coefficient_one_and_a_zero_step_holds() {
    let b = pair(0.0, 0.0);
    assert_eq!(coefficients(b, SampleRate::new(RATE).unwrap()), (1.0, 1.0));
    assert_eq!(over(b.attack(), Seconds::new(0.001)), 1.0);
    assert_eq!(over(b.release(), Seconds::new(0.001)), 1.0);
    assert_eq!(over(pair(0.1, 0.1).attack(), Seconds::ZERO), 0.0);
}
