use tutti_buffers::ChannelCount;
use tutti_dsp_fixtures::{assert_close, sine, wide_signal};
use tutti_units::{Hz, Seconds};

use super::*;

// The tests other than the `f64` ones pin the `f32` instantiation, the session's audio format, so
// their tolerances are `f32`'s.

const RATE: f64 = 48_000.0;
const ATTACK: f64 = 0.01;
const RELEASE: f64 = 0.1;

fn rate() -> SampleRate {
    SampleRate::new(RATE).unwrap()
}

fn pair(attack: f64, release: f64) -> Ballistics {
    Ballistics::new(Seconds::new(attack), Seconds::new(release)).expect("a valid pair")
}

/// The one-pole coefficient `1 - exp(-1 / (tau * rate))` in `f64`.
fn closed(tau: f64) -> f64 {
    -(-1.0 / (tau * RATE)).exp_m1()
}

fn follower<F: Real>() -> Follower<F> {
    Follower::new(pair(ATTACK, RELEASE), rate())
}

/// From 0 toward a target, one step is `attack * target` with the closed-form `f64` attack
/// coefficient, to `1e-12` relative: an `f32` coefficient is off by about `1e-8`.
#[test]
fn an_f64_attack_step_from_zero_is_the_coefficient_times_the_target() {
    let follower = follower::<f64>();
    let targets = wide_signal(64);
    let got: Vec<f64> = targets
        .iter()
        .map(|&t| follower.step(&mut OnePoleState::new(0.0), t))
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
        .map(|&s| follower.step(&mut OnePoleState::new(s), 0.0))
        .collect();
    let want: Vec<f64> = states
        .iter()
        .map(|&s| s * (1.0 - closed(RELEASE)))
        .collect();
    assert_close(&got, &want, 1e-12);
}

/// The holding follower closes none of the gap, so a wide state stays exactly where it is.
#[test]
fn an_f64_holding_follower_keeps_a_wide_state_exactly() {
    let signal = wide_signal(16);
    let got: Vec<f64> = signal
        .iter()
        .map(|&s| Follower::<f64>::HOLD.step(&mut OnePoleState::new(s), 0.0))
        .collect();
    assert_close(&got, &signal, 0.0);
}

/// The attack's pole is the one taken while the target is above the value, and the release's
/// otherwise, equal included: a state at its target is released, so a constant level decays.
#[test]
fn a_target_above_the_value_attacks_and_any_other_releases() {
    let times = pair(0.0, f64::MAX);
    let follower = Follower::<f64>::new(times, SampleRate::HZ_48000);
    assert_eq!(
        follower.step(&mut OnePoleState::new(0.5), 0.75),
        0.75,
        "instant attack"
    );
    assert_eq!(
        follower.step(&mut OnePoleState::new(0.5), 0.25),
        0.5,
        "release that does not move"
    );
    assert_eq!(follower.step(&mut OnePoleState::new(0.5), 0.5), 0.5);
}

/// The time constant is the time to cover `1 - 1/e` of the distance to a constant target: after
/// `tau` seconds of frames the attack has risen to `1 - 1/e` of the target and the release has
/// fallen to `1/e` of the value it started from. This is the oracle of the attack and release of
/// every processor that follows with a [`Follower`].
#[test]
fn after_one_time_constant_the_follower_has_covered_one_minus_inverse_e() {
    let rate = SampleRate::new(1_000.0).unwrap();
    let follower = Follower::<f64>::new(pair(0.1, 0.25), rate);
    let covered = 1.0 - (-1.0f64).exp();
    let mut state = OnePoleState::ZERO;
    let mut up = 0.0;
    for _ in 0..100 {
        up = follower.step(&mut state, 1.0);
    }
    assert!((up - covered).abs() < 1e-12, "{up}");
    // From a level of 1 to a target of 0, 250 frames are one release time constant.
    let mut state = OnePoleState::new(1.0);
    let mut down = 1.0;
    for _ in 0..250 {
        down = follower.step(&mut state, 0.0);
    }
    assert!((down - (-1.0f64).exp()).abs() < 1e-12, "{down}");
}

/// The `f32` follower takes the same one-step values: `attack * target` exactly, and
/// `state * (1 - release)` to `f32` rounding.
#[test]
fn the_f32_follower_takes_the_same_one_step_values() {
    let follower = follower::<f32>();
    let (attack, release) = (closed(ATTACK) as f32, closed(RELEASE) as f32);
    let up = follower.step(&mut OnePoleState::new(0.0), 0.5);
    assert_eq!(up, attack * 0.5);
    let down = follower.step(&mut OnePoleState::new(0.5), 0.0);
    assert!(
        (down - 0.5 * (1.0 - release)).abs() <= 0.5 * 2f32.powi(-24),
        "{down}"
    );
}

/// The edges of the pair: a time of zero is the instant pole, and the largest time is the pole
/// that holds, at every rate above 1 Hz.
#[test]
fn the_edges_of_the_pair_are_the_instant_and_the_holding_pole() {
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        let follower = Follower::<f64>::new(pair(0.0, f64::MAX), SampleRate::new(rate).unwrap());
        assert_eq!(
            follower,
            Follower {
                attack: OnePole::INSTANT,
                release: OnePole::HOLD
            },
            "at {rate}"
        );
    }
}

/// A target that is not finite is ignored: the level keeps its last finite value, so a NaN or an
/// infinity in a measure does not latch the follower.
#[test]
fn a_target_that_is_not_finite_leaves_the_level() {
    let follower = follower::<f32>();
    let mut state = OnePoleState::new(0.25f32);
    for target in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(follower.step(&mut state, target), 0.25);
    }
}

/// A peak detector with an instant attack and a release that holds reads the largest magnitude
/// seen so far, whatever the sign.
#[test]
fn a_peak_detector_follows_the_magnitude() {
    let mut detector = PeakDetector::<f64>::new(pair(0.0, f64::MAX), rate());
    let levels: Vec<f64> = [0.1, -0.4, 0.2, -0.3, 0.9, -0.5]
        .iter()
        .map(|&x| detector.step(x))
        .collect();
    assert_eq!(levels, [0.1, 0.4, 0.4, 0.4, 0.9, 0.9]);
    assert_eq!(detector.level(), 0.9);
    detector.reset();
    assert_eq!(detector.level(), 0.0);
}

/// The mean square of a full-scale sine is 1/2, so the root of the level a mean-square detector
/// converges to is `1/sqrt 2`: the RMS of a sine of amplitude 1.
#[test]
fn a_mean_square_detector_converges_to_half_for_a_full_scale_sine() {
    let mut detector = MeanSquareDetector::<f64>::new(pair(0.05, 0.05), rate());
    let wave = sine(48_000, Hz::new(1_000.0), rate());
    let mut level = 0.0;
    for &x in &wave {
        detector.step(x);
        level = detector.level();
    }
    assert!((level - 0.5).abs() < 2e-3, "{level}");
    assert!(
        (detector.rms() - 0.5f64.sqrt()).abs() < 2e-3,
        "{}",
        detector.rms()
    );
}

/// A key's levels pass through the detector frame by frame, the loudest channel first.
#[test]
fn a_detector_follows_the_loudest_channel_of_a_key() {
    let mut detector = PeakDetector::<f32>::new(pair(0.0, f64::MAX), rate());
    let key = [0.5f32, -0.25, 0.0, 2.0, 0.1, -0.75];
    let planes = Planes::new(&key, ChannelCount::STEREO).unwrap();
    let mut out = [0.0f32; 3];
    detector.follow_key(&planes, 0..3, &mut out);
    assert_eq!(out, [2.0, 2.0, 2.0]);
    let mut again = PeakDetector::<f32>::new(pair(0.0, 0.0), rate());
    again.follow_key(&planes, 0..3, &mut out);
    assert_eq!(out, [2.0, 0.25, 0.75]);
}

/// A release of any length keeps its time constant in `f32` (the claim `Dynamics` makes): after
/// one time constant of frames a level of 1 has fallen to `1/e`, for 10 s at 48 kHz and 192 kHz and
/// for 60 s at 48 kHz, where a one-pole coefficient of `1 - e^(-1/n)` would round to 0 in a
/// careless `f32` form.
#[test]
fn a_long_f32_release_keeps_its_time_constant() {
    for (rate, seconds) in [(48_000.0, 10.0), (192_000.0, 10.0), (48_000.0, 60.0)] {
        let follower = Follower::<f32>::new(pair(0.0, seconds), SampleRate::new(rate).unwrap());
        let mut state = OnePoleState::new(1.0);
        for _ in 0..(rate * seconds) as usize {
            follower.step(&mut state, 0.0);
        }
        let want = (-1.0f64).exp();
        assert!(
            (f64::from(state.get()) - want).abs() < 1e-3,
            "{seconds} s at {rate}: {}",
            state.get()
        );
    }
}

/// The public figure is the frames a detector's level takes on silence to fall to the floor of
/// what it was, and no frame more than one past it: for a peak and a mean square, whose RMS takes
/// the figure of twice the decibels.
#[test]
fn a_detectors_tail_is_the_fall_of_its_level_on_silence() {
    fn fall<M: Measure>(level_after: impl Fn(f64) -> f64, floor: Db, asked: Db) {
        let times = Ballistics::new(Seconds::ZERO, Seconds::new(0.01)).unwrap();
        let mut detector = Detector::<f64, M>::new(times, SampleRate::HZ_48000);
        detector.step(0.8);
        let start = level_after(detector.level());
        let tail = detector.tail(asked).samples().expect("a finite tail").get();
        let bound = start * floor.to_amplitude().get();
        let first = (1..=tail + 1)
            .find(|_| level_after(detector.step(0.0)) <= bound)
            .expect("the level comes down inside the figure");
        assert!(first <= tail && tail <= first + 2, "{first} against {tail}");
    }
    let floor = Db::new(-60.0);
    fall::<Peak>(|level| level, floor, floor);
    fall::<MeanSquare>(|level| level, floor, floor);
    fall::<MeanSquare>(f64::sqrt, floor, Db::new(-120.0));
}

/// A release of 0 has no tail and one so long that the level never moves has no end.
#[test]
fn a_detector_that_jumps_has_no_tail_and_one_that_never_moves_an_unbounded_one() {
    let tail = |release: f64| {
        let times = Ballistics::new(Seconds::new(0.5), Seconds::new(release)).unwrap();
        PeakDetector::<f32>::new(times, SampleRate::HZ_48000).tail(Db::new(-60.0))
    };
    assert_eq!(tail(0.0), Tail::None);
    assert_eq!(tail(f64::MAX), Tail::Unbounded);
}
