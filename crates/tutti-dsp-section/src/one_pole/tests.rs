use super::*;
use tutti_dsp_fixtures::{assert_close, wide_signal};

// The tests other than the `f64` ones pin the `f32` instantiation, the session's audio format,
// so their tolerances are `f32`'s.

const RATE: f64 = 48_000.0;

fn rate() -> SampleRate {
    SampleRate::new(RATE).unwrap()
}

/// In `f64`, `n` steps of coefficient `c` from `y0` toward a wide target `t` land on the closed
/// form `t - (t - y0) * (1 - c)^n` to `2^-45`, a bound an `f32` state cannot meet.
#[test]
fn an_f64_pole_follows_the_closed_form_of_the_one_pole() {
    let (y0, t) = (wide_signal(1)[0], wide_signal(40)[39]);
    let c = 0.125_f64;
    let pole = OnePole::<f64>::from_coefficient(c);
    let mut state = OnePoleState::new(y0);
    let got: Vec<f64> = (0..32).map(|_| pole.step(&mut state, t)).collect();
    let want: Vec<f64> = (1..=32).map(|n| t - (t - y0) * (1.0 - c).powi(n)).collect();
    assert_close(&got, &want, 2f64.powi(-45));
}

/// The `f32` step closes the coefficient of the gap: a tenth of the way up from 0 is `0.1_f32`'s
/// product, the full gap at 1 is the target, and none at 0 stays put.
#[test]
fn an_f32_step_closes_the_coefficient_of_the_gap() {
    let step = |from: f32, to: f32, c: f64| {
        OnePole::<f32>::from_coefficient(c).step(&mut OnePoleState::new(from), to)
    };
    assert_eq!(step(0.0, 1.0, 0.1), 0.1_f32);
    assert_eq!(step(1.0, 0.0, 0.1), 0.9_f32);
    assert_eq!(step(1.0, 0.0, 1.0), 0.0);
    assert_eq!(step(0.25, 1.0, 0.0), 0.25);
}

/// A coefficient of one lands on the target to the bit, whatever the state: the retention form
/// `(1 - c) x + c t` would only land within half an ulp of the larger of the two.
#[test]
fn a_coefficient_of_one_lands_on_the_target() {
    for (state, target) in [(1.0e8_f32, 1.0), (-3.0, 1.0e-8), (0.3, 0.7)] {
        let got = OnePole::<f32>::from_coefficient(1.0).step(&mut OnePoleState::new(state), target);
        assert_eq!(got.to_bits(), target.to_bits());
    }
}

/// A coefficient up to one half is kept as it is and one over it as its complement.
#[test]
fn a_coefficient_is_kept_to_one_half_and_its_complement_beyond() {
    assert_eq!(
        OnePole::<f64>::from_coefficient(0.5),
        OnePole::Coefficient(0.5)
    );
    assert_eq!(OnePole::<f64>::from_coefficient(0.75), OnePole::Decay(0.25));
    assert_eq!(OnePole::<f64>::from_coefficient(1.0), OnePole::INSTANT);
    assert_eq!(OnePole::<f64>::from_coefficient(0.0), OnePole::HOLD);
}

/// A time constant of up to 1.44 frames (a coefficient over one half) is a pole that leaves
/// `exp(-1 / n)` of the gap, and a longer one a pole that closes `1 - exp(-1 / n)`; each is a step
/// of the same one-pole (`f64`, to rounding).
#[test]
fn a_pole_leaves_its_exponential_to_one_half_and_closes_its_complement_beyond() {
    let frames = |n: f64| Seconds::new(n / RATE);
    // The figures are compared to the closed forms to a few ulps, since the closed forms here are
    // the platform's functions and the pole's are `libm`'s.
    let ulps = |got: f64, want: f64| (got - want).abs() <= 4.0 * f64::EPSILON * want.abs();
    let OnePole::Decay(r) = OnePole::<f64>::from_time_constant(Some(frames(1.0)), rate()) else {
        panic!("a time constant of one frame decays")
    };
    assert!(ulps(r, (-1.0f64).exp()), "{r}");
    let OnePole::Coefficient(c) = OnePole::<f64>::from_time_constant(Some(frames(3.0)), rate())
    else {
        panic!("a time constant of three frames closes")
    };
    assert!(ulps(c, -(-1.0f64 / 3.0).exp_m1()), "{c}");
    assert_eq!(
        OnePole::<f64>::from_time_constant(Some(Seconds::ZERO), rate()),
        OnePole::<f64>::INSTANT
    );
    assert_eq!(
        OnePole::<f64>::from_time_constant(None, rate()),
        OnePole::<f64>::HOLD
    );
    for n in [0.5, 1.0, 1.4, 1.5, 3.0, 100.0] {
        let mut state = OnePoleState::new(0.3);
        let got = OnePole::<f64>::from_time_constant(Some(frames(n)), rate()).step(&mut state, 1.1);
        let want = 1.1 + (0.3 - 1.1) * (-1.0 / n).exp();
        assert!((got - want).abs() < 1e-15, "{n} frames: {got} vs {want}");
    }
}

/// A hostile time reads as the coefficient's edges: a NaN, negative or zero time is instant and an
/// time of `None` (no limit) holds, at every rate, a sub-hertz one included.
#[test]
fn a_nan_or_negative_time_is_instant_and_none_holds() {
    for rate in [44_100.0, 48_000.0, 96_000.0, 0.5] {
        let rate = SampleRate::new(rate).unwrap();
        for instant in [f64::NAN, -1.0, f64::NEG_INFINITY, -0.0, 0.0] {
            assert_eq!(
                OnePole::<f64>::from_time_constant(Some(Seconds::new(instant)), rate),
                OnePole::INSTANT,
                "{instant} at {rate:?}"
            );
        }
        assert_eq!(
            OnePole::<f64>::from_time_constant(None, rate),
            OnePole::HOLD,
            "at {rate:?}"
        );
        // The largest finite time is a finite number of frames at a rate under 1 Hz, whose
        // coefficient `-expm1` keeps as the `1e-308` it is, where `1 - exp` would round it to 0.
        let longest = OnePole::<f64>::from_time_constant(Some(Seconds::new(f64::MAX)), rate);
        if rate.get() > 1.0 {
            assert_eq!(longest, OnePole::HOLD, "at {rate:?}");
        } else {
            assert!(longest.coefficient() < 1e-300, "at {rate:?}");
        }
    }
}

/// A cutoff that is not above zero holds, and one at the rate over two pi is a time constant of one
/// frame.
#[test]
fn a_cutoff_not_above_zero_holds() {
    let rate = SampleRate::HZ_48000;
    for hz in [0.0, -0.0, -100.0, f64::NAN, f64::NEG_INFINITY] {
        assert_eq!(
            OnePole::<f64>::from_cutoff(Hz::new(hz), rate),
            OnePole::HOLD,
            "{hz}"
        );
    }
    let one_frame = OnePole::<f64>::from_cutoff(Hz::new(48_000.0 / core::f64::consts::TAU), rate);
    let OnePole::Decay(r) = one_frame else {
        panic!("a cutoff of fs / 2 pi decays")
    };
    assert!((r - (-1.0f64).exp()).abs() <= 4.0 * f64::EPSILON, "{r}");
}

/// A target that is NaN or infinite is ignored in both forms: the value stays where it was and the
/// steps after it follow the finite targets, where a NaN would have latched.
#[test]
fn a_target_that_is_not_finite_is_ignored() {
    let rate = SampleRate::HZ_48000;
    for pole in [
        OnePole::<f32>::from_time_constant(Some(Seconds::new(0.01)), rate),
        OnePole::<f32>::from_time_constant(Some(Seconds::new(1e-6)), rate),
    ] {
        let mut state = OnePoleState::ZERO;
        pole.step(&mut state, 1.0);
        let before = state;
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(pole.step(&mut state, bad), before.get());
            assert_eq!(state, before, "{bad}");
        }
        let after = pole.step(&mut state, 1.0);
        assert!(after.is_finite() && after >= before.get());
    }
}

/// The decay and the coefficient of a pole are complements, whichever form it is stored in.
#[test]
fn the_coefficient_and_the_decay_are_complements() {
    for pole in [
        OnePole::Coefficient(0.25f64),
        OnePole::Decay(0.125),
        OnePole::HOLD,
        OnePole::INSTANT,
    ] {
        assert_eq!(pole.coefficient() + pole.decay(), 1.0, "{pole:?}");
    }
}

/// The f32 range extreme of the leave form: a time constant of a fraction of a frame at 192 kHz (a
/// step that leaves `r = exp(-1 / n)` of the gap, `n` frames), over 200 time constants from 0.05 to
/// 0.7 frames, so `r` runs from 2e-9 to 0.24. Four steps to 0 from 1 leave `r^4`. Each step is one
/// product: `r` is the `f64` design rounded once (a relative error of at most `2^-24`) and the
/// product rounds once more, so the state is `r^4` to `4 * 2 * 2^-24` relative, whatever `r` is: a
/// deterministic bound with no noise term. The coefficient `c = 1 - r` rounded to f32 and applied
/// as `s + c (0 - s)` has an absolute error of up to `2^-25` in `1 - c`, so the relative error in
/// `r` is `2^-25 / r`, which is over 100 times the bound at the worst point of the sweep.
#[test]
fn an_f32_sub_frame_time_constant_keeps_its_retained_fraction_where_the_coefficient_form_loses_it()
{
    let rate = SampleRate::HZ_192000;
    let (mut stored, mut coefficient) = (0.0f64, 0.0f64);
    for i in 0..200 {
        let frames = 0.05 + 0.65 * f64::from(i) / 199.0;
        let tau = Seconds::new(frames / rate.get());
        let keep = (-1.0 / frames).exp();
        let pole = OnePole::<f32>::from_time_constant(Some(tau), rate);
        let c = OnePole::<f64>::from_time_constant(Some(tau), rate).coefficient() as f32;
        let (mut new, mut old) = (OnePoleState::new(1.0f32), 1.0f32);
        for _ in 0..4 {
            pole.step(&mut new, 0.0);
            old += c * (0.0 - old);
        }
        let want = keep.powi(4);
        stored = stored.max(((f64::from(new.get()) - want) / want).abs());
        coefficient = coefficient.max(((f64::from(old) - want) / want).abs());
    }
    assert!(stored <= 8.0 * 2f64.powi(-24), "leave form {stored:e}");
    assert!(
        coefficient > 100.0 * 8.0 * 2f64.powi(-24),
        "the coefficient form {coefficient:e} is not clearly worse than {stored:e}"
    );
}

/// An f32 one-pole of 100 s and of 300 s at 192 kHz (coefficients `5.2e-8` and `1.7e-8`, under
/// `2^-24`) reaches `1 - 1/e` of a unit step after `tau * rate` frames to within one frame's
/// advance, `c / e`, plus the value's own rounding, `2^-24`, because the part of each step the
/// value's ulp rounds off is carried into the next. The same recurrence without that part,
/// `s + c (1 - s)` in f32, adds less than half an ulp of the value from `s = 1/2` on and stalls
/// there, `0.13` short.
#[test]
fn a_compensated_f32_pole_reaches_one_minus_one_over_e_in_tau_frames_where_the_plain_recurrence_stalls()
 {
    let rate = SampleRate::HZ_192000;
    let want = 1.0 - (-1.0f64).exp();
    for tau in [100.0, 300.0] {
        let n = (tau * rate.get()) as u64;
        let pole = OnePole::<f32>::from_time_constant(Some(Seconds::new(tau)), rate);
        let OnePole::Coefficient(c) = pole else {
            panic!("{pole:?}")
        };
        assert!(f64::from(c) < 2f64.powi(-24), "{tau} s: c {c}");
        let (mut state, mut plain) = (OnePoleState::ZERO, 0.0f32);
        let mut frozen_at = None;
        for k in 0..n {
            pole.step(&mut state, 1.0);
            let next = plain + c * (1.0 - plain);
            if next == plain && frozen_at.is_none() {
                frozen_at = Some(k);
            }
            plain = next;
        }
        let bound = f64::from(c) * (-1.0f64).exp() + 2f64.powi(-24);
        let got = f64::from(state.get());
        assert!(
            (got - want).abs() <= bound,
            "{tau} s: {got} vs {want}, bound {bound:e}"
        );
        let stalled = f64::from(plain);
        assert!(
            frozen_at.is_some(),
            "{tau} s: the plain recurrence never froze"
        );
        assert!(
            (stalled - want).abs() > 0.1 && stalled <= 0.5 + 1e-6,
            "{tau} s: the plain recurrence reads {stalled}, not stalled at one half"
        );
    }
}

/// **A one-pole smoother built from `OnePole::from_time_constant` reaches `1 − e⁻¹`
/// of a unit step after `τ` seconds**, stepped per sample at `rate` and
/// per block through `OnePole::from_time_constant_over`.
#[test]
fn one_pole_step_response_reaches_one_minus_inverse_e_after_tau() {
    let want = 1.0 - (-1.0f64).exp();
    for (tau, rate) in [(0.01, 48_000.0), (0.5, 44_100.0), (2.0, 96_000.0)] {
        let c = OnePole::<f64>::from_time_constant(
            Some(Seconds::new(tau)),
            SampleRate::new(rate).unwrap(),
        )
        .coefficient();
        let n = Seconds::new(tau)
            .to_samples(SampleRate::new(rate).unwrap())
            .get();
        let mut y = 0.0f64;
        for _ in 0..n {
            y += c * (1.0 - y);
        }
        assert!((y - want).abs() < 1e-4, "τ {tau} at {rate}: {y}");
    }
    // Stepped once per 10 ms block, τ = 100 ms: ten steps.
    let c = OnePole::<f64>::from_time_constant_over(Some(Seconds::new(0.1)), Seconds::new(0.01))
        .coefficient();
    let mut y = 0.0f64;
    for _ in 0..10 {
        y += c * (1.0 - y);
    }
    assert!((y - want).abs() < 1e-5, "per block: {y}");
}

/// **A zero, negative or NaN time constant is instant (1); `None`, no limit,
/// holds (0); a step form's empty step moves nothing.** And a long
/// time constant keeps a coefficient above zero.
///
/// A zero smoothing time is instant, never frozen.
#[test]
fn one_pole_zero_time_is_instant_and_bad_input_is_defined() {
    let sample_rate = SampleRate::HZ_48000;
    for tau in [0.0, -0.0, -1.0, f64::NAN, f64::NEG_INFINITY] {
        assert_eq!(
            OnePole::<f64>::from_time_constant(Some(Seconds::new(tau)), sample_rate).coefficient(),
            1.0,
            "τ {tau}"
        );
        assert_eq!(
            OnePole::<f64>::from_time_constant_over(Some(Seconds::new(tau)), Seconds::new(0.01))
                .coefficient(),
            1.0
        );
        assert_eq!(
            OnePole::<f64>::from_time_constant_over(Some(Seconds::new(tau)), Seconds::new(0.0))
                .coefficient(),
            1.0
        );
    }
    assert_eq!(
        OnePole::<f64>::from_time_constant(None, sample_rate).coefficient(),
        0.0
    );
    for step in [0.0, -0.01, f64::NAN] {
        assert_eq!(
            OnePole::<f64>::from_time_constant_over(Some(Seconds::new(0.1)), Seconds::new(step))
                .coefficient(),
            0.0
        );
    }
    // 1000 s at 48 kHz: about 2.08e-8, not cancelled to 0.
    let long =
        OnePole::<f64>::from_time_constant(Some(Seconds::new(1_000.0)), sample_rate).coefficient();
    assert!((long * 48e6 - 1.0).abs() < 1e-6, "{long}");
    // Every finite positive input lands in [0, 1].
    for tau in [1e-9, 1e-3, 1.0, 1e6] {
        let c =
            OnePole::<f64>::from_time_constant(Some(Seconds::new(tau)), sample_rate).coefficient();
        assert!((0.0..=1.0).contains(&c), "τ {tau}: {c}");
    }
}

/// `OnePole::from_time_constant` has the coefficient of the closed form `-expm1(-1 / (tau * rate))` to `1e-15` relative and
/// `OnePole::from_time_constant_over` that of `-expm1(-step / tau)` to `1e-12` relative, both in `f64`; narrowed
/// once they are the closed form's `f32`.
#[test]
fn the_one_pole_coefficients_are_the_closed_form_in_f64() {
    for (tau, rate) in [
        (0.01_f64, 48_000.0_f64),
        (0.1, 44_100.0),
        (1_000.0, 96_000.0),
        (1e-5, 8_000.0),
    ] {
        let closed = -(-1.0 / (tau * rate)).exp_m1();
        let c = OnePole::<f64>::from_time_constant(
            Some(Seconds::new(tau)),
            SampleRate::new(rate).unwrap(),
        )
        .coefficient();
        assert!(
            ((c - closed) / closed).abs() <= 1e-15,
            "τ {tau}: {c} vs {closed}"
        );
        assert_eq!(c as f32, closed as f32);
        let step = 1.0 / rate;
        let closed_over = -(-step / tau).exp_m1();
        let over =
            OnePole::<f64>::from_time_constant_over(Some(Seconds::new(tau)), Seconds::new(step))
                .coefficient();
        assert!(
            ((over - closed_over) / closed_over).abs() <= 1e-12,
            "over, τ {tau}"
        );
        assert_eq!(over as f32, closed_over as f32);
    }
}

/// **The decay of a one-pole is `exp(-1 / (τ rate))`, to the exponential's digits**: a time
/// constant of a twentieth of a frame leaves `exp(-20) = 2.06e-9` of the gap, and instant and
/// holding times are 0 and 1.
#[test]
fn one_pole_leave_is_the_exponential_and_is_not_cancelled() {
    let sample_rate = SampleRate::HZ_48000;
    let tau = Seconds::new(0.05 / 48_000.0);
    let want = (-20.0f64).exp();
    assert!(
        (OnePole::<f64>::from_time_constant(Some(tau), sample_rate).decay() - want).abs()
            <= 4.0 * f64::EPSILON * want
    );
    for t in [0.0, -1.0, f64::NAN, f64::NEG_INFINITY] {
        assert_eq!(
            OnePole::<f64>::from_time_constant(Some(Seconds::new(t)), sample_rate).decay(),
            0.0,
            "τ {t}"
        );
    }
    assert_eq!(
        OnePole::<f64>::from_time_constant(None, sample_rate).decay(),
        1.0
    );
    for t in [1e-6, 1e-3, 0.1, 10.0] {
        let (c, r) = (
            OnePole::<f64>::from_time_constant(Some(Seconds::new(t)), sample_rate).coefficient(),
            OnePole::<f64>::from_time_constant(Some(Seconds::new(t)), sample_rate).decay(),
        );
        assert!((c + r - 1.0).abs() < 1e-15, "τ {t}: {c} + {r}");
    }
}

/// **A long time constant keeps its relative precision.** At `n = tau * rate = 1e9` frames the
/// coefficient is `x - x^2/2 + x^3/6` for `x = 1e-9`, to a relative `1e-12`; `1 - exp(-x)` is off by
/// the rounding of `exp(-x)` near 1, about `1e-16 / 1e-9`, which is over `1e-8` relative.
#[test]
fn a_long_time_constant_keeps_its_relative_precision() {
    let sample_rate = SampleRate::HZ_48000;
    let x = 1e-9f64;
    let series = x - x * x / 2.0 + x * x * x / 6.0;
    let tau = Seconds::new(1e9 / 48_000.0);
    let got = OnePole::<f64>::from_time_constant(Some(tau), sample_rate).coefficient();
    assert!(((got - series) / series).abs() < 1e-12, "{got} vs {series}");
    // The coefficient over a step of one frame is the same figure.
    let over = OnePole::<f64>::from_time_constant_over(Some(tau), Seconds::new(1.0 / 48_000.0))
        .coefficient();
    assert!(
        ((over - series) / series).abs() < 1e-12,
        "{over} vs {series}"
    );
    // The form this replaced fails the same bound.
    let naive = 1.0 - (-x).exp();
    assert!(((naive - series) / series).abs() > 1e-9, "{naive}");
}

/// A cutoff of `fs / (2 pi)` has a time constant of one frame: the pole is `exp(-1)` and the
/// coefficient its complement. The two sum to one, and a low cutoff at a high rate keeps its
/// relative precision where `1 - pole` has none.
#[test]
fn a_cutoff_one_pole_is_exp_minus_one_at_a_frame_and_keeps_its_precision() {
    let rate = SampleRate::HZ_48000;
    let fc = Hz::new(48_000.0 / core::f64::consts::TAU);
    assert!(
        (OnePole::<f64>::from_cutoff(fc, rate).decay() - (-1.0f64).exp()).abs() <= f64::EPSILON
    );
    let sum = OnePole::<f64>::from_cutoff(fc, rate).decay()
        + OnePole::<f64>::from_cutoff(fc, rate).coefficient();
    assert!((sum - 1.0).abs() <= f64::EPSILON);
    let rate = SampleRate::HZ_192000;
    for hz in [1.0, 1e-3] {
        let x = core::f64::consts::TAU * hz / rate.get();
        // `-expm1(-x) = x - x^2/2 + x^3/6 - x^4/24`, to a relative error under `x^4 / 120`.
        let series = x - x.powi(2) / 2.0 + x.powi(3) / 6.0 - x.powi(4) / 24.0;
        let got = OnePole::<f64>::from_cutoff(Hz::new(hz), rate).coefficient();
        assert!(
            ((got - series) / series).abs() < 1e-15,
            "{hz} Hz: {got} vs {series}"
        );
    }
    assert_eq!(
        OnePole::<f64>::from_cutoff(Hz::ZERO, rate).coefficient(),
        0.0
    );
    assert_eq!(OnePole::<f64>::from_cutoff(Hz::ZERO, rate).decay(), 1.0);
}

/// A struct holding a state derives `Default`: the default state is at 0 and steps like a fresh one,
/// with no remainder.
#[test]
fn the_default_state_starts_at_zero_with_no_remainder() {
    #[derive(Default)]
    struct Holder {
        state: OnePoleState<f64>,
    }
    let mut holder = Holder::default();
    assert_eq!(holder.state.get(), 0.0);
    let pole = OnePole::<f64>::from_coefficient(0.5);
    assert_eq!(pole.step(&mut holder.state, 1.0), 0.5);
    assert_eq!(pole.step(&mut holder.state, 1.0), 0.75);
}

/// A time constant of `None` has no limit, as the infinity it replaces: both forms are the hold, the
/// state never moves toward a target, and a finite time is not a hold.
#[test]
fn no_time_constant_holds_in_both_forms() {
    let rate = SampleRate::HZ_48000;
    assert_eq!(
        OnePole::<f64>::from_time_constant(None, rate),
        OnePole::HOLD
    );
    assert_eq!(
        OnePole::<f64>::from_time_constant_over(None, Seconds::new(0.01)),
        OnePole::HOLD
    );
    let pole = OnePole::<f64>::from_time_constant(None, rate);
    let mut state = OnePoleState::ZERO;
    for _ in 0..1_000 {
        assert_eq!(pole.step(&mut state, 1.0), 0.0);
    }
    assert_ne!(
        OnePole::<f64>::from_time_constant(Some(Seconds::new(1e3)), rate),
        OnePole::HOLD
    );
}
