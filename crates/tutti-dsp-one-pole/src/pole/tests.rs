use super::*;
use crate::testing::{assert_close, wide_signal};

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
    let pole = Pole::<f64>::from_coefficient(c);
    let mut state = Smoothed::at(y0);
    let got: Vec<f64> = (0..32).map(|_| pole.step(&mut state, t)).collect();
    let want: Vec<f64> = (1..=32).map(|n| t - (t - y0) * (1.0 - c).powi(n)).collect();
    assert_close(&got, &want, 2f64.powi(-45));
}

/// The `f32` step closes the coefficient of the gap: a tenth of the way up from 0 is `0.1_f32`'s
/// product, the full gap at 1 is the target, and none at 0 holds.
#[test]
fn an_f32_step_closes_the_coefficient_of_the_gap() {
    let step = |from: f32, to: f32, c: f64| {
        Pole::<f32>::from_coefficient(c).step(&mut Smoothed::at(from), to)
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
        let got = Pole::<f32>::from_coefficient(1.0).step(&mut Smoothed::at(state), target);
        assert_eq!(got.to_bits(), target.to_bits());
    }
}

/// A coefficient up to one half is kept as it is and one over it as its complement.
#[test]
fn a_coefficient_is_kept_to_one_half_and_its_complement_beyond() {
    assert_eq!(Pole::<f64>::from_coefficient(0.5), Pole::Closes(0.5));
    assert_eq!(Pole::<f64>::from_coefficient(0.75), Pole::Leaves(0.25));
    assert_eq!(Pole::<f64>::from_coefficient(1.0), Pole::INSTANT);
    assert_eq!(Pole::<f64>::from_coefficient(0.0), Pole::HOLD);
}

/// A time constant of up to 1.44 frames (a coefficient over one half) is a pole that leaves
/// `exp(-1 / n)` of the gap, and a longer one a pole that closes `1 - exp(-1 / n)`; each is a step
/// of the same one-pole (`f64`, to rounding).
#[test]
fn a_pole_leaves_its_exponential_to_one_half_and_closes_its_complement_beyond() {
    let frames = |n: f64| Seconds::new(n / RATE);
    assert_eq!(
        Pole::<f64>::of(frames(1.0), rate()),
        Pole::Leaves((-1.0f64).exp())
    );
    assert_eq!(
        Pole::<f64>::of(frames(3.0), rate()),
        Pole::Closes(-(-1.0f64 / 3.0).exp_m1())
    );
    assert_eq!(Pole::<f64>::of(Seconds::ZERO, rate()), Pole::<f64>::INSTANT);
    assert_eq!(
        Pole::<f64>::of(Seconds::new(f64::INFINITY), rate()),
        Pole::<f64>::HOLD
    );
    for n in [0.5, 1.0, 1.4, 1.5, 3.0, 100.0] {
        let mut state = Smoothed::at(0.3);
        let got = Pole::<f64>::of(frames(n), rate()).step(&mut state, 1.1);
        let want = 1.1 + (0.3 - 1.1) * (-1.0 / n).exp();
        assert!((got - want).abs() < 1e-15, "{n} frames: {got} vs {want}");
    }
}

/// A hostile time reads as the coefficient's edges: a NaN, negative or zero time is instant and an
/// infinite one holds, at every rate, a sub-hertz one included.
#[test]
fn a_nan_or_negative_time_is_instant_and_an_infinite_one_holds() {
    for rate in [44_100.0, 48_000.0, 96_000.0, 0.5] {
        let rate = SampleRate::new(rate).unwrap();
        for instant in [f64::NAN, -1.0, f64::NEG_INFINITY, -0.0, 0.0] {
            assert_eq!(
                Pole::<f64>::of(Seconds::new(instant), rate),
                Pole::INSTANT,
                "{instant} at {rate:?}"
            );
        }
        for hold in [f64::INFINITY, f64::MAX] {
            assert_eq!(
                Pole::<f64>::of(Seconds::new(hold), rate),
                Pole::HOLD,
                "{hold} at {rate:?}"
            );
        }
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
        let pole = Pole::<f32>::of(tau, rate);
        let c = tau.to_one_pole_coefficient(rate) as f32;
        let (mut new, mut old) = (Smoothed::at(1.0f32), 1.0f32);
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
/// value's ulp drops is carried into the next. The same recurrence with that part dropped,
/// `s + c (1 - s)` in f32, adds less than half an ulp of the value from `s = 1/2` on and stalls
/// there, `0.13` short.
#[test]
fn a_compensated_f32_pole_reaches_one_minus_one_over_e_in_tau_frames_where_the_plain_recurrence_stalls()
 {
    let rate = SampleRate::HZ_192000;
    let want = 1.0 - (-1.0f64).exp();
    for tau in [100.0, 300.0] {
        let n = (tau * rate.get()) as u64;
        let pole = Pole::<f32>::of(Seconds::new(tau), rate);
        let Pole::Closes(c) = pole else {
            panic!("{pole:?}")
        };
        assert!(f64::from(c) < 2f64.powi(-24), "{tau} s: c {c}");
        let (mut state, mut plain) = (Smoothed::ZERO, 0.0f32);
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
