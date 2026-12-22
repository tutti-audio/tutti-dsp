use core::num::NonZeroUsize;

use tutti_dsp_fixtures::dtft_magnitude;
use tutti_dsp_section::{FirstOrderState, Pole};
use tutti_units::{Hz, PerTripDecay, SampleRate, Seconds};

use super::*;

fn frames(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn pole(p: f64) -> Pole {
    Pole::new(p).unwrap()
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
                Some(Seconds::new(low)),
                Some(Seconds::new(low * ratio)),
                rate,
            )
            .unwrap();
            let [dc, nyquist] = a.rt60(frames(m), rate).map(Option::unwrap);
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
    let a = Absorption::new(PerTripDecay::new(0.93).unwrap(), pole(0.42));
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
    let a = Absorption::from_rt60(
        frames(1_000),
        Some(Seconds::new(3.0)),
        Some(Seconds::new(3.0)),
        rate,
    )
    .unwrap();
    assert_eq!(a.pole(), Pole::ZERO);
    let forever = Absorption::from_rt60(frames(1_000), None, None, rate).unwrap();
    assert_eq!(forever, Absorption::LOSSLESS);
    assert_eq!(forever.rt60(frames(1_000), rate), [None; 2]);
}

/// The refusals are named and nothing is clamped.
#[test]
fn a_design_that_cannot_exist_is_refused() {
    let rate = SampleRate::HZ_48000;
    let ok = Some(Seconds::new(1.0));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let bad = Some(Seconds::new(bad));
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
        Absorption::from_rt60(
            frames(10),
            Some(Seconds::new(1.0)),
            Some(Seconds::new(2.0)),
            rate
        ),
        Err(AbsorptionError::HighLongerThanLow {
            low: Some(Seconds::new(1.0)),
            high: Some(Seconds::new(2.0))
        })
    );
    // No limit is longer than any time: a high of `None` is longer than a low that is a time.
    assert_eq!(
        Absorption::from_rt60(frames(10), Some(Seconds::new(1.0)), None, rate),
        Err(AbsorptionError::HighLongerThanLow {
            low: Some(Seconds::new(1.0)),
            high: None
        })
    );
}

/// A decay at Nyquist too short for a pole an `f32` holds gets the largest pole under one, and still
/// decays far faster at Nyquist than at DC (longer than the 0.05 s asked: the clamp).
#[test]
fn a_pole_never_passes_the_largest_f32_below_one() {
    let rate = SampleRate::HZ_48000;
    let a = Absorption::from_rt60(
        frames(20_000),
        Some(Seconds::new(10.0)),
        Some(Seconds::new(0.05)),
        rate,
    )
    .unwrap();
    assert_eq!(a.pole().get(), 1.0 - 2.0f64.powi(-24));
    assert_eq!(a.pole().get() as f32 as f64, a.pole().get());
    let [dc, nyquist] = a.rt60(frames(20_000), rate).map(Option::unwrap);
    assert!((dc.get() / 10.0 - 1.0).abs() < 1e-9 && nyquist.get() > 0.05 && nyquist.get() < 0.5);
}

const CROSSOVER: [Hz; 2] = [Hz::new(300.0), Hz::new(3_000.0)];

fn three_bands(m: usize, times: [f64; 3], rate: SampleRate) -> Absorption {
    Absorption::from_band_rt60(
        frames(m),
        times.map(|t| Some(Seconds::new(t))),
        CROSSOVER,
        rate,
    )
    .unwrap()
}

/// The three-band absorption has the decays asked for at DC and at Nyquist exactly, at lengths from a
/// millisecond to two seconds and rates from 8 kHz to 192 kHz, and between them the mid gain times each
/// shelf's analog prototype, `|S_low| = sqrt((W^2 + A^2) / (W^2 + A^-2))` and `|S_high| = sqrt((1 + A^2 W^2) /
/// (1 + W^2 / A^2))` (`A` the root of the gain ratio, `W = tan(w / 2) / tan(w_c / 2)`), whose gain at the
/// crossover is `A`.
#[test]
fn the_three_bands_decay_as_asked_and_follow_the_shelves() {
    use core::f64::consts::PI;
    for (hz, m) in [
        (8_000.0, 17),
        (44_100.0, 1_031),
        (48_000.0, 5_393),
        (192_000.0, 20_001),
    ] {
        let rate = SampleRate::new(hz).unwrap();
        let times = [8.0, 2.0, 0.3];
        let a = three_bands(m, times, rate);
        let [dc, nyquist] = a.rt60(frames(m), rate).map(Option::unwrap);
        assert!((dc.get() / times[0] - 1.0).abs() < 1e-9, "{hz} Hz: {dc:?}");
        assert!(
            (nyquist.get() / times[2] - 1.0).abs() < 1e-8,
            "{hz} Hz: {nyquist:?}"
        );
        let per_trip = |t: f64| 3.0 * m as f64 / (t * hz);
        let [gl, gm, gh] = times.map(|t| libm::pow(10.0, -per_trip(t)));
        let wc = CROSSOVER.map(|f| 2.0 * PI * f.get() / hz);
        for k in 1..64 {
            let w = PI * f64::from(k) / 64.0;
            let low = {
                let (a2, big) = (gl / gm, libm::tan(w / 2.0) / libm::tan(wc[0] / 2.0));
                libm::sqrt((big * big + a2) / (big * big + 1.0 / a2))
            };
            let high = {
                let (a2, big) = (gh / gm, libm::tan(w / 2.0) / libm::tan(wc[1] / 2.0));
                libm::sqrt((1.0 + a2 * big * big) / (1.0 + big * big / a2))
            };
            let want = gm * low * high;
            assert!(
                (a.magnitude(w) / want - 1.0).abs() < 1e-10,
                "{hz} Hz, M {m}, w {w}: {} against {want}",
                a.magnitude(w)
            );
            // No frequency is slower than DC.
            assert!(a.magnitude(w) <= a.gain().get());
        }
    }
}

/// The magnitude is that of the impulse response of the filter the absorption makes: the mid gain
/// through the two shelves, run as a recurrence.
#[test]
fn the_three_band_magnitude_is_that_of_the_impulse_response() {
    let rate = SampleRate::HZ_48000;
    let a = three_bands(1_000, [3.0, 1.0, 0.2], rate);
    let (mid, low, high) = a.sections::<f64>().unwrap();
    let (mut s1, mut s2) = (FirstOrderState::default(), FirstOrderState::default());
    let h: Vec<f64> = (0..20_000)
        .map(|n| mid * high.tick(&mut s2, low.tick(&mut s1, if n == 0 { 1.0 } else { 0.0 })))
        .collect();
    for k in 0..=24 {
        let w = core::f64::consts::PI * f64::from(k) / 24.0;
        let (got, want) = (a.magnitude(w), dtft_magnitude(&h, w));
        assert!((got - want).abs() < 1e-12, "w = {w}: {got} against {want}");
    }
}

/// `dc_group_delay` is the slope of the phase at DC, and `peak_group_delay` is at least the group delay
/// at every frequency, from the phase of the shelves.
#[test]
fn the_group_delays_are_the_phase_slope_and_its_bound() {
    use core::f64::consts::PI;
    for (hz, m, times) in [
        (48_000.0, 1_031, [3.0, 2.0, 1.2]),
        (48_000.0, 1_031, [8.0, 0.05, 0.05]),
        (192_000.0, 20_000, [8.0, 0.3, 0.05]),
    ] {
        let rate = SampleRate::new(hz).unwrap();
        let a = three_bands(m, times, rate);
        let (_, low, high) = a.sections::<f64>().unwrap();
        let phase = |w: f64| {
            let f = Hz::new(w * hz / (2.0 * PI));
            let (l, h) = (low.response(f, rate), high.response(f, rate));
            let z = l * h;
            libm::atan2(z.im, z.re)
        };
        let tau = |w: f64| {
            let dw = 1e-6;
            -(phase(w + dw) - phase(w - dw)) / (2.0 * dw)
        };
        // The phase at DC is odd, so a one-sided difference there.
        let dc = -(phase(1e-6) - phase(0.0)) / 1e-6;
        assert!(
            (a.dc_group_delay().get() - dc).abs() < 1e-3 * (1.0 + dc.abs()),
            "{times:?}: {} against {dc}",
            a.dc_group_delay().get()
        );
        let bound = a.peak_group_delay().get();
        for k in 1..400 {
            let w = PI * f64::from(k) / 400.0;
            assert!(
                tau(w) <= bound + 1e-6,
                "{times:?}, w {w}: {} past {bound}",
                tau(w)
            );
        }
        assert!(bound >= a.dc_group_delay().get());
    }
    // The one-pole's is its DC figure.
    let one = Absorption::new(PerTripDecay::new(0.9).unwrap(), pole(0.5));
    assert_eq!(one.peak_group_delay(), one.dc_group_delay());
}

/// What cannot be designed is named; a step of more than 40 dB a trip between bands is clamped to it; the
/// loop with every band `None` is lossless.
#[test]
fn three_bands_refuse_what_cannot_exist_and_hold_a_step() {
    let rate = SampleRate::HZ_48000;
    let ok = [2.0, 1.0, 0.5].map(|t| Some(Seconds::new(t)));
    let designed =
        |t: [Option<Seconds>; 3], c: [Hz; 2]| Absorption::from_band_rt60(frames(1_000), t, c, rate);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        for band in 0..3 {
            let mut t = ok;
            t[band] = Some(Seconds::new(bad));
            assert!(matches!(
                designed(t, CROSSOVER),
                Err(AbsorptionError::Decay(_))
            ));
        }
    }
    for t in [[1.0, 2.0, 0.5], [2.0, 1.0, 1.5], [1.0, 2.0, 3.0]] {
        let t = t.map(|t| Some(Seconds::new(t)));
        assert_eq!(
            designed(t, CROSSOVER),
            Err(AbsorptionError::Bands {
                low: t[0],
                mid: t[1],
                high: t[2]
            })
        );
    }
    for c in [
        [Hz::new(4_000.0), Hz::new(300.0)],
        [Hz::new(300.0), Hz::new(300.0)],
        [Hz::new(0.0), Hz::new(300.0)],
        [Hz::new(300.0), Hz::new(24_000.0)],
    ] {
        assert_eq!(
            designed(ok, c),
            Err(AbsorptionError::Crossover {
                low: c[0],
                high: c[1]
            }),
            "{c:?}"
        );
    }
    assert!(matches!(
        designed(ok, [Hz::new(300.0), Hz::new(f64::NAN)]),
        Err(AbsorptionError::Crossover { .. })
    ));
    // 8 s, then 50 ms: on 8000 frames at 48 kHz a trip is 167 ms, which asks 220 dB of the mid band and
    // again of the high one; each is kept 40 dB (two decades) below the band under it.
    let a = Absorption::from_band_rt60(
        frames(8_000),
        [8.0, 0.05, 0.05].map(|t| Some(Seconds::new(t))),
        CROSSOVER,
        rate,
    )
    .unwrap();
    let (mid, _, _) = a.sections::<f64>().unwrap();
    assert!(
        (mid / a.gain().get() - 0.01).abs() < 1e-12,
        "{}",
        mid / a.gain().get()
    );
    assert!((a.magnitude(libm::acos(-1.0)) / mid - 0.01).abs() < 1e-12);
    let [dc, _] = a.rt60(frames(8_000), rate).map(Option::unwrap);
    assert!((dc.get() / 8.0 - 1.0).abs() < 1e-9);
    let lossless = designed([None; 3], CROSSOVER).unwrap();
    assert!(lossless.is_lossless());
    assert_eq!(lossless.rt60(frames(1_000), rate), [None; 2]);
    assert!(
        !a.is_lossless()
            && !Absorption::new(PerTripDecay::new(0.5).unwrap(), Pole::ZERO).is_lossless()
    );
    assert!(Absorption::LOSSLESS.is_lossless());
}

/// `circle_gain(s)` is the supremum of the filter's transfer function on the circle of radius `1 / s`,
/// and `weighted_sum(s)` is the sum of the impulse response in absolute value weighted by `s^n`: each is
/// read off the impulse response run as a recurrence, the first by scanning the circle (which it
/// bounds from above and meets, at the real axis) and the second as the sum itself; a pole on or
/// outside the circle gives `None`.
#[test]
fn the_circle_gain_and_the_weighted_sum_are_those_of_the_impulse_response() {
    let rate = SampleRate::HZ_48000;
    for times in [
        [3.0, 1.0, 0.2],
        [8.0, 0.05, 0.05],
        [0.4, 0.4, 0.4],
        [3.0, 2.0, 1.0],
        [3.0, 3.0, 0.05],
    ] {
        let a = three_bands(1_031, times, rate);
        let (mid, low, high) = a.sections::<f64>().unwrap();
        let (mut s1, mut s2) = (FirstOrderState::default(), FirstOrderState::default());
        let h: Vec<f64> = (0..8_000)
            .map(|n| mid * high.tick(&mut s2, low.tick(&mut s1, if n == 0 { 1.0 } else { 0.0 })))
            .collect();
        for s in [1.0, 1.0005, 1.002] {
            let (Some(circle), Some(sum)) = (a.circle_gain(s), a.weighted_sum(s)) else {
                panic!("{times:?} {s}: the poles are inside")
            };
            let weighted = |theta: f64| {
                let (mut re, mut im, mut w) = (0.0, 0.0, 1.0);
                for (n, &x) in h.iter().enumerate() {
                    re += x * w * libm::cos(theta * n as f64);
                    im -= x * w * libm::sin(theta * n as f64);
                    w *= s;
                }
                libm::sqrt(re * re + im * im)
            };
            let scanned = (0..=64)
                .map(|k| weighted(core::f64::consts::PI * f64::from(k) / 64.0))
                .fold(0.0, f64::max);
            assert!(
                scanned <= circle * (1.0 + 1e-9),
                "{times:?} {s}: {scanned} past {circle}"
            );
            assert!(
                circle <= scanned * (1.0 + 1e-6),
                "{times:?} {s}: {circle} is no tight bound of {scanned}"
            );
            let mut w = 1.0;
            let l1: f64 = h
                .iter()
                .map(|x| {
                    let t = x.abs() * w;
                    w *= s;
                    t
                })
                .sum();
            assert!(
                l1 <= sum * (1.0 + 1e-9) && sum <= l1 * (1.0 + 1e-6),
                "{times:?} {s}: {l1} {sum}"
            );
        }
    }
    // A pole outside the circle of radius `1 / s` has no gain there.
    let a = Absorption::new(PerTripDecay::new(0.9).unwrap(), pole(0.99));
    assert_eq!(a.circle_gain(1.02), None);
    assert_eq!(a.weighted_sum(1.02), None);
    assert!(a.circle_gain(1.005).is_some());
}
