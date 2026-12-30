use super::*;
use crate::{AllPassFilter, AllPassForm};
use core::f64::consts::TAU;
use core::num::NonZeroUsize;
use tutti_dsp_fixtures::{dtft, dtft_magnitude, impulse};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::AllPassCoefficient;

fn order(n: u8) -> ThiranOrder {
    ThiranOrder::new(n).unwrap()
}

fn span(d: f64) -> SampleSpan {
    SampleSpan::new(d).unwrap()
}

fn thiran(n: u8, d: f64) -> ThiranAllPass<f64> {
    ThiranAllPass::new(order(n), span(d)).unwrap()
}

/// The impulse response of the order `n`, delay `d` filter, `len` frames long.
fn response(n: u8, d: f64, len: usize) -> Vec<f64> {
    let mut h = impulse::<f64>(len);
    thiran(n, d).process(&mut h);
    h
}

/// The group delay at `w` of the impulse response `h`:
/// `Re(sum n h[n] e^{-jwn} / sum h[n] e^{-jwn})`.
fn group_delay(h: &[f64], w: f64) -> f64 {
    let nh: Vec<f64> = h.iter().enumerate().map(|(n, &x)| n as f64 * x).collect();
    let (hr, hi) = dtft(h, w);
    let (nr, ni) = dtft(&nh, w);
    (nr * hr + ni * hi) / (hr * hr + hi * hi)
}

/// `ThiranOrder` keeps the range-checked shape of `tutti_units::Unit`.
#[test]
fn an_order_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: ThiranOrder::new,
        get: ThiranOrder::get,
        valid: &[1, 2, 8, 15, 16],
        invalid: &[0, 17, 18, 255],
    });
}

/// Order 1 is `a = (1 - D) / (1 + D)` (Smith, "Thiran Allpass Interpolators", at `N = 1`), and
/// `D = 1` is `a = 0`: a unit impulse delayed by one frame.
#[test]
fn the_first_order_coefficient_is_one_minus_d_over_one_plus_d() {
    for d in [0.1, 0.5, 1.0, 1.5, 3.0, 40.0] {
        let want = (1.0 - d) / (1.0 + d);
        assert!(
            (thiran(1, d).coefficients()[0] - want).abs() < 1e-15,
            "D = {d}"
        );
    }
    let h = response(1, 1.0, 5);
    assert_eq!(h, [0.0, 1.0, 0.0, 0.0, 0.0]);
}

/// Order 2, from the product formula by hand: `a_1 = -2 (D - 2) / (D + 1)` and
/// `a_2 = (D - 2)(D - 1) / ((D + 1)(D + 2))`. At `D = 2` both vanish: a delay of two frames.
#[test]
fn the_second_order_coefficients_are_the_product_formula_worked_out() {
    for d in [1.2, 1.7, 2.0, 2.4, 5.0] {
        let ap = thiran(2, d);
        let want = [
            -2.0 * (d - 2.0) / (d + 1.0),
            (d - 2.0) * (d - 1.0) / ((d + 1.0) * (d + 2.0)),
        ];
        for (got, want) in ap.coefficients().iter().zip(want) {
            assert!((got - want).abs() < 1e-14, "D = {d}: {got} vs {want}");
        }
    }
    assert_eq!(response(3, 3.0, 6), [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
}

/// The group delay at DC of the running filter is `D`: `sum n h[n] / sum h[n]` of its impulse
/// response (the filter's group delay at DC, read off what it outputs), for orders 1 to 5 and
/// delays around the order.
#[test]
fn the_group_delay_at_dc_is_the_delay() {
    for n in 1..=5u8 {
        for offset in [-0.4, 0.0, 0.3, 0.5, 1.5] {
            let d = f64::from(n) + offset;
            let h = response(n, d, 6000);
            let tau = group_delay(&h, 0.0);
            assert!((tau - d).abs() < 1e-9, "N = {n}, D = {d}: {tau}");
        }
    }
}

/// The magnitude is 1 at every frequency (the filter is all-pass), and the response has unit
/// energy (Parseval), measured on the running filter's impulse response.
#[test]
fn the_magnitude_is_one_at_every_frequency() {
    for n in 1..=6u8 {
        let d = f64::from(n) - 0.3;
        let h = response(n, d, 8000);
        for step in 0..=64 {
            let w = core::f64::consts::PI * f64::from(step) / 64.0;
            let m = dtft_magnitude(&h, w);
            assert!((m - 1.0).abs() < 1e-9, "N = {n}, w = {w}: {m}");
        }
        let energy: f64 = h.iter().map(|x| x * x).sum();
        assert!((energy - 1.0).abs() < 1e-9, "N = {n}: energy {energy}");
    }
}

/// Maximal flatness: the group delay misses `D` by a term in `w^(2N)`, so doubling the
/// frequency multiplies the miss by `2^(2N)`, for orders 1 to 3.
#[test]
fn the_group_delay_is_flat_to_the_power_of_twice_the_order() {
    for n in 1..=3u8 {
        let d = f64::from(n) + 0.4;
        let h = response(n, d, 20_000);
        let (w1, w2) = (0.05, 0.1);
        let (e1, e2) = (
            (group_delay(&h, w1) - d).abs(),
            (group_delay(&h, w2) - d).abs(),
        );
        let want = 2f64.powi(2 * i32::from(n));
        let ratio = e2 / e1;
        assert!(
            (ratio / want - 1.0).abs() < 0.15,
            "N = {n}: ratio {ratio} vs {want}"
        );
    }
}

/// The reflection coefficients of `1 + a_1 z^-1 + ... + a_N z^-N`, by the step-down recursion:
/// the polynomial has all its roots inside the unit circle iff every one is below 1 in magnitude
/// (the Schur-Cohn test).
fn reflection(a: &[f64]) -> Vec<f64> {
    let mut a = a.to_vec();
    let mut out = Vec::new();
    while let Some(&k) = a.last() {
        out.push(k);
        if k.abs() >= 1.0 {
            return out;
        }
        let m = a.len();
        a = (0..m - 1)
            .map(|i| (a[i] - k * a[m - 2 - i]) / (1.0 - k * k))
            .collect();
    }
    out
}

/// The denominator is stable (poles inside the unit circle) for every `D > N - 1` and unstable
/// below it: delays just above `N - 1`, around `N` and far above are inside the circle, and a
/// design (made past the guard of the type) just under `N - 1` is not.
#[test]
fn the_poles_are_inside_the_circle_exactly_above_n_minus_one() {
    for n in 1..=8u8 {
        let base = f64::from(n) - 1.0;
        for d in [base + 0.01, base + 0.5, base + 1.0, base + 3.0, base + 60.0] {
            let ap = thiran(n, d);
            let k = reflection(ap.coefficients());
            assert!(
                k.iter().all(|k| k.abs() < 1.0),
                "N = {n}, D = {d}: reflections {k:?}"
            );
        }
        // Just below the limit: the same product, past the guard.
        let a = design(usize::from(n), base - 0.01);
        assert!(
            reflection(&a[..usize::from(n)])
                .iter()
                .any(|k| k.abs() >= 1.0),
            "N = {n}: stable below the limit"
        );
    }
}

/// A delay at or under `order - 1` is refused at the call, by name, in `new` and in `retarget`,
/// and a refused `retarget` keeps the delay.
#[test]
fn a_delay_at_or_under_order_minus_one_is_refused_by_name() {
    assert_eq!(
        ThiranAllPass::<f64>::new(order(3), span(2.0)).unwrap_err(),
        ThiranError::TooShort {
            order: 3,
            delay: 2.0
        }
    );
    assert!(ThiranAllPass::<f64>::new(order(1), span(0.0)).is_err());
    assert!(ThiranAllPass::<f64>::new(order(3), span(2.0001)).is_ok());
    let mut ap = thiran(2, 1.5);
    assert!(ap.retarget(span(1.0)).is_err());
    assert_eq!(ap.delay(), span(1.5));
    assert!(ap.retarget(span(1.25)).is_ok());
    assert_eq!(ap.delay(), span(1.25));
}

/// Order 1 is the one-frame lattice all-pass with `g = -a`: the two give the same impulse
/// response (a Schroeder lattice of `D = 1` has `H = (z^-1 - g) / (1 - g z^-1)`).
#[test]
fn order_one_is_the_one_frame_lattice() {
    for d in [0.3, 0.8, 1.4, 2.5] {
        let a = (1.0 - d) / (1.0 + d);
        let mut lattice = AllPassFilter::<f64>::new(
            AllPassForm::Lattice,
            NonZeroUsize::MIN,
            AllPassCoefficient::new(-a).unwrap(),
        );
        let mut want = impulse::<f64>(40);
        lattice.process(&mut want);
        let got = response(1, d, 40);
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-14, "D = {d}");
        }
    }
}

/// A delay that is an integer is a pure delay of that many frames, at every order from 1 to
/// the delay (each `a_k` has a zero factor).
#[test]
fn an_integer_delay_at_the_order_is_a_pure_delay() {
    for n in 1..=8u8 {
        let mut h = vec![0.0; 12];
        h[usize::from(n)] = 1.0;
        assert_eq!(response(n, f64::from(n), 12), h, "N = {n}");
    }
}

/// A NaN in the input is passed on in its block and the filter starts the next one from silence;
/// retargeting keeps the state and the coefficients follow the delay.
#[test]
fn a_non_finite_block_resets_the_state_after_it() {
    let mut ap = thiran(3, 3.2);
    let mut block = [1.0, f64::NAN, 0.0, 0.0];
    ap.process(&mut block);
    assert!(block[1].is_nan());
    assert!(ap.is_finite());
    let mut next = impulse::<f64>(8);
    ap.process(&mut next);
    assert_eq!(next, response(3, 3.2, 8));
}

/// A retarget keeps the state: the response after it continues from what the filter had seen, so
/// a fresh filter at the new delay would output silence for it.
#[test]
fn a_retarget_keeps_the_state() {
    let mut ap = thiran(2, 2.3);
    let mut x = [1.0, 0.0];
    ap.process(&mut x);
    ap.retarget(span(2.7)).unwrap();
    let mut tail = [0.0; 4];
    ap.process(&mut tail);
    assert!(tail.iter().any(|&v| v != 0.0));
}

/// An `f32` filter of order 1 to 3 runs the same response as the `f64` one to single precision.
#[test]
fn an_f32_filter_follows_the_f64_one() {
    let mut a32 = ThiranAllPass::<f32>::new(order(3), span(3.4)).unwrap();
    let mut x32 = impulse::<f32>(200);
    a32.process(&mut x32);
    let h = response(3, 3.4, 200);
    for (g, w) in x32.iter().zip(&h) {
        assert!((f64::from(*g) - w).abs() < 1e-5);
    }
}

/// Every design the constructor accepts, from just above `N - 1` to 20000 frames, stays bounded:
/// an all-pass of magnitude 1 on full-scale sines and noise puts out under 3.
fn assert_accepted_designs_stay_bounded<F: Real>() {
    let frames = 24_000;
    let sine = |f: f64| {
        (0..frames)
            .map(|t| (TAU * f * f64::from(t) / 48_000.0).sin())
            .collect::<Vec<_>>()
    };
    let signals = [
        sine(50.0),
        sine(440.0),
        tutti_dsp_fixtures::noise(24_000, 3),
    ];
    for n in 1..=16u8 {
        let mut d = f64::from(n) - 0.9;
        while d < 20_000.0 {
            if let Ok(filter) = ThiranAllPass::<F>::new(order(n), span(d)) {
                for x in &signals {
                    let mut filter = filter.clone();
                    let peak = x.iter().fold(0.0f64, |peak, &x| {
                        let y: f64 = filter.tick(F::from_design(x)).into();
                        if y.abs() <= peak { peak } else { y.abs() }
                    });
                    assert!(peak <= 3.0, "order {n}, delay {d}: {peak}");
                }
            }
            d = d * 1.2 + 0.1;
        }
    }
}

#[test]
fn every_accepted_design_stays_bounded_in_f32() {
    assert_accepted_designs_stay_bounded::<f32>();
}

#[test]
fn every_accepted_design_stays_bounded_in_f64() {
    assert_accepted_designs_stay_bounded::<f64>();
}

#[test]
fn a_delay_within_half_a_frame_of_the_order_is_accepted() {
    for n in 1..=16u8 {
        for step in 0..=20 {
            let d = f64::from(n) - 0.5 + 0.05 * f64::from(step);
            assert!(
                ThiranAllPass::<f32>::new(order(n), span(d)).is_ok(),
                "f32 {n} {d}"
            );
            assert!(
                ThiranAllPass::<f64>::new(order(n), span(d)).is_ok(),
                "f64 {n} {d}"
            );
        }
    }
}

/// A delay far above the order is refused by name, and a refused retarget keeps the filter as it
/// was.
#[test]
fn a_design_that_is_not_stable_in_its_float_is_refused() {
    let unstable = |order, delay| ThiranError::Unstable { order, delay };
    assert_eq!(
        ThiranAllPass::<f32>::new(order(8), span(100.0)).unwrap_err(),
        unstable(8, 100.0)
    );
    assert_eq!(
        ThiranAllPass::<f64>::new(order(16), span(1_000.0)).unwrap_err(),
        unstable(16, 1_000.0)
    );
    let mut filter = ThiranAllPass::<f32>::new(order(4), span(4.2)).unwrap();
    let before = filter.coefficients().to_vec();
    assert_eq!(filter.retarget(span(4_000.0)), Err(unstable(4, 4_000.0)));
    assert_eq!(filter.coefficients(), before);
    assert_eq!(filter.delay(), span(4.2));
}

/// What [`PoleBound`] finds for the delay `d` of order `n`, rounded as a filter in `F` runs it, or
/// `None` where the filter is refused.
fn bound<F: Real + Into<f64>>(n: u8, d: f64) -> Option<PoleBound> {
    ThiranAllPass::<F>::new(order(n), span(d)).ok()?;
    let a = design_in::<F>(usize::from(n), d).map(Into::into);
    Some(PoleBound::new(&a[..usize::from(n)], 0.0))
}

/// [`ThiranAllPass::tail`] takes the ends of the delays that filled the memory for all between
/// them: neither figure falls as a delay moves away from the order.
fn assert_figures_rise_away_from_the_order<F: Real + Into<f64>>() {
    for n in 1..=16u8 {
        let base = f64::from(n);
        let below = (1..400).map(|i| base - f64::from(i) / 400.0);
        let above = (0..600).map(|i| base + f64::from(i * i) / 2_000.0);
        for side in [below.collect::<Vec<_>>(), above.collect()] {
            let (mut radius, mut weight) = (0.0, 0.0);
            for d in side {
                let Some(found) = bound::<F>(n, d) else {
                    continue;
                };
                assert!(
                    found.radius >= radius - 1e-8,
                    "order {n} at {d}: the radius"
                );
                assert!(
                    found.weight >= weight - 1e-8,
                    "order {n} at {d}: the weight"
                );
                (radius, weight) = (found.radius, found.weight);
            }
        }
    }
}

#[test]
fn the_figures_of_the_tail_rise_away_from_the_order() {
    assert_figures_rise_away_from_the_order::<f32>();
    assert_figures_rise_away_from_the_order::<f64>();
}

/// A delay changed with sound inside counts until the filter is silenced or changed while silent:
/// the tail is longer than either delay's own.
#[test]
fn a_delay_changed_with_sound_inside_lengthens_the_tail() {
    let floor = Db::new(-90.0);
    let frames = |filter: &ThiranAllPass<f64>| filter.tail(floor).samples().expect("a figure");
    for (n, from, to) in [
        (1, 0.2, 1.3),
        (3, 3.6, 2.7),
        (8, 7.4, 8.1),
        (16, 15.1, 16.5),
    ] {
        let (old, new) = (frames(&thiran(n, from)), frames(&thiran(n, to)));
        let mut filter = thiran(n, from);
        filter.tick(1.0);
        filter.retarget(span(to)).unwrap();
        let changed = frames(&filter);
        assert!(
            changed > old.max(new),
            "order {n}: {changed:?} {old:?} {new:?}"
        );
        // A change back keeps it: both have been in the memory.
        filter.retarget(span(from)).unwrap();
        assert!(frames(&filter) >= changed, "order {n}");
        filter.reset();
        assert_eq!(frames(&filter), old, "order {n}");
        filter.retarget(span(to)).unwrap();
        assert_eq!(frames(&filter), new, "order {n}: changed while silent");
    }
}

/// What [`ThiranAllPass::retarget`] warns of: a filter stable at both delays, swung between them
/// each frame, grows without end.
#[test]
fn swinging_the_delay_each_frame_makes_the_memory_grow() {
    let mut filter = thiran(4, 3.001);
    let mut peak = 0.0f64;
    for frame in 0..4_000 {
        let delay = if frame % 2 == 0 { 3.001 } else { 6.0 };
        filter.retarget(span(delay)).unwrap();
        // A full-scale input whose sign has no period of the swing's.
        let x = if (frame * frame + frame / 3) % 7 < 3 {
            1.0
        } else {
            -1.0
        };
        peak = peak.max(filter.tick(x).abs());
    }
    assert!(peak > 1e12, "{peak}");
}

/// Silence may leave the memory short of 0 for ever, and a skipper then asks for the tail at every
/// block it skips: `advance` empties it.
#[test]
fn a_skipped_filter_is_at_rest() {
    let mut filter = ThiranAllPass::<f32>::new(order(4), span(4.2)).unwrap();
    filter.tick(1.0);
    StatefulProcessor::advance(&mut filter, Samples::new(0));
    assert!(!filter.is_at_rest());
    StatefulProcessor::advance(&mut filter, Samples::new(64));
    assert!(filter.is_at_rest());
}

/// The tail that is kept is for one floor, one delay and one memory.
#[test]
fn the_tail_kept_is_dropped_with_what_it_was_for() {
    let floor = Db::new(-60.0);
    let new_at = |d: f64| ThiranAllPass::<f64>::new(order(8), span(d)).unwrap();
    let (near, far) = (new_at(8.0).tail(floor), new_at(12.0).tail(floor));
    assert_ne!(near, far);
    let mut filter = new_at(8.0);
    assert_eq!(filter.tail(floor), near);
    assert_eq!(
        filter.tail(Db::new(-120.0)),
        new_at(8.0).tail(Db::new(-120.0))
    );
    assert_eq!(filter.tail(floor), near);
    filter.retarget(span(12.0)).unwrap();
    assert_eq!(filter.tail(floor), far);
    // With a memory, the delay it was filled at still counts, until a reset.
    filter.tick(1.0);
    filter.retarget(span(8.0)).unwrap();
    assert_ne!(filter.tail(floor), near);
    filter.reset();
    assert_eq!(filter.tail(floor), near);
}
