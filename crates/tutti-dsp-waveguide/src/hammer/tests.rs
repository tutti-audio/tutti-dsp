use core::f64::consts::PI;

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_fixtures::noise;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;

/// The force of the hammer's last frame, for the contact times of a note.
pub(crate) fn force(h: &Hammer) -> f64 {
    h.force
}

fn rate(hz: f64) -> SampleRate {
    SampleRate::new(hz).unwrap()
}

fn load(z: f64) -> StringImpedance {
    StringImpedance::new(z).unwrap()
}

fn speed(v: f64) -> StrikeSpeed {
    StrikeSpeed::new(v).unwrap()
}

/// A hammer of `mass` with a felt of `stiffness` and `exponent` that loses `hysteresis` of its
/// force in `tau` seconds.
fn hammer(mass: f64, stiffness: f64, exponent: f64, hysteresis: f64, tau: f64) -> HammerControls {
    HammerControls {
        mass: HammerMass::new(mass).unwrap(),
        felt: Felt {
            stiffness: FeltStiffness::new(stiffness).unwrap(),
            exponent: FeltExponent::new(exponent).unwrap(),
            hysteresis: FeltHysteresis::new(hysteresis).unwrap(),
            relaxation: FeltRelaxation::new(Seconds::new(tau)).unwrap(),
        },
    }
}

/// The contact of a hammer with a point nothing comes back to: its frames of force, the largest
/// force and the hammer's speed at its end.
struct Contact {
    frames: usize,
    peak: f64,
    speed: f64,
}

fn contact(controls: &HammerControls, v: f64, z: f64, fs: f64) -> Contact {
    let mut h = Hammer::new(rate(fs));
    h.strike(controls, speed(v));
    let mut c = Contact {
        frames: 0,
        peak: 0.0,
        speed: 0.0,
    };
    for _ in 0..(fs as usize) {
        let force = h.tick(0.0, load(z));
        if force == 0.0 {
            break;
        }
        c.frames += 1;
        c.peak = c.peak.max(force);
        c.speed = h.speed;
    }
    c
}

#[test]
fn the_values_keep_the_range_checked_shape() {
    macro_rules! check {
        ($t:ty, $lo:expr, $hi:expr) => {
            check_range_contract(&RangeContract {
                new: <$t>::new,
                get: <$t>::get,
                valid: &[$lo, ($lo + $hi) / 2.0, $hi],
                invalid: &[
                    $lo - 1e-9 - $lo.abs() * 1e-9,
                    $hi * 1.001,
                    f64::NAN,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                ],
            })
        };
    }
    check!(StrikeSpeed, 0.0, 10.0);
    check!(HammerMass, 5e-4, 0.1);
    check!(FeltStiffness, 1e2, 1e16);
    check!(FeltExponent, 1.0, 5.0);
    check!(FeltHysteresis, 0.0, 0.999);
    check!(StringImpedance, 0.1, 1e5);
    let seconds = Seconds::new;
    check_range_contract(&RangeContract {
        new: FeltRelaxation::new,
        get: FeltRelaxation::get,
        valid: &[seconds(0.0), seconds(1e-5), seconds(0.01)],
        invalid: &[seconds(-1e-9), seconds(0.010_001), seconds(f64::NAN)],
    });
}

/// A linear felt on a point that hardly moves is a mass on a spring: the contact is half a period,
/// `pi sqrt(m / K)`.
#[test]
fn a_linear_felt_on_a_rigid_point_is_half_a_period_of_contact() {
    let (m, k, fs) = (8.9e-3, 1e4, 48_000.0);
    let c = contact(&hammer(m, k, 1.0, 0.0, 0.0), 2.0, 1e5, fs);
    let want = PI * (m / k).sqrt() * fs;
    assert!((c.frames as f64 - want).abs() <= 1.0, "{} {want}", c.frames);
}

/// On a string so long that nothing comes back, a linear felt obeys
/// `xi'' + K / (2 Z) xi' + K / m xi = 0`: the contact is `pi / sqrt(K / m - (K / (4 Z))^2)`.
#[test]
fn a_linear_felt_on_an_endless_string_is_a_damped_half_period() {
    let (m, k, z, fs): (f64, f64, f64, f64) = (8.9e-3, 1e4, 6.0, 48_000.0);
    let c = contact(&hammer(m, k, 1.0, 0.0, 0.0), 2.0, z, fs);
    let damping = k / (4.0 * z);
    let want = PI / (k / m - damping * damping).sqrt() * fs;
    assert!((c.frames as f64 - want).abs() <= 1.0, "{} {want}", c.frames);
}

/// On a point that hardly moves the hammer's energy goes into the felt: the peak force is
/// `K ((p + 1) m v^2 / (2 K))^(p / (p + 1))` and the contact time goes as `v^(-(p-1)/(p+1))`.
#[test]
fn a_harder_blow_on_a_power_law_felt_is_stiffer_and_shorter() {
    let (m, k, p, fs): (f64, f64, f64, f64) = (8.9e-3, 1.35e10, 2.5, 768_000.0);
    let felt = hammer(m, k, p, 0.0, 0.0);
    let mut times = Vec::new();
    for v in [0.5, 2.0, 8.0] {
        let c = contact(&felt, v, 1e5, fs);
        let want = k * ((p + 1.0) * m * v * v / (2.0 * k)).powf(p / (p + 1.0));
        assert!((c.peak / want - 1.0).abs() < 0.01, "{v}: {} {want}", c.peak);
        times.push(c.frames as f64);
    }
    let ratio = 4.0f64.powf(-(p - 1.0) / (p + 1.0));
    for pair in times.windows(2) {
        assert!((pair[1] / pair[0] / ratio - 1.0).abs() < 0.02, "{times:?}");
    }
}

/// A linear felt with hysteresis on a rigid point: `m xi'' = -F`, `F = K (xi - eps w)`,
/// `tau w' = xi - w`, whose characteristic polynomial is
/// `tau s^3 + s^2 + (K tau / m) s + K (1 - eps) / m`, one real root and a pair. The force ends at
/// the first zero of `xi''`.
#[test]
fn a_linear_felt_with_hysteresis_is_its_third_order_solution() {
    let (m, k, eps, tau, v): (f64, f64, f64, f64, f64) = (8.9e-3, 1e4, 0.5, 1e-4, 2.0);
    // The real root by Newton from that of the elastic limit, and the pair from what is left.
    let (b, c, d) = (1.0 / tau, k / m, k * (1.0 - eps) / (m * tau));
    let mut r = -1.0 / tau;
    for _ in 0..100 {
        r -= (((r + b) * r + c) * r + d) / ((3.0 * r + 2.0 * b) * r + c);
    }
    let (p, q) = (b + r, -d / r);
    let (sigma, omega) = (-p / 2.0, (q - p * p / 4.0).sqrt());
    // `xi = a e^(r t) + e^(sigma t) (b cos + c sin)` with `xi(0) = 0`, `xi'(0) = v`, `xi''(0) = 0`.
    let sc = sigma * sigma - omega * omega;
    // With `b = -a`: `a (r - sigma) + omega c = v` and `a (r^2 - sc) + 2 sigma omega c = 0`.
    let det = (r - sigma) * 2.0 * sigma * omega - omega * (r * r - sc);
    let a = v * 2.0 * sigma * omega / det;
    let cc = -v * (r * r - sc) / det;
    let at = |t: f64| {
        let (e, f) = ((r * t).exp(), (sigma * t).exp());
        let (sin, cos) = (omega * t).sin_cos();
        let velocity =
            a * r * e + f * ((-a * sigma + cc * omega) * cos + (a * omega + cc * sigma) * sin);
        let acceleration = a * r * r * e
            + f * ((-a * sc + 2.0 * cc * sigma * omega) * cos
                + (2.0 * a * sigma * omega + cc * sc) * sin);
        (velocity, acceleration)
    };
    assert!((at(0.0).0 - v).abs() < 1e-9 && at(0.0).1.abs() < 1e-6);
    let mut end = 1e-5;
    while at(end).1 < 0.0 {
        end += 1e-8;
    }
    let fs = 384_000.0;
    let got = contact(&hammer(m, k, 1.0, eps, tau), v, 1e5, fs);
    let want = end * fs;
    assert!(
        (got.frames as f64 / want - 1.0).abs() < 0.005,
        "{} {want}",
        got.frames
    );
    assert!(
        (got.speed / at(end).0 - 1.0).abs() < 0.005,
        "{} {}",
        got.speed,
        at(end).0
    );
}

/// The felt's stored energy: `V(xi) + eps (1 - eps^(1/p)) p / (p + 1) w (w / K)^(1/p)`.
fn stored(h: &Hammer) -> f64 {
    let (k, p, eps, w) = (h.law.stiffness, h.law.exponent, h.hysteresis, h.relaxed);
    let relaxed = if eps > 0.0 && w > 0.0 {
        eps * (1.0 - eps.powf(1.0 / p)) * p / (p + 1.0) * w * (w / k).powf(1.0 / p)
    } else {
        0.0
    };
    h.law.potential(h.compression) + relaxed
}

/// The work the force does on the string, the hammer's motion and the felt's stored energy never
/// grow together, whatever the string's waves and whatever the controls, hysteresis or none.
#[test]
fn no_frame_of_a_hammer_adds_energy() {
    let draw = noise(4_000, 11);
    let mut i = 0;
    let mut next = |lo: f64, hi: f64| {
        i += 1;
        lo + (hi - lo) * 0.5 * (draw[i % draw.len()] + 1.0)
    };
    let waves = noise(2_000, 12);
    for case in 0..120 {
        let p = next(1.0, 5.0);
        // A stiffness that compresses the felt by 0.01 mm to 10 mm under 10 N.
        let k = (10.0 / 10f64.powf(next(-5.0, -2.0)).powf(p)).clamp(1e2, 1e16);
        let eps = if case % 3 == 0 { 0.0 } else { next(0.0, 0.999) };
        let controls = hammer(
            10f64.powf(next(-3.3, -1.0)),
            k,
            p,
            eps,
            10f64.powf(next(-7.0, -2.0)),
        );
        let z = load(10f64.powf(next(-1.0, 4.0)));
        let fs = [44_100.0, 48_000.0, 384_000.0][case % 3];
        let v = next(0.01, 10.0);
        let amplitude = if case % 2 == 0 { 0.0 } else { next(0.0, 5.0) };
        let mut h = Hammer::new(rate(fs));
        h.strike(&controls, speed(v));
        let start = 0.5 * h.mass * v * v;
        let mut given = 0.0;
        let mut before = start;
        for (n, &x) in waves.iter().enumerate() {
            let a = amplitude * x;
            let force = h.tick(a, z);
            assert!(force >= 0.0 && force.is_finite(), "{case} {n}: {force}");
            given += force * (a + force / (2.0 * z.get())) / fs;
            let now = 0.5 * h.mass * h.speed * h.speed + stored(&h) + given;
            assert!(
                now <= before + 1e-9 * start,
                "{case} {n} {controls:?}: {before} to {now}"
            );
            before = now;
        }
    }
}

/// A hammer comes to leave the string and, caught, is free. It is not leaving while it pushes, nor
/// while it moves toward the string.
#[test]
fn a_hammer_leaves_and_is_caught() {
    let mut h = Hammer::new(SampleRate::HZ_48000);
    assert!(h.is_free() && !h.is_leaving());
    h.strike(&HammerControls::DEFAULT, speed(2.0));
    let mut left = None;
    for n in 0..4_800 {
        let force = h.tick(0.0, load(6.0));
        assert!(!(h.is_leaving() && force > 0.0), "{n}");
        assert!(!(h.is_leaving() && h.speed > 0.0), "{n}");
        if h.is_leaving() {
            left.get_or_insert(n);
        } else {
            assert_eq!(left, None, "{n}: back on an endless string");
        }
    }
    assert!(left.is_some_and(|n| n < 960), "{left:?}");
    h.catch();
    assert!(h.is_free() && !h.is_leaving());
    assert_eq!(h.tick(0.0, load(6.0)), 0.0);
}

/// A speed of 0 is no strike, and a frame the string's waves are not finite in is not taken.
#[test]
fn no_speed_is_no_strike_and_a_wave_that_is_not_a_number_is_not_taken() {
    let mut h = Hammer::new(SampleRate::HZ_48000);
    h.strike(&HammerControls::DEFAULT, speed(0.0));
    assert!(h.is_free());
    h.strike(&HammerControls::DEFAULT, speed(2.0));
    let mut other = h.clone();
    for a in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(h.tick(a, load(6.0)), 0.0);
    }
    for _ in 0..100 {
        assert_eq!(h.tick(0.1, load(6.0)), other.tick(0.1, load(6.0)));
    }
}

/// Every control at each end of its range, a string that moves with the hammer included, gives a
/// force that is a number.
#[test]
fn the_controls_at_their_limits_give_finite_forces() {
    let ends = |lo: f64, hi: f64| [lo, hi];
    for m in ends(5e-4, 0.1) {
        for k in ends(1e2, 1e16) {
            for p in ends(1.0, 5.0) {
                for eps in ends(0.0, 0.999) {
                    for tau in ends(0.0, 0.01) {
                        for z in ends(0.1, 1e5) {
                            let v = 10.0;
                            let mut h = Hammer::new(SampleRate::HZ_48000);
                            h.strike(&hammer(m, k, p, eps, tau), speed(v));
                            for n in 0..200 {
                                // At the hammer's own speed there is no change to solve for.
                                let a = if n % 2 == 0 { v } else { h.speed };
                                let force = h.tick(a, load(z));
                                assert!(
                                    force.is_finite() && h.compression.is_finite(),
                                    "{m} {k} {p} {eps} {tau} {z} at {n}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_strike_and_its_frames_do_not_allocate() {
    let mut h = Hammer::new(SampleRate::HZ_48000);
    assert_no_alloc(|| {
        h.strike(&HammerControls::DEFAULT, speed(3.0));
        for _ in 0..512 {
            h.tick(0.0, load(6.0));
        }
        h.catch();
    });
}

/// A `Param` of each of a hammer's numbers holds it: a clone reads what was stored, and a write
/// outside the range is refused.
#[cfg(feature = "param")]
#[test]
fn the_hammer_values_are_params_with_their_own_ranges() {
    use tutti_param::{Param, ParamValue};

    fn check<P: ParamValue + core::fmt::Debug>(start: P, next: P, edge: f64, past: f64) {
        let control = Param::new(start);
        let reader = control.clone();
        control.store(next);
        assert_eq!(reader.load(), next);
        assert_eq!(P::checked_from_cell(next.to_cell()), Some(next));
        assert!(P::checked_from_cell(edge).is_some());
        assert_eq!(P::checked_from_cell(past), None);
        assert_eq!(P::checked_from_cell(f64::NAN), None);
        assert_eq!(P::from_cell(past).to_cell(), edge);
    }

    check(speed(1.0), speed(3.0), 10.0, 11.0);
    let mass = |v| HammerMass::new(v).unwrap();
    check(mass(0.01), mass(0.02), 0.1, 0.2);
    let stiffness = |v| FeltStiffness::new(v).unwrap();
    check(stiffness(1e9), stiffness(1e10), 1e16, 1e17);
    let exponent = |v| FeltExponent::new(v).unwrap();
    check(exponent(2.0), exponent(3.0), 5.0, 6.0);
    let hysteresis = |v| FeltHysteresis::new(v).unwrap();
    check(hysteresis(0.1), hysteresis(0.5), 0.999, 1.5);
    check(load(2.0), load(3.0), 1e5, 2e5);
}

/// The energy a hammer has on its way: its motion and its felt's. A free hammer has none.
pub(crate) fn energy(h: &Hammer) -> f64 {
    if h.striking {
        0.5 * h.mass * h.speed * h.speed + stored(h)
    } else {
        0.0
    }
}
