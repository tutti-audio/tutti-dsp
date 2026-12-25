use super::*;
use crate::dynamics::DynamicsBandwidth;
use crate::karplus_strong::{KarplusStrong, KarplusStrongControls};
use crate::stretch::DecayStretch;
use crate::string_loss::StringLoss;
use crate::testing::PLAIN_KARPLUS;
use crate::tuning::LowestPitch;
use core::f64::consts::TAU;
use num_complex::Complex64;
use tutti_dsp_fixtures::impulse;
use tutti_units::{Hz, SampleRate, Seconds};

const FLOOR: Db = Db::new(-60.0);

fn plain(whole: usize, gain: f64) -> LoopBound {
    LoopBound {
        entry: Entry::Loop,
        whole,
        gain,
        loss: 0.0,
        ends: 1,
        pole: 0.0,
        tuning: Fraction::AllPass(0.0),
        dispersion: None,
        front: 0.0,
    }
}

fn frames(tail: Tail) -> usize {
    tail.samples().unwrap().get()
}

/// A loop of `whole` frames and a one-frame delay as its all-pass, with no loss, has the echoes
/// `gain^k` at `k (whole + 1)`: the sum past the `k`th is `gain^k / (1 - gain)`, and the figure is
/// at least where that falls to the floor and not much past it.
#[test]
fn a_loop_of_pure_delay_is_covered_and_not_far_past_the_exact_sum() {
    for (whole, gain) in [(100, 0.5), (100, 0.9), (400, 0.99), (30, 0.999)] {
        let trip = whole + 1;
        // The least `k` where `gain^k / (1 - gain)` is at the floor, the frames past it the sum is in.
        let level = FLOOR.to_amplitude().get();
        let k = (f64::ln(level * (1.0 - gain)) / f64::ln(gain)).ceil() as usize;
        let exact = k * trip;
        let got = frames(plain(whole, gain).tail(FLOOR));
        assert!(got >= exact, "{whole} {gain}: {got} is short of {exact}");
        assert!(
            got <= 3 * exact,
            "{whole} {gain}: {got} is far past {exact}"
        );
    }
}

/// A deeper floor, a longer trip and a higher gain each take a longer tail.
#[test]
fn the_figure_grows_with_the_depth_the_trip_and_the_gain() {
    let base = frames(plain(100, 0.9).tail(FLOOR));
    assert!(frames(plain(100, 0.9).tail(Db::new(-120.0))) > base);
    assert!(frames(plain(200, 0.9).tail(FLOOR)) > base);
    assert!(frames(plain(100, 0.95).tail(FLOOR)) > base);
    assert!(frames(plain(100, 0.8).tail(FLOOR)) < base);
}

/// A gain of 1 or more, a pole on the unit circle and a gain that is not a number never fall.
#[test]
fn a_loop_that_cannot_fall_is_unbounded() {
    assert_eq!(plain(100, 1.0).tail(FLOOR), Tail::Unbounded);
    assert_eq!(plain(100, f64::NAN).tail(FLOOR), Tail::Unbounded);
    let mut pole = plain(100, 0.5);
    pole.tuning = Fraction::AllPass(1.0);
    assert_eq!(pole.tail(FLOOR), Tail::Unbounded);
    let mut front = plain(100, 0.5);
    front.front = 1.0;
    assert_eq!(front.tail(FLOOR), Tail::Unbounded);
}

/// A loop that keeps nothing has the tail of the filters in front of it alone: none without a
/// front low-pass, and the low-pass's own ring with one.
#[test]
fn a_loop_that_keeps_nothing_has_the_tail_of_its_front_filter() {
    assert!(frames(plain(100, 0.0).tail(FLOOR)) < 20);
    let mut front = plain(100, 0.0);
    front.front = 0.9;
    // The low-pass `(1 - r) r^m` falls to 1e-3 of the input's peak after `ln(1e-3 / (1 - r)) / ln r`
    // frames: 39 for `r` of 0.9.
    let got = frames(front.tail(FLOOR));
    assert!((39..120).contains(&got), "{got}");
}

/// The supremum of each section on the circle is what the lemma uses: the closed forms are the
/// largest of the section's magnitude over the circle, found by sampling the angle.
#[test]
fn the_sections_suprema_are_the_largest_magnitudes_on_the_circle() {
    let angles = (0..4_096).map(|i| TAU * i as f64 / 4_096.0);
    for s in [1.001, 1.01, 1.1] {
        for a in [-0.9f64, -0.5, 0.0, 0.3, 0.7] {
            if a.abs() * s >= 1.0 {
                continue;
            }
            let sampled = angles
                .clone()
                .map(|t| {
                    let u = Complex64::from_polar(s, t);
                    ((Complex64::new(a, 0.0) + u) / (Complex64::new(1.0, 0.0) + a * u)).norm()
                })
                .fold(0.0, f64::max);
            let closed = ln_allpass(a.abs(), s).exp();
            assert!(
                closed >= sampled - 1e-12,
                "{a} at {s}: {closed} < {sampled}"
            );
            assert!(
                closed <= sampled * 1.0001,
                "{a} at {s}: {closed} >> {sampled}"
            );
        }
        for w in [0.0, 0.3, 0.5, 1.0] {
            let sampled = angles
                .clone()
                .map(|t| ((1.0 - w) + Complex64::from_polar(s, t) * w).norm())
                .fold(0.0, f64::max);
            assert!(((1.0 - w) + w * s - sampled).abs() < 1e-12);
        }
    }
}

/// The weight of the average in `c`.
fn average_weight(c: &KarplusStrongControls) -> f64 {
    let StringLoss::Average(stretch) = c.loss else {
        panic!("not the average: {:?}", c.loss);
    };
    stretch.get()
}

/// The loop of a Karplus-Strong string as the bound reads it, from what the string gives.
fn string_loop(c: &KarplusStrongControls, rate: SampleRate) -> (KarplusStrong<f64>, LoopBound) {
    let mut s = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, rate);
    s.retarget(c);
    let bound = LoopBound {
        entry: Entry::Loop,
        whole: s.tuning().whole().get(),
        gain: s.loop_gain().get(),
        loss: average_weight(c),
        ends: 1,
        pole: 0.0,
        tuning: Fraction::AllPass(s.tuning().coefficient().get().abs()),
        dispersion: None,
        front: DynamicsBandwidth::pole(c.dynamics, rate),
    };
    (s, bound)
}

/// The lemma on a real string: for a circle inside the poles where `q` is under 1, the supremum
/// of the response of the loop (sampled on the circle from the response's own series) is under the
/// bound's `M`, and the sum of the response past each frame is under `M s^-(T+1) / sqrt(1 - s^-2)`.
#[test]
fn the_lemma_bounds_the_exact_response_of_a_string() {
    let rate = SampleRate::HZ_48000;
    let average = |s| StringLoss::Average(DecayStretch::new(s).unwrap());
    let cases = [
        (440.0, 0.1, average(0.5), None),
        (220.0, 0.3, average(0.2), None),
        (330.0, 0.1, average(0.5), Some(200.0)),
        // A guitar string's one-pole, whose pole is in the loop.
        (82.4, 0.05, StringLoss::default(), None),
    ];
    for (f0, t60, loss, dynamics) in cases {
        let c = KarplusStrongControls {
            frequency: Hz::new(f0),
            decay: Some(Seconds::new(t60)),
            loss,
            dynamics: dynamics.map(|hz| DynamicsBandwidth::new(Hz::new(hz)).unwrap()),
            ..PLAIN_KARPLUS
        };
        // The average's loop is built here from what the string gives; a designed filter's pole
        // and gain are the string's own.
        let (mut string, bound) = match loss {
            StringLoss::Average(_) => string_loop(&c, rate),
            _ => {
                let mut string = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, rate);
                string.retarget(&c);
                let bound = string.bound_at(&c);
                (string, bound)
            }
        };
        let mut h = impulse(12_000);
        string.process(&mut h);
        let reach = bound.reach();
        for fraction in [0.2, 0.5, 0.8] {
            let s = 1.0 + fraction * (reach - 1.0);
            let ln_q = bound.ln_loop(s);
            assert!(ln_q < 0.0);
            let m = f64::exp(bound.ln_numerator(s) - f64::ln(-f64::exp_m1(ln_q)));
            // The series `sum h[m] s^m e^(i m t)` at 128 angles: the response on the circle.
            let weighted: Vec<f64> = h
                .iter()
                .enumerate()
                .map(|(i, v)| v * f64::powf(s, i as f64))
                .collect();
            let sampled = (0..128)
                .map(|k| {
                    let t = TAU * k as f64 / 128.0;
                    let (mut re, mut im) = (0.0, 0.0);
                    for (i, v) in weighted.iter().enumerate() {
                        re += v * f64::cos(t * i as f64);
                        im += v * f64::sin(t * i as f64);
                    }
                    re.hypot(im)
                })
                .fold(0.0, f64::max);
            assert!(m >= sampled, "{f0} Hz at {fraction}: M {m} < {sampled}");
            let mut past = 0.0;
            let gap = f64::sqrt(1.0 - s.powi(-2));
            for t in (0..h.len()).rev() {
                // `past` is the sum over frames after `t`.
                let rhs = m * f64::powf(s, -(t as f64 + 1.0)) / gap;
                assert!(
                    past <= rhs * (1.0 + 1e-9) + 1e-300,
                    "{f0} Hz at {fraction}, frame {t}: {past} > {rhs}"
                );
                past += h[t].abs();
            }
        }
    }
}

/// A one-pole in the loop delays it by up to `b / (1 - b)` frames, which the figure counts: a loop
/// of 2 frames with a pole of 0.9 rings as a loop of 11.
#[test]
fn a_one_pole_in_the_loop_is_covered_with_its_delay() {
    let (whole, gain, b) = (2usize, 0.9, 0.9);
    let mut bound = plain(whole, gain);
    bound.pole = b;
    let mut h = vec![0.0f64; 20_000];
    let mut low = 0.0;
    for n in 0..h.len() {
        let back = if n >= whole { h[n - whole] } else { 0.0 };
        low = (1.0 - b) * back + b * low;
        h[n] = f64::from(u8::from(n == 0)) + gain * low;
    }
    // The frame past which the sum of the response is at the floor.
    let level = FLOOR.to_amplitude().get();
    let mut sum = 0.0;
    let exact = h
        .iter()
        .rposition(|v| {
            sum += v.abs();
            sum > level
        })
        .unwrap();
    let got = frames(bound.tail(FLOOR));
    assert!(got >= exact, "{got} is short of {exact}");
}

/// Two all-passes in the loop delay it by up to `(1 + c) / (1 - c)` frames each, which the figure
/// counts for both.
#[test]
fn two_all_passes_in_the_loop_are_covered_with_their_delays() {
    let (whole, gain, c) = (2usize, 0.9, 0.9);
    let mut bound = plain(whole, gain);
    bound.tuning = Fraction::TwoAllPasses(c, c);
    let mut h = vec![0.0f64; 40_000];
    let mut states = [(0.0, 0.0); 2];
    for n in 0..h.len() {
        let mut x = if n >= whole { h[n - whole] } else { 0.0 };
        for (last_in, last_out) in &mut states {
            let y = -c * x + *last_in + c * *last_out;
            (*last_in, *last_out) = (x, y);
            x = y;
        }
        h[n] = f64::from(u8::from(n == 0)) + gain * x;
    }
    let level = FLOOR.to_amplitude().get();
    let mut sum = 0.0;
    let exact = h
        .iter()
        .rposition(|v| {
            sum += v.abs();
            sum > level
        })
        .unwrap();
    let got = frames(bound.tail(FLOOR));
    assert!(got >= exact, "{got} is short of {exact}");
}
