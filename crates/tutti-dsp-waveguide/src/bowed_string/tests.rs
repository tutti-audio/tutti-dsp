use super::*;
use crate::testing::{cents, peak_near, rings_to};
use core::f64::consts::TAU;
use tutti_dsp_fir::OversamplingFactor;
use tutti_dsp_fixtures::{
    assert_tail_covers, assert_tail_covers_probed_worst_input, impulse, noise, ring_longest_input,
};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Db, Latency};

/// A string whose loop runs at the sample rate, up to the highest pitch the model plays.
fn single<F: Float>(lowest: LowestPitch, rate: SampleRate) -> BowedString<F> {
    BowedString::with_oversampling(lowest, highest(rate.get()), rate, None)
}

fn highest(hz: f64) -> HighestPitch {
    HighestPitch::new(Hz::new(hz)).unwrap()
}

fn normalized(x: f64) -> Normalized {
    Normalized::new(x).unwrap()
}

/// Controls read at 0.9 from the nut, where the figures of the tails below are.
fn controls(frequency: f64, bow: f64, capture: f64) -> BowedControls {
    BowedControls {
        frequency: Hz::new(frequency),
        bow: normalized(bow),
        pickup: normalized(0.9),
        capture: CaptureVelocity::new(capture).unwrap(),
        ..BowedControls::DEFAULT
    }
}

fn string(c: &BowedControls) -> BowedString<f64> {
    let mut s = single(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    s.retarget(c);
    s
}

/// The default bows where a violinist does, a tenth of the string from the bridge, and reads
/// between the bow and the bridge, at both ends of the frames the positions round to.
#[test]
fn the_default_bows_a_tenth_from_the_bridge_and_reads_nearer_it() {
    let c = BowedControls::DEFAULT;
    // Positions run from the nut, 0, to the bridge, 1.
    assert!((1.0 - c.bow.get() - 0.1).abs() < 1e-12, "{c:?}");
    assert!((1.0 - c.pickup.get() - 0.05).abs() < 1e-12, "{c:?}");
    // At 220 Hz the string is some 109 frames: the bow 98 of them from the nut, the pickup 104.
    let taps = string(&c).taps();
    let length = 48_000.0 / 220.0 / 2.0;
    let at = |frames: Samples| frames.get() as f64 / length;
    assert!((at(taps.excitation) - 0.9).abs() < 0.02, "{taps:?}");
    assert!(at(taps.pickup) > at(taps.excitation) + 0.03, "{taps:?}");
}

#[test]
fn the_capture_velocity_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: CaptureVelocity::new,
        get: CaptureVelocity::get,
        valid: &[0.0, 0.1, 0.5, 1000.0],
        invalid: &[-0.001, 1000.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
}

/// The table is `s` for `|v| <= vc` and `s (vc / |v|)^2` beyond, here at `s = 1/2`, `vc = 1/10`:
/// 0.5 up to the corner, `0.5 (0.1 / 0.2)^2 = 0.125` at 0.2, `0.5 / 25 = 0.02` at 0.5, even in `v`.
#[test]
fn the_bow_table_is_the_closed_form() {
    let table = BowTable::new(normalized(0.5), CaptureVelocity::new(0.1).unwrap());
    for (v, want) in [
        (0.0, 0.5),
        (0.05, 0.5),
        (0.1, 0.5),
        (0.2, 0.125),
        (0.5, 0.02),
        (1.0, 0.005),
        (-0.05, 0.5),
        (-0.2, 0.125),
        (-1.0, 0.005),
    ] {
        assert!((table.reflection(v) - want).abs() < 1e-15, "v {v}");
        assert!(
            (table.reflection(v as f32) - want as f32).abs() < 1e-6,
            "v {v} in f32"
        );
    }
}

/// A table with no static reflection reflects nothing, at any differential velocity and corner.
#[test]
fn a_table_of_zero_reflection_is_zero_everywhere() {
    for vc in [0.0, 0.1, 5.0] {
        let table = BowTable::new(normalized(0.0), CaptureVelocity::new(vc).unwrap());
        for v in [-3.0, -0.1, 0.0, 0.05, 2.0] {
            assert_eq!(table.reflection(v), 0.0, "vc {vc}, v {v}");
        }
    }
}

/// The table lies in `[0, 1]`, and its force `rho(v) v` is flat-topped: it rises to `s vc` at the
/// corner and falls beyond (the negative resistance the bow feeds a string with), never above
/// `s vc` in size.
#[test]
fn the_bow_force_peaks_at_the_corner_and_falls_beyond_it() {
    for (s, vc) in [(0.9, 0.45), (0.3, 0.05), (1.0, 2.0)] {
        let table = BowTable::new(normalized(s), CaptureVelocity::new(vc).unwrap());
        let mut previous = f64::INFINITY;
        for i in 1..=2_000 {
            let v = f64::from(i) * 0.005;
            let r = table.reflection(v);
            assert!((0.0..=1.0).contains(&r));
            let force = r * v;
            assert!(force <= s * vc + 1e-12, "s {s}, v {v}");
            if v > vc {
                assert!(force < previous, "s {s}, v {v}: falling beyond the corner");
            }
            previous = force;
        }
        assert!((table.reflection(vc) * vc - s * vc).abs() < 1e-12);
    }
}

/// No force, no sound: whatever the bow velocity (noise, a step, an offset), the output is exactly
/// zero, since the table is zero and nothing reaches the string.
#[test]
fn zero_force_is_silent() {
    for velocity in [noise(20_000, 5), vec![0.7; 20_000]] {
        for f0 in [55.0, 220.0, 1_760.0] {
            let mut x = velocity.clone();
            string(&controls(f0, 0.9, 0.5)).process(&mut x, normalized(0.0));
            assert!(x.iter().all(|&y| y == 0.0), "{f0} Hz");
        }
    }
    // The same string, with the force on, sounds.
    let mut x = vec![0.2; 20_000];
    string(&controls(220.0, 0.9, 0.5)).process(&mut x, normalized(0.9));
    assert!(x.iter().any(|&y| y.abs() > 0.1));
}

/// With the bow still on the string (velocity zero) the string is only loaded, not driven: it rings
/// down faster than the free string, whose bow is off.
#[test]
fn a_resting_bow_damps_the_string() {
    let mut bowed = string(&controls(220.0, 0.9, 0.5));
    let mut x = vec![0.2; 24_000];
    bowed.process(&mut x, normalized(0.9));
    let mut free = bowed.clone();
    let rms = |y: &[f64]| (y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64).sqrt();
    let (mut resting, mut off) = (vec![0.0; 9_600], vec![0.0; 9_600]);
    bowed.process(&mut resting, normalized(0.9));
    free.process(&mut off, normalized(0.0));
    assert!(rms(&resting[4_800..]) < 0.5 * rms(&off[4_800..]));
}

/// The error in cents of `string`, bowed with a force of 0.9 and a velocity of 0.2 at `f0`: the
/// Hann-windowed spectrum peak of the frames from 2 s on, 40 periods of them and at least 16 384.
/// The window counts periods: a few periods of a low note put the neighbouring partials' skirts
/// under its peak and read it tens of cents off.
fn pitch_error(mut string: BowedString<f64>, rate: f64, f0: f64) -> f64 {
    string.retarget(&controls(f0, 0.9, 0.5));
    let from = (2.0 * rate) as usize;
    let frames = 16_384.max((40.0 * rate / f0) as usize);
    let mut x = vec![0.2; from + frames];
    string.process(&mut x, normalized(0.9));
    let got = peak_near(&x[from..], TAU * f0 / rate) / TAU * rate;
    cents(got, f0).abs()
}

/// The worst [`pitch_error`], and where, of the string [`BowedString::new`] builds for 20 Hz to
/// `top` at `rate`, over `count` pitches spread evenly by ratio and over `also`.
fn worst_at(rate: f64, top: f64, count: u32, also: &[f64]) -> (f64, f64) {
    let spread = (0..count).map(|i| 20.0 * (top / 20.0).powf(f64::from(i) / f64::from(count - 1)));
    let mut worst = (0.0f64, 0.0);
    for f0 in spread.chain(also.iter().copied()) {
        let string = BowedString::<f64>::new(
            LowestPitch::DEFAULT,
            highest(top),
            SampleRate::new(rate).unwrap(),
        );
        let error = pitch_error(string, rate, f0);
        if error > worst.0 {
            worst = (error, f0);
        }
    }
    worst
}

/// A bowed string that is not oversampled sounds its tuned pitch to 3.5 cents from 20 Hz to where
/// its period is 20.1 frames: pitches spread evenly by ratio, among them low notes of thousands of
/// frames a period, and 880 and 1760 Hz, whose loops are far from a whole even number of frames.
fn keeps_the_bound_at_one_times(rate: f64) {
    let worst = worst_at(rate, rate / 20.1, 30, &[55.0, 880.0, 1_760.0]);
    assert!(worst.0 < 3.5, "{rate}: {} cents at {} Hz", worst.0, worst.1);
}

/// A first-order all-pass for the fraction of a frame delays the harmonics of the stick-slip corner
/// unlike the fundamental and is 17 cents off at 1760 Hz.
#[test]
fn a_bowed_string_sounds_its_tuned_pitch_at_44_1_khz() {
    keeps_the_bound_at_one_times(44_100.0);
}

/// At 48 kHz the period is also just over 20 frames at 2404.4 Hz, the furthest off in the range,
/// and at 2489 Hz.
#[test]
fn a_bowed_string_sounds_its_tuned_pitch_at_48_khz() {
    keeps_the_bound_at_one_times(48_000.0);
    for f0 in [2_404.4, 2_489.0] {
        let string = single(LowestPitch::DEFAULT, SampleRate::HZ_48000);
        let error = pitch_error(string, 48_000.0, f0);
        assert!(error < 3.5, "{error} cents at {f0} Hz");
    }
}

#[test]
fn a_bowed_string_sounds_its_tuned_pitch_at_96_khz() {
    keeps_the_bound_at_one_times(96_000.0);
}

/// The strings for the whole range a model plays, 20 Hz to `fs / 8`, keep the bound: twice
/// oversampled to `fs / 10.05` and four times to `fs / 8`.
fn keeps_the_bound_oversampled(rate: f64) {
    for top in [rate / 10.05, rate / 8.0] {
        let worst = worst_at(rate, top, 6, &[41.2, 55.0, 73.4]);
        assert!(
            worst.0 < 3.5,
            "{rate}, {top}: {} cents at {} Hz",
            worst.0,
            worst.1
        );
    }
}

#[test]
fn an_oversampled_string_keeps_its_pitch_across_the_range_at_44_1_khz() {
    keeps_the_bound_oversampled(44_100.0);
}

#[test]
fn an_oversampled_string_keeps_its_pitch_across_the_range_at_48_khz() {
    keeps_the_bound_oversampled(48_000.0);
}

#[test]
fn an_oversampled_string_keeps_its_pitch_across_the_range_at_96_khz() {
    keeps_the_bound_oversampled(96_000.0);
}

/// The pitch of a low note is in the waveform from its attack: the period that repeats best over
/// eight periods from 0.25 s is the tuned one to 3.5 cents, at periods of 800 to 4800 frames.
#[test]
fn a_low_note_keeps_its_period_from_the_attack() {
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        for f0 in [20.0, 30.0, 41.2, 55.0] {
            let mut s = single::<f64>(LowestPitch::DEFAULT, SampleRate::new(rate).unwrap());
            s.retarget(&controls(f0, 0.9, 0.5));
            let period = rate / f0;
            let from = (0.25 * rate) as usize;
            let mut x = vec![0.2; from + (9.1 * period) as usize];
            s.process(&mut x, normalized(0.9));
            let error = cents(rate / period_of(&x[from..], period), f0).abs();
            assert!(error < 3.5, "{error} cents at {f0} Hz, {rate}");
        }
    }
}

/// The lag near `period` at which `x` differs least from itself, over eight periods, refined by a
/// parabola through its neighbours.
fn period_of(x: &[f64], period: f64) -> f64 {
    let (low, high) = ((0.97 * period) as usize, (1.03 * period) as usize + 1);
    let n = (8.0 * period) as usize;
    let differ = |lag: usize| (0..n).map(|i| (x[i + lag] - x[i]).powi(2)).sum::<f64>();
    let d: Vec<f64> = (low..=high).map(differ).collect();
    let k = (1..d.len() - 1)
        .min_by(|&a, &b| d[a].total_cmp(&d[b]))
        .unwrap();
    let (a, b, c) = (d[k - 1], d[k], d[k + 1]);
    (low + k) as f64 + 0.5 * (a - c) / (a - 2.0 * b + c)
}

/// The bowed loop is one period at the fundamental: the rails' whole frames, the two ends' averages
/// (1) and the interpolator's delay add up to `fs / f0`; the weight gives `(1 - a) + a z^-1` the
/// phase delay of the fraction there.
#[test]
fn the_bowed_loop_is_one_period_long_at_the_fundamental() {
    for f0 in [20.0, 55.0, 441.0, 1_760.0, 2_489.0, 5_999.0] {
        let s = string(&controls(f0, 0.9, 0.5));
        let t = s.tuning();
        let w = TAU * f0 / 48_000.0;
        let total = t.whole().get() as f64 + 1.0 + t.interpolator_delay().get();
        assert!((total - 48_000.0 / f0).abs() < 1e-9, "{f0} Hz");
        assert_eq!(t.whole().get() % 2, 0);
        assert!((0.0..2.0).contains(&t.interpolator_delay().get()));
        let a = t.weight().get();
        let delay = (a * w.sin()).atan2(1.0 - a + a * w.cos()) / w;
        let f = t.interpolator_delay().get().fract();
        assert!((delay - f).abs() < 1e-9, "{f0} Hz: {delay} for {f}");
    }
}

/// Helmholtz motion: the string sticks to the bow for the fraction `1 - beta` of the period, `beta`
/// the bow's distance from the bridge as a fraction of the string. The fraction of frames in
/// which the differential velocity is inside the table's flat centre is that, to 0.03.
#[test]
fn the_string_sticks_for_one_minus_beta_of_the_period() {
    for (f0, bow) in [(100.0, 0.9), (220.0, 0.9), (220.0, 0.8)] {
        let c = controls(f0, bow, 0.5);
        let mut s = string(&c);
        let table = BowTable::new(normalized(0.9), CaptureVelocity::new(0.45).unwrap());
        let (mut stuck, mut frames) = (0usize, 0usize);
        for i in 0..48_000 {
            let mut slipping = false;
            s.string.tick_with(|arriving| {
                slipping = (0.2 - arriving).abs() > 0.45;
                BowedString::<f64>::injection(&table, 0.2, arriving)
            });
            if i >= 24_000 {
                frames += 1;
                stuck += usize::from(!slipping);
            }
        }
        let fraction = stuck as f64 / frames as f64;
        let beta = 1.0 - s.taps().excitation.get() as f64 / (s.tuning().whole().get() / 2) as f64;
        assert!(
            (fraction - (1.0 - beta)).abs() < 0.03,
            "{f0} Hz at {bow}: {fraction}"
        );
    }
}

/// The first frame: a bow of velocity `vb` on a silent string, in the table's flat centre, injects
/// `rho vb` into each of the two waves, and the pickup at the bow's own position reads both: `2 s vb`.
#[test]
fn the_first_frame_injects_rho_times_the_bow_velocity() {
    let c = BowedControls {
        pickup: normalized(0.9),
        bow: normalized(0.9),
        ..controls(220.0, 0.9, 1000.0)
    };
    let mut s = string(&c);
    let y = s.tick(0.1, normalized(0.5));
    assert!((y - 2.0 * 0.5 * 0.1).abs() < 1e-15, "{y}");
}

/// The force sets the corner too: at force 1/2 and a capture velocity of 0.1 at full force the corner
/// is 0.05, so a bow velocity of 0.1 is beyond it and the first frame injects
/// `2 s (vc / v)^2 v = 2 * 0.5 * 0.25 * 0.1 = 0.025`.
#[test]
fn the_force_scales_the_capture_velocity() {
    let mut s = string(&BowedControls {
        pickup: normalized(0.9),
        ..controls(220.0, 0.9, 0.1)
    });
    let y = s.tick(0.1, normalized(0.5));
    assert!((y - 0.025).abs() < 1e-15, "{y}");
}

/// Over seeded sweeps of the pitch, the decay, the two positions, the capture velocity, the force
/// and a noisy, offset bow velocity (and the Helmholtz case among them), the output stays finite and
/// within 100 times the largest bow velocity.
#[test]
fn the_bowed_string_stays_finite_and_bounded_over_seeded_sweeps() {
    let draws = noise(80 * 7, 91);
    for i in 0..80 {
        let u = |j: usize| draws[i * 7 + j] * 0.5 + 0.5;
        let c = if i == 0 {
            BowedControls::DEFAULT
        } else {
            BowedControls {
                frequency: Hz::new(40.0 * 200.0f64.powf(u(0))),
                decay: Some(Seconds::new(0.05 + 5.0 * u(1))),
                bow: normalized(u(2)),
                pickup: normalized(u(3)),
                capture: CaptureVelocity::new(5.0 * u(4)).unwrap(),
            }
        };
        let mut x: Vec<f64> = noise(20_000, i as u64 + 1)
            .iter()
            .map(|v| 2.0 * (u(6) - 0.5) + 2.0 * u(5) * v)
            .collect();
        if i == 0 {
            x.fill(0.2);
        }
        let big = x.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        string(&c).process(&mut x, normalized(if i == 0 { 0.9 } else { u(5) }));
        assert!(x.iter().all(|y| y.is_finite()), "sweep {i}");
        assert!(
            x.iter().all(|y| y.abs() <= 100.0 * big),
            "sweep {i}: bound {big}"
        );
    }
}

/// A block cut anywhere renders the same bits, in `f32`, whole against pieces of each length, at
/// a force that changes between blocks as it does for a host.
#[test]
fn a_cut_stream_renders_the_same_bits() {
    let velocity: Vec<f32> = noise(5_000, 3)
        .iter()
        .map(|&v| 0.2 + 0.1 * v as f32)
        .collect();
    let fresh_string = || {
        let mut s = single::<f32>(LowestPitch::DEFAULT, SampleRate::HZ_48000);
        s.retarget(&BowedControls::DEFAULT);
        s
    };
    let mut whole = velocity.clone();
    fresh_string().process(&mut whole, normalized(0.9));
    assert!(whole.iter().any(|&y| y != 0.0));
    for cut in [1, 7, 64, 333, 4_999] {
        let mut s = fresh_string();
        let mut pieces = velocity.clone();
        for chunk in pieces.chunks_mut(cut) {
            s.process(chunk, normalized(0.9));
        }
        assert!(
            pieces
                .iter()
                .zip(&whole)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "cut {cut}"
        );
    }
}

/// A NaN or an infinity in the bow velocity is passed on in the block that carries it, and the
/// string is reset after it: the next block sounds as a fresh string's does, bit for bit.
#[test]
fn a_non_finite_bow_velocity_does_not_latch() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let c = BowedControls::DEFAULT;
        let mut s = string(&c);
        let mut first = vec![0.2; 400];
        first[9] = bad;
        s.process(&mut first, normalized(0.9));
        assert!(first.iter().any(|y| !y.is_finite()), "{bad}: passed on");
        assert!(s.is_finite(), "{bad}: reset after the block");
        let (mut again, mut fresh) = (vec![0.2; 2_000], vec![0.2; 2_000]);
        s.process(&mut again, normalized(0.9));
        string(&c).process(&mut fresh, normalized(0.9));
        assert!(
            again
                .iter()
                .zip(&fresh)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{bad}: the next block is a fresh string's"
        );
    }
}

/// The bow sits on a whole frame of the rails, `round(bow * rail)` clamped inside them.
#[test]
fn the_bow_sits_on_a_frame_of_the_rails() {
    for (f0, bow) in [(220.0, 0.9), (220.0, 0.0), (220.0, 1.0), (1_000.0, 0.37)] {
        let s = string(&controls(f0, bow, 0.5));
        let rail = (s.tuning().whole().get() / 2) as f64;
        let want = (bow * rail).round().clamp(1.0, rail - 1.0) as usize;
        assert_eq!(s.taps().excitation.get(), want, "{f0} Hz at {bow}");
    }
}

/// The tail covers the ring after the bow lifts: bowed to the steady state (the junction is in its
/// nonlinear range, the bow slipping past the capture velocity), then the force goes to zero. The
/// bow injects at most `2 s vc` a frame (`s` the force, `vc` the capture velocity at that force), and
/// the string past the tail is under the floor of that peak, at -60 and -120 dB. It also rings to
/// within a factor of the tail of the level it sounded at.
#[test]
fn the_tail_covers_the_ring_out_after_the_bow_lifts() {
    for (f0, decay) in [(110.0, 1.0), (440.0, 0.5), (220.0, 2.0)] {
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let mut s = string(&BowedControls {
                decay: Some(Seconds::new(decay)),
                ..controls(f0, 0.9, 0.5)
            });
            let Tail::Finite(tail) = s.tail(floor) else {
                panic!("a finite tail")
            };
            let (force, capture) = (0.9, 0.5 * 0.9);
            let mut y = vec![0.2; 24_000];
            s.process(&mut y, normalized(force));
            let sounding = y.iter().fold(0.0f64, |p, v| p.max(v.abs()));
            let bow = vec![2.0 * force * capture; y.len()];
            let mut lifted = vec![0.0; tail.get() + 20_000];
            s.process(&mut lifted, normalized(0.0));
            y.extend_from_slice(&lifted);
            let what = format!("{f0} Hz, {floor:?}");
            assert_tail_covers(&what, &bow, tail.get(), floor, &[&y]);
            let last = rings_to(&lifted, sounding, floor);
            assert!(
                last > tail.get() / 20,
                "{what}: tail {} is far past {last}",
                tail.get()
            );
        }
    }
}

/// The worst bow the junction allows: each frame the bow's velocity holds the slip at the capture
/// velocity, which injects `2 s vc` with the sign the string's response past the tail asks for.
/// Then the force goes to zero, and the string past the tail is under the floor of that peak, at -60
/// and -120 dB, with the bow near the bridge, at the middle and near the nut.
#[test]
fn the_tail_covers_the_worst_bow() {
    let (force, capture) = (0.8, 0.5);
    let vc = capture * force;
    let table = BowTable::new(normalized(force), CaptureVelocity::new(vc).unwrap());
    for (f0, bow, decay) in [(220.0, 0.1, 0.3), (110.0, 0.5, 0.3), (880.0, 0.9, 0.1)] {
        let c = BowedControls {
            decay: Some(Seconds::new(decay)),
            capture: CaptureVelocity::new(capture).unwrap(),
            ..controls(f0, bow, capture)
        };
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let mut plain =
                WaveguideString::<f64>::bowed(LowestPitch::DEFAULT, SampleRate::HZ_48000);
            plain.retarget(&string(&c).waveguide(&c));
            let Tail::Finite(tail) = plain.tail(floor) else {
                panic!("a finite tail")
            };
            let (tail, window) = (tail.get(), tail.get() / 2 + 1);
            let mut h = impulse(tail + window + 1);
            plain.process(&mut h);
            let signs = ring_longest_input(&h, tail, window);
            let mut s = string(&c);
            assert_eq!(s.tail(floor), Tail::Finite(Samples::new(tail)));
            let mut y: Vec<f64> = signs
                .iter()
                .map(|&sign| {
                    s.string.tick_with(|arriving| {
                        let injected =
                            BowedString::injection(&table, arriving + sign * vc, arriving);
                        assert!(injected.abs() <= 2.0 * force * vc + 1e-12);
                        injected
                    })
                })
                .collect();
            let mut lifted = vec![0.0; tail + window];
            s.process(&mut lifted, normalized(0.0));
            y.extend_from_slice(&lifted);
            let peak = vec![2.0 * force * vc; window];
            assert_tail_covers(&format!("{f0} Hz, {floor:?}"), &peak, tail, floor, &[&y]);
        }
    }
}

fn rest_string(rate: SampleRate, c: &BowedControls) -> BowedString<f32> {
    let mut s = single(LowestPitch::new(Hz::new(20.0)).unwrap(), rate);
    s.retarget(c);
    s
}

/// `string` bowed with noise at a force of 0.8 for `frames`.
fn bow(string: &mut BowedString<f32>, frames: usize) {
    let mut x: Vec<f32> = noise(frames, 21).iter().map(|&v| v as f32).collect();
    string.process(&mut x, normalized(0.8));
}

/// At a decay of 4 s and a glide of 300 frames on its way as the bow lifts, a bowed string comes to
/// rest after the bow does, in the frames a waveguide string takes (the bow injects nothing at no force):
/// 380 / 60 decay times, a quarter more, and the rails to empty, as `WaveguideString`'s test counts
/// them (about 31.7 s at 8 kHz).
#[test]
fn a_bowed_string_comes_to_rest_after_the_bow_lifts() {
    flush_denormals::with_no_denormals(|| {
        let rate = SampleRate::new(8_000.0).unwrap();
        let c = BowedControls {
            frequency: Hz::new(110.0),
            decay: Some(Seconds::new(4.0)),
            ..BowedControls::DEFAULT
        };
        let mut s = rest_string(rate, &c);
        assert!(s.is_at_rest(), "a new string");
        let mut x: Vec<f32> = noise(2_000, 21).iter().map(|&v| v as f32).collect();
        s.process(&mut x, normalized(0.8));
        assert!(!s.is_at_rest());
        s.retarget_in(
            &BowedControls {
                frequency: Hz::new(147.0),
                ..c
            },
            Samples::new(300),
        );
        let limit =
            (380.0 / 60.0 * 4.0 * 1.25 * rate.get()) as usize + 2 * s.tuning().whole().get();
        let mut landed = None;
        for blocks in 0..=limit / 480 {
            if s.is_at_rest() {
                landed = Some(blocks * 480);
                break;
            }
            let mut y = vec![0.0f32; 480];
            s.process(&mut y, normalized(0.0));
            assert!(y.iter().all(|v| v.is_finite()));
        }
        assert!(landed.is_some(), "not at rest in {limit} frames");
        // At rest silence stays silence, to the bit.
        let mut quiet = vec![0.0f32; 4_800];
        s.process(&mut quiet, normalized(0.0));
        assert!(quiet.iter().all(|y| y.to_bits() == 0));
        // A bow of no velocity on the string at rest injects nothing either.
        s.process(&mut [0.0f32; 480], normalized(1.0));
        assert!(s.is_at_rest());
        // Sound makes it not at rest and reset makes it at rest again.
        s.tick(1.0, normalized(1.0));
        assert!(!s.is_at_rest());
        s.reset();
        assert!(s.is_at_rest());
    });
}

/// A bowed string that skipped the silence after the bow lifted (`advance` by the frames) renders a
/// bow that returns to the bit what one that ran the silence renders, with a glide on its way through
/// the skipped frames.
#[test]
fn a_bowed_string_that_skipped_its_rest_renders_the_bits_of_one_that_ran_it() {
    flush_denormals::with_no_denormals(|| {
        let rate = SampleRate::new(8_000.0).unwrap();
        let from = BowedControls {
            frequency: Hz::new(110.0),
            decay: Some(Seconds::new(0.5)),
            ..BowedControls::DEFAULT
        };
        let to = BowedControls {
            frequency: Hz::new(173.0),
            decay: Some(Seconds::new(0.3)),
            bow: normalized(0.3),
            ..from
        };
        let again: Vec<f32> = noise(3_000, 6).iter().map(|&v| v as f32).collect();
        let bits = |s: &mut BowedString<f32>| -> Vec<u32> {
            let mut y = again.clone();
            s.process(&mut y, normalized(0.7));
            y.iter().map(|v| v.to_bits()).collect()
        };
        for glide in [0, 1_000, 9_001] {
            let (mut ran, mut skipped) = (rest_string(rate, &from), rest_string(rate, &from));
            bow(&mut ran, 700);
            bow(&mut skipped, 700);
            let mut at_rest = None;
            for done in (0..100_000).step_by(100) {
                if skipped.is_at_rest() {
                    at_rest = Some(done);
                    break;
                }
                skipped.process(&mut [0.0f32; 100], normalized(0.0));
            }
            let at_rest = at_rest.expect("it comes to rest");
            ran.process(&mut vec![0.0f32; at_rest], normalized(0.0));
            assert!(ran.is_at_rest());
            let silence = 20_000 + 17;
            for s in [&mut ran, &mut skipped] {
                s.retarget_in(&to, Samples::new(glide));
            }
            ran.process(&mut vec![0.0f32; silence], normalized(0.0));
            skipped.advance(Samples::new(silence));
            let want = bits(&mut ran);
            assert_eq!(bits(&mut skipped), want, "glide {glide}");
            assert!(want.iter().any(|&b| f32::from_bits(b) != 0.0), "it sounds");
        }
    });
}

/// While a glide is on its way the tail is `Unknown`, as the waveguide string's; once it arrives it is
/// the figure at the target.
#[test]
fn the_tail_of_a_bowed_string_on_a_glide_is_unknown_until_it_arrives() {
    let target = controls(330.0, 0.1, 0.5);
    let mut s = string(&controls(220.0, 0.1, 0.5));
    s.retarget_in(&target, Samples::new(100));
    let floor = Db::new(-120.0);
    assert_eq!(s.tail(floor), Tail::Unknown);
    s.process(&mut [0.0; 99], normalized(0.0));
    assert_eq!(s.tail(floor), Tail::Unknown);
    s.process(&mut [0.0], normalized(0.0));
    assert!(matches!(s.tail(floor), Tail::Finite(_)));
    assert_eq!(s.tail(floor), string(&target).tail(floor));
}

/// The frames a glide has run before it is skipped: not a whole count of glide steps.
const INTO: usize = 7;

/// A string at rest, `INTO` frames into a glide of `glide` frames.
fn gliding(glide: usize) -> BowedString<f32> {
    let mut s = rest_string(
        SampleRate::new(8_000.0).unwrap(),
        &controls(110.0, 0.5, 0.2),
    );
    s.retarget_in(&controls(173.0, 0.3, 0.3), Samples::new(glide));
    quiet(&mut s, INTO);
    s
}

/// Runs `frames` frames of a still bow.
fn quiet(s: &mut BowedString<f32>, frames: usize) {
    let mut block = [0.0f32; 512];
    let mut left = frames;
    while left > 0 {
        let take = left.min(block.len());
        block[..take].fill(0.0);
        s.process(&mut block[..take], normalized(0.0));
        left -= take;
    }
}

/// The period now and the bits of what a sound then renders, through the rest of a glide.
fn period_and_bits(s: &BowedString<f32>) -> (u64, Vec<u32>) {
    let mut s = s.clone();
    let period = s.tuning().whole().get() as u64;
    let mut y: Vec<f32> = noise(2_000, 6).iter().map(|&v| v as f32).collect();
    s.process(&mut y, normalized(0.7));
    (period, y.iter().map(|v| v.to_bits()).collect())
}

/// Mid-glide, `advance(n)` leaves the string as `n` frames of a still bow do, bit for bit: within a
/// glide step, on its edge, over many steps, over a million frames and past the glide's end.
#[test]
fn advance_on_a_glide_of_a_bowed_string_is_running_bit_for_bit() {
    let million = (1 << 20) + 7;
    let short = 1_000;
    let left = short - INTO;
    for (glide, counts) in [
        (
            short,
            &[1, 8, 9, 10, 15, 16, 17, left - 1, left, left + 1, 1_000][..],
        ),
        (3_000_001, &[1, 15, 16, 17, 1_000, million][..]),
        (million - 100, &[million][..]),
    ] {
        let from = gliding(glide);
        for &n in counts {
            let (mut ran, mut skipped) = (from.clone(), from.clone());
            quiet(&mut ran, n);
            skipped.advance(Samples::new(n));
            assert_eq!(
                period_and_bits(&skipped),
                period_and_bits(&ran),
                "glide {glide}, {n} frames"
            );
        }
    }
}

/// `advance(a); advance(b)` on a glide is `advance(a + b)`, and both are running.
#[test]
fn a_split_advance_on_a_glide_of_a_bowed_string_is_the_whole_advance() {
    let from = gliding(1_000);
    for (a, b) in [(0, 17), (1, 1), (9, 16), (15, 17), (500, 493), (999, 100)] {
        let (mut ran, mut split, mut whole) = (from.clone(), from.clone(), from.clone());
        quiet(&mut ran, a + b);
        split.advance(Samples::new(a));
        split.advance(Samples::new(b));
        whole.advance(Samples::new(a + b));
        assert_eq!(period_and_bits(&split), period_and_bits(&ran), "{a} + {b}");
        assert_eq!(period_and_bits(&whole), period_and_bits(&ran), "{a} + {b}");
    }
}

/// `advance` on a glide does not step through its frames: a glide of 1e9 s is skipped, part way
/// and then past its end, where a loop over it would not return.
#[test]
fn advance_of_any_count_on_a_glide_of_a_bowed_string_returns() {
    let glide = 1_000_000_000 * 8_000;
    let mut s = gliding(glide);
    s.advance(Samples::new(glide / 2));
    assert_eq!(s.tail(Db::new(-120.0)), Tail::Unknown);
    s.advance(Samples::new(usize::MAX / 2));
    assert_ne!(s.tail(Db::new(-120.0)), Tail::Unknown);
}

/// A moving bow has no tail; a still one has its own, longer than the free string's; a lifted one
/// has the free string's, from the first frame of no force and after a reset.
#[test]
fn the_tail_follows_what_the_bow_does() {
    let c = BowedControls::DEFAULT;
    let floor = Db::new(-120.0);
    let mut s = string(&c);
    let lifted = s.tail(floor);
    assert!(matches!(lifted, Tail::Finite(_)));
    s.tick(1e-9, normalized(0.01));
    assert_eq!(s.tail(floor), Tail::Unknown);
    let mut block = [0.2; 64];
    s.process(&mut block, normalized(0.9));
    assert_eq!(s.tail(floor), Tail::Unknown);
    s.tick(0.0, normalized(0.9));
    let still = s.tail(floor);
    assert!(still.samples() > lifted.samples(), "{still:?}, {lifted:?}");
    s.tick(-0.0, normalized(0.01));
    assert_eq!(s.tail(floor), still, "the force does not enter it");
    s.tick(0.2, normalized(0.0));
    assert_eq!(s.tail(floor), lifted);
    s.tick(0.2, normalized(0.5));
    s.reset();
    assert_eq!(s.tail(floor), lifted);
    // A skipped stretch is one of no velocity: the force is still on the string.
    s.tick(0.2, normalized(0.5));
    s.advance(Samples::ZERO);
    assert_eq!(s.tail(floor), Tail::Unknown);
    s.advance(Samples::new(1));
    assert_eq!(s.tail(floor), still);
}

/// A bowed string whose bow sticks at any slip under 1000 at full force.
fn sticky<F: Float>(c: &BowedControls) -> BowedString<F> {
    let mut s = single(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    s.retarget(&BowedControls {
        capture: CaptureVelocity::new(1000.0).unwrap(),
        ..*c
    });
    s
}

/// The string excited by `x` for its first `driven` frames and then left to a bow of no velocity,
/// whose force is `forces` in turn.
fn drive_and_still<F: Float>(c: &BowedControls, forces: &[f64], x: &[F], driven: usize) -> Vec<F> {
    let mut s = sticky::<F>(c);
    let driven = driven.min(x.len());
    let mut y: Vec<F> = x[..driven]
        .iter()
        .map(|&f| s.string.tick_with(|_| f))
        .collect();
    for i in 0..x.len() - driven {
        y.push(s.tick(F::ZERO, normalized(forces[i % forces.len()])));
    }
    y
}

/// The excitation signed frame by frame as the output past the tail answers it, probed through a
/// still bow: stuck (force 1), and pressing and letting up in turn. The tail covers the ring, with
/// the bow near either end and at the middle, at -60 and -120 dB.
fn the_tail_covers_the_worst_past_of_a_still_bow<F: Float>() {
    let mut exercised = 0;
    for (bow, forces) in [
        (1.0, &[1.0][..]),
        (0.5, &[1.0][..]),
        (0.0, &[1.0][..]),
        (0.9, &[1.0, 1.0, 0.3, 0.7, 0.05][..]),
    ] {
        let c = BowedControls {
            decay: Some(Seconds::new(0.05)),
            ..controls(2_000.0, bow, 0.5)
        };
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let mut s = sticky::<F>(&c);
            s.tick(F::ZERO, normalized(1.0));
            let tail = s.tail(floor).samples().expect("a finite tail").get();
            let driven = 150;
            let checked = assert_tail_covers_probed_worst_input::<F>(
                &format!("bow {bow}, {floor:?}"),
                tail,
                floor,
                driven,
                |x| vec![drive_and_still(&c, forces, x, driven)],
            );
            exercised += checked;
        }
    }
    // A case where the ring is under what the lines write as 0 by the tail answers the probe with
    // exactly 0 and checks nothing; that happens in `f32` alone, and not at most of them.
    assert!(exercised >= if size_of::<F>() == 8 { 8 } else { 5 });
}

#[test]
fn the_tail_covers_the_worst_past_of_a_still_bow_in_f64() {
    the_tail_covers_the_worst_past_of_a_still_bow::<f64>();
}

#[test]
fn the_tail_covers_the_worst_past_of_a_still_bow_in_f32() {
    the_tail_covers_the_worst_past_of_a_still_bow::<f32>();
}

/// A square wave at the pitch builds the string up over many times its ring, and the bow then sticks
/// without moving: the tail covers what follows, over long strings and slow decays, and is within
/// 8 times the frames the ring in fact takes. The stuck bow near an end rings longer than the
/// free string's figure says.
fn the_tail_covers_a_resonant_past_of_a_still_bow<F: Float>() {
    for (f0, bow, decay) in [(110.0, 1.0, 1.0), (220.0, 0.9, 0.5), (880.0, 0.0, 2.0)] {
        let c = BowedControls {
            decay: Some(Seconds::new(decay)),
            ..controls(f0, bow, 0.5)
        };
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let what = format!("{f0} Hz at {bow}, {floor:?}");
            let mut s = sticky::<F>(&c);
            s.tick(F::ZERO, normalized(1.0));
            let tail = s.tail(floor).samples().expect("a finite tail").get();
            let driven = (48_000.0 * decay) as usize;
            let half = 48_000.0 / f0 / 2.0;
            let mut x = vec![F::ZERO; driven + tail + 4_000];
            for (i, f) in x[..driven].iter_mut().enumerate() {
                let back = (driven - 1 - i) as f64;
                *f = if ((back / half) as usize).is_multiple_of(2) {
                    F::ONE
                } else {
                    -F::ONE
                };
            }
            let y = drive_and_still(&c, &[1.0], &x, driven);
            assert_tail_covers(&what, &x[..driven], tail, floor, &[&y]);
            let level = floor.to_amplitude().get();
            let last = y[driven..]
                .iter()
                .rposition(|&v| Into::<f64>::into(v).abs() > level)
                .expect("it rings");
            assert!(tail <= 8 * last, "{what}: tail {tail}, the ring {last}");
        }
    }
}

#[test]
fn the_tail_covers_a_resonant_past_of_a_still_bow_in_f64() {
    the_tail_covers_a_resonant_past_of_a_still_bow::<f64>();
}

#[test]
fn the_tail_covers_a_resonant_past_of_a_still_bow_in_f32() {
    the_tail_covers_a_resonant_past_of_a_still_bow::<f32>();
}

/// A string under a still bow comes to rest under flush-to-zero within its tail to the level its
/// lines write as 0 and the frames of its rails, and then gives exactly 0.
#[test]
fn a_string_under_a_still_bow_comes_to_rest_within_its_tail() {
    flush_denormals::with_no_denormals(|| {
        for bow_at in [0.0, 0.5, 1.0] {
            let c = BowedControls {
                decay: Some(Seconds::new(0.3)),
                ..controls(220.0, bow_at, 0.5)
            };
            let mut s = rest_string(SampleRate::HZ_48000, &c);
            bow(&mut s, 4_000);
            s.tick(0.0, normalized(1.0));
            let limit =
                s.tail(Db::new(-380.0)).samples().unwrap().get() + 2 * s.tuning().whole().get();
            let at_rest = (0..limit).find(|_| {
                s.tick(0.0, normalized(1.0));
                s.is_at_rest()
            });
            assert!(
                at_rest.is_some(),
                "bow {bow_at}: not at rest in {limit} frames"
            );
            let mut y = vec![0.0f32; 4_800];
            s.process(&mut y, normalized(1.0));
            assert!(y.iter().all(|&v| v == 0.0));
        }
    });
}

const FACTORS: [Option<OversamplingFactor>; 3] = [
    Some(OversamplingFactor::X2),
    Some(OversamplingFactor::X4),
    Some(OversamplingFactor::X8),
];

const HIGHEST_PLAYED: f64 = 6_000.0;

fn oversampled<F: Float>(factor: Option<OversamplingFactor>, c: &BowedControls) -> BowedString<F> {
    let mut s = BowedString::with_oversampling(
        LowestPitch::DEFAULT,
        highest(HIGHEST_PLAYED),
        SampleRate::HZ_48000,
        factor,
    );
    s.retarget(c);
    s
}

/// The largest error in cents, and where, of the string built for `lowest` to `top` at 48 kHz over
/// `count` pitches spread evenly by ratio from `lowest` to `top`, and over `also`.
fn worst_pitch(
    factor: Option<OversamplingFactor>,
    lowest: f64,
    top: f64,
    count: u32,
    also: &[f64],
) -> (f64, f64) {
    let spread =
        (0..count).map(|i| lowest * (top / lowest).powf(f64::from(i) / f64::from(count - 1)));
    let mut worst = (0.0f64, 0.0);
    for f0 in spread.chain(also.iter().copied()) {
        let mut s = BowedString::<f64>::with_oversampling(
            LowestPitch::DEFAULT,
            highest(top),
            SampleRate::HZ_48000,
            factor,
        );
        s.retarget(&controls(f0, 0.9, 0.5));
        let mut x = vec![0.2; 40_384];
        s.process(&mut x, normalized(0.9));
        let got = peak_near(&x[24_000..], TAU * f0 / 48_000.0) / TAU * 48_000.0;
        if cents(got, f0).abs() > worst.0 {
            worst = (cents(got, f0).abs(), f0);
        }
    }
    worst
}

/// A factor of 2 keeps the bound to 4.77 kHz: pitches spread over 55 Hz to there, and the furthest
/// off of 6000 in each part of it.
#[test]
fn twice_oversampled_it_sounds_its_pitch_to_4776_hz() {
    let worst = worst_pitch(
        Some(OversamplingFactor::X2),
        55.0,
        4_776.0,
        20,
        &[56.79, 2_404.8, 3_434.88, 4_776.0],
    );
    assert!(worst.0 < 3.5, "{} cents at {} Hz", worst.0, worst.1);
}

/// A factor of 4 keeps the bound to the highest pitch the model plays, 6 kHz at 48 kHz.
#[test]
fn four_times_oversampled_it_sounds_its_pitch_to_6_khz() {
    let worst = worst_pitch(
        Some(OversamplingFactor::X4),
        55.0,
        HIGHEST_PLAYED,
        20,
        &[56.81, 5_657.50, 5_687.54, 6_000.0],
    );
    assert!(worst.0 < 3.5, "{} cents at {} Hz", worst.0, worst.1);
}

/// A factor of 8 keeps the bound to 6 kHz too, and is closer above 2.5 kHz than 1.3 cents.
#[test]
fn eight_times_oversampled_it_sounds_its_pitch_to_6_khz() {
    let factor = Some(OversamplingFactor::X8);
    let low = worst_pitch(factor, 55.0, 2_500.0, 8, &[56.81]);
    assert!(low.0 < 3.5, "{} cents at {} Hz", low.0, low.1);
    let high = worst_pitch(factor, 2_500.0, HIGHEST_PLAYED, 10, &[5_192.85]);
    assert!(high.0 < 1.3, "{} cents at {} Hz", high.0, high.1);
}

/// The string built for a range is within the bound at its top and at the furthest off pitches
/// below it, among them 2.4 and 4.8 kHz, where a loop at the sample rate and at twice it has a
/// period of 20 frames and is 3.6 cents and more off.
#[test]
fn the_string_built_for_a_range_is_within_the_bound() {
    for (top, spots) in [
        (2_388.0, &[1_409.30, 2_388.0][..]),
        (2_400.0, &[2_400.0][..]),
        (4_776.0, &[3_434.88, 4_776.0][..]),
        (4_800.0, &[4_789.64, 4_800.0][..]),
        (6_000.0, &[5_657.42, 6_000.0][..]),
    ] {
        let factor = factor_for(Hz::new(top), SampleRate::HZ_48000);
        let worst = worst_pitch(factor, 110.0, top, 6, spots);
        assert!(worst.0 < 3.5, "{} cents at {} Hz", worst.0, worst.1);
    }
}

/// The table of factors by the highest pitch over the rate: a cello's range (65 Hz to 1 kHz) takes
/// none and a violin's (196 Hz to 3.5 kHz) twice. A factor serves while the period at the top is
/// at least 20.1 frames of the loop: 2388 Hz at 48 kHz without one, 4776 Hz at twice. A highest
/// pitch above `fs / 8` counts as that.
#[test]
fn the_range_chooses_the_factor() {
    use OversamplingFactor::{X2, X4};
    for (lowest, top, rate, want) in [
        (65.0, 1_000.0, 48_000.0, None),
        (196.0, 3_500.0, 48_000.0, Some(X2)),
        (20.0, 2_388.0, 48_000.0, None),
        (20.0, 2_389.0, 48_000.0, Some(X2)),
        (20.0, 4_776.0, 48_000.0, Some(X2)),
        (20.0, 4_777.0, 48_000.0, Some(X4)),
        (20.0, 20_000.0, 48_000.0, Some(X4)),
        (65.0, 2_194.0, 44_100.0, None),
        (65.0, 2_195.0, 44_100.0, Some(X2)),
        (196.0, 3_500.0, 44_100.0, Some(X2)),
        (196.0, 3_500.0, 96_000.0, None),
        (196.0, 24_000.0, 192_000.0, Some(X4)),
    ] {
        let s = BowedString::<f32>::new(
            LowestPitch::new(Hz::new(lowest)).unwrap(),
            highest(top),
            SampleRate::new(rate).unwrap(),
        );
        assert_eq!(s.oversampling(), want, "{lowest} to {top} Hz at {rate}");
        assert_eq!(s.latency().is_zero(), want.is_none());
    }
}

/// A pitch above the range's top moves to it; one that is not finite is the lowest, as below.
#[test]
fn a_pitch_above_the_range_moves_to_its_top() {
    let tuning = |f: f64| {
        let mut s =
            BowedString::<f64>::new(LowestPitch::DEFAULT, highest(1_000.0), SampleRate::HZ_48000);
        s.retarget(&controls(f, 0.9, 0.5));
        s.tuning()
    };
    assert_eq!(tuning(1_500.0), tuning(1_000.0));
    assert_ne!(tuning(900.0), tuning(1_000.0));
    assert_eq!(tuning(f64::INFINITY), tuning(20.0));
}

/// At a factor of 1 the string is the bowed waveguide string and its junction and nothing else, bit
/// for bit, through retunes, a glide and a change of force.
#[test]
fn not_oversampled_it_is_the_waveguide_string_and_the_junction() {
    let mut s =
        BowedString::<f32>::new(LowestPitch::DEFAULT, highest(1_000.0), SampleRate::HZ_48000);
    assert_eq!(s.latency(), Latency::ZERO);
    let mut plain = WaveguideString::<f32>::bowed(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    let mut c = BowedControls::DEFAULT;
    plain.retarget(&s.waveguide(&c));
    s.retarget(&c);
    for (f0, glide, force) in [(220.0, 0, 0.9), (330.0, 200, 0.4), (98.0, 0, 0.7)] {
        c.frequency = Hz::new(f0);
        s.retarget_in(&c, Samples::new(glide));
        plain.retarget_in(&s.waveguide(&c), Samples::new(glide));
        let table = BowTable::new(
            normalized(force),
            CaptureVelocity::new(c.capture.get() * force).unwrap(),
        );
        for &v in &noise(2_000, 4) {
            let v = 0.2 + 0.1 * v as f32;
            let want = plain.tick_with(|arriving| BowedString::injection(&table, v, arriving));
            assert_eq!(s.tick(v, normalized(force)).to_bits(), want.to_bits());
        }
    }
}

/// A frame of an oversampled string is its factor of frames of the loop with the frame's velocity
/// and force, so a glide of `n` frames arrives after `n`, and no sooner.
#[test]
fn a_glide_of_an_oversampled_string_counts_frames_of_the_sample_rate() {
    for factor in FACTORS {
        let mut s = oversampled::<f64>(factor, &controls(220.0, 0.1, 0.5));
        s.retarget_in(&controls(330.0, 0.1, 0.5), Samples::new(100));
        s.process(&mut [0.0; 99], normalized(0.0));
        assert_eq!(s.tail(Db::new(-120.0)), Tail::Unknown, "{factor:?}");
        s.process(&mut [0.0], normalized(0.0));
        assert_ne!(s.tail(Db::new(-120.0)), Tail::Unknown, "{factor:?}");

        let mut ran = oversampled::<f64>(factor, &controls(220.0, 0.1, 0.5));
        ran.retarget_in(&controls(330.0, 0.1, 0.5), Samples::new(1_000));
        let mut skipped = ran.clone();
        ran.process(&mut [0.0; 357], normalized(0.0));
        skipped.advance(Samples::new(357));
        assert_eq!(ran.tuning(), skipped.tuning(), "{factor:?}");
        let (mut a, mut b) = ([0.2; 500], [0.2; 500]);
        ran.process(&mut a, normalized(0.9));
        skipped.process(&mut b, normalized(0.9));
        assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits), "{factor:?}");
    }
}

/// Bowed to the steady state and then lifted, and bowed then left to a bow that presses and does not
/// move: at each factor the output past the latency and the tail is under the floor of the largest
/// excitation the bow injects, at -60 and -120 dB.
#[test]
fn the_tail_of_an_oversampled_string_covers_the_ring_out() {
    for factor in FACTORS {
        for (f0, decay, force_after) in [(440.0, 0.3, 0.0), (1_000.0, 0.2, 0.9)] {
            let c = BowedControls {
                decay: Some(Seconds::new(decay)),
                ..controls(f0, 0.9, 0.5)
            };
            for floor in [Db::new(-60.0), Db::new(-120.0)] {
                let (force, capture) = (0.9, 0.5 * 0.9);
                let mut s = oversampled::<f64>(factor, &c);
                let mut y = vec![0.2; 12_000];
                s.process(&mut y, normalized(force));
                let bow = vec![2.0 * force * capture; y.len()];
                s.tick(0.0, normalized(force_after));
                let tail = s.tail(floor).samples().expect("a finite tail").get();
                let from = tail + s.latency().get().get();
                let mut after = vec![0.0; from + 8_000];
                s.process(&mut after, normalized(force_after));
                y.push(0.0);
                y.extend_from_slice(&after);
                let what = format!("{factor:?}, {f0} Hz, {floor:?}");
                assert_tail_covers(&what, &bow, from + 1, floor, &[&y]);
                let last = rings_to(&after, 0.1, floor);
                assert!(last > from / 20, "{what}: {from} is far past {last}");
            }
        }
    }
}

/// Without a limit to its decay the tail is `Unbounded` at each factor, and with a bow moving
/// `Unknown`.
#[test]
fn an_oversampled_string_keeps_the_tails_that_are_not_figures() {
    let c = BowedControls {
        decay: None,
        ..BowedControls::DEFAULT
    };
    for factor in FACTORS {
        let mut s = oversampled::<f64>(factor, &c);
        assert_eq!(s.tail(Db::new(-120.0)), Tail::Unbounded);
        s.tick(0.2, normalized(0.5));
        assert_eq!(s.tail(Db::new(-120.0)), Tail::Unknown);
    }
}

/// A NaN or an infinity in the bow velocity of an oversampled string is passed on in its block, and
/// the next block is a fresh string's, bit for bit.
#[test]
fn a_non_finite_bow_velocity_does_not_latch_in_an_oversampled_string() {
    for factor in FACTORS {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let c = BowedControls::DEFAULT;
            let mut s = oversampled::<f64>(factor, &c);
            let mut first = vec![0.2; 600];
            first[9] = bad;
            s.process(&mut first, normalized(0.9));
            assert!(
                first.iter().any(|y| !y.is_finite()),
                "{factor:?}, {bad}: passed on"
            );
            let (mut again, mut fresh) = (vec![0.2; 600], vec![0.2; 600]);
            s.process(&mut again, normalized(0.9));
            oversampled::<f64>(factor, &c).process(&mut fresh, normalized(0.9));
            assert!(
                again
                    .iter()
                    .zip(&fresh)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{factor:?}, {bad}: the next block is a fresh string's"
            );
        }
    }
}

/// A reset oversampled string is a new one, its half-bands included.
#[test]
fn a_reset_oversampled_string_renders_as_a_new_one() {
    for factor in FACTORS {
        let c = BowedControls::DEFAULT;
        let mut s = oversampled::<f64>(factor, &c);
        s.process(&mut [0.2; 700], normalized(0.9));
        s.reset();
        assert!(s.is_at_rest());
        let (mut again, mut fresh) = ([0.2; 600], [0.2; 600]);
        s.process(&mut again, normalized(0.9));
        oversampled::<f64>(factor, &c).process(&mut fresh, normalized(0.9));
        assert_eq!(
            again.map(f64::to_bits),
            fresh.map(f64::to_bits),
            "{factor:?}"
        );
    }
}

/// An oversampled string is at rest only when its half-bands are empty too: from then silence gives
/// exactly 0. Its lines are built for no pitch under 4 kHz, so they empty well before the
/// half-bands do.
#[test]
fn an_oversampled_string_at_rest_gives_exactly_zero() {
    flush_denormals::with_no_denormals(|| {
        for factor in FACTORS {
            let mut s = BowedString::<f32>::with_oversampling(
                LowestPitch::new(Hz::new(4_000.0)).unwrap(),
                highest(HIGHEST_PLAYED),
                SampleRate::HZ_48000,
                factor,
            );
            s.retarget(&BowedControls {
                decay: Some(Seconds::new(0.01)),
                ..controls(4_000.0, 0.5, 0.5)
            });
            s.process(&mut [0.2; 500], normalized(0.8));
            let frames = (0..200_000).find(|_| {
                s.tick(0.0, normalized(0.0));
                s.is_at_rest()
            });
            assert!(frames.is_some(), "{factor:?}");
            let mut y = [0.0f32; 400];
            s.process(&mut y, normalized(0.0));
            assert!(y.iter().all(|&v| v == 0.0), "{factor:?}");
        }
    });
}
