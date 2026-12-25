use super::*;
use crate::stretch::DecayStretch;
use crate::testing::{AVERAGE, PLAIN_WAVEGUIDE};
use crate::testing::{
    assert_covers_worst_input, cents, frames_to_rest, peak, peak_near, ring_frames, t60,
};
use core::f64::consts::TAU;
use num_complex::Complex64;
use tutti_dsp_fixtures::{
    assert_tail_covers, assert_tail_covers_probed_worst_input, dtft, impulse, noise,
};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{Db, Samples};

fn controls(frequency: f64, decay: f64, excitation: f64, pickup: f64) -> WaveguideControls {
    WaveguideControls {
        frequency: Hz::new(frequency),
        decay: Some(Seconds::new(decay)),
        excitation: Normalized::new(excitation).unwrap(),
        pickup: Normalized::new(pickup).unwrap(),
        ..PLAIN_WAVEGUIDE
    }
}

fn string_with(lowest: f64, c: &WaveguideControls, rate: f64) -> WaveguideString<f64> {
    let mut s = WaveguideString::new(
        LowestPitch::new(Hz::new(lowest)).unwrap(),
        SampleRate::new(rate).unwrap(),
    );
    s.retarget(c);
    s
}

fn string(c: &WaveguideControls, rate: f64) -> WaveguideString<f64> {
    string_with(20.0, c, rate)
}

fn impulse_response(s: &mut WaveguideString<f64>, len: usize) -> Vec<f64> {
    let mut h = impulse(len);
    s.process(&mut h);
    h
}

/// The transfer function from the input to the pickup at `z^-1 = e^(-jw)`, from the rails'
/// equations. With `r` the wave entering the right rail at the nut and `l` the one entering the left
/// rail at the bridge (`M` frames), an input `X` injected at `e` frames from the nut as `X / 2` into
/// each rail, the ends `Rn = -g A (1 + z^-1) / 2` (nut, with the tuning all-pass `A`) and `Rb = -g (1 +
/// z^-1) / 2` (bridge), `g^2 = rho`:
/// `r = Rn (l z^-M + X z^-e / 2)`, `l = Rb (r z^-M + X z^-(M-e) / 2)`. The pickup at `p` is the
/// right rail's wave there, `r z^-p` plus the injection's if it has passed (`p >= e`), and the
/// left rail's, `l z^-(M-p)` plus the injection's if it has passed (`p <= e`).
fn transfer(w: f64, rho: f64, g_allpass: f64, m: usize, e: usize, p: usize) -> Complex64 {
    let zi = Complex64::new(w.cos(), -w.sin());
    let z = |k: i64| zi.powi(k as i32);
    let allpass = (zi - g_allpass) / (1.0 - zi * g_allpass);
    let average = (zi + 1.0) * 0.5;
    let end = rho.sqrt();
    let rb = average * (-end);
    let rn = allpass * rb;
    let (m, e, p) = (m as i64, e as i64, p as i64);
    let den = Complex64::new(1.0, 0.0) - rn * rb * z(2 * m);
    let r = (rn * z(e) + rn * rb * z(2 * m - e)) * 0.5 / den;
    let l = rb * (r * z(m) + z(m - e) * 0.5);
    let mut out = r * z(p) + l * z(m - p);
    if p >= e {
        out += z(p - e) * 0.5;
    }
    if p <= e {
        out += z(e - p) * 0.5;
    }
    out
}

/// The pickup's response is the rails' transfer function at every frequency: the impulse response
/// summed to where it has fallen under 1e-14, its DTFT against the closed form, for several pitches,
/// rates and every order of the excitation and the pickup (before it, after it, at it), with the
/// tuning all-pass of the string (a coefficient above zero where the loop is not a whole frame).
#[test]
fn the_pickup_response_is_the_transfer_function_of_the_rails() {
    let cases = [
        (500.0, 49_000.0, 0.2, 0.33),
        (500.0, 49_000.0, 0.6, 0.25),
        (440.0, 48_000.0, 0.3, 0.3),
        (1_234.5, 44_100.0, 0.15, 0.9),
        (110.0, 96_000.0, 0.5, 0.05),
    ];
    for (f0, rate, excitation, pickup) in cases {
        let c = controls(f0, 0.4, excitation, pickup);
        let mut s = string(&c, rate);
        let StringTaps {
            excitation: e,
            pickup: p,
        } = s.taps();
        let m = s.tuning().whole().get() / 2;
        let rho = s.loop_gain().get();
        let g = s.tuning().coefficient().get();
        let h = impulse_response(&mut s, ring_frames(rho, rate / f0));
        let w0 = TAU * f0 / rate;
        for w in [0.01, 0.3 * w0, w0, 1.7 * w0, 2.0 * w0, 3.1 * w0, 0.9, 2.5] {
            let (re, im) = dtft(&h, w);
            let want = transfer(w, rho, g, m, e.get(), p.get());
            let err = (Complex64::new(re, im) - want)
                .re
                .hypot((Complex64::new(re, im) - want).im);
            assert!(
                err < 1e-9 * (1.0 + want.re.hypot(want.im)),
                "{f0} Hz, e {excitation} p {pickup}, w {w}: {re} {im} against {want}"
            );
        }
    }
}

/// At `d = 1` the all-pass is a frame of delay, so with the ends' averages `[1/2, 1/2]` and the end
/// gains `g g = rho` the pickup repeats at the round trip:
/// `h[n] = rho (h[n - 2M - 1] + 2 h[n - 2M - 2] + h[n - 2M - 3]) / 4` once the first injection has
/// been through (`n >= 2M + 3`). The long decay has a round-trip gain above the 0.99 that bounds a comb's feedback, which holds.
#[test]
fn the_pickup_repeats_at_the_round_trip_through_the_two_averages() {
    let (rate, f0, m) = (49_000.0, 500.0, 48usize);
    for t60 in [0.5, 5.0] {
        let mut s = string(&controls(f0, t60, 0.2, 0.33), rate);
        assert_eq!(s.tuning().whole().get(), 2 * m);
        assert_eq!(s.tuning().coefficient().get(), 0.0);
        let rho = s.loop_gain().get();
        assert!(t60 < 1.0 || rho > 0.99);
        let h = impulse_response(&mut s, 3_000);
        let k = 2 * m;
        for n in k + 3..h.len() {
            let want = rho * (h[n - k - 1] + 2.0 * h[n - k - 2] + h[n - k - 3]) / 4.0;
            assert!((h[n] - want).abs() < 1e-14, "t60 {t60}, frame {n}");
        }
    }
}

/// The pickup's spectrum peaks at the requested frequency: within the pole's shift, which for two
/// ends is `e tan(w0 / 2) / D` (the loop's log-gain falls `tan(w0 / 2)` a radian: `rho cos^2(w0 / 2)`
/// a round trip), `e = -ln(rho cos^2(w0 / 2)) / D` a frame and `D` the round trip's group delay,
/// `2M + 1` and the all-pass's; the bound is 10% over that for the second order, plus 1e-7 of `w0`.
#[test]
fn the_pitch_is_the_requested_frequency_to_the_poles_shift() {
    let cases = [
        (50.0, 48_000.0),
        (110.0, 48_000.0),
        (220.0, 44_100.0),
        (440.0, 48_000.0),
        (1_000.0, 48_000.0),
        (1_760.0, 96_000.0),
        (3_000.0, 48_000.0),
        (5_000.0, 48_000.0),
    ];
    for (f0, rate) in cases {
        let mut s = string(&controls(f0, 2.0, 0.2, 0.33), rate);
        // A record of at least 330 periods keeps the DC mode's leak under the bound.
        let h = impulse_response(&mut s, (330.0 * rate / f0).max(16_384.0) as usize);
        let w0 = TAU * f0 / rate;
        let eta = -s.tuning().coefficient().get();
        let group = s.tuning().whole().get() as f64
            + 1.0
            + (1.0 - eta * eta) / (1.0 + 2.0 * eta * w0.cos() + eta * eta);
        let rho = s.loop_gain().get();
        let decay = -(rho * (w0 / 2.0).cos().powi(2)).ln() / group;
        let shift = decay * (w0 / 2.0).tan() / group;
        let got = peak(&h, 0.97 * w0, 1.03 * w0);
        let bound = 1.1 * shift + 1e-7 * w0;
        assert!(
            (got - w0).abs() <= bound,
            "{f0} Hz at {rate}: {} cents off, the pole's shift {} cents",
            cents(got, w0),
            cents(w0 + bound, w0)
        );
    }
}

/// A frequency above an eighth of the rate is clamped to it (a loop of 8 frames: rails of 3), a
/// frequency that is not finite and above zero reads as the lowest, and the excitation and the
/// pickup are rounded to a whole frame of the rail and clamped inside it (`1..M`).
#[test]
fn the_pitch_and_the_positions_are_clamped() {
    let rate = 48_000.0;
    let render = |c: &WaveguideControls| {
        let mut s = string_with(50.0, c, rate);
        (impulse_response(&mut s, 1_500), s.tuning(), s.taps())
    };
    let (at_limit, tuning, _) = render(&controls(6_000.0, 1.0, 0.2, 0.33));
    assert_eq!(tuning.whole().get(), 6);
    for high in [6_001.0, 20_000.0, 1e9] {
        let (h, t, _) = render(&controls(high, 1.0, 0.2, 0.33));
        assert_eq!(t, tuning);
        assert!(
            h.iter()
                .zip(&at_limit)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    let (lowest, lowest_tuning, _) = render(&controls(50.0, 1.0, 0.2, 0.33));
    for bad in [f64::NAN, 0.0, -3.0, f64::INFINITY, 10.0] {
        let (h, t, _) = render(&controls(bad, 1.0, 0.2, 0.33));
        assert_eq!(t, lowest_tuning, "{bad}");
        assert!(
            h.iter()
                .zip(&lowest)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    // 49 kHz at 500 Hz: rails of 48.
    let taps_at = |x: f64, y: f64| {
        let s = string(&controls(500.0, 1.0, x, y), 49_000.0);
        (s.taps().excitation.get(), s.taps().pickup.get())
    };
    assert_eq!(taps_at(0.2, 0.33), (10, 16));
    assert_eq!(taps_at(0.0, 0.0), (1, 1));
    assert_eq!(taps_at(1.0, 1.0), (47, 47));
    assert_eq!(taps_at(0.5, 0.5), (24, 24));
}

/// A decay that is not above zero is a string that does not ring: the response is the input's own
/// two halves met at the pickup, and nothing after.
#[test]
fn a_decay_of_no_time_does_not_ring() {
    for decay in [0.0, -1.0, f64::NAN] {
        let mut s = string(&controls(500.0, decay, 0.3, 0.3), 49_000.0);
        assert_eq!(s.loop_gain(), PerTripDecay::SILENT);
        let h = impulse_response(&mut s, 400);
        assert_eq!(h[0], 1.0, "excited and read at one point: the input itself");
        assert!(h[1..].iter().all(|&y| y == 0.0), "{decay}");
    }
}

/// A NaN or an infinity in the input enters the rails by `DelayLine::add`, is passed on in its block and
/// the string is reset after it: the next block, an impulse, sounds as a fresh string's does.
#[test]
fn a_non_finite_input_does_not_latch() {
    let c = controls(440.0, 1.0, 0.2, 0.33);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = string(&c, 48_000.0);
        let mut first = noise(400, 11);
        first[7] = bad;
        s.process(&mut first);
        assert!(first.iter().any(|y| !y.is_finite()), "{bad}: passed on");
        assert!(s.is_finite(), "{bad}: reset after the block");
        let mut fresh = string(&c, 48_000.0);
        let after = impulse_response(&mut s, 1_000);
        let want = impulse_response(&mut fresh, 1_000);
        assert!(
            after
                .iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{bad}: the second block is a fresh string's"
        );
    }
}

/// A caller of `tick` finds an injected NaN with `is_finite`, which the injection alone reaches
/// (nothing was pushed that was not finite).
#[test]
fn a_tick_that_injected_a_non_finite_frame_is_found_by_is_finite() {
    let mut s = string(&controls(440.0, 1.0, 0.2, 0.33), 48_000.0);
    assert!(s.is_finite());
    let _ = s.tick(1.0);
    assert!(s.is_finite());
    let _ = s.tick(f64::NAN);
    assert!(!s.is_finite());
    s.reset();
    assert!(s.is_finite());
}

/// The tail covers the ring-out of an impulse, a noise burst and a step at -60 and -120 dB of the
/// input's peak.
#[test]
fn the_tail_covers_the_ring_out_of_every_stimulus() {
    for (f0, t60, rate) in [
        (100.0, 0.3, 48_000.0),
        (400.0, 0.3, 48_000.0),
        (2_000.0, 1.0, 44_100.0),
    ] {
        let period = (rate / f0) as usize;
        let stimuli: [(&str, Vec<f64>); 3] = [
            ("impulse", impulse(1)),
            ("noise burst", noise(2 * period, 5)),
            ("step", vec![1.0; 2 * period]),
        ];
        for (name, input) in stimuli {
            for floor in [Db::new(-60.0), Db::new(-120.0)] {
                let mut s = string(&controls(f0, t60, 0.2, 0.33), rate);
                let Tail::Finite(tail) = s.tail(floor) else {
                    panic!("a finite tail")
                };
                let mut y = input.clone();
                y.resize(input.len() + tail.get() + 20_000, 0.0);
                s.process(&mut y);
                let what = format!("{f0} Hz, {name}, {floor:?}");
                assert_tail_covers(&what, &input, tail.get(), floor, &[&y]);
            }
        }
    }
}

/// The tail covers the worst input of peak 1, the one signed as the response reversed, at -60 and
/// -120 dB, across the decay from short to long, the highest pitch, a low one and the positions of
/// the injection and the pickup (together, at the ends and either side of the middle).
#[test]
fn the_tail_covers_the_worst_input_across_the_range() {
    let rate = 48_000.0;
    // The highest pitch has rails of a few frames, and the two waves at its pickup nearly cancel: the
    // response is far shorter than the figure that covers any positions.
    let cases = [
        ("default", 3.0, controls(220.0, 0.3, 0.2, 0.33)),
        ("low and long", 3.0, controls(55.0, 0.5, 0.2, 0.33)),
        ("short", 3.0, controls(220.0, 0.02, 0.2, 0.33)),
        ("highest", f64::INFINITY, controls(6_000.0, 0.5, 0.2, 0.33)),
        ("together", 3.0, controls(330.0, 0.3, 0.4, 0.4)),
        ("at the ends", 3.0, controls(330.0, 0.3, 0.02, 0.98)),
        ("across the middle", 3.0, controls(330.0, 0.3, 0.45, 0.55)),
    ];
    for (name, slack, c) in cases {
        let s = string(&c, rate);
        assert_covers_worst_input(
            name,
            slack,
            |floor| s.tail(floor),
            |x| {
                let mut fresh = string(&c, rate);
                let mut y = x.to_vec();
                fresh.process(&mut y);
                y
            },
        );
    }
}

/// A deeper floor takes a longer tail, and the answer is the same asked again after a different one.
#[test]
fn a_deeper_floor_takes_a_longer_tail_and_the_answer_is_kept() {
    let s = string(&controls(220.0, 0.5, 0.2, 0.33), 48_000.0);
    let tail_frames = |db: f64| s.tail(Db::new(db)).samples().unwrap().get();
    let (a, b, c) = (tail_frames(-60.0), tail_frames(-120.0), tail_frames(-90.0));
    assert!(a < c && c < b, "{a:?} {c:?} {b:?}");
    assert_eq!((tail_frames(-60.0), tail_frames(-120.0)), (a, b));
}

/// Any cut of the stream renders the same bits.
#[test]
fn any_split_of_the_stream_renders_the_same_bits() {
    let c = controls(330.0, 1.0, 0.2, 0.33);
    let input = noise(1_000, 3);
    let mut want = input.clone();
    string(&c, 48_000.0).process(&mut want);
    let mut cut = string(&c, 48_000.0);
    let mut got = input;
    let mut at = 0;
    for len in [1, 7, 64, 200, 1, 727] {
        cut.process(&mut got[at..at + len]);
        at += len;
    }
    assert_eq!(at, got.len());
    assert!(
        got.iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

/// A rate no device has saturates the rails at `MAX_CAPACITY` frames each and the string still
/// sounds the period it was asked for: `2M + 1 + d` is the longest loop.
#[test]
fn a_loop_past_the_longest_line_saturates_to_it() {
    let rate = SampleRate::new(4e9).unwrap();
    let mut s = WaveguideString::<f32>::new(LowestPitch::new(Hz::new(1.0)).unwrap(), rate);
    s.retarget(&WaveguideControls {
        frequency: Hz::new(1.0),
        ..PLAIN_WAVEGUIDE
    });
    let t = s.tuning();
    let total = t.whole().get() as f64 + 1.0 + t.allpass_delay().get();
    assert_eq!(total, tutti_dsp_delay_line::MAX_CAPACITY.get() as f64);
    assert!(t.whole().get() / 2 <= tutti_dsp_delay_line::MAX_CAPACITY.get());
    let _ = s.tick(1.0);
}

/// A new string is at the default controls, read from what it does and not from the constants: its
/// fundamental is at 220 Hz and falls 60 dB in 2 s, and its
/// excitation and pickup are within a frame of a fifth and a third of the rail.
#[test]
fn a_new_string_rings_at_220_hz_and_falls_60_db_in_two_seconds() {
    let rate = 48_000.0;
    let s = WaveguideString::<f64>::new(LowestPitch::DEFAULT, SampleRate::new(rate).unwrap());
    let h = impulse_response(&mut s.clone(), 48_000);
    let w = TAU * 220.0 / rate;
    let got = peak(&h[..9_600], 0.98 * w, 1.02 * w);
    assert!(cents(got, w).abs() < 0.5, "{} cents", cents(got, w));
    let fall = t60(&h, got, rate, 0.05, 0.5, 0.1);
    assert!((fall / 2.0 - 1.0).abs() < 0.01, "{fall} s");
    let t = s.tuning();
    let rail = (t.whole().get() / 2) as f64;
    let StringTaps {
        excitation: excite,
        pickup: pick,
    } = s.taps();
    assert!(
        (excite.get() as f64 - rail / 5.0).abs() <= 0.5,
        "{excite:?}"
    );
    assert!((pick.get() as f64 - rail * 0.33).abs() <= 0.5, "{pick:?}");
}

/// `tail_at(c)` on a string at other controls is the `tail()` of a string after `retarget(c)`, for
/// pitches from the lowest to the highest and decays from none to no limit (`None`); the positions do not
/// enter it.
#[test]
fn the_tail_at_controls_is_the_tail_after_retargeting_to_them() {
    for frequency in [0.0, 20.0, 110.0, 440.0, 3_000.0, 7_000.0] {
        for decay in [Some(0.0), Some(0.05), Some(2.0), None] {
            for (excitation, pickup) in [(0.2, 0.33), (0.7, 0.9)] {
                let c = WaveguideControls {
                    decay: decay.map(Seconds::new),
                    ..controls(frequency, 1.0, excitation, pickup)
                };
                let other = string(&controls(330.0, 1.0, 0.2, 0.33), 48_000.0);
                let mut retargeted = other.clone();
                retargeted.retarget(&c);
                assert_eq!(
                    other.tail_at(&c, TAIL_FLOOR),
                    retargeted.tail(TAIL_FLOOR),
                    "{frequency} Hz {decay:?} s"
                );
            }
        }
    }
}

/// Asking `tail_at` changes nothing: the render is bit-identical to one that never asked, and the
/// string's own `tail`, tuning and taps are as they were.
#[test]
fn asking_for_a_tail_at_controls_leaves_the_render_bit_identical() {
    let c = controls(330.0, 1.0, 0.2, 0.33);
    let input = noise(2_000, 5);
    let mut want = input.clone();
    string(&c, 48_000.0).process(&mut want);
    let mut asked = string(&c, 48_000.0);
    let (tail, tuning, taps) = (asked.tail(TAIL_FLOOR), asked.tuning(), asked.taps());
    let mut got = input;
    for part in got.chunks_mut(500) {
        let _ = asked.tail_at(&controls(1_000.0, 0.1, 0.5, 0.6), TAIL_FLOOR);
        asked.process(part);
    }
    assert_eq!(
        (asked.tail(TAIL_FLOOR), asked.tuning(), asked.taps()),
        (tail, tuning, taps)
    );
    assert!(
        got.iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

/// A string is linear at its controls, so a pluck on a ringing string is the ringing signal plus the
/// pluck: the output of two bursts, the second while the first rings, is the sum of the outputs of
/// each alone, to rounding.
#[test]
fn a_pluck_while_ringing_adds_to_the_ringing() {
    let c = controls(220.0, 2.0, 0.2, 0.33);
    let len = 6_000;
    let mut first = noise(len, 1);
    first[100..].fill(0.0);
    let mut second = vec![0.0; len];
    second[3_000..3_100].copy_from_slice(&noise(100, 2));
    let both: Vec<f64> = first.iter().zip(&second).map(|(a, b)| a + b).collect();
    let run = |mut x: Vec<f64>| {
        string(&c, 48_000.0).process(&mut x);
        x
    };
    let (sum, a, b) = (run(both), run(first), run(second));
    let worst = sum
        .iter()
        .zip(a.iter().zip(&b))
        .map(|(s, (a, b))| (s - a - b).abs())
        .fold(0.0, f64::max);
    let scale = sum.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(scale > 0.1, "{scale}");
    assert!(worst <= 1e-12 * scale, "{worst} vs {scale}");
}

fn ringing(frequency: f64) -> WaveguideString<f64> {
    let mut s = string(&controls(frequency, 4.0, 0.2, 0.33), 48_000.0);
    // A pulse of a raised cosine, 120 frames: a pluck with little above its low partials.
    let mut y: Vec<f64> = (0..120)
        .map(|n| 0.5 - 0.5 * (TAU * f64::from(n) / 120.0).cos())
        .collect();
    y.resize(8_000, 0.0);
    s.process(&mut y);
    s
}

/// The largest step between two frames, against the largest frame.
fn steepest(y: &[f64]) -> f64 {
    let step = y
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0, f64::max);
    step / y.iter().fold(0.0f64, |p, v| p.max(v.abs()))
}

/// The round trip's period moves from where it is to the target in a straight line, redesigned
/// every 16 frames: within one redesign's step of the line at every frame, never jumping by more,
/// and the target's exactly from the last frame on. A retune that jumps puts it at the target at
/// the call.
#[test]
fn a_ramped_retune_moves_the_period_in_a_straight_line_without_a_jump() {
    for (from, to, frames) in [(220.0, 247.0, 4_800usize), (1_000.0, 800.0, 600)] {
        let mut s = ringing(from);
        let start = s.period;
        let target = 48_000.0 / to;
        let step = 16.0 * (target - start).abs() / frames as f64;
        s.retarget_in(&controls(to, 4.0, 0.2, 0.33), Samples::new(frames));
        assert_eq!(
            s.period, start,
            "{from} -> {to}: the call leaves the period"
        );
        let mut last = s.period;
        for k in 1..=frames + 40 {
            s.tick(0.0);
            let line = start + (target - start) * (k.min(frames) as f64 / frames as f64);
            assert!(
                (s.period - line).abs() <= step * (1.0 + 1e-9),
                "{from} -> {to}, frame {k}: period {} against the line {line}",
                s.period
            );
            assert!(
                (s.period - last).abs() <= step * (1.0 + 1e-9),
                "{from} -> {to}, frame {k}: a jump"
            );
            last = s.period;
        }
        assert_eq!(s.period, target, "{from} -> {to}");
    }
    let mut jumped = ringing(220.0);
    jumped.retarget(&controls(247.0, 4.0, 0.2, 0.33));
    assert_eq!(jumped.period, 48_000.0 / 247.0);
}

/// The output has no step on the way larger than the string's own: within 1.6 of the steeper of the
/// strings steady at the two ends (the pickup moves a frame along the string where the rails'
/// length changes, which is the step beyond it), where a retune that jumps goes past twice it (the
/// first case, 220 to 247 Hz: 3.3 times).
#[test]
fn a_ramped_retune_has_no_step_larger_than_the_strings_own() {
    for (from, to, frames) in [(220.0, 247.0, 4_800usize), (880.0, 988.0, 4_800)] {
        let render = |mode: u8| {
            let mut s = ringing(from);
            match mode {
                0 => {}
                1 => s.retarget(&controls(to, 4.0, 0.2, 0.33)),
                _ => s.retarget_in(&controls(to, 4.0, 0.2, 0.33), Samples::new(frames)),
            }
            let mut y = vec![0.0; frames + 2_000];
            s.process(&mut y);
            y
        };
        let mut at_target = ringing(to);
        let mut steady_to = vec![0.0; frames + 2_000];
        at_target.process(&mut steady_to);
        let reference = steepest(&render(0)).max(steepest(&steady_to));
        let ramp = steepest(&render(2));
        let jump = steepest(&render(1));
        assert!(
            ramp <= 1.6 * reference,
            "{from} -> {to}: ramp {ramp}, steady {reference}"
        );
        if from == 220.0 {
            assert!(
                jump > 2.0 * reference,
                "{from} -> {to}: jump {jump}, steady {reference}"
            );
        }
    }
}

/// A glide of no frames is the retune that jumps, bit for bit; any split of the stream renders the
/// same bits across a glide.
#[test]
fn a_glide_of_no_frames_is_a_jump_and_a_split_stream_renders_the_same_bits() {
    let mut a = ringing(300.0);
    let mut b = a.clone();
    a.retarget(&controls(350.0, 4.0, 0.2, 0.33));
    b.retarget_in(&controls(350.0, 4.0, 0.2, 0.33), Samples::new(0));
    let (mut ya, mut yb) = (vec![0.0; 3_000], vec![0.0; 3_000]);
    a.process(&mut ya);
    b.process(&mut yb);
    assert_eq!(ya, yb);
    let mut whole = ringing(440.0);
    let mut cut = whole.clone();
    whole.retarget_in(&controls(523.0, 4.0, 0.2, 0.33), Samples::new(2_000));
    cut.retarget_in(&controls(523.0, 4.0, 0.2, 0.33), Samples::new(2_000));
    let mut u = noise(4_000, 9);
    let mut v = u.clone();
    whole.process(&mut u);
    for part in v.chunks_mut(97) {
        cut.process(part);
    }
    assert_eq!(u, v);
}

/// While a glide is on its way the tail is `Unknown`: the loop changes in time and its memory is
/// rebuilt where the length changes, which the lemma for a fixed loop does not cover. From the frame
/// the glide arrives the tail is that of the loop at the target, and it covers the worst input that
/// begins there, at -60 and -120 dB of the input's peak, for a glide down and a glide up.
#[test]
fn the_tail_of_a_string_on_a_glide_is_unknown_until_it_arrives() {
    let glide = 300;
    for (from, to) in [(880.0, 330.0), (110.0, 330.0)] {
        let target = controls(to, 0.1, 0.2, 0.33);
        let start = || {
            let mut s = string(&controls(from, 0.1, 0.2, 0.33), 48_000.0);
            s.retarget_in(&target, Samples::new(glide));
            s
        };
        for floor in [Db::new(-60.0), Db::new(-120.0)] {
            let mut s = start();
            assert_eq!(
                s.tail(floor),
                Tail::Unknown,
                "{from} Hz to {to} Hz at the start"
            );
            s.process(&mut vec![0.0; glide - 1]);
            assert_eq!(
                s.tail(floor),
                Tail::Unknown,
                "{from} Hz to {to} Hz, a frame short"
            );
            s.process(&mut [0.0]);
            let Tail::Finite(tail) = s.tail(floor) else {
                panic!("a finite tail once it has arrived")
            };
            assert_eq!(s.tail(floor), s.tail_at(&target, floor));
            assert_tail_covers_probed_worst_input(
                &format!("a glide from {from} Hz to {to} Hz, {floor:?}"),
                tail.get(),
                floor,
                300,
                |x: &[f64]| {
                    let mut s = start();
                    s.process(&mut vec![0.0; glide]);
                    let mut y = x.to_vec();
                    s.process(&mut y);
                    vec![y]
                },
            );
        }
    }
}

/// A decay of `None` has no limit, as the infinity it replaces: the loop gain is the longest, just
/// under one; a decay of infinity is no time and gives a string that does not ring.
#[test]
fn a_decay_of_none_is_the_longest_loop_gain() {
    let with = |decay: Option<Seconds>| {
        string(
            &WaveguideControls {
                decay,
                ..controls(220.0, 1.0, 0.2, 0.33)
            },
            48_000.0,
        )
        .loop_gain()
    };
    assert_eq!(with(None), tutti_units::PerTripDecay::LONGEST);
    assert_eq!(
        with(Some(Seconds::new(f64::INFINITY))),
        tutti_units::PerTripDecay::SILENT
    );
    assert!(with(Some(Seconds::new(1.0))) < with(None));
}

/// A string in `f32` at `rate`, lowest 20 Hz, on `c`.
fn rest_string(rate: SampleRate, c: &WaveguideControls) -> WaveguideString<f32> {
    let mut s = WaveguideString::new(LowestPitch::new(Hz::new(20.0)).unwrap(), rate);
    s.retarget(c);
    s
}

fn run_block(s: &mut WaveguideString<f32>, block: &mut [f32]) {
    s.process(block);
}

fn run_block_bits(s: &mut WaveguideString<f32>, x: &[f32]) -> Vec<u32> {
    let mut y = x.to_vec();
    s.process(&mut y);
    y.iter().map(|v| v.to_bits()).collect()
}

/// At a decay of 4 s (a round trip gain of `10^(-3 period / (4 fs))`, 0.992 at 110 Hz and 8 kHz), with
/// the excitation at the bridge end and a glide of 300 frames on its way as the burst goes in, a string
/// comes to rest after the sound stops: the loop falls 60 dB in a decay time, so from a full-scale burst
/// to the level of `negligible()` (1e-19, 380 dB under full scale) takes 380 / 60 decay times, a quarter
/// more for the loop's own gain over the input's and the burst's, and the rails to empty. At 8 kHz that
/// is 6.33 * 4 * 1.25 * 8000 + 2 rails (about 31.7 s of silence and the rails); the figure is the same in
/// decay times at 48 kHz.
#[test]
fn a_waveguide_string_at_a_long_decay_comes_to_rest() {
    flush_denormals::with_no_denormals(|| {
        let rate = SampleRate::new(8_000.0).unwrap();
        let mut s = rest_string(rate, &controls(110.0, 4.0, 0.9, 0.2));
        assert!(s.is_at_rest(), "a new string");
        s.retarget_in(&controls(147.0, 4.0, 0.9, 0.2), Samples::new(300));
        let limit = (380.0 / 60.0 * 4.0 * 1.25 * rate.get()) as usize + 4 * s.rail;
        let landed = frames_to_rest(&mut s, run_block, WaveguideString::is_at_rest, 2_000, limit);
        assert!(landed.is_some(), "not at rest in {limit} frames");
        assert!(!s.glide.is_moving());
        // At rest silence stays silence, to the bit, and the state stays 0.
        let mut quiet = vec![0.0f32; 4_800];
        s.process(&mut quiet);
        assert!(quiet.iter().all(|y| y.to_bits() == 0));
        assert!(s.is_at_rest());
        // Sound makes it not at rest and reset makes it at rest again.
        s.tick(1.0);
        assert!(!s.is_at_rest());
        s.reset();
        assert!(s.is_at_rest());
    });
}

/// A string that skipped the silence after it came to rest (`advance` by the frames, the states
/// untouched) renders a sound that returns to the bit what one that ran the silence renders, with a
/// glide that begins as the silence does and ends inside it, and the silence not a whole count of glide
/// steps. A string that is not advanced renders differently.
#[test]
fn a_waveguide_string_that_skipped_its_rest_renders_the_bits_of_one_that_ran_it() {
    flush_denormals::with_no_denormals(|| {
        let rate = SampleRate::new(8_000.0).unwrap();
        let from = controls(110.0, 0.5, 0.9, 0.2);
        let to = controls(173.0, 0.3, 0.7, 0.4);
        let burst: Vec<f32> = noise(700, 5).iter().map(|&v| v as f32).collect();
        let again: Vec<f32> = noise(3_000, 6).iter().map(|&v| v as f32).collect();
        for glide in [0, 1_000, 9_001, 40_000] {
            let (mut ran, mut skipped) = (rest_string(rate, &from), rest_string(rate, &from));
            for s in [&mut ran, &mut skipped] {
                s.process(&mut burst.clone());
            }
            let mut at_rest = None;
            for done in (0..100_000).step_by(100) {
                if skipped.is_at_rest() {
                    at_rest = Some(done);
                    break;
                }
                skipped.process(&mut [0.0f32; 100]);
            }
            let at_rest = at_rest.expect("it comes to rest");
            ran.process(&mut vec![0.0f32; at_rest]);
            assert!(ran.is_at_rest());
            let silence = 20_000 + 17;
            for s in [&mut ran, &mut skipped] {
                s.retarget_in(&to, Samples::new(glide));
            }
            ran.process(&mut vec![0.0f32; silence]);
            let mut idle = skipped.clone();
            skipped.advance(Samples::new(silence));
            let want = run_block_bits(&mut ran, &again);
            assert_eq!(run_block_bits(&mut skipped, &again), want, "glide {glide}");
            if glide > 0 {
                assert_ne!(
                    run_block_bits(&mut idle, &again),
                    want,
                    "glide {glide}: not advanced"
                );
            }
            assert!(want.iter().any(|&b| f32::from_bits(b) != 0.0), "it sounds");
        }
    });
}

/// Each state the next frame reads, alone, makes a string not at rest: the two rails, the two ends'
/// averages and the tuning all-pass.
#[test]
fn any_one_state_of_a_waveguide_string_with_sound_in_it_is_not_at_rest() {
    let at_rest = rest_string(SampleRate::HZ_48000, &controls(220.0, 1.0, 0.9, 0.2));
    assert!(at_rest.is_at_rest());
    let mut s = at_rest.clone();
    s.right.push(1.0);
    assert!(!s.is_at_rest(), "the right rail");
    let mut s = at_rest.clone();
    s.left.push(1.0);
    assert!(!s.is_at_rest(), "the left rail");
    let mut s = at_rest.clone();
    s.bridge_loss.tick(&mut s.bridge_state, 1.0);
    assert!(!s.is_at_rest(), "the bridge's average");
    let mut s = at_rest.clone();
    s.nut_loss.tick(&mut s.nut_state, 1.0);
    assert!(!s.is_at_rest(), "the nut's average");
    let mut s = at_rest.clone();
    s.allpass.tick(1.0);
    assert!(!s.is_at_rest(), "the tuning all-pass");
}

/// The frames a glide has run before it is skipped: not a whole count of glide steps.
const INTO: usize = 7;

/// A string at rest, `INTO` frames into a glide of `glide` frames.
fn gliding(glide: usize) -> WaveguideString<f32> {
    let mut s = rest_string(
        SampleRate::new(8_000.0).unwrap(),
        &controls(110.0, 0.5, 0.9, 0.2),
    );
    s.retarget_in(&controls(173.0, 0.3, 0.7, 0.4), Samples::new(glide));
    quiet(&mut s, INTO);
    s
}

/// Runs `frames` frames of silence.
fn quiet(s: &mut WaveguideString<f32>, frames: usize) {
    let mut block = [0.0f32; 512];
    let mut left = frames;
    while left > 0 {
        let take = left.min(block.len());
        block[..take].fill(0.0);
        s.process(&mut block[..take]);
        left -= take;
    }
}

/// The period now and the bits of what a sound then renders, through the rest of a glide.
fn period_and_bits(s: &WaveguideString<f32>) -> (u64, Vec<u32>) {
    let mut s = s.clone();
    let period = s.period.to_bits();
    let mut y: Vec<f32> = noise(2_000, 6).iter().map(|&v| v as f32).collect();
    s.process(&mut y);
    (period, y.iter().map(|v| v.to_bits()).collect())
}

/// Mid-glide, `advance(n)` leaves the string as `n` frames of silence do, bit for bit: within a
/// glide step, on its edge, over many steps, over a million frames and past the glide's end.
#[test]
fn advance_on_a_glide_of_a_waveguide_string_is_running_bit_for_bit() {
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
fn a_split_advance_on_a_glide_of_a_waveguide_string_is_the_whole_advance() {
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
fn advance_of_any_count_on_a_glide_of_a_waveguide_string_returns() {
    let glide = 1_000_000_000 * 8_000;
    let mut s = gliding(glide);
    s.advance(Samples::new(glide / 2));
    assert_eq!(s.tail(Db::new(-120.0)), Tail::Unknown);
    s.advance(Samples::new(usize::MAX / 2));
    assert_ne!(s.tail(Db::new(-120.0)), Tail::Unknown);
}

/// A string with both settings on: a stiff one that loses through one pole.
fn stiff(frequency: f64) -> WaveguideControls {
    WaveguideControls {
        inharmonicity: Inharmonicity::new(3.8e-4).unwrap(),
        loss: StringLoss::OnePole {
            high_decay: Some(Seconds::new(0.4)),
        },
        ..controls(frequency, 2.0, 0.13, 0.33)
    }
}

/// Handing the bridge's wave back negated is the string's own rigid end, to the bit, on a glide and
/// with every setting.
#[test]
fn a_rigid_bridge_given_back_by_hand_is_the_string_to_the_bit() {
    for c in [controls(330.0, 1.0, 0.2, 0.33), stiff(330.0)] {
        let mut own = string(&c, 48_000.0);
        let mut joined = own.clone();
        let target = WaveguideControls {
            frequency: Hz::new(247.0),
            ..c
        };
        own.retarget_in(&target, Samples::new(700));
        joined.retarget_in(&target, Samples::new(700));
        for x in noise(3_000, 9) {
            let arriving = joined.bridge_wave();
            let y = joined.tick_reflected(-arriving, x);
            assert_eq!(y.to_bits(), own.tick(x).to_bits());
        }
    }
}

/// A bridge that gives back `k` of the wave is a round trip of `rho k`: at a whole all-pass the
/// pickup repeats as `h[n] = rho k (h[n - 97] + 2 h[n - 98] + h[n - 99]) / 4`.
#[test]
fn a_bridge_that_gives_back_less_is_a_round_trip_that_keeps_less() {
    let k = 0.8;
    let mut s = string(&controls(500.0, 0.5, 0.2, 0.33), 49_000.0);
    let rho = s.loop_gain().get();
    let h: Vec<f64> = (0..2_000)
        .map(|n| {
            let arriving = s.bridge_wave();
            s.tick_reflected(-k * arriving, f64::from(u8::from(n == 0)))
        })
        .collect();
    assert!(h[500..].iter().any(|&v| v.abs() > 1e-4));
    for n in 99..h.len() {
        let want = rho * k * (h[n - 97] + 2.0 * h[n - 98] + h[n - 99]) / 4.0;
        assert!((h[n] - want).abs() < 1e-14, "frame {n}");
    }
}

/// A stiff string's partials are at `f_m = m f0 sqrt(1 + B m^2)`, `f1` the pitch asked for: within
/// 1.5 cents to the eighth, where the eighth is 20 cents over the harmonic.
#[test]
fn a_stiff_strings_partials_are_stretched_as_the_stiffness_says() {
    let (rate, f1, b) = (48_000.0, 261.63, 3.8e-4);
    for loss in [AVERAGE, StringLoss::OnePole { high_decay: None }] {
        let c = WaveguideControls {
            inharmonicity: Inharmonicity::new(b).unwrap(),
            loss,
            ..controls(f1, 4.0, 0.13, 0.33)
        };
        let h = impulse_response(&mut string(&c, rate), 48_000);
        let f0 = f1 / (1.0 + b).sqrt();
        for m in 1..=7 {
            let m = f64::from(m);
            let want = TAU * m * f0 * (1.0 + b * m * m).sqrt() / rate;
            let got = peak_near(&h, want);
            assert!(
                cents(got, want).abs() < 1.5,
                "{loss:?}, partial {m}: {} cents",
                cents(got, want)
            );
        }
    }
}

/// The amplitude of the partial at `w` in the `len` frames of `h` from `from`.
fn level(h: &[f64], w: f64, from: usize, len: usize) -> f64 {
    let windowed: Vec<f64> = h[from..from + len]
        .iter()
        .enumerate()
        .map(|(n, &v)| v * (0.5 - 0.5 * (TAU * n as f64 / len as f64).cos()))
        .collect();
    tutti_dsp_fixtures::dtft_magnitude(&windowed, w)
}

/// The T60 of the partial near `hz`, from its amplitude at two times.
fn partial_t60(h: &[f64], hz: f64, rate: f64) -> f64 {
    let len = (0.04 * rate) as usize;
    let (early, late) = ((0.05 * rate) as usize, (0.2 * rate) as usize);
    let w = peak_near(&h[early..early + len], TAU * hz / rate);
    let fall = 20.0 * (level(h, w, late, len) / level(h, w, early, len)).log10();
    -60.0 * (late - early) as f64 / rate / fall
}

/// The one-pole's two decay times are the T60 of the low modes and of the modes at 4 kHz, at 48 kHz
/// and at 192 kHz alike.
#[test]
fn the_one_pole_holds_its_two_decay_times_at_any_rate() {
    let c = WaveguideControls {
        loss: StringLoss::OnePole {
            high_decay: Some(Seconds::new(0.3)),
        },
        ..controls(200.0, 2.0, 0.13, 0.33)
    };
    for rate in [48_000.0, 192_000.0] {
        let h = impulse_response(&mut string(&c, rate), (0.25 * rate) as usize);
        let low = partial_t60(&h, 200.0, rate);
        let high = partial_t60(&h, 4_000.0, rate);
        assert!((low / 2.0 - 1.0).abs() < 0.05, "{rate}: low {low} s");
        assert!((high / 0.3 - 1.0).abs() < 0.05, "{rate}: high {high} s");
    }
}

/// At the lowest pitch a flat one-pole, and a stiffness, leave more of the loop to the rails than
/// the averages do: the all-pass takes what the rails cannot hold, and the pitch is kept.
#[test]
fn the_lowest_pitch_is_in_tune_where_the_rails_are_full() {
    // A lowest period of 2401 frames: rails of 1199 under the averages, 1200 without them.
    let (rate, f0) = (48_000.0, 48_000.0 / 2_401.0);
    let c = WaveguideControls {
        loss: StringLoss::OnePole { high_decay: None },
        ..controls(f0, 30.0, 0.13, 0.33)
    };
    let h = impulse_response(&mut string_with(f0, &c, rate), 192_000);
    let w0 = TAU * f0 / rate;
    let got = peak_near(&h, w0);
    assert!(cents(got, w0).abs() < 0.2, "{} cents", cents(got, w0));
}

/// The tail of a string with the settings on covers the worst input.
#[test]
fn the_tail_covers_the_worst_input_with_stiffness_and_one_pole() {
    let cases = [
        stiff(220.0),
        stiff(1_760.0),
        // A short loop whose pole carries more than half of its delay.
        WaveguideControls {
            loss: StringLoss::OnePole {
                high_decay: Some(Seconds::new(1e-6)),
            },
            ..controls(3_000.0, 0.3, 0.3, 0.7)
        },
        WaveguideControls {
            loss: StringLoss::OnePole {
                high_decay: Some(Seconds::new(0.02)),
            },
            ..controls(440.0, 0.3, 0.3, 0.7)
        },
        WaveguideControls {
            inharmonicity: Inharmonicity::new(0.01).unwrap(),
            ..controls(880.0, 0.3, 0.3, 0.7)
        },
    ];
    for c in cases {
        assert_covers_worst_input(
            &format!("{c:?}"),
            f64::INFINITY,
            |floor| string(&c, 48_000.0).tail(floor),
            |x| {
                let mut y = x.to_vec();
                string(&c, 48_000.0).process(&mut y);
                y
            },
        );
    }
}

/// A reset silences the dispersion cascade with the rest.
#[test]
fn a_reset_stiff_string_is_at_rest_and_silent() {
    let mut s = string(&stiff(220.0), 48_000.0);
    let mut x = noise(2_000, 4);
    s.process(&mut x);
    assert!(!s.is_at_rest());
    s.reset();
    assert!(s.is_at_rest());
    assert!((0..2_000).all(|_| s.tick(0.0) == 0.0));
}

/// A glide on a stiff string rebuilds the cascade where the rails change length: no step larger
/// than the string's own.
#[test]
fn a_glide_on_a_stiff_string_has_no_step_larger_than_its_own() {
    let mut s = string(&stiff(330.0), 48_000.0);
    let mut x = vec![0.0; 24_000];
    for (i, v) in x.iter_mut().take(100).enumerate() {
        *v = (TAU * i as f64 / 100.0).sin();
    }
    s.process(&mut x[..12_000]);
    let own = steepest(&x[4_000..12_000]);
    s.retarget_in(&stiff(294.0), Samples::new(6_000));
    s.process(&mut x[12_000..]);
    let glided = steepest(&x[11_999..]);
    assert!(glided < 1.5 * own, "{glided} against {own}");
}

/// A stiffness taken off leaves its sound in the bypassed cascade: the string is not at rest, since
/// that sound comes out when the stiffness returns, until a reset.
#[test]
fn a_cascade_bypassed_with_sound_in_it_keeps_the_string_from_rest() {
    flush_denormals::with_no_denormals(|| {
        let mut s = WaveguideString::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
        s.retarget(&stiff(220.0));
        let mut x: Vec<f32> = noise(2_000, 6).iter().map(|&v| v as f32).collect();
        s.process(&mut x);
        s.retarget(&controls(220.0, 0.05, 0.13, 0.33));
        let mut silence = vec![0.0f32; 48_000];
        s.process(&mut silence);
        assert!(silence[47_000..].iter().all(|&y| y == 0.0));
        assert!(!s.is_at_rest());
        s.reset();
        assert!(s.is_at_rest());
    });
}

/// What a stage whose state gives `tick` has stored: for a lossless one, all that comes out of it
/// with no input.
fn released(mut tick: impl FnMut() -> f64) -> f64 {
    (0..1_500).map(|_| tick().powi(2)).sum()
}

/// The energy of a string's waves as a sum of squares, without the impedance and the frame: the
/// rails, the all-passes and the bridge's low-pass `y = (1 - b) x + b y'`, which stores
/// `b / (1 - b) y'^2` and gives no more than it takes.
pub(crate) fn wave_energy(s: &WaveguideString<f64>) -> f64 {
    let mut sum: f64 = (0..s.rail)
        .map(|k| {
            let at = Samples::new(k);
            s.right.read_whole(at).powi(2) + s.left.read_whole(at).powi(2)
        })
        .sum();
    let LossDesign::Pole(b) = s.loss else {
        panic!("a struck string has a one-pole");
    };
    if b > 0.0 {
        let mut state = s.bridge_state;
        let out = s.bridge_loss.tick(&mut state, 0.0);
        sum += out * out / (b * (1.0 - b));
    }
    let mut allpass = s.allpass.clone();
    sum += released(|| allpass.tick(0.0));
    let mut dispersion = s.dispersion.clone();
    sum += released(|| dispersion.tick(0.0));
    let struck = s.struck.as_ref().expect("a struck string");
    let mut allpass = struck.allpass.clone();
    sum += released(|| allpass.tick(0.0));
    let mut dispersion = struck.dispersion.clone();
    sum + released(|| dispersion.tick(0.0))
}

/// A weighted average at each end keeps the pitch and takes from the fundamental what the closed
/// form says: each end has `|(1 - S) + S z^-1| = sqrt(1 - 2 S (1 - S) (1 - cos w))`, so a round
/// trip keeps `rho` times its square.
#[test]
fn a_stretched_average_at_each_end_keeps_its_pitch_and_decays_by_the_closed_form() {
    let (f0, rate) = (880.0, 48_000.0);
    for weight in [0.5, 0.2, 0.05, 0.8] {
        let c = WaveguideControls {
            loss: StringLoss::Average(DecayStretch::new(weight).unwrap()),
            ..controls(f0, 1.0, 0.13, 0.33)
        };
        let mut s = string(&c, rate);
        let rho = s.loop_gain().get();
        let h = impulse_response(&mut s, 24_000);
        let w = TAU * f0 / rate;
        let got = peak(&h[..4_800], 0.98 * w, 1.02 * w);
        assert!(cents(got, w).abs() < 0.5, "S {weight}: {}", cents(got, w));
        let kept = rho * (1.0 - 2.0 * weight * (1.0 - weight) * (1.0 - w.cos()));
        let want = 1_000f64.ln() / -kept.ln() / f0;
        let fall = t60(&h, got, rate, 0.05, 0.3, 0.05);
        assert!(
            (fall / want - 1.0).abs() < 0.01,
            "S {weight}: {fall} s against {want}"
        );
    }
}
