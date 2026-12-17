use super::*;
use crate::testing::{cents, peak, ring_frames};
use core::f64::consts::TAU;
use tutti_dsp_delay_line::AllPassForm;
use tutti_dsp_fixtures::{dtft, dtft_magnitude, impulse, noise};
use tutti_dsp_lti::TAIL_FLOOR;

fn string_with(lowest: f64, frequency: f64, decay: f64, rate: f64) -> KarplusStrong<f64> {
    let mut s = KarplusStrong::new(
        LowestPitch::new(Hz::new(lowest)).unwrap(),
        SampleRate::new(rate).unwrap(),
    );
    s.retarget(&KarplusStrongControls {
        frequency: Hz::new(frequency),
        decay: Seconds::new(decay),
    });
    s
}

/// A string of `frequency` and `decay` at `rate`, lowest 20 Hz, in `f64`.
fn string(frequency: f64, decay: f64, rate: f64) -> KarplusStrong<f64> {
    string_with(20.0, frequency, decay, rate)
}

/// The impulse response of `s`, `len` frames.
fn impulse_response(s: &mut KarplusStrong<f64>, len: usize) -> Vec<f64> {
    let mut h = impulse(len);
    s.process(&mut h);
    h
}

/// The pitches and rates the range is checked at: from 50 Hz to a sixth of the rate.
const CASES: [(f64, f64); 12] = [
    (50.0, 48_000.0),
    (110.0, 48_000.0),
    (220.0, 44_100.0),
    (261.63, 44_100.0),
    (440.0, 48_000.0),
    (880.0, 96_000.0),
    (1_000.0, 48_000.0),
    (1_760.0, 48_000.0),
    (3_520.0, 44_100.0),
    (6_000.0, 48_000.0),
    (15_000.0, 96_000.0),
    (8_000.0, 48_000.0),
];

/// The loop is `P = N + 1/2 + d` frames at the fundamental: the line's `N` whole frames, the
/// average's half a frame (`FirstOrder::response` of the loss filter) and the phase delay of the
/// tuning all-pass (the impulse response of the `AllPassFilter` that runs it, at `w0`), added up,
/// are `fs / f0` to 1e-9 of a frame, for the whole range. A frame off in `P` is `1200 / P` cents.
#[test]
fn the_loop_delay_plus_the_loss_and_all_pass_phase_delays_is_the_period() {
    for (f0, rate) in CASES {
        let s = string(f0, 1.0, rate);
        let w0 = TAU * f0 / rate;
        let loss = two_point_average::<f64>().response(Hz::new(f0), SampleRate::new(rate).unwrap());
        let loss_delay = -loss.im.atan2(loss.re) / w0;
        let mut allpass = AllPassFilter::<f64>::new(
            AllPassForm::Lattice,
            NonZeroUsize::MIN,
            s.tuning().coefficient(),
        );
        let mut h = impulse::<f64>(4_000);
        allpass.process(&mut h);
        let (re, im) = dtft(&h, w0);
        let allpass_delay = -im.atan2(re) / w0;
        let total = s.tuning().whole().get() as f64 + loss_delay + allpass_delay;
        assert!(
            (total - rate / f0).abs() < 1e-9,
            "{f0} Hz at {rate}: {total} frames against {}",
            rate / f0
        );
    }
}

/// The impulse response of the string peaks at the requested frequency: the Hann-windowed spectrum's
/// maximum is within the pole's shift of `f0`. The pole sits off the unit circle by the loop's decay a
/// frame `e = -ln(rho cos(w0 / 2)) / D`, `D` the loop's group delay `N + 1/2 + (1 - eta^2) /
/// (1 + 2 eta cos w0 + eta^2)` (the average's half frame and the all-pass's group delay), which
/// moves the resonance down by `e tan(w0 / 2) / (2 D)` radians a frame (the loop's log-gain is
/// analytic and falls `tan(w0 / 2) / 2` a radian); the bound is that, 10% over for the second order, plus 1e-7 of
/// `w0` for the other harmonics' leak; up to 1.76 kHz it is under 0.01 cent. Dropping the half frame of the average, or the all-pass's delay,
/// moves the peak by 0.5 to 1.5 frames in the period: 1% or more of the frequency.
#[test]
fn the_pitch_is_the_requested_frequency_to_the_poles_shift() {
    for (f0, rate) in CASES {
        let mut s = string(f0, 2.0, rate);
        let h = impulse_response(&mut s, 16_384);
        let tuning = s.tuning();
        let w0 = TAU * f0 / rate;
        let eta = -tuning.coefficient().get();
        let group = tuning.whole().get() as f64
            + 0.5
            + (1.0 - eta * eta) / (1.0 + 2.0 * eta * w0.cos() + eta * eta);
        let rho = s.loop_gain().get();
        let decay = -(rho * (w0 / 2.0).cos()).ln() / group;
        let shift = decay * (w0 / 2.0).tan() / (2.0 * group);
        let got = peak(&h, 0.97 * w0, 1.03 * w0);
        let bound = 1.1 * shift + 1e-7 * w0;
        assert!(
            (got - w0).abs() <= bound,
            "{f0} Hz at {rate}: {} cents off, the pole's shift {} cents",
            cents(got, w0),
            cents(w0 + bound, w0)
        );
        if f0 <= 1_760.0 {
            assert!(
                cents(got, w0).abs() < 0.01,
                "{f0} Hz at {rate}: {} cents off",
                cents(got, w0)
            );
        }
    }
}

/// The fundamental keeps `rho cos(w0 / 2)` of its amplitude each period: the loop's gain at `w0` is
/// that, real and positive, because the tuning makes the loop's phase a whole turn there (the
/// all-pass has magnitude 1), so the resonance has the height `1 / (1 - rho cos(w0 / 2))`. The
/// impulse response is summed to where it has fallen under 1e-14; a phase that is off by `phi` makes
/// `|1 - G|` larger by order `G phi`.
#[test]
fn the_fundamental_keeps_the_decay_times_the_averages_gain_each_period() {
    for (f0, rate) in CASES {
        for t60 in [0.3, 2.0] {
            let mut s = string(f0, t60, rate);
            let rho = s.loop_gain().get();
            let w0 = TAU * f0 / rate;
            let h = impulse_response(&mut s, ring_frames(rho, rate / f0));
            let want = 1.0 / (1.0 - rho * (w0 / 2.0).cos());
            let got = dtft_magnitude(&h, w0);
            assert!(
                (got - want).abs() < 1e-9 * want,
                "{f0} Hz at {rate}, T60 {t60}: {got} against {want}"
            );
        }
    }
}

/// The loop gain is the decay factor of the decay time: after `T60` seconds of trips it is 1e-3.
#[test]
fn the_loop_gain_falls_60_db_in_the_decay_time() {
    for (f0, rate, t60) in [
        (220.0, 48_000.0, 2.0),
        (1_000.0, 44_100.0, 0.5),
        (50.0, 48_000.0, 9.0),
    ] {
        let s = string(f0, t60, rate);
        let trips = t60 * f0;
        assert!(
            (s.loop_gain().get().powf(trips) - 1e-3).abs() < 1e-12,
            "{f0} Hz, T60 {t60}"
        );
    }
}

/// With a loop of `N + 3/2` frames the all-pass is a delay of one frame (`d = 1`, `g = 0`) and the
/// string is the textbook loop `y[n] = x[n] + rho (y[n - N - 1] + y[n - N - 2]) / 2`. Its impulse
/// response is the binomial: after `j` trips the echo has the weight `(rho / 2)^j C(j, i)` at the
/// frame `j (N + 1) + i`, and nothing sounds between. Its harmonic `k` keeps `rho cos(pi k f0 /
/// fs)` a period, so its resonance is `1 / (1 - rho cos(pi k f0 / fs))` at `k f0`, exactly,
/// for every harmonic whose peak the average has not taken under the floor.
#[test]
fn the_textbook_loop_is_binomial_and_each_harmonic_keeps_cos_pi_k_f0_over_fs_a_period() {
    let (rate, n) = (48_000.0, 46usize);
    let period = n as f64 + 1.5;
    let f0 = rate / period;
    let mut s = string(f0, 0.5, rate);
    assert_eq!(s.tuning().whole().get(), n);
    assert_eq!(s.tuning().coefficient().get(), 0.0);
    let rho = s.loop_gain().get();
    let h = impulse_response(&mut s, ring_frames(rho, period));
    let mut want = vec![0.0; 7 * (n + 1) + 8];
    let mut binomial = 1.0;
    for j in 0..=6usize {
        binomial = 1.0;
        for i in 0..=j {
            want[j * (n + 1) + i] = (rho / 2.0).powi(j as i32) * binomial;
            binomial = binomial * (j - i) as f64 / (i + 1) as f64;
        }
    }
    let _ = binomial;
    for (i, &w) in want.iter().enumerate().take(7 * (n + 1)) {
        assert!((h[i] - w).abs() < 1e-15, "frame {i}: {} against {w}", h[i]);
    }
    for k in 1..=6 {
        let w = TAU * k as f64 * f0 / rate;
        let want = 1.0 / (1.0 - rho * (core::f64::consts::PI * k as f64 * f0 / rate).cos());
        let got = dtft_magnitude(&h, w);
        assert!(
            (got - want).abs() < 1e-9 * want,
            "harmonic {k}: {got} against {want}"
        );
    }
}

/// A frequency above a sixth of the rate is clamped to it (a loop of six frames: `N = 4`), and one that
/// is not finite and above zero reads as the lowest: the string answers as the one built at the clamped
/// value, bit for bit.
#[test]
fn a_frequency_past_a_sixth_of_the_rate_is_clamped_and_a_bad_one_reads_as_the_lowest() {
    let rate = 48_000.0;
    let response = |f: f64| {
        let mut s = string_with(50.0, f, 1.0, rate);
        (impulse_response(&mut s, 2_000), s.tuning())
    };
    let (at_limit, tuning) = response(8_000.0);
    assert_eq!(tuning.whole().get(), 4);
    for high in [8_000.1, 20_000.0, 1e9] {
        let (h, t) = response(high);
        assert_eq!(t, tuning);
        assert!(
            h.iter()
                .zip(&at_limit)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    let (lowest, lowest_tuning) = response(50.0);
    assert_eq!(lowest_tuning.whole().get(), 958);
    for bad in [
        f64::NAN,
        0.0,
        -440.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        10.0,
    ] {
        let (h, t) = response(bad);
        assert_eq!(t, lowest_tuning, "{bad}");
        assert!(
            h.iter()
                .zip(&lowest)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

/// A decay that is not above zero, or NaN, is a loop that does not ring: the response is the input.
/// An infinite one is the slowest decay, the loop gain just under one, and the string still rings.
#[test]
fn a_decay_of_no_time_does_not_ring_and_an_infinite_one_rings() {
    for decay in [0.0, -1.0, f64::NAN] {
        let mut s = string(1_000.0, decay, 48_000.0);
        assert_eq!(s.loop_gain(), PerTripDecay::SILENT);
        let h = impulse_response(&mut s, 300);
        assert_eq!(h[0], 1.0);
        assert!(h[1..].iter().all(|&y| y == 0.0), "{decay}");
    }
    let mut s = string(1_000.0, f64::INFINITY, 48_000.0);
    assert_eq!(s.loop_gain(), PerTripDecay::LONGEST);
    let h = impulse_response(&mut s, 300);
    assert!(h[46..50].iter().any(|&y| y > 0.1));
}

/// A NaN or an infinity in the input is passed on in the block that carries it, and the string is
/// reset after it: the next block, an impulse, sounds as a fresh string's does, bit for bit
/// (the loop, the average's word and the all-pass's loop all start from silence).
#[test]
fn a_non_finite_input_does_not_latch() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = string(440.0, 1.0, 48_000.0);
        let mut first = noise(400, 11);
        first[7] = bad;
        s.process(&mut first);
        assert!(first.iter().any(|y| !y.is_finite()), "{bad}: passed on");
        assert!(s.is_finite(), "{bad}: reset after the block");
        let mut fresh = string(440.0, 1.0, 48_000.0);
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

/// A caller of `tick` finds the poison with `is_finite` and resets.
#[test]
fn a_tick_that_wrote_a_non_finite_frame_is_found_by_is_finite() {
    let mut s = string(440.0, 1.0, 48_000.0);
    assert!(s.is_finite());
    let _ = s.tick(1.0);
    assert!(s.is_finite());
    let _ = s.tick(f64::NAN);
    assert!(!s.is_finite());
    s.reset();
    assert!(s.is_finite());
}

/// A string reset after ringing is silent: the impulse that follows sounds as on a fresh string,
/// and the tuning and the decay are kept.
#[test]
fn a_reset_string_is_silent_and_keeps_its_tuning() {
    let mut s = string(440.0, 1.0, 48_000.0);
    let tuning = s.tuning();
    let _ = impulse_response(&mut s, 500);
    s.reset();
    assert_eq!(s.tuning(), tuning);
    let mut fresh = string(440.0, 1.0, 48_000.0);
    let a = impulse_response(&mut s, 500);
    let b = impulse_response(&mut fresh, 500);
    assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()));
}

/// The tail covers the ring-out: no frame past it is above `TAIL_FLOOR` of the render's own peak,
/// for an impulse, a burst of noise and a step, and it is not absurdly long.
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
            let mut s = string(f0, t60, rate);
            let Tail::Finite(tail) = s.tail() else {
                panic!("a finite tail")
            };
            let mut y = input.clone();
            y.resize(input.len() + tail.get() + 20_000, 0.0);
            s.process(&mut y);
            let peak = y.iter().fold(0.0f64, |p, v| p.max(v.abs()));
            let floor = TAIL_FLOOR.to_amplitude().get() * peak;
            let last = y.iter().rposition(|v| v.abs() > floor).unwrap();
            assert!(
                last < input.len() - 1 + tail.get(),
                "{f0} Hz, {name}: rings to {last}, tail {}",
                tail.get()
            );
            assert!(
                last > tail.get() / 20,
                "{f0} Hz, {name}: tail {} is far past {last}",
                tail.get()
            );
        }
    }
}

/// Any cut of the stream renders the same bits.
#[test]
fn any_split_of_the_stream_renders_the_same_bits() {
    let input = noise(1_000, 3);
    let mut whole = string(330.0, 1.0, 48_000.0);
    let mut want = input.clone();
    whole.process(&mut want);
    let mut cut = string(330.0, 1.0, 48_000.0);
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

/// The string at the lowest pitch of a rate no device has holds the longest line, not an allocation
/// that aborts: the loop saturates at `MAX_CAPACITY` frames and the string still sounds that period.
#[test]
fn a_loop_past_the_longest_line_saturates_to_it() {
    let rate = SampleRate::new(4e9).unwrap();
    let mut s = KarplusStrong::<f32>::new(LowestPitch::new(Hz::new(1.0)).unwrap(), rate);
    s.retarget(&KarplusStrongControls {
        frequency: Hz::new(1.0),
        decay: Seconds::new(1.0),
    });
    let t = s.tuning();
    let total = t.whole().get() as f64 + AVERAGE_DELAY + t.allpass_delay().get();
    assert_eq!(total, tutti_dsp_delay_line::MAX_CAPACITY.get() as f64);
    assert!(t.whole().get() < tutti_dsp_delay_line::MAX_CAPACITY.get());
    let _ = s.tick(1.0);
}

/// A new string is at the default controls, read from what it does and not from the constants: its
/// loop is `fs / 220` frames and its gain falls 60 dB in 2 s (`rho^(2 fs / P) = 1e-3`).
#[test]
fn a_new_string_has_a_220_hz_loop_that_falls_60_db_in_two_seconds() {
    let rate = 48_000.0;
    let s = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, SampleRate::new(rate).unwrap());
    let t = s.tuning();
    let period = t.whole().get() as f64 + AVERAGE_DELAY + t.allpass_delay().get();
    assert!((period - rate / 220.0).abs() < 1e-9, "{period}");
    let fall = s.loop_gain().get().powf(2.0 * rate / period);
    assert!((fall / 1e-3 - 1.0).abs() < 1e-9, "{fall}");
}

/// `tail_at(c)` on a string at other controls is the `tail()` of a string after `retarget(c)`, for
/// pitches from the lowest to the highest and decays from none to infinite.
#[test]
fn the_tail_at_controls_is_the_tail_after_retargeting_to_them() {
    for frequency in [0.0, 20.0, 110.0, 440.0, 4_000.0, 9_000.0] {
        for decay in [0.0, 0.05, 2.0, f64::INFINITY] {
            let c = KarplusStrongControls {
                frequency: Hz::new(frequency),
                decay: Seconds::new(decay),
            };
            let other = string(330.0, 1.0, 48_000.0);
            let mut retargeted = other.clone();
            retargeted.retarget(&c);
            assert_eq!(
                other.tail_at(&c),
                retargeted.tail(),
                "{frequency} Hz {decay} s"
            );
        }
    }
}

/// Asking `tail_at` changes nothing: the render is bit-identical to one that never asked, and the
/// string's own `tail` and tuning are as they were.
#[test]
fn asking_for_a_tail_at_controls_leaves_the_render_bit_identical() {
    let input = noise(2_000, 5);
    let mut quiet = string(330.0, 1.0, 48_000.0);
    let mut want = input.clone();
    quiet.process(&mut want);
    let mut asked = string(330.0, 1.0, 48_000.0);
    let (tail, tuning) = (asked.tail(), asked.tuning());
    let mut got = input;
    for part in got.chunks_mut(500) {
        let _ = asked.tail_at(&KarplusStrongControls {
            frequency: Hz::new(1_000.0),
            decay: Seconds::new(0.1),
        });
        asked.process(part);
    }
    assert_eq!((asked.tail(), asked.tuning()), (tail, tuning));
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
    let len = 6_000;
    let mut first = noise(len, 1);
    first[100..].fill(0.0);
    let mut second = vec![0.0; len];
    second[3_000..3_100].copy_from_slice(&noise(100, 2));
    let both: Vec<f64> = first.iter().zip(&second).map(|(a, b)| a + b).collect();
    let run = |mut x: Vec<f64>| {
        string(220.0, 2.0, 48_000.0).process(&mut x);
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
