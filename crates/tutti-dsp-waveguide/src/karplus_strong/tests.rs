use super::*;
use crate::dynamics::DynamicsBandwidth;
use crate::stiffness::Inharmonicity;
use crate::testing::{assert_covers_worst_input, cents, frames_to_rest, peak, ring_frames};
use crate::tuning::{AVERAGE_DELAY, two_point_average};
use core::f64::consts::TAU;
use tutti_dsp_delay_line::AllPassForm;
use tutti_dsp_fixtures::{
    assert_tail_covers, assert_tail_covers_probed_worst_input, dtft, dtft_magnitude, impulse, noise,
};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{Db, Samples};

fn string_with(lowest: f64, frequency: f64, decay: f64, rate: f64) -> KarplusStrong<f64> {
    let mut s = KarplusStrong::new(
        LowestPitch::new(Hz::new(lowest)).unwrap(),
        SampleRate::new(rate).unwrap(),
    );
    s.retarget(&KarplusStrongControls {
        frequency: Hz::new(frequency),
        decay: Some(Seconds::new(decay)),
        ..KarplusStrongControls::DEFAULT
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
/// A decay of `None` has no limit: the loop gain is the longest, just under one, and the string still
/// rings. A decay of infinity is no time and does not ring.
#[test]
fn a_decay_of_no_time_does_not_ring_and_none_rings() {
    for decay in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut s = string(1_000.0, decay, 48_000.0);
        assert_eq!(s.loop_gain(), PerTripDecay::SILENT);
        let h = impulse_response(&mut s, 300);
        assert_eq!(h[0], 1.0);
        assert!(h[1..].iter().all(|&y| y == 0.0), "{decay}");
    }
    let mut s = string(1_000.0, 1.0, 48_000.0);
    s.retarget(&KarplusStrongControls {
        frequency: Hz::new(1_000.0),
        decay: None,
        ..KarplusStrongControls::DEFAULT
    });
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

/// The tail covers the ring-out of an impulse, a burst of noise and a step at -60 and -120 dB of
/// the input's peak, and is not absurdly long.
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
                let mut s = string(f0, t60, rate);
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

/// One setting of the string's loop.
struct Loop {
    name: &'static str,
    f0: f64,
    /// The decay, in seconds.
    t60: f64,
    /// The weight of the loss filter.
    weight: f64,
    /// The inharmonicity.
    b: f64,
    /// The dynamics bandwidth in Hz, where the filter is in.
    dynamics: Option<f64>,
}

/// The tail covers the worst input of peak 1, the one signed as the response reversed (an input of
/// one sign adds every echo), at -60 and -120 dB, across the loop's parameters: the decay from short
/// to long, the weight of the loss filter at both ends of its range, the dispersion at its largest
/// and the narrowest dynamics bandwidth, at a low pitch and at the highest.
#[test]
fn the_tail_covers_the_worst_input_across_the_range() {
    let rate = 48_000.0;
    let cases = [
        Loop {
            name: "low and long",
            f0: 55.0,
            t60: 0.5,
            weight: 0.5,
            b: 0.0,
            dynamics: None,
        },
        Loop {
            name: "default",
            f0: 220.0,
            t60: 0.3,
            weight: 0.5,
            b: 0.0,
            dynamics: None,
        },
        Loop {
            name: "short",
            f0: 220.0,
            t60: 0.02,
            weight: 0.5,
            b: 0.0,
            dynamics: None,
        },
        Loop {
            name: "highest",
            f0: 8_000.0,
            t60: 0.5,
            weight: 0.5,
            b: 0.0,
            dynamics: None,
        },
        Loop {
            name: "loss at one end",
            f0: 330.0,
            t60: 0.3,
            weight: 1.0,
            b: 0.0,
            dynamics: None,
        },
        Loop {
            name: "loss at the other end",
            f0: 330.0,
            t60: 0.3,
            weight: 0.0,
            b: 0.0,
            dynamics: None,
        },
        Loop {
            name: "stiff",
            f0: 110.0,
            t60: 0.3,
            weight: 0.5,
            b: 0.05,
            dynamics: None,
        },
        Loop {
            name: "stiff and stretched",
            f0: 400.0,
            t60: 0.3,
            weight: 0.9,
            b: 1e-3,
            dynamics: None,
        },
        Loop {
            name: "narrow dynamics",
            f0: 330.0,
            t60: 0.3,
            weight: 0.5,
            b: 0.0,
            dynamics: Some(20.0),
        },
    ];
    for Loop {
        name,
        f0,
        t60,
        weight,
        b,
        dynamics,
    } in cases
    {
        let controls = KarplusStrongControls {
            frequency: Hz::new(f0),
            decay: Some(Seconds::new(t60)),
            stretch: DecayStretch::new(weight).unwrap(),
            inharmonicity: Inharmonicity::new(b).unwrap(),
            dynamics: dynamics.map(|hz| DynamicsBandwidth::new(Hz::new(hz)).unwrap()),
        };
        let mut s = string(f0, t60, rate);
        s.retarget(&controls);
        assert_covers_worst_input(
            name,
            3.0,
            |floor| s.tail(floor),
            |x| {
                let mut fresh = string(f0, t60, rate);
                fresh.retarget(&controls);
                let mut y = x.to_vec();
                fresh.process(&mut y);
                y
            },
        );
    }
}

/// A string with no limit on its decay never falls, a decay of a million seconds takes more than a
/// billion frames, and a string that keeps nothing has nearly no tail.
#[test]
fn the_tail_of_the_longest_and_of_the_shortest_decay() {
    let mut s = string(220.0, 1.0, 48_000.0);
    s.retarget(&KarplusStrongControls {
        decay: None,
        ..KarplusStrongControls::DEFAULT
    });
    assert_eq!(s.tail(TAIL_FLOOR), Tail::Unbounded);
    s.retarget(&KarplusStrongControls {
        decay: Some(Seconds::new(1e6)),
        ..KarplusStrongControls::DEFAULT
    });
    let Tail::Finite(long) = s.tail(TAIL_FLOOR) else {
        panic!("a finite tail")
    };
    assert!(long.get() > 1_000_000_000, "{long:?}");
    s.retarget(&KarplusStrongControls {
        decay: Some(Seconds::ZERO),
        ..KarplusStrongControls::DEFAULT
    });
    let Tail::Finite(none) = s.tail(TAIL_FLOOR) else {
        panic!("a finite tail")
    };
    assert!(none.get() < 20, "{none:?}");
}

/// A deeper floor takes a longer tail, and the answer is the same asked again after a different one.
#[test]
fn a_deeper_floor_takes_a_longer_tail_and_the_answer_is_kept() {
    let s = string(220.0, 0.5, 48_000.0);
    let tail_frames = |db: f64| s.tail(Db::new(db)).samples().unwrap().get();
    let (a, b, c) = (tail_frames(-60.0), tail_frames(-120.0), tail_frames(-90.0));
    assert!(a < c && c < b, "{a:?} {c:?} {b:?}");
    assert_eq!((tail_frames(-60.0), tail_frames(-120.0)), (a, b));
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
        decay: Some(Seconds::new(1.0)),
        ..KarplusStrongControls::DEFAULT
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
/// pitches from the lowest to the highest and decays from none to no limit (`None`).
#[test]
fn the_tail_at_controls_is_the_tail_after_retargeting_to_them() {
    for frequency in [0.0, 20.0, 110.0, 440.0, 4_000.0, 9_000.0] {
        for decay in [Some(0.0), Some(0.05), Some(2.0), None] {
            let c = KarplusStrongControls {
                frequency: Hz::new(frequency),
                decay: decay.map(Seconds::new),
                ..KarplusStrongControls::DEFAULT
            };
            let other = string(330.0, 1.0, 48_000.0);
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

/// Asking `tail_at` changes nothing: the render is bit-identical to one that never asked, and the
/// string's own `tail` and tuning are as they were.
#[test]
fn asking_for_a_tail_at_controls_leaves_the_render_bit_identical() {
    let input = noise(2_000, 5);
    let mut quiet = string(330.0, 1.0, 48_000.0);
    let mut want = input.clone();
    quiet.process(&mut want);
    let mut asked = string(330.0, 1.0, 48_000.0);
    let (tail, tuning) = (asked.tail(TAIL_FLOOR), asked.tuning());
    let mut got = input;
    for part in got.chunks_mut(500) {
        let _ = asked.tail_at(
            &KarplusStrongControls {
                frequency: Hz::new(1_000.0),
                decay: Some(Seconds::new(0.1)),
                ..KarplusStrongControls::DEFAULT
            },
            TAIL_FLOOR,
        );
        asked.process(part);
    }
    assert_eq!((asked.tail(TAIL_FLOOR), asked.tuning()), (tail, tuning));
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

/// The stretch moves the loop's loss: the resonance at the fundamental has the height
/// `1 / (1 - rho |L(w0)|)` with `|L| = sqrt(1 - 2 S (1 - S) (1 - cos w0))`, to 1e-9 for every
/// weight (the tuning absorbs the loss filter's phase delay `atan2(S sin w0, 1 - S + S cos w0) /
/// w0`, so the loop is a whole turn at `w0`), so the fundamental falls 60 dB in
/// `trip ln(1000) / -ln(rho |L|)` seconds.
#[test]
fn the_stretch_sets_the_fundamentals_gain_a_period_to_the_closed_form() {
    for (f0, rate) in [(110.0, 48_000.0), (440.0, 48_000.0), (1_760.0, 44_100.0)] {
        for weight in [0.5, 0.35, 0.2, 0.05, 0.0, 0.7, 0.95, 1.0] {
            let mut s = string(f0, 0.5, rate);
            s.retarget(&KarplusStrongControls {
                frequency: Hz::new(f0),
                decay: Some(Seconds::new(0.5)),
                stretch: DecayStretch::new(weight).unwrap(),
                ..KarplusStrongControls::DEFAULT
            });
            let rho = s.loop_gain().get();
            let w0 = TAU * f0 / rate;
            let gain = (1.0 - 2.0 * weight * (1.0 - weight) * (1.0 - w0.cos())).sqrt();
            let h = impulse_response(&mut s, ring_frames(rho * gain, rate / f0));
            let want = 1.0 / (1.0 - rho * gain);
            let got = dtft_magnitude(&h, w0);
            assert!(
                (got - want).abs() < 1e-9 * want,
                "{f0} Hz at {rate}, S {weight}: {got} against {want}"
            );
            // The string still sounds the requested pitch.
            let t = s.tuning();
            let loss = -(weight * w0.sin()).atan2(1.0 - weight + weight * w0.cos());
            let total = t.whole().get() as f64 - loss / w0 + t.allpass_delay().get();
            assert!((total - rate / f0).abs() < 1e-9, "{f0} Hz, S {weight}");
        }
    }
}

/// Near zero frequency `1 - |L|` is `S (1 - S) w^2 / 2`, so against the average (`S = 1/2`) the
/// fundamental's decay time beyond the loop gain's is `1 / (4 S (1 - S))` times as long: the loss
/// `-ln |L|` of a period, read from the resonance height with `rho` taken out, falls by
/// `4 S (1 - S)`, to the `w0^2` of the series.
#[test]
fn the_stretch_multiplies_the_low_frequency_decay_time_by_the_closed_form() {
    let (f0, rate) = (55.0, 48_000.0);
    let loss_per_period = |weight: f64| {
        let mut s = string(f0, 20.0, rate);
        s.retarget(&KarplusStrongControls {
            frequency: Hz::new(f0),
            decay: Some(Seconds::new(20.0)),
            stretch: DecayStretch::new(weight).unwrap(),
            ..KarplusStrongControls::DEFAULT
        });
        let rho = s.loop_gain().get();
        let w0 = TAU * f0 / rate;
        let gain = (1.0 - 2.0 * weight * (1.0 - weight) * (1.0 - w0.cos())).sqrt();
        let h = impulse_response(&mut s, ring_frames(rho * gain, rate / f0));
        let height = dtft_magnitude(&h, w0);
        // `-ln |L|`: the loss of the filter alone, the loop gain taken out.
        -(1.0 - 1.0 / height).ln() + rho.ln()
    };
    let average = loss_per_period(0.5);
    for weight in [0.4, 0.25, 0.1] {
        let stretched = loss_per_period(weight);
        let want_decay_ratio = 1.0 / (4.0 * weight * (1.0 - weight));
        let got = average / stretched;
        assert!(
            (got / want_decay_ratio - 1.0).abs() < 2e-3,
            "S {weight}: decay time x{got}, closed form x{want_decay_ratio}"
        );
    }
}

/// Every weight keeps the pitch: the spectral peak is where the average puts it, to the pole's
/// shift, as `the_pitch_is_the_requested_frequency_to_the_poles_shift` bounds it.
#[test]
fn a_stretched_string_keeps_its_pitch() {
    for weight in [0.5, 0.2, 0.05, 0.8] {
        let (f0, rate) = (440.0, 48_000.0);
        let mut s = string(f0, 0.5, rate);
        s.retarget(&KarplusStrongControls {
            frequency: Hz::new(f0),
            decay: Some(Seconds::new(0.5)),
            stretch: DecayStretch::new(weight).unwrap(),
            ..KarplusStrongControls::DEFAULT
        });
        let rho = s.loop_gain().get();
        let h = impulse_response(&mut s, ring_frames(rho, rate / f0));
        let w0 = TAU * f0 / rate;
        let got = peak(&h, 0.98 * w0, 1.02 * w0);
        assert!(
            cents(got, w0).abs() < 0.2,
            "S {weight}: {} cents",
            cents(got, w0)
        );
    }
}

/// Before the first echo (a frame under the loop's whole delay) the output is the excitation
/// through the dynamics low-pass: an impulse gives `(1 - R) R^n` with `R = exp(-pi L / fs)`, which
/// sums to `1 - R^m` and has the gain `(1 - R) / sqrt(1 - 2 R cos w + R^2)` at `w`.
#[test]
fn the_dynamics_low_pass_shapes_the_excitation_as_the_one_pole_of_the_closed_form() {
    let (f0, rate) = (110.0, 48_000.0);
    for bandwidth in [1_500.0, 3_000.0, 9_000.0] {
        let mut s = string(f0, 2.0, rate);
        s.retarget(&KarplusStrongControls {
            frequency: Hz::new(f0),
            dynamics: Some(DynamicsBandwidth::new(Hz::new(bandwidth)).unwrap()),
            ..KarplusStrongControls::DEFAULT
        });
        let n = s.tuning().whole().get();
        let h = impulse_response(&mut s, n);
        let r = (-core::f64::consts::PI * bandwidth / rate).exp();
        for (i, &y) in h.iter().enumerate() {
            let want = (1.0 - r) * r.powi(i as i32);
            assert!(
                (y - want).abs() < 1e-14,
                "L {bandwidth}, frame {i}: {y} against {want}"
            );
        }
        for f in [50.0, 700.0, 4_000.0, 12_000.0] {
            let w = TAU * f / rate;
            let want = (1.0 - r) / (1.0 - 2.0 * r * w.cos() + r * r).sqrt();
            // The tail past the line's length is `R^n` small, so the truncated sum is the gain.
            let got = dtft_magnitude(&h, w);
            assert!(
                (got - want).abs() < 1e-9,
                "L {bandwidth} at {f} Hz: {got} against {want}"
            );
        }
    }
}

/// The low-pass is in front of the loop, so a string with a bandwidth is the string without one
/// fed the low-passed excitation: its impulse response is the unlimited string's, filtered by
/// `y[n] = (1 - R) x[n] + R y[n - 1]`, to rounding.
#[test]
fn the_dynamics_low_pass_leaves_the_pitch_and_the_decay_of_the_loop_alone() {
    let (f0, rate, bandwidth) = (330.0, 48_000.0, 1_500.0);
    let mut plain = string(f0, 1.0, rate);
    let h = impulse_response(&mut plain, 6_000);
    let mut soft = string(f0, 1.0, rate);
    soft.retarget(&KarplusStrongControls {
        frequency: Hz::new(f0),
        decay: Some(Seconds::new(1.0)),
        dynamics: Some(DynamicsBandwidth::new(Hz::new(bandwidth)).unwrap()),
        ..KarplusStrongControls::DEFAULT
    });
    let got = impulse_response(&mut soft, 6_000);
    let r = (-core::f64::consts::PI * bandwidth / rate).exp();
    let mut y = 0.0;
    for (n, (&x, &g)) in h.iter().zip(&got).enumerate() {
        y = (1.0 - r) * x + r * y;
        assert!((g - y).abs() < 1e-12, "frame {n}: {g} against {y}");
    }
}

/// A bandwidth of `None` has no limit, as the infinity it replaces: the excitation enters the loop
/// as it is, bit for bit the same as through a low-pass of the widest finite bandwidth (whose pole
/// is exactly zero), and unlike one of 1.5 kHz.
#[test]
fn no_bandwidth_passes_the_excitation_unfiltered() {
    let (f0, rate) = (330.0, 48_000.0);
    let render = |dynamics: Option<DynamicsBandwidth>| {
        let mut s = string(f0, 1.0, rate);
        s.retarget(&KarplusStrongControls {
            frequency: Hz::new(f0),
            decay: Some(Seconds::new(1.0)),
            dynamics,
            ..KarplusStrongControls::DEFAULT
        });
        impulse_response(&mut s, 2_000)
    };
    let none = render(None);
    let widest = render(Some(DynamicsBandwidth::new(Hz::new(f64::MAX)).unwrap()));
    assert_eq!(none, widest);
    assert_ne!(
        none,
        render(Some(DynamicsBandwidth::new(Hz::new(1_500.0)).unwrap()))
    );
    // The first frame of the impulse enters whole.
    assert!(none[0] > 0.0);
    assert_eq!(none[0], 1.0);
}

/// A non-finite excitation through the low-pass is found by `is_finite` and reset away like one in
/// the loop: the next block renders as from silence.
#[test]
fn a_non_finite_excitation_through_the_dynamics_low_pass_does_not_latch() {
    let controls = KarplusStrongControls {
        dynamics: Some(DynamicsBandwidth::new(Hz::new(800.0)).unwrap()),
        ..KarplusStrongControls::DEFAULT
    };
    let mut s = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    s.retarget(&controls);
    let mut fresh = s.clone();
    let mut bad = impulse(300);
    bad[7] = f64::NAN;
    s.process(&mut bad);
    assert!(s.is_finite());
    let mut a = impulse(2_000);
    let mut b = a.clone();
    s.process(&mut a);
    fresh.process(&mut b);
    assert_eq!(a, b);
}

/// The first eight partials of a stiff string: the loop's impulse response has its spectral peaks
/// at `f_n = n f0 sqrt(1 + B n^2)` (Smith, *Physical Audio Signal Processing*, "Stiff String"; `f0`
/// the pitch with no stiffness, `frequency / sqrt(1 + B)`), each within 12 cents, and the
/// fundamental, which the tuning fixes, within 0.05 cent. Without the dispersion all-pass the
/// eighth partial of the stiffest case would be 196 cents off the harmonic.
#[test]
fn the_partials_of_a_stiff_string_are_n_f0_sqrt_1_plus_b_n_squared() {
    let rate = 48_000.0;
    for (frequency, b) in [(110.0, 4e-4), (220.0, 1e-3), (440.0, 1e-3), (220.0, 4e-3)] {
        let mut s = string(frequency, 2.0, rate);
        s.retarget(&KarplusStrongControls {
            frequency: Hz::new(frequency),
            decay: Some(Seconds::new(2.0)),
            inharmonicity: Inharmonicity::new(b).unwrap(),
            ..KarplusStrongControls::DEFAULT
        });
        let h = impulse_response(&mut s, 16_384);
        let f0 = frequency / (1.0 + b).sqrt();
        for n in 1..=8 {
            let want = f64::from(n) * f0 * (1.0 + b * f64::from(n * n)).sqrt();
            let w = TAU * want / rate;
            let got = peak(&h, w * 0.97, w * 1.03);
            let bound = if n == 1 { 0.05 } else { 12.0 };
            assert!(
                cents(got, w).abs() < bound,
                "{frequency} Hz, B {b}, partial {n}: {} cents off {want} Hz",
                cents(got, w)
            );
        }
        if b == 4e-3 {
            let harmonic = 8.0 * f0;
            let stiff = 8.0 * f0 * (1.0 + b * 64.0f64).sqrt();
            assert!(cents(stiff, harmonic) > 190.0);
        }
    }
}

/// A string too high for the dispersion all-pass to fit (the loop is a few frames) or squeezed by
/// it (the cascade's delay leaves the tuning one whole frame) sounds the pitch the same string
/// with no stiffness does (the pole's own shift is the same, and under a cent), and every frame is
/// finite, at the largest stiffness.
#[test]
fn a_high_stiff_string_keeps_its_pitch_and_stays_finite() {
    let rate = 48_000.0;
    for frequency in [1_000.0, 2_000.0, 3_000.0, 4_000.0, 6_000.0] {
        let sounded = |b: f64| {
            let mut s = string(frequency, 0.3, rate);
            s.retarget(&KarplusStrongControls {
                frequency: Hz::new(frequency),
                decay: Some(Seconds::new(0.3)),
                inharmonicity: Inharmonicity::new(b).unwrap(),
                ..KarplusStrongControls::DEFAULT
            });
            let h = impulse_response(&mut s, 8_192);
            assert!(h.iter().all(|y| y.is_finite()), "{frequency} Hz, B {b}");
            let w0 = TAU * frequency / rate;
            cents(peak(&h, 0.98 * w0, 1.02 * w0), w0)
        };
        let (plain, stiff) = (sounded(0.0), sounded(0.05));
        assert!(
            (plain - stiff).abs() < 0.05,
            "{frequency} Hz: {stiff} cents against {plain} with no stiffness"
        );
    }
}

/// A string with the largest stiffness, the strongest stretch and a dark pluck rings no longer
/// than its tail, for the impulse, a burst and a step.
#[test]
fn the_tail_covers_a_stiff_stretched_string() {
    let rate = 48_000.0;
    for (f0, t60, weight, b) in [
        (110.0, 0.3, 0.5, 4e-3),
        (400.0, 0.3, 0.1, 1e-3),
        (110.0, 0.3, 0.9, 0.05),
    ] {
        let controls = KarplusStrongControls {
            frequency: Hz::new(f0),
            decay: Some(Seconds::new(t60)),
            stretch: DecayStretch::new(weight).unwrap(),
            inharmonicity: Inharmonicity::new(b).unwrap(),
            ..KarplusStrongControls::DEFAULT
        };
        let period = (rate / f0) as usize;
        let stimuli: [(&str, Vec<f64>); 3] = [
            ("impulse", impulse(1)),
            ("noise burst", noise(2 * period, 5)),
            ("step", vec![1.0; 2 * period]),
        ];
        for (name, input) in stimuli {
            let floor = TAIL_FLOOR;
            let mut s = string(f0, t60, rate);
            let asked = s.tail_at(&controls, floor);
            s.retarget(&controls);
            assert_eq!(s.tail(floor), asked);
            let Tail::Finite(tail) = s.tail(floor) else {
                panic!("a finite tail")
            };
            let mut y = input.clone();
            y.resize(input.len() + tail.get() + 20_000, 0.0);
            s.process(&mut y);
            let what = format!("{f0} Hz, S {weight}, B {b}, {name}");
            assert_tail_covers(&what, &input, tail.get(), floor, &[&y]);
        }
    }
}

/// A non-finite frame through a string with the dispersion all-pass is found and reset away: the
/// next block renders as from silence, because the cascade's states are reset too.
#[test]
fn a_non_finite_frame_in_the_dispersion_all_pass_does_not_latch() {
    let controls = KarplusStrongControls {
        inharmonicity: Inharmonicity::new(2e-3).unwrap(),
        ..KarplusStrongControls::DEFAULT
    };
    let mut s = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    s.retarget(&controls);
    let mut fresh = s.clone();
    let mut bad = impulse(300);
    bad[7] = f64::INFINITY;
    s.process(&mut bad);
    assert!(s.is_finite());
    let mut a = impulse(3_000);
    let mut b = a.clone();
    s.process(&mut a);
    fresh.process(&mut b);
    assert_eq!(a, b);
}

/// A string ringing from a noise burst, its excitation soft (a dynamics bandwidth of 1.5 times the
/// pitch), so that its steps are those of its low partials.
fn soft_controls(frequency: f64) -> KarplusStrongControls {
    KarplusStrongControls {
        frequency: Hz::new(frequency),
        decay: Some(Seconds::new(4.0)),
        dynamics: Some(DynamicsBandwidth::new(Hz::new(1.5 * frequency)).unwrap()),
        ..KarplusStrongControls::DEFAULT
    }
}

fn ringing(frequency: f64) -> KarplusStrong<f64> {
    let mut s = string(frequency, 4.0, 48_000.0);
    s.retarget(&soft_controls(frequency));
    let mut y = noise(400, 5);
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

/// The loop's period moves from where it is to the target in a straight line, redesigned every 16
/// frames: at each frame it is the line's value at the last redesign, so it is within one
/// redesign's step of the line, and never jumps by more than that step; it is the target's exactly
/// from the last frame on. A retune that jumps puts the period at the target at the call.
#[test]
fn a_ramped_retune_moves_the_period_in_a_straight_line_without_a_jump() {
    for (from, to, frames) in [
        (220.0, 247.0, 4_800usize),
        (1_000.0, 800.0, 600),
        (330.0, 300.0, 100),
    ] {
        let mut s = ringing(from);
        let start = s.period;
        let target = 48_000.0 / to;
        let step = 16.0 * (target - start).abs() / frames as f64;
        s.retarget_in(&soft_controls(to), Samples::new(frames));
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
    jumped.retarget(&soft_controls(247.0));
    assert_eq!(jumped.period, 48_000.0 / 247.0);
}

/// The output has no step on the way larger than the string's own: the steepest step of the
/// glided render is within 1.2 of the steeper of the strings at its two ends, to which a string
/// steady at either pitch is the reference. A retune that jumps puts a click of order the signal's
/// own range into the loop (the last case, 880 to 988 Hz: 3 times the glide's).
#[test]
fn a_ramped_retune_has_no_step_larger_than_the_strings_own() {
    for (from, to, frames) in [
        (220.0, 247.0, 4_800usize),
        (880.0, 988.0, 4_800),
        (1_000.0, 1_122.0, 2_400),
    ] {
        let render = |mode: u8| {
            let mut s = ringing(from);
            match mode {
                0 => {}
                1 => s.retarget(&soft_controls(to)),
                _ => s.retarget_in(&soft_controls(to), Samples::new(frames)),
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
        assert!(
            ramp <= 1.2 * reference,
            "{from} -> {to}: ramp {ramp}, steady {reference}"
        );
        if from == 880.0 {
            let jump = steepest(&render(1));
            assert!(
                jump > 2.0 * ramp,
                "{from} -> {to}: jump {jump}, ramp {ramp}"
            );
        }
    }
}

/// A glide of no frames is the retune that jumps, bit for bit, and a glide to the pitch it is at
/// takes no steps.
#[test]
fn a_glide_of_no_frames_is_a_jump_and_one_to_the_same_pitch_stays_put() {
    let mut a = ringing(300.0);
    let mut b = a.clone();
    a.retarget(&soft_controls(350.0));
    b.retarget_in(&soft_controls(350.0), Samples::new(0));
    let (mut ya, mut yb) = (vec![0.0; 3_000], vec![0.0; 3_000]);
    a.process(&mut ya);
    b.process(&mut yb);
    assert_eq!(ya, yb);
    let mut c = ringing(300.0);
    let mut d = c.clone();
    c.retarget_in(&soft_controls(300.0), Samples::new(5_000));
    let (mut yc, mut yd) = (vec![0.0; 3_000], vec![0.0; 3_000]);
    c.process(&mut yc);
    d.process(&mut yd);
    assert_eq!(yc, yd);
}

/// Any split of the stream renders the same bits across a glide.
#[test]
fn any_split_of_the_stream_renders_the_same_bits_across_a_glide() {
    let mut whole = ringing(440.0);
    let mut cut = whole.clone();
    whole.retarget_in(&soft_controls(523.0), Samples::new(2_000));
    cut.retarget_in(&soft_controls(523.0), Samples::new(2_000));
    let mut a = noise(4_000, 9);
    let mut b = a.clone();
    whole.process(&mut a);
    for part in b.chunks_mut(97) {
        cut.process(part);
    }
    assert_eq!(a, b);
}

/// While a glide is on its way the tail is `Unknown`: the loop changes in time and its memory is
/// rebuilt where the length changes, which the lemma for a fixed loop does not cover. From the frame
/// the glide arrives the tail is that of the loop at the target, and it covers the worst input that
/// begins there, at -60 and -120 dB of the input's peak, for a glide down and a glide up.
#[test]
fn the_tail_of_a_string_on_a_glide_is_unknown_until_it_arrives() {
    let glide = 300;
    for (from, to) in [(880.0, 330.0), (110.0, 330.0)] {
        let target = KarplusStrongControls {
            frequency: Hz::new(to),
            decay: Some(Seconds::new(0.1)),
            ..KarplusStrongControls::DEFAULT
        };
        let start = || {
            let mut s = string(from, 0.1, 48_000.0);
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
                400,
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

/// A string in `f32` at `rate`, lowest 20 Hz, on `controls`.
fn rest_string(rate: SampleRate, controls: &KarplusStrongControls) -> KarplusStrong<f32> {
    let mut s = KarplusStrong::new(LowestPitch::new(Hz::new(20.0)).unwrap(), rate);
    s.retarget(controls);
    s
}

/// The controls of the rest tests: a long decay, the loss filter's weight above the average's, the
/// dynamics low-pass and the stiffness's cascade all in the loop.
fn stiff_and_bright(decay: f64) -> KarplusStrongControls {
    KarplusStrongControls {
        frequency: Hz::new(110.0),
        decay: Some(Seconds::new(decay)),
        dynamics: Some(DynamicsBandwidth::new(Hz::new(2_000.0)).unwrap()),
        inharmonicity: Inharmonicity::new(0.01).unwrap(),
        ..KarplusStrongControls::DEFAULT
    }
}

fn run_block(s: &mut KarplusStrong<f32>, block: &mut [f32]) {
    s.process(block);
}

/// At a decay of 4 s (the loop gain `10^(-3 period / (4 fs))` a trip, 0.992 at 110 Hz and 8 kHz), with
/// the loss filter, the dynamics low-pass and the dispersion cascade in the loop, and with a glide of
/// 300 frames on its way as the burst goes in, a string comes to rest after the sound stops: the loop
/// falls 60 dB in a decay time, so from a full-scale burst to the level of `negligible()` (1e-19,
/// 380 dB under full scale) takes 380 / 60 decay times, a quarter more for the loop's own gain over the
/// input's and the burst's, and the line to empty. At 8 kHz that is 6.33 * 4 * 1.25 * 8000 + 2 lines
/// (about 31.7 s of silence and the lines); the figure is the same in decay times at 48 kHz.
#[test]
fn a_string_at_a_long_decay_comes_to_rest() {
    flush_denormals::with_no_denormals(|| {
        let rate = SampleRate::new(8_000.0).unwrap();
        let mut s = rest_string(rate, &stiff_and_bright(4.0));
        assert!(s.is_at_rest(), "a new string");
        s.retarget_in(
            &KarplusStrongControls {
                frequency: Hz::new(147.0),
                ..stiff_and_bright(4.0)
            },
            Samples::new(300),
        );
        let limit = (380.0 / 60.0 * 4.0 * 1.25 * rate.get()) as usize + 2 * s.line.capacity().get();
        let landed = frames_to_rest(&mut s, run_block, KarplusStrong::is_at_rest, 2_000, limit);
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
/// glide that begins as the silence does and ends inside it, and the silence not a whole count of
/// glide steps. A string that is not advanced renders differently.
#[test]
fn a_string_that_skipped_its_rest_renders_the_bits_of_one_that_ran_it() {
    flush_denormals::with_no_denormals(|| {
        let rate = SampleRate::new(8_000.0).unwrap();
        let from = stiff_and_bright(0.5);
        let to = KarplusStrongControls {
            frequency: Hz::new(173.0),
            decay: Some(Seconds::new(0.3)),
            ..from
        };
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

fn run_block_bits(s: &mut KarplusStrong<f32>, x: &[f32]) -> Vec<u32> {
    let mut y = x.to_vec();
    s.process(&mut y);
    y.iter().map(|v| v.to_bits()).collect()
}

/// Each state the next frame reads, alone, makes a string not at rest: the line, the dynamics low-pass,
/// the loss filter, the dispersion cascade and the tuning all-pass.
#[test]
fn any_one_state_of_a_string_with_sound_in_it_is_not_at_rest() {
    let at_rest = rest_string(SampleRate::HZ_48000, &stiff_and_bright(1.0));
    assert!(at_rest.is_at_rest());
    let mut s = at_rest.clone();
    s.line.push(1.0);
    assert!(!s.is_at_rest(), "the line");
    let mut s = at_rest.clone();
    s.dynamics.tick(&mut s.dynamics_state, 1.0);
    assert!(!s.is_at_rest(), "the dynamics low-pass");
    let mut s = at_rest.clone();
    s.loss.tick(&mut s.loss_state, 1.0);
    assert!(!s.is_at_rest(), "the loss filter");
    let mut s = at_rest.clone();
    s.allpass.tick(1.0);
    assert!(!s.is_at_rest(), "the tuning all-pass");
    // The cascade's sections are the cascade's own test; here it is one state of the string.
    let mut s = at_rest.clone();
    s.dispersion.tick(1.0);
    assert!(!s.is_at_rest(), "the dispersion cascade");
}

/// A string whose decay is `None` never falls, so it is never at rest once it has sound.
#[test]
fn a_string_of_no_decay_is_not_at_rest_after_sound() {
    flush_denormals::with_no_denormals(|| {
        let mut s = rest_string(
            SampleRate::new(8_000.0).unwrap(),
            &KarplusStrongControls {
                decay: None,
                ..KarplusStrongControls::DEFAULT
            },
        );
        s.process(&mut [1.0f32; 64]);
        s.process(&mut vec![0.0f32; 20_000]);
        assert!(!s.is_at_rest());
    });
}

/// The frames a glide has run before it is skipped: not a whole count of glide steps.
const INTO: usize = 7;

/// A string at rest, `INTO` frames into a glide of `glide` frames.
fn gliding(glide: usize) -> KarplusStrong<f32> {
    let mut s = rest_string(SampleRate::new(8_000.0).unwrap(), &stiff_and_bright(0.5));
    let to = KarplusStrongControls {
        frequency: Hz::new(173.0),
        ..stiff_and_bright(0.3)
    };
    s.retarget_in(&to, Samples::new(glide));
    quiet(&mut s, INTO);
    s
}

/// Runs `frames` frames of silence.
fn quiet(s: &mut KarplusStrong<f32>, frames: usize) {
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
fn period_and_bits(s: &KarplusStrong<f32>) -> (u64, Vec<u32>) {
    let mut s = s.clone();
    let period = s.period.to_bits();
    let mut y: Vec<f32> = noise(2_000, 6).iter().map(|&v| v as f32).collect();
    s.process(&mut y);
    (period, y.iter().map(|v| v.to_bits()).collect())
}

/// Mid-glide, `advance(n)` leaves the string as `n` frames of silence do, bit for bit: within a
/// glide step, on its edge, over many steps, over a million frames and past the glide's end.
#[test]
fn advance_on_a_glide_of_a_karplus_strong_string_is_running_bit_for_bit() {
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
fn a_split_advance_on_a_glide_of_a_karplus_strong_string_is_the_whole_advance() {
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
fn advance_of_any_count_on_a_glide_of_a_karplus_strong_string_returns() {
    let glide = 1_000_000_000 * 8_000;
    let mut s = gliding(glide);
    s.advance(Samples::new(glide / 2));
    assert_eq!(s.tail(Db::new(-120.0)), Tail::Unknown);
    s.advance(Samples::new(usize::MAX / 2));
    assert_ne!(s.tail(Db::new(-120.0)), Tail::Unknown);
}

/// A state pumped by a long decay rings past the figure of the shorter decay that follows: the tail
/// counts it.
#[test]
fn the_tail_counts_what_an_earlier_decay_left_in_the_loop() {
    let frequency = 100.0;
    for (to, floor) in [
        (0.02, TAIL_FLOOR),
        (0.02, Db::new(-120.0)),
        (0.2, TAIL_FLOOR),
    ] {
        let mut s = string(frequency, 1_000.0, 48_000.0);
        for n in 0..2_400_000u32 {
            s.tick((TAU * frequency * f64::from(n) / 48_000.0).sin());
        }
        let short = KarplusStrongControls {
            frequency: Hz::new(frequency),
            decay: Some(Seconds::new(to)),
            ..KarplusStrongControls::DEFAULT
        };
        let design = s.tail_at(&short, floor).samples().unwrap().get();
        s.retarget(&short);
        let stated = s.tail(floor).samples().unwrap().get();
        // The input's peak was 1.
        let level = floor.to_amplitude().get();
        let out: Vec<f64> = (0..stated + 20_000).map(|_| s.tick(0.0)).collect();
        let rung = out
            .iter()
            .rposition(|y| y.abs() > level)
            .map_or(0, |last| last + 1);
        assert!(rung > design, "{to} {floor:?}: {rung} is within {design}");
        assert!(rung <= stated, "{to} {floor:?}: {rung} against {stated}");
        assert!(stated <= 2 * rung, "{to} {floor:?}: {stated} for {rung}");
    }
}
