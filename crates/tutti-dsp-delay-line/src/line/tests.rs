use super::*;
use crate::testing::read_position;
use tutti_dsp_fixtures::{assert_close, wide_signal};

/// The fraction of a frame that `at` holds: the `2^-32` counts below its whole frames, which is
/// what a read weighs by (`pos` rounds a fraction to them).
fn fraction_of(at: ReadPosition) -> f64 {
    (at.get() & 0xffff_ffff) as f64 / ReadPosition::COUNTS_PER_FRAME
}

/// The order `n` Lagrange read.
fn lagrange_mode(n: u8) -> InterpolationMode {
    InterpolationMode::Lagrange(LagrangeOrder::new(n).unwrap())
}

const MODES: [InterpolationMode; 6] = [
    InterpolationMode::Nearest,
    InterpolationMode::Linear,
    InterpolationMode::CubicHermite,
    InterpolationMode::Lagrange(LagrangeOrder::MIN),
    InterpolationMode::Lagrange(LagrangeOrder::MID),
    InterpolationMode::Lagrange(LagrangeOrder::MAX),
];

/// An integer delay is exact: an impulse pushed at frame `k` is read at delay `d` on frame
/// `k + d` and on no other, for every delay the line holds, every mode and every position of the
/// write cursor (so across every wrap).
#[test]
fn an_integer_delay_is_exact_at_every_cursor_position() {
    const MAX: usize = 6;
    for mode in MODES {
        for at in 0..3 * (MAX + 3) {
            let mut line = DelayLine::<f32>::new(Samples::new(MAX));
            for frame in 0..at + MAX + 2 {
                line.push(if frame == at { 1.0 } else { 0.0 });
                for d in 0..=MAX {
                    let want = f32::from(frame == at + d);
                    assert_eq!(
                        line.read(read_position(d as f64), mode),
                        want,
                        "{mode:?}: impulse at {at}, frame {frame}, delay {d}"
                    );
                    assert_eq!(line.read_whole(Samples::new(d)), want);
                }
            }
        }
    }
}

/// A line of `f64` returns a 29-bit signal `d` frames later bit for bit, in every mode: nothing
/// is narrowed to `f32` on the way through the buffer or the read.
#[test]
fn an_f64_line_returns_a_wide_signal_d_frames_later_exactly() {
    const MAX: usize = 6;
    let signal = wide_signal(4 * MAX + 1);
    assert_ne!(
        f64::from(signal[0] as f32),
        signal[0],
        "the signal needs 29 bits"
    );
    for mode in MODES {
        for d in 0..=MAX {
            let mut line = DelayLine::<f64>::new(Samples::new(MAX));
            let got: Vec<f64> = signal
                .iter()
                .map(|&x| {
                    line.push(x);
                    line.read(read_position(d as f64), mode)
                })
                .collect();
            let want: Vec<f64> = (0..signal.len())
                .map(|i| if i >= d { signal[i - d] } else { 0.0 })
                .collect();
            assert_close(&got, &want, 0.0);
        }
    }
}

/// Halfway between delay `d` (frame `a`) and delay `d + 1` (frame `b`) the linear read is
/// `(a + b) / 2`, and a quarter of the way it is `(3a + b) / 4`: `(1 - f) a + f b`.
#[test]
fn a_linear_read_is_one_minus_f_of_the_nearer_frame_and_f_of_the_older() {
    let mut line = DelayLine::<f64>::new(Samples::new(8));
    for n in 0..11 {
        line.push(f64::from(n * n));
    }
    for d in 0..7usize {
        let (a, b) = (
            line.read_whole(Samples::new(d)),
            line.read_whole(Samples::new(d + 1)),
        );
        for (f, name) in [(0.5, "half"), (0.25, "quarter"), (0.875, "seven eighths")] {
            let got = line.read(read_position(d as f64 + f), InterpolationMode::Linear);
            assert_eq!(got, (1.0 - f) * a + f * b, "{name} at {d}");
        }
    }
}

/// The cubic read is the Catmull-Rom spline written out as its polynomial in `t`,
/// `y1 + t (y2 - y0) / 2 + t^2 (2 y0 - 5 y1 + 4 y2 - y3) / 2 + t^3 (3 (y1 - y2) + y3 - y0) / 2`,
/// through the frames at delays `d - 1`, `d`, `d + 1` and `d + 2`; and it reproduces a line that
/// is a quadratic in the delay exactly (a Catmull-Rom spline is exact up to degree two).
#[test]
fn a_cubic_read_is_the_catmull_rom_polynomial_and_exact_on_a_quadratic() {
    let mut line = DelayLine::<f64>::new(Samples::new(16));
    let samples = [0.3, -1.2, 0.7, 2.5, -0.4, 1.1, 0.0, -2.0, 0.9, 0.2];
    for &x in &samples {
        line.push(x);
    }
    for d in 1..6usize {
        let frame = |k: usize| line.read_whole(Samples::new(k));
        let (y0, y1, y2, y3) = (frame(d - 1), frame(d), frame(d + 1), frame(d + 2));
        for t in [0.1, 0.5, 0.9] {
            let t = fraction_of(read_position(t));
            let want = y1
                + 0.5 * t * (y2 - y0)
                + 0.5 * t * t * (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3)
                + 0.5 * t * t * t * (3.0 * (y1 - y2) + y3 - y0);
            let got = line.read(read_position(d as f64 + t), InterpolationMode::CubicHermite);
            assert!(
                (got - want).abs() < 1e-12,
                "delay {d} + {t}: {got} vs {want}"
            );
        }
    }
    // The newest frame is delay 0: a quadratic p(delay) = 3 delay^2 - 2 delay + 5.
    let p = |delay: f64| 3.0 * delay * delay - 2.0 * delay + 5.0;
    let mut quadratic = DelayLine::<f64>::new(Samples::new(16));
    for age in (0..12).rev() {
        quadratic.push(p(age as f64));
    }
    for d in 1..9 {
        for t in [0.2, 0.5, 0.8] {
            let t = fraction_of(read_position(t));
            let got = quadratic.read(read_position(d as f64 + t), InterpolationMode::CubicHermite);
            assert!((got - p(d as f64 + t)).abs() < 1e-9, "delay {d} + {t}");
        }
    }
}

/// The nearest read rounds the delay to the nearest whole frame, a half to the older one.
#[test]
fn a_nearest_read_rounds_to_the_nearest_frame_and_a_half_to_the_older() {
    let mut line = DelayLine::<f32>::new(Samples::new(8));
    for n in 0..9 {
        line.push(n as f32);
    }
    // The frame at delay `d` holds `8 - d`.
    for (delay, want) in [
        (2.0, 6.0),
        (2.25, 6.0),
        (2.49, 6.0),
        (2.5, 5.0),
        (2.75, 5.0),
    ] {
        assert_eq!(
            line.read(read_position(delay), InterpolationMode::Nearest),
            want,
            "{delay}"
        );
    }
}

/// A delay past the capacity reads the capacity, in every mode and by `read_whole`: the longest
/// frame the line holds, never a wrapped one and never a panic.
#[test]
fn a_delay_past_the_capacity_reads_the_capacity() {
    const MAX: usize = 5;
    let mut line = DelayLine::<f32>::new(Samples::new(MAX));
    for n in 0..20 {
        line.push(n as f32);
    }
    let longest = 19.0 - MAX as f32;
    for mode in MODES {
        for delay in [MAX as f64, MAX as f64 + 0.5, 9.0, 1e6] {
            assert_eq!(
                line.read(read_position(delay), mode),
                longest,
                "{mode:?} at {delay}"
            );
        }
        assert_eq!(line.read(ReadPosition::MAX, mode), longest);
    }
    assert_eq!(line.read_whole(Samples::new(usize::MAX)), longest);
    assert_eq!(line.capacity(), Samples::new(MAX));
}

/// At a whole delay the read is the stored frame whatever its neighbours hold: a NaN or an
/// infinity beside it is not weighed by a zero.
#[test]
fn a_whole_delay_ignores_a_non_finite_neighbour() {
    let mut line = DelayLine::<f32>::new(Samples::new(8));
    for x in [f32::NAN, 2.0, f32::INFINITY, 3.0, f32::NEG_INFINITY] {
        line.push(x);
    }
    for mode in MODES {
        assert_eq!(line.read(read_position(1.0), mode), 3.0, "{mode:?}");
        assert_eq!(line.read(read_position(3.0), mode), 2.0, "{mode:?}");
    }
}

/// `reset` silences the line: a read of any delay is 0 after it, and the cursor starts again.
#[test]
fn a_reset_line_reads_silence() {
    let mut line = DelayLine::<f32>::new(Samples::new(4));
    for x in [1.0, 2.0, 3.0, 4.0, 5.0] {
        line.push(x);
    }
    line.reset();
    for mode in MODES {
        assert!((0..=4).all(|d| line.read(read_position(d as f64), mode) == 0.0));
    }
    line.push(7.0);
    assert_eq!(line.read_whole(Samples::new(0)), 7.0);
}

/// A linear read at 100000.3 frames on a long `f64` line is the lerp of its two wide slots at
/// the position's own fraction, to `2^-45`: an `f32` position (a fraction error near `4e-3`) or an
/// `f32` slot (an error near `2^-25`) misses it.
#[test]
fn an_f64_read_at_a_distant_fraction_is_the_lerp_of_the_wide_slots() {
    const N: usize = 200_000;
    let signal = wide_signal(N);
    let mut line = DelayLine::<f64>::new(Samples::new(N));
    signal.iter().for_each(|&x| line.push(x));
    let at = read_position(100_000.3);
    let fraction = (at.get() & 0xffff_ffff) as f64 / ReadPosition::COUNTS_PER_FRAME;
    let (a, b) = (signal[N - 1 - 100_000], signal[N - 1 - 100_001]);
    let want = a + fraction * (b - a);
    let got = line.read(at, InterpolationMode::Linear);
    assert!(
        (got - want).abs() <= 2f64.powi(-45),
        "got {got} want {want}"
    );
}

/// 9.9 s at 192 kHz is 1 900 800 frames. On an `f32` line holding the ramp `0, 1, 2, ..`, the
/// linear read at that delay plus 0.3 of a frame is the ramp at that fraction: an `f32` delay has
/// steps of 1/8 frame at that distance, so a position kept in `f32` would read 0.25 or 0.375 and
/// miss by 0.05 or more. The fraction is cut to its top 24 bits (error under `2^-24`) and the blend
/// of `2` and `1` rounds three `f32` operations: `12 * 2^-25` bounds them.
#[test]
fn an_f32_read_at_9_9_seconds_and_a_third_of_a_frame_interpolates_at_that_fraction() {
    const WHOLE: usize = 1_900_800;
    const N: usize = WHOLE + 3;
    let mut line = DelayLine::<f32>::new(Samples::new(WHOLE + 1));
    for n in 0..N {
        line.push(n as f32);
    }
    let at = ReadPosition::from_seconds(
        tutti_units::Seconds::new((WHOLE as f64 + 0.3) / 192_000.0),
        tutti_units::SampleRate::new(192_000.0).unwrap(),
    );
    assert_eq!(at.frames().get(), WHOLE);
    // Delay `k` holds the ramp's `N - 1 - k`, so `WHOLE + 0.3` back is `2 - 0.3`.
    let want = 2.0 - 0.3;
    let got = f64::from(line.read(at, InterpolationMode::Linear));
    assert!(
        (got - want).abs() <= 12.0 * 2f64.powi(-25),
        "got {got} want {want}"
    );
}

/// Sweeping an `f64` read through a whole-frame boundary in steps of one quantum (`2^-32`
/// frame) moves the value by the ramp's slope (1 a frame) times the quantum, and the
/// interpolation's rounding (a few `f64` half-ulps of values under 2048): no step jumps, at the
/// boundary or either side, in the linear and the cubic read.
#[test]
fn an_f64_read_swept_across_a_whole_frame_moves_by_the_slope_times_the_quantum() {
    const LEN: usize = 2048;
    let mut line = DelayLine::<f64>::new(Samples::new(LEN - 4));
    for n in 0..LEN {
        line.push(n as f64);
    }
    let boundary = 1000_u64 << 32;
    let quantum = 2f64.powi(-32);
    for mode in [InterpolationMode::Linear, InterpolationMode::CubicHermite] {
        // The ramp rises toward the newest frame, so a larger delay reads a smaller value.
        let mut last = line.read(ReadPosition::new(boundary - 64), mode);
        for count in boundary - 63..=boundary + 64 {
            let now = line.read(ReadPosition::new(count), mode);
            let step = last - now;
            assert!(
                (step - quantum).abs() <= 2f64.powi(-40),
                "{mode:?}, count {count}: step {step}"
            );
            last = now;
        }
    }
}

/// A feedback `tick` of `d` frames in `f64` follows `w[n] = x[n] + g w[n - d]`, output `w[n - d]`
/// (PASP, "Feedback Comb Filters"), to `2^-50` with a `g` an `f32` cannot hold; with `g = 0` it
/// returns the input `d` frames later exactly.
#[test]
fn a_tick_follows_the_feedback_comb_recursion() {
    const D: usize = 4;
    const G: f64 = 0.3;
    let x = wide_signal(60);
    let run = |g: f64| {
        let mut line = DelayLine::<f64>::new(Samples::new(8));
        x.iter()
            .map(|&x| line.tick(x, read_position(D as f64), g, InterpolationMode::Linear))
            .collect::<Vec<_>>()
    };
    let mut w = vec![0.0f64; x.len()];
    for n in 0..x.len() {
        w[n] = x[n] + if n >= D { G * w[n - D] } else { 0.0 };
    }
    let want: Vec<f64> = (0..x.len())
        .map(|n| if n >= D { w[n - D] } else { 0.0 })
        .collect();
    assert_close(&run(G), &want, 2f64.powi(-50));
    let plain: Vec<f64> = (0..x.len())
        .map(|n| if n >= D { x[n - D] } else { 0.0 })
        .collect();
    assert_close(&run(0.0), &plain, 0.0);
}

/// With a whole delay of `D` frames and feedback `g` the impulse response of `tick` is `g^k` at
/// `(k + 1) D` and zero between; and a delay under one frame feeds back the frame just pushed, so
/// the loop is as short as the line allows.
#[test]
fn a_tick_has_the_impulse_response_g_to_the_k_at_k_plus_one_periods() {
    let (d, g) = (7usize, 0.5f64);
    let mut line = DelayLine::<f64>::new(Samples::new(16));
    let y: Vec<f64> = (0..10 * d)
        .map(|n| {
            line.tick(
                f64::from(n == 0),
                read_position(d as f64),
                g,
                InterpolationMode::Linear,
            )
        })
        .collect();
    for (n, &y) in y.iter().enumerate() {
        let want = if n >= d && n % d == 0 {
            g.powi((n / d - 1) as i32)
        } else {
            0.0
        };
        assert_eq!(y, want, "frame {n}");
    }
}

/// A NaN or an infinity pushed into the line makes [`DelayLine::is_finite`] false until the line
/// is reset, however long ago it was pushed; a finite frame, however large, does not.
#[test]
fn a_non_finite_push_is_remembered_until_reset() {
    let mut line = DelayLine::<f32>::new(Samples::new(4));
    assert!(line.is_finite());
    for x in [1.0, f32::MAX, -f32::MAX, 0.0] {
        line.push(x);
    }
    assert!(line.is_finite(), "finite frames, large ones too");
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut line = DelayLine::<f32>::new(Samples::new(4));
        line.push(bad);
        for _ in 0..50 {
            line.push(0.0);
        }
        assert!(!line.is_finite(), "{bad}");
        line.reset();
        assert!(line.is_finite());
    }
}

/// A capacity past [`MAX_CAPACITY`](crate::MAX_CAPACITY), `usize::MAX` included, is built at the maximum and
/// `capacity` says so; one under it is kept; the line reads its oldest frame at the maximum.
#[test]
fn a_capacity_past_the_maximum_saturates() {
    assert_eq!(MAX_CAPACITY, Samples::new(1 << 24));
    let mut line = DelayLine::<f32>::new(Samples::new(usize::MAX));
    assert_eq!(line.capacity(), MAX_CAPACITY);
    let exact = DelayLine::<f32>::new(MAX_CAPACITY);
    assert_eq!(exact.capacity(), MAX_CAPACITY);
    let small = DelayLine::<f32>::new(Samples::new(5));
    assert_eq!(small.capacity(), Samples::new(5));
    line.push(1.0);
    for _ in 0..(1 << 24) {
        line.push(0.0);
    }
    // The impulse is exactly `MAX_CAPACITY` pushes back, and a delay past that reads it too.
    assert_eq!(line.read_whole(MAX_CAPACITY), 1.0);
    assert_eq!(line.read_whole(Samples::new(usize::MAX)), 1.0);
}

/// The loop tap of a delay `D` is the frame `D - 1` back, in every mode at a whole `D`; a delay
/// past the capacity is the capacity's tap; a delay under a frame is the frame pushed last.
#[test]
fn the_loop_tap_is_one_frame_nearer_than_the_output() {
    let mut line = DelayLine::<f64>::new(Samples::new(6));
    for k in 0..20 {
        line.push(f64::from(k) + 1.0);
    }
    for mode in MODES {
        for d in 1..=6usize {
            assert_eq!(
                line.loop_tap(read_position(d as f64), mode),
                line.read_whole(Samples::new(d - 1))
            );
        }
        assert_eq!(
            line.loop_tap(read_position(40.0), mode),
            line.read_whole(Samples::new(5))
        );
        assert_eq!(
            line.loop_tap(read_position(0.5), mode),
            line.read_whole(Samples::ZERO)
        );
    }
}

/// An injection adds to the frame `d` back and to no other: the frame is then read at `d` with
/// the injection and, one push later, at `d + 1`; injecting at every delay the line holds, at every
/// cursor position, leaves the other frames as they were.
#[test]
fn an_added_frame_is_the_sum_at_its_delay_and_moves_with_the_line() {
    const MAX: usize = 6;
    for at in 0..3 * (MAX + 3) {
        for d in 0..=MAX {
            let mut line = DelayLine::<f64>::new(Samples::new(MAX));
            for k in 0..at {
                line.push(f64::from(k as u32) + 1.0);
            }
            let before: Vec<f64> = (0..=MAX)
                .map(|k| line.read_whole(Samples::new(k)))
                .collect();
            line.add(Samples::new(d), 100.0);
            for (k, &old) in before.iter().enumerate() {
                let want = if k == d { old + 100.0 } else { old };
                assert_eq!(
                    line.read_whole(Samples::new(k)),
                    want,
                    "at {at}, d {d}, k {k}"
                );
            }
            line.push(0.0);
            for (k, &old) in before.iter().enumerate().take(MAX) {
                let want = if k == d { old + 100.0 } else { old };
                assert_eq!(
                    line.read_whole(Samples::new(k + 1)),
                    want,
                    "pushed: at {at}, d {d}, k {k}"
                );
            }
        }
    }
}

/// A delay past the capacity adds to the capacity's frame.
#[test]
fn an_add_past_the_capacity_is_the_capacity() {
    let mut line = DelayLine::<f32>::new(Samples::new(4));
    for k in 0..10 {
        line.push(k as f32);
    }
    let oldest = line.read_whole(Samples::new(4));
    line.add(Samples::new(1_000), 0.5);
    assert_eq!(line.read_whole(Samples::new(4)), oldest + 0.5);
}

/// A NaN or an infinity injected into a frame is found by `is_finite` as a pushed one is, until the
/// line is reset; a large finite one is not.
#[test]
fn a_non_finite_add_is_remembered_until_reset() {
    let mut line = DelayLine::<f32>::new(Samples::new(4));
    line.add(Samples::new(2), f32::MAX);
    assert!(line.is_finite());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut line = DelayLine::<f32>::new(Samples::new(4));
        line.add(Samples::new(1), bad);
        for _ in 0..50 {
            line.push(0.0);
        }
        assert!(!line.is_finite(), "{bad}");
        line.reset();
        assert!(line.is_finite());
    }
}

/// The value at `n` of the degree-`d` polynomial `sum_i c_i n^i` with small coefficients.
fn poly(d: usize, n: f64) -> f64 {
    let c = [0.7, -0.4, 0.25, -0.125, 0.0625, -0.03, 0.015, -0.007];
    c[..=d].iter().rev().fold(0.0, |acc, &ci| acc * n + ci)
}

/// An order `N` Lagrange read returns a degree-`N` polynomial signal at any delay: the frame
/// `K - 1 - d` of the signal, for delays across the line and at the capacity, for every order (Smith,
/// "Lagrange Interpolation": the polynomial through the `N + 1` frames is unique). Within the
/// `floor(d)` frames of the newest frame that the centred nodes of the order would reach before it,
/// the read has the highest centred order there is room for, `2 floor(d) + 2`, and returns a
/// polynomial of that degree.
#[test]
fn a_lagrange_read_returns_a_polynomial_of_its_degree_at_any_delay() {
    const K: usize = 40;
    const CAP: usize = 30;
    for order in 1..=7u8 {
        let mode = lagrange_mode(order);
        for step in 0..=(CAP * 8) {
            let d = step as f64 / 8.0 + 0.013;
            if d > CAP as f64 {
                break;
            }
            let degree = usize::from(order).min(2 * d as usize + 2);
            let mut line = DelayLine::<f64>::new(Samples::new(CAP));
            for n in 0..K {
                line.push(poly(degree, n as f64 / 8.0));
            }
            let want = poly(degree, (K as f64 - 1.0 - d) / 8.0);
            let got = line.read(read_position(d), mode);
            assert!(
                (got - want).abs() < 1e-8 * want.abs().max(1.0),
                "order {order}, delay {d}: {got} vs {want}"
            );
        }
    }
}

/// A polynomial one degree above the order is not read exactly: the error of the order 3 read of
/// `n^4` between the middle two frames at half a frame is `prod (x - k)` over the nodes
/// `0..3` at `x = 1.5`: `1.5 * 0.5 * -0.5 * -1.5 = 0.5625`.
#[test]
fn a_lagrange_read_of_a_polynomial_one_degree_up_misses_by_the_remainder() {
    let mut line = DelayLine::<f64>::new(Samples::new(8));
    for n in 0..12 {
        line.push(f64::from(n).powi(4));
    }
    // Delay 4.5 is frame `11 - 4.5 = 6.5`; its nodes are the frames 5, 6, 7, 8.
    let got = line.read(read_position(4.5), lagrange_mode(3));
    let want = 6.5f64.powi(4) - 0.5625;
    assert!((got - want).abs() < 1e-9, "{got} vs {want}");
}

/// Order 1 is the linear read, to rounding, and a whole delay is the stored frame whatever its
/// neighbours hold, as for every mode (a NaN neighbour does not reach it).
#[test]
fn a_first_order_lagrange_read_is_the_linear_read() {
    let mut line = DelayLine::<f64>::new(Samples::new(8));
    for n in 0..11 {
        line.push(f64::from(n * n));
    }
    for step in 0..=56 {
        let at = read_position(f64::from(step) / 8.0);
        let (a, b) = (
            line.read(at, InterpolationMode::Linear),
            line.read(at, lagrange_mode(1)),
        );
        assert!((a - b).abs() < 1e-12, "{at:?}: {a} vs {b}");
    }
}

/// An odd-order read centres its nodes on the delay: order 3 at delay 4.5 reads the frames
/// 3, 4, 5, 6 back, so a spike at 6 back moves the result and one at 7 back does not.
#[test]
fn an_odd_order_read_is_centred_on_the_delay() {
    for (spike, moves) in [(3, true), (6, true), (2, false), (7, false)] {
        let mut line = DelayLine::<f64>::new(Samples::new(12));
        for n in 0..12 {
            line.push(if n == 11 - spike { 1.0 } else { 0.0 });
        }
        let got = line.read(read_position(4.5), lagrange_mode(3));
        assert_eq!(got != 0.0, moves, "spike {spike} back: {got}");
    }
}

/// The largest order at a delay that reaches the end of the line reads only frames the buffer
/// holds: the read at the capacity and just under it, on a line of 1 frame (the nodes then start
/// at the newest frame and reach 8 frames).
#[test]
fn a_lagrange_read_near_both_ends_of_a_short_line_stays_in_the_buffer() {
    for cap in [1usize, 2, 5] {
        let mut line = DelayLine::<f64>::new(Samples::new(cap));
        for n in 0..20 {
            line.push(f64::from(n));
        }
        for step in 0..=(cap * 4) {
            let d = step as f64 / 4.0 + 0.01;
            let got = line.read(read_position(d.min(cap as f64)), lagrange_mode(7));
            assert!(got.is_finite());
        }
    }
}

/// An even-order read starts its nodes at the delay's whole frame: order 2 at delay 4.5 reads
/// the frames 4, 5, 6 back, so a spike at 6 back moves the result and one at 3 back does not.
#[test]
fn an_even_order_read_starts_its_nodes_at_the_whole_frame() {
    for (spike, moves) in [(4, true), (6, true), (3, false), (7, false)] {
        let mut line = DelayLine::<f64>::new(Samples::new(12));
        for n in 0..12 {
            line.push(if n == 11 - spike { 1.0 } else { 0.0 });
        }
        let got = line.read(read_position(4.5), lagrange_mode(2));
        assert_eq!(got != 0.0, moves, "spike {spike} back: {got}");
    }
}

/// The magnitude `|sum_m h[m] e^{-j w m}|` of the impulse response `h`, at `steps + 1` frequencies
/// from DC to the Nyquist frequency, as `(peak, at Nyquist)`.
fn magnitude_peak(h: &[f64], steps: usize) -> (f64, f64) {
    let response_magnitude = |w: f64| {
        let (re, im) = h.iter().enumerate().fold((0.0, 0.0), |(re, im), (m, &v)| {
            let (s, c) = (w * m as f64).sin_cos();
            (re + v * c, im - v * s)
        });
        re.hypot(im)
    };
    let peak = (0..=steps)
        .map(|i| response_magnitude(core::f64::consts::PI * i as f64 / steps as f64))
        .fold(0.0, f64::max);
    (peak, response_magnitude(core::f64::consts::PI))
}

/// The impulse response of the read at delay `d`: an impulse is pushed, then zeros, and the read
/// is taken after each push.
fn read_impulse_response(order: u8, d: f64) -> Vec<f64> {
    let mut line = DelayLine::<f64>::new(Samples::new(16));
    let mode = lagrange_mode(order);
    let mut h = Vec::new();
    for n in 0..=24 {
        line.push(f64::from(u8::from(n == 0)));
        h.push(line.read(read_position(d), mode));
    }
    h
}

/// A delay-centred Lagrange read (an odd order, the delay between the middle two nodes) has
/// magnitude 1 at DC and never above 1 anywhere: a lowpass.
#[test]
fn a_centred_lagrange_read_has_unit_dc_gain_and_never_boosts() {
    for order in [1u8, 3, 5, 7] {
        for step in 0..=20 {
            let d = f64::from(order + 1) / 2.0 + f64::from(step) / 20.0;
            let h = read_impulse_response(order, d);
            let (peak, _) = magnitude_peak(&h, 2000);
            let dc: f64 = h.iter().sum();
            assert!((dc - 1.0).abs() < 1e-9, "order {order}, delay {d}: DC {dc}");
            assert!(peak < 1.0 + 1e-9, "order {order}, delay {d}: peak {peak}");
        }
    }
}

/// A read near the newest frame has the highest order that is still centred, `2 floor(d) + 2`: the
/// order 5 read at half a frame is the order 2 read there, at one and a half the order 4, and from two
/// and a half it is its own. Every order has a lowpass magnitude (1 at DC, never above 1) and weighs the
/// frames by at most its [`LagrangeOrder::weight_sum`] in absolute value at every delay, the newest
/// frame's neighbourhood included, where the nodes of a polynomial through the newest frames off to
/// one side would boost (the order 5 read at half a frame by 2.5 at the Nyquist frequency, the order 7
/// by over 6) and weigh them by up to 7.
#[test]
fn a_lagrange_read_near_the_newest_frame_is_centred_at_a_lower_order() {
    for (d, lower) in [(0.5, 2), (1.5, 4), (2.5, 5), (7.5, 5)] {
        assert_eq!(
            read_impulse_response(5, d),
            read_impulse_response(lower, d),
            "delay {d}"
        );
    }
    for order in 1..=7u8 {
        let sum = LagrangeOrder::new(order).unwrap().weight_sum();
        let mut widest = 0.0f64;
        for step in 1..=(11 * 32) {
            let d = f64::from(step) / 32.0;
            let h = read_impulse_response(order, d);
            let (peak, _) = magnitude_peak(&h, 1000);
            let dc: f64 = h.iter().sum();
            let weights: f64 = h.iter().map(|w| w.abs()).sum();
            assert!((dc - 1.0).abs() < 1e-9, "order {order}, delay {d}: DC {dc}");
            assert!(peak < 1.0 + 1e-9, "order {order}, delay {d}: peak {peak}");
            assert!(
                weights <= sum + 1e-12,
                "order {order}, delay {d}: {weights}"
            );
            widest = widest.max(weights);
        }
        // The figure is the most there is, reached half a frame past the first centred whole delay.
        assert!(
            (widest - sum).abs() < 1e-12,
            "order {order}: {widest} vs {sum}"
        );
    }
}

/// The cubic Hermite read weighs the frames by `1 + t (1 - t)` at most in magnitude (5/4, as the order 3
/// Lagrange read does) and never boosts, at every delay, the newest frame's neighbourhood included
/// (where it reads the newest frame twice): the figures a tail's bound for a moving read relies on.
#[test]
fn the_cubic_read_weighs_five_quarters_at_most_and_never_boosts() {
    let mut widest = 0.0f64;
    for step in 1..=(11 * 64) {
        let d = f64::from(step) / 64.0;
        let mut line = DelayLine::<f64>::new(Samples::new(16));
        let h: Vec<f64> = (0..=24)
            .map(|n| {
                line.push(f64::from(u8::from(n == 0)));
                line.read(read_position(d), InterpolationMode::CubicHermite)
            })
            .collect();
        let weights: f64 = h.iter().map(|w| w.abs()).sum();
        let t = d - d.floor();
        assert!(
            weights <= 1.0 + t * (1.0 - t) + 1e-12,
            "delay {d}: {weights}"
        );
        let (peak, _) = magnitude_peak(&h, 1000);
        assert!(peak < 1.0 + 1e-9, "delay {d}: peak {peak}");
        widest = widest.max(weights);
    }
    assert!((widest - 1.25).abs() < 1e-12, "{widest}");
}

/// Element `k` of a chunk is the single read `back + N - 1 - k` frames back, wherever the write
/// position is in the buffer and however far past the capacity the chunk reaches.
fn assert_a_chunk_is_its_single_reads<const N: usize>(line: &DelayLine<f32>) {
    for back in 0..line.capacity().get() + 3 {
        let chunk = line.read_whole_chunk::<N>(Samples::new(back));
        let singles: [f32; N] =
            core::array::from_fn(|k| line.read_whole(Samples::new(back + N - 1 - k)));
        assert_eq!(
            chunk.map(f32::to_bits),
            singles.map(f32::to_bits),
            "{N} frames ending {back} back: {chunk:?} against {singles:?}"
        );
    }
}

#[test]
fn a_chunk_read_is_the_single_reads_at_every_distance_and_write_position() {
    for capacity in [0, 1, 7, 40] {
        let mut line = DelayLine::<f32>::new(Samples::new(capacity));
        // Every write position, twice over, each frame a value of its own.
        for n in 1..=u16::try_from(2 * (capacity + SPARE) + 2).unwrap_or(u16::MAX) {
            line.push(f32::from(n));
            assert_a_chunk_is_its_single_reads::<0>(&line);
            assert_a_chunk_is_its_single_reads::<1>(&line);
            assert_a_chunk_is_its_single_reads::<4>(&line);
            assert_a_chunk_is_its_single_reads::<8>(&line);
            assert_a_chunk_is_its_single_reads::<64>(&line);
        }
    }
}

/// A forgotten line gives, by every way of reading it and writing to it, what a reset one gives:
/// across every position of the cursor, and with one forget after another.
#[test]
fn a_forgotten_line_is_a_reset_one() {
    const CAPACITY: usize = 6;
    const TRIP: usize = CAPACITY + 1;
    let same = |forgotten: &DelayLine<f64>, reset: &DelayLine<f64>| {
        assert_eq!(forgotten.is_at_rest(), reset.is_at_rest());
        assert_eq!(forgotten.is_finite(), reset.is_finite());
        for d in 0..=CAPACITY + 1 {
            let at = Samples::new(d);
            assert_eq!(forgotten.read_whole(at), reset.read_whole(at), "{d}");
            assert_eq!(
                forgotten.read_whole_chunk::<3>(at),
                reset.read_whole_chunk::<3>(at),
                "{d}"
            );
            for mode in MODES {
                let at = read_position(d as f64 + 0.3);
                assert_eq!(forgotten.read(at, mode), reset.read(at, mode), "{d}");
            }
        }
    };
    for before in 0..3 * (CAPACITY + SPARE) {
        for after in [0, 1, 3, CAPACITY, CAPACITY + SPARE + 1] {
            let mut forgotten = DelayLine::<f64>::new(Samples::new(CAPACITY));
            let mut reset = forgotten.clone();
            for i in 0..before {
                forgotten.push(1.0 + i as f64);
            }
            forgotten.forget();
            reset.reset();
            same(&forgotten, &reset);
            for i in 0..after {
                forgotten.push(0.5 + i as f64);
                reset.push(0.5 + i as f64);
                same(&forgotten, &reset);
            }
            // A value added behind what was pushed since, then a whole trip of a loop.
            let (mut added, mut plain) = (forgotten.clone(), reset.clone());
            added.add(Samples::new(after.min(CAPACITY - 1) + 1), 0.25);
            plain.add(Samples::new(after.min(CAPACITY - 1) + 1), 0.25);
            same(&added, &plain);
            let mut groups = [[1.0; TRIP]; 2];
            let mut others = groups;
            forgotten.exchange::<_, true>(&mut groups, |old, x| (x + 0.5 * old, old - x));
            reset.exchange::<_, true>(&mut others, |old, x| (x + 0.5 * old, old - x));
            assert_eq!(groups, others);
            same(&forgotten, &reset);
            forgotten.forget();
            reset.reset();
            same(&forgotten, &reset);
        }
    }
}

/// `reset` ends what a `forget` began: what is pushed after it is read as ever.
#[test]
fn a_reset_ends_a_forget() {
    let mut line = DelayLine::<f64>::new(Samples::new(4));
    for x in [7.0, 8.0, 9.0] {
        line.push(x);
    }
    line.forget();
    line.reset();
    for x in 1..=5 {
        line.push(f64::from(x));
    }
    assert_eq!(line.read_whole(Samples::new(4)), 1.0);
}
