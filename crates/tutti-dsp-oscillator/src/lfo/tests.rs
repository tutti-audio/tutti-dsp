//! The LFO's figures: the waves at eighths of a cycle, the delay and the fade-in at named
//! frames, and the phase after a chunk against the same frames one at a time. Every rate here
//! is 480 Hz at 48 kHz, 0.01 of a cycle a frame, so a frame count is a phase to the
//! `2^-64` quantum of the step.

use super::*;

use core::num::NonZeroU32;

const RATE: f64 = 48_000.0;

fn lfo(wave: LfoWave) -> Lfo {
    Lfo::new(wave, Hz::new(480.0), SampleRate::new(RATE).unwrap())
}

fn frames(n: usize) -> Samples {
    Samples::new(n)
}

fn run(mut lfo: Lfo, n: usize) -> f64 {
    lfo.advance(frames(n));
    lfo.value().get()
}

/// The sine is `sin(2 pi p)` and the triangle `0, 1/2, 1, 1/2, 0, -1/2, -1, -1/2` at the
/// eighths of a cycle (SF2 2.04 section 9.1.6: it starts at zero and rises). Both are exact
/// at an eighth, to the sine's rounding.
#[test]
fn the_waves_are_their_closed_forms_at_the_eighths_of_a_cycle() {
    let triangle = [0.0, 0.5, 1.0, 0.5, 0.0, -0.5, -1.0, -0.5];
    for (k, want) in triangle.into_iter().enumerate() {
        let phase = RunningPhase::at(Phase::wrapped(k as f64 / 8.0).unwrap());
        let sine = LfoWave::Sine.value_at(phase).get();
        let sine_want = (core::f64::consts::TAU * k as f64 / 8.0).sin();
        assert!((sine - sine_want).abs() < 4e-16, "sine at {k}/8: {sine}");
        let got = LfoWave::Triangle.value_at(phase).get();
        assert!((got - want).abs() < 1e-15, "triangle at {k}/8: {got}");
    }
}

/// The delay holds the start value, zero, for exactly its frames, and the first cycle begins
/// where it ends: at 100 frames the triangle is 0, 25 frames later (a quarter cycle) it is 1,
/// and a delay of 100.5 frames puts the phase half a frame, 0.005 of a cycle, behind.
#[test]
fn the_delay_holds_the_start_value_for_exactly_its_frames() {
    let delayed = lfo(LfoWave::Triangle).with_delay(Seconds::new(100.0 / RATE));
    for n in [0, 1, 99, 100] {
        assert!(run(delayed, n).abs() < 1e-15, "{n} frames in the delay");
    }
    assert!((run(delayed, 101) - 0.04).abs() < 1e-15);
    assert!((run(delayed, 125) - 1.0).abs() < 1e-15);
    let half = lfo(LfoWave::Triangle).with_delay(Seconds::new(100.5 / RATE));
    assert!(run(half, 100).abs() < 1e-15);
    assert!((run(half, 101) - 0.02).abs() < 1e-15);
}

/// A fade-in is a gain of `n / T` on the wave `n` frames after the delay, up to 1 at `T`: with
/// a fade of 200 frames, the triangle at 25 frames (value 1) is 1/8, and past the fade it is the
/// wave itself.
#[test]
fn a_fade_in_is_linear_from_the_end_of_the_delay_over_its_time() {
    let faded = lfo(LfoWave::Triangle)
        .with_delay(Seconds::new(50.0 / RATE))
        .with_fade_in(Seconds::new(200.0 / RATE));
    assert!((run(faded, 50 + 25) - 1.0 / 8.0).abs() < 1e-15);
    // 10 frames in: the wave is 0.04 * 10 = 0.4, the gain 10 / 200.
    assert!((run(faded, 50 + 10) - 0.4 * 10.0 / 200.0).abs() < 1e-15);
    // 225 frames: the phase is 2.25 cycles, the wave 1, the gain 1.
    assert!((run(faded, 50 + 225) - 1.0).abs() < 1e-15);
}

/// A chunk is the same frames: the phase adds `n` steps as one wrapping product, so any
/// chunking reads the value of the same phase count, bit for bit.
#[test]
fn a_chunk_reads_the_same_value_as_the_frames_one_at_a_time() {
    let start = lfo(LfoWave::Sine).with_delay(Seconds::new(7.3 / RATE));
    for total in [1, 8, 37, 1000, 4801] {
        let mut ones = start;
        (0..total).for_each(|_| ones.advance(frames(1)));
        assert_eq!(run(start, total), ones.value().get());
    }
}

/// A rate change keeps the phase: a quarter cycle at 480 Hz, then 25 frames at 960 Hz (half a
/// cycle) is three quarters, where the triangle is -1.
#[test]
fn a_retarget_keeps_the_phase_and_changes_the_step() {
    let mut lfo = lfo(LfoWave::Triangle);
    lfo.advance(frames(25));
    lfo.retarget(Hz::new(960.0), SampleRate::new(RATE).unwrap());
    lfo.advance(frames(25));
    assert!((lfo.value().get() + 1.0).abs() < 1e-15);
}

/// The phase is a wrapping count, so it does not drift: after 10^9 frames at 0.01 of a cycle,
/// 10^7 whole cycles, the triangle is back at zero to the count's error, `n 2^-64` cycles of
/// quantum per frame, far under 1e-8.
#[test]
fn the_phase_does_not_drift_over_a_billion_frames() {
    let mut lfo = lfo(LfoWave::Triangle);
    for _ in 0..1000 {
        lfo.advance(frames(1_000_000));
    }
    assert!(lfo.value().get().abs() < 1e-8, "{}", lfo.value().get());
}

/// A restart starts the delay again.
#[test]
fn a_restart_returns_to_the_delay() {
    let mut lfo = lfo(LfoWave::Triangle).with_delay(Seconds::new(100.0 / RATE));
    lfo.advance(frames(125));
    lfo.restart();
    lfo.advance(frames(99));
    assert_eq!(lfo.value(), LfoWave::Triangle.start());
}

/// The clock position in cycles is the rate times the frames over the sample rate, exact in
/// whole cycles, whether the frames came as one chunk or one at a time, running forward or
/// backward.
#[test]
fn the_clock_position_counts_whole_cycles_forward_and_backward() {
    let rate = SampleRate::new(100.0).unwrap();
    for hz in [1.0, 2.5, -1.0, -7.25] {
        let mut chunk = Lfo::new(LfoWave::Sine, Hz::new(hz), rate);
        let mut single = chunk;
        chunk.advance(Samples::new(1_000));
        for _ in 0..1_000 {
            single.advance(Samples::new(1));
        }
        let want = hz * 10.0;
        assert!(
            (chunk.cycles() - want).abs() < 1e-9,
            "{hz}: {}",
            chunk.cycles()
        );
        assert_eq!(chunk.cycles(), single.cycles(), "{hz}");
    }
}

/// A rate of half a cycle a frame or more is kept under half a cycle: it never reads as a
/// step back, so the position keeps moving forward.
#[test]
fn a_rate_past_the_nyquist_is_limited_to_under_half_a_cycle_a_frame() {
    let mut lfo = Lfo::new(
        LfoWave::Sine,
        Hz::new(90.0),
        SampleRate::new(100.0).unwrap(),
    );
    lfo.advance(Samples::new(10));
    assert!(lfo.cycles() > 4.9 && lfo.cycles() < 5.0, "{}", lfo.cycles());
}

/// A located clock reads the cycles it was put at, forward and backward, and advances from
/// there as a clock that ran to it would: 2.75 and -0.25 are dyadic, so the phase holds them
/// exactly, and 25 frames at 0.01 of a cycle a frame later it is a quarter cycle on.
#[test]
fn a_located_clock_reads_its_cycles_and_advances_from_them() {
    for at in [2.75, -0.25, 0.0, -3.5] {
        let mut clock = lfo(LfoWave::Sine);
        clock.advance(frames(37));
        clock.locate(at);
        assert_eq!(clock.cycles(), at);
        clock.advance(frames(25));
        assert!((clock.cycles() - (at + 0.25)).abs() < 1e-15, "{at}");
    }
}

/// A position that is not finite leaves the clock where it is.
#[test]
fn a_located_clock_ignores_a_position_that_is_not_finite() {
    let mut clock = lfo(LfoWave::Sine);
    clock.advance(frames(10));
    let before = clock.cycles();
    for at in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        clock.locate(at);
        assert_eq!(clock.cycles(), before);
    }
}

/// The square is `1, 1, 1, 1, -1, -1, -1, -1`, the rising saw `2 p - 1` and the falling saw `1 - 2 p`
/// at the eighths of a cycle (a jump has the value of the cycle that starts there), and each wave's
/// start value is its value at phase 0.
#[test]
fn the_square_and_the_saws_are_their_closed_forms_at_the_eighths_of_a_cycle() {
    for k in 0..8 {
        let p = k as f64 / 8.0;
        let phase = RunningPhase::at(Phase::wrapped(p).unwrap());
        let square = if k < 4 { 1.0 } else { -1.0 };
        assert_eq!(
            LfoWave::Square.value_at(phase).get(),
            square,
            "square {k}/8"
        );
        let rising = LfoWave::Sawtooth.value_at(phase).get();
        assert!(
            (rising - (2.0 * p - 1.0)).abs() < 1e-15,
            "saw {k}/8: {rising}"
        );
        let falling = LfoWave::SawtoothDown.value_at(phase).get();
        assert!(
            (falling - (1.0 - 2.0 * p)).abs() < 1e-15,
            "saw down {k}/8: {falling}"
        );
    }
    assert_eq!(LfoWave::Square.start().get(), 1.0);
    assert_eq!(LfoWave::Sawtooth.start().get(), -1.0);
    assert_eq!(LfoWave::SawtoothDown.start().get(), 1.0);
    assert_eq!(LfoWave::Sine.start().get(), 0.0);
}

/// The jumps are PolyBLEP steps over the frame the phase moves (0.01 of a cycle at 480 Hz): half a
/// step either side of a jump of 2 is `ideal -+ 2 blep(+-1/2)`, `blep(-1/2) = 1/8` and
/// `blep(1/2) = -1/8`, so the rising saw is 0.74 just before its wrap and -0.74 just after, the
/// square 0.75 and -0.75 around its two jumps; a step or more away the value is the ideal curve. A
/// phase that runs backwards is the same function of the phase.
#[test]
fn the_jumps_of_the_square_and_the_saws_are_polyblep_steps() {
    for rate in [480.0, -480.0] {
        let lfo_value = |wave: LfoWave, cycles: f64| {
            let mut lfo = Lfo::new(wave, Hz::new(rate), SampleRate::new(RATE).unwrap());
            lfo.locate(cycles);
            lfo.value().get()
        };
        let close = |got: f64, want: f64, what: &str| {
            assert!(
                (got - want).abs() < 1e-12,
                "{what} at {rate} Hz: {got} against {want}"
            );
        };
        close(lfo_value(LfoWave::Sawtooth, 0.995), 0.74, "saw before");
        close(lfo_value(LfoWave::Sawtooth, 0.005), -0.74, "saw after");
        close(
            lfo_value(LfoWave::SawtoothDown, 0.995),
            -0.74,
            "saw down before",
        );
        close(
            lfo_value(LfoWave::SawtoothDown, 0.005),
            0.74,
            "saw down after",
        );
        close(
            lfo_value(LfoWave::Square, 0.005),
            0.75,
            "square after the first jump",
        );
        close(
            lfo_value(LfoWave::Square, 0.995),
            -0.75,
            "square before the first jump",
        );
        close(
            lfo_value(LfoWave::Square, 0.495),
            0.75,
            "square before the second jump",
        );
        close(
            lfo_value(LfoWave::Square, 0.505),
            -0.75,
            "square after the second jump",
        );
        close(
            lfo_value(LfoWave::Sawtooth, 0.25),
            -0.5,
            "saw away from a jump",
        );
        close(
            lfo_value(LfoWave::Square, 0.25),
            1.0,
            "square away from a jump",
        );
        close(
            lfo_value(LfoWave::Sawtooth, 0.98),
            0.96,
            "saw a step and more before",
        );
        close(lfo_value(LfoWave::Sine, 0.25), 1.0, "sine is not touched");
    }
}

/// A rate of zero holds the phase, so a phase on a jump has no step to correct over and reads the
/// ideal value.
#[test]
fn a_zero_rate_phase_reads_the_ideal_curve_on_a_jump() {
    let mut lfo = Lfo::new(LfoWave::Sawtooth, Hz::ZERO, SampleRate::new(RATE).unwrap());
    lfo.locate(0.0);
    assert_eq!(lfo.value().get(), -1.0);
}

/// The value after a chunk is the value after the same frames one at a time, for the new waves too,
/// and on the frame of a jump (every 50 frames for the square, 100 for the saws, at 0.01 of a cycle
/// a frame) the value is the PolyBLEP midpoint of the jump, 0, where the ideal curve is at an end,
/// +-1.
#[test]
fn a_chunk_of_the_new_waves_is_the_same_frames_one_at_a_time() {
    for wave in [LfoWave::Square, LfoWave::Sawtooth, LfoWave::SawtoothDown] {
        let mut chunk = lfo(wave);
        let mut single = lfo(wave);
        for n in 0..300 {
            chunk.advance(frames(1));
            single.advance(frames(1));
            assert_eq!(chunk.value(), single.value(), "{wave:?} at {n}");
            let frames_in = n + 1;
            let jump_every = if wave == LfoWave::Square { 50 } else { 100 };
            if frames_in % jump_every == 0 {
                assert!(chunk.value().get().abs() < 1e-9, "{wave:?} at {frames_in}");
            }
        }
        let mut one = lfo(wave);
        one.advance(frames(300));
        assert_eq!(one.value(), single.value(), "{wave:?}");
    }
}

/// A retarget during the delay moves where the delay ends in the cycle, not when: the first cycle
/// still starts at the frame the delay ends, now at the new rate. A sine delayed 30 frames at 1 Hz
/// of 100 frames a second, retargeted to 2 Hz at frame 15, is at `sin(2 pi 2 n / 100)` at `n`
/// frames past the delay; with the phase left where the old rate put it, it would be off by
/// `15 (2 - 1) / 100` of a cycle.
#[test]
fn a_retarget_during_the_delay_starts_the_cycle_where_the_delay_ends() {
    let rate = SampleRate::new(100.0).unwrap();
    let mut lfo = Lfo::new(LfoWave::Sine, Hz::new(1.0), rate).with_delay(Seconds::new(0.3));
    lfo.advance(frames(15));
    lfo.retarget(Hz::new(2.0), rate);
    lfo.advance(frames(15));
    assert!(lfo.value().get().abs() < 1e-12, "{}", lfo.value().get());
    for n in [1, 7, 12, 25] {
        let mut later = lfo;
        later.advance(frames(n));
        let want = (core::f64::consts::TAU * 2.0 * n as f64 / 100.0).sin();
        assert!(
            (later.value().get() - want).abs() < 1e-12,
            "{n} frames past the delay"
        );
    }
}

/// A retarget after the delay leaves where the cycle started alone, and a delay of a fraction of
/// a frame still ends between two frames after a retarget in it.
#[test]
fn a_retarget_after_the_delay_does_not_move_the_start_of_the_cycle() {
    let rate = SampleRate::new(100.0).unwrap();
    let mut lfo = Lfo::new(LfoWave::Sine, Hz::new(1.0), rate).with_delay(Seconds::new(0.1));
    lfo.advance(frames(10 + 25));
    lfo.retarget(Hz::new(2.0), rate);
    assert!((lfo.value().get() - 1.0).abs() < 1e-12);
    lfo.advance(frames(25));
    // A quarter cycle at 1 Hz, then 25 frames at 2 Hz: three quarters.
    assert!((lfo.value().get() + 1.0).abs() < 1e-12);
    let mut half = Lfo::new(LfoWave::Sine, Hz::new(1.0), rate).with_delay(Seconds::new(0.105));
    half.advance(frames(4));
    half.retarget(Hz::new(2.0), rate);
    half.advance(frames(7));
    // 10.5 frames of delay: 0.5 frame at 2 Hz past it is 0.01 of a cycle after 7 frames at 0.02.
    let want = (core::f64::consts::TAU * 0.5 * 0.02).sin();
    assert!(
        (half.value().get() - want).abs() < 1e-12,
        "{}",
        half.value().get()
    );
}

/// A position past `2^62` cycles is taken as `2^62`, in either direction, and the clock then runs
/// on without the count of cycles overflowing, even when it is advanced by the most frames at the
/// fastest step; it is never a value that is not finite.
#[test]
fn a_located_clock_far_out_saturates_and_runs_on_without_overflow() {
    let mut up = Lfo::new(LfoWave::Sine, Hz::new(49_999.0), SampleRate::HZ_48000);
    up.locate(1e300);
    assert_eq!(up.cycles(), 4_611_686_018_427_387_904.0);
    for _ in 0..4 {
        up.advance(Samples::new(usize::MAX));
        assert!(up.cycles().is_finite() && up.value().get().is_finite());
    }
    assert_eq!(up.cycles(), 9_223_372_036_854_775_807.0);
    let mut down = lfo(LfoWave::Sine);
    down.locate(-1e300);
    assert_eq!(down.cycles(), -4_611_686_018_427_387_904.0);
    down.advance(Samples::new(1000));
    assert!(down.cycles() < -4_611_686_018_427_387_000.0);
}

/// A rate that is NaN or infinite stops the phase, as it does for an oscillator's step, in `new`
/// and in `retarget`.
#[test]
fn a_rate_that_is_not_finite_stops_the_phase() {
    for rate in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut stopped = Lfo::new(LfoWave::Sine, Hz::new(rate), SampleRate::HZ_48000);
        stopped.advance(frames(1000));
        assert_eq!(stopped.cycles(), 0.0, "{rate}");
        let mut moving = lfo(LfoWave::Sine);
        moving.advance(frames(25));
        moving.retarget(Hz::new(rate), SampleRate::new(RATE).unwrap());
        moving.advance(frames(1000));
        assert!((moving.cycles() - 0.25).abs() < 1e-15, "{rate}");
    }
}

fn sample_and_hold(seed: u64) -> Lfo {
    lfo(LfoWave::SampleAndHold { seed })
}

fn smooth_random(seed: u64) -> Lfo {
    lfo(LfoWave::SmoothRandom { seed })
}

/// The value of a published SplitMix64 output, as the LFO maps it: the top 53 bits to `-1..1`.
fn mapped(output: u64) -> f64 {
    (output >> 11) as f64 / 9_007_199_254_740_992.0 * 2.0 - 1.0
}

/// **The random values are the SplitMix64 stream.** Cycle `n` under seed `s` is the `n + 1`th output
/// of SplitMix64 started from `s`: the first outputs of the reference implementation (G. Steele, D.
/// Lea and C. Flood 2014; Vigna's `splitmix64.c`) from the seeds 0 and 1234567, which the
/// `rand_xoshiro` generator of `tutti-dsp-noise` also gives.
#[test]
fn the_random_values_are_the_splitmix64_stream() {
    let from_zero: [u64; 5] = [
        0xe220_a839_7b1d_cdaf,
        0x6e78_9e6a_a1b9_65f4,
        0x06c4_5d18_8009_454f,
        0xf88b_b8a8_724c_81ec,
        0x1b39_896a_51a8_749b,
    ];
    let from_1234567: [u64; 5] = [
        6_457_827_717_110_365_317,
        3_203_168_211_198_807_973,
        9_817_491_932_198_370_423,
        4_593_380_528_125_082_431,
        16_408_922_859_458_223_821,
    ];
    for (seed, outputs) in [(0, from_zero), (1_234_567, from_1234567)] {
        for (n, output) in outputs.into_iter().enumerate() {
            assert_eq!(
                random_of_cycle(n as i64, seed),
                mapped(output),
                "seed {seed} cycle {n}"
            );
        }
    }
}

/// The values are uniform in `-1..1`: over 200 000 cycles of a fixed seed the mean is within five
/// standard errors of 0, the variance within five of 1/3, and a cycle's value is not correlated with
/// the next (the lag-1 coefficient within five standard errors of 0).
#[test]
fn the_random_values_are_uniform_and_uncorrelated() {
    let n = 200_000usize;
    let x: Vec<f64> = (0..n as i64).map(|k| random_of_cycle(k, 99)).collect();
    assert!(x.iter().all(|v| (-1.0..1.0).contains(v)));
    let mean = x.iter().sum::<f64>() / n as f64;
    assert!(mean.abs() < 5.0 * (1.0 / 3.0 / n as f64).sqrt(), "{mean}");
    let variance = x.iter().map(|v| v * v).sum::<f64>() / n as f64;
    // The variance of the square of a uniform is `E[x^4] - 1/9 = 1/5 - 1/9`.
    let bound = 5.0 * ((1.0 / 5.0 - 1.0 / 9.0) / n as f64).sqrt();
    assert!((variance - 1.0 / 3.0).abs() < bound, "{variance}");
    let lag = x.windows(2).map(|w| w[0] * w[1]).sum::<f64>() / (n - 1) as f64;
    assert!(lag.abs() < 5.0 * (1.0 / 9.0 / n as f64).sqrt(), "{lag}");
}

/// **Sample and hold holds each cycle's value.** At 100 frames a cycle, the frames well inside a
/// cycle read that cycle's value; the next cycle reads the next.
#[test]
fn sample_and_hold_holds_one_value_a_cycle() {
    let start = sample_and_hold(7);
    for cycle in 0..40usize {
        let want = random_of_cycle(cycle as i64, 7);
        for frame in [3, 20, 50, 80, 96] {
            let got = run(start, cycle * 100 + frame);
            assert!(
                (got - want).abs() < 1e-15,
                "cycle {cycle} frame {frame}: {got} against {want}"
            );
        }
    }
    assert_ne!(run(start, 50), run(start, 150));
}

/// A frame that falls on the jump reads halfway across it, as the square's does, and the frames
/// either side of it lie between the two values: the jump is band-limited, not a step.
#[test]
fn the_jump_of_sample_and_hold_is_band_limited_between_the_two_values() {
    let start = sample_and_hold(11);
    for cycle in 1..30usize {
        let (a, b) = (
            random_of_cycle(cycle as i64 - 1, 11),
            random_of_cycle(cycle as i64, 11),
        );
        let (low, high) = (a.min(b) - 1e-12, a.max(b) + 1e-12);
        let on = run(start, cycle * 100);
        assert!((on - 0.5 * (a + b)).abs() < 1e-12, "cycle {cycle}: {on}");
        for frame in [cycle * 100 - 1, cycle * 100 + 1] {
            let got = run(start, frame);
            assert!(
                (low..=high).contains(&got),
                "frame {frame}: {got} outside {a} {b}"
            );
        }
        assert!((run(start, cycle * 100 - 2) - a).abs() < 1e-15);
        assert!((run(start, cycle * 100 + 2) - b).abs() < 1e-15);
    }
}

/// **Smooth random is the straight line between the values.** Cycle `n` runs from the value of
/// cycle `n - 1` to that of cycle `n`: the start, the middle and a quarter point of each cycle are
/// the line's, and the wave is continuous across every cycle boundary.
#[test]
fn smooth_random_joins_the_values_by_straight_lines() {
    let start = smooth_random(5);
    for cycle in 0..30usize {
        let (a, b) = (
            random_of_cycle(cycle as i64 - 1, 5),
            random_of_cycle(cycle as i64, 5),
        );
        for (frame, t) in [(0, 0.0), (25, 0.25), (50, 0.5), (75, 0.75)] {
            let got = run(start, cycle * 100 + frame);
            let want = a + (b - a) * t;
            assert!(
                (got - want).abs() < 1e-12,
                "cycle {cycle} frame {frame}: {got} against {want}"
            );
        }
        // Continuous: a frame is 0.01 of a cycle, the slope at most 2 a cycle.
        for frame in (cycle * 100).saturating_sub(1)..=cycle * 100 + 1 {
            if frame > 0 {
                let step = (run(start, frame + 1) - run(start, frame)).abs();
                assert!(step <= 2.0 * 0.01 + 1e-12, "frame {frame}: {step}");
            }
        }
    }
    assert_eq!(
        LfoWave::SmoothRandom { seed: 5 }.start().get(),
        random_of_cycle(-1, 5)
    );
    assert_eq!(
        LfoWave::SampleAndHold { seed: 5 }.start().get(),
        random_of_cycle(0, 5)
    );
}

/// The same seed is the same sequence, another seed another; and the wave is a function of the
/// clock: a chunk and single frames, a copy, a located position and a restart read the same.
#[test]
fn a_random_wave_is_a_function_of_the_clock() {
    for wave in [
        LfoWave::SampleAndHold { seed: 3 },
        LfoWave::SmoothRandom { seed: 3 },
    ] {
        let start = lfo(wave).with_delay(Seconds::new(237.0 / RATE));
        for total in [1, 237, 238, 1000, 4_801] {
            let mut ones = start;
            (0..total).for_each(|_| ones.advance(frames(1)));
            assert_eq!(run(start, total), ones.value().get(), "{wave:?} {total}");
        }
        let mut located = lfo(wave);
        located.locate(37.25);
        let mut played = lfo(wave);
        played.advance(frames(3_725));
        // The two phases differ by the rounding of 3725 steps of 0.01, a few quanta of `2^-64`.
        assert!(
            (located.value().get() - played.value().get()).abs() < 1e-12,
            "{wave:?}"
        );
        let mut again = played;
        again.restart();
        again.advance(frames(3_725));
        assert_eq!(again.value(), played.value(), "{wave:?}");
    }
    let (a, b) = (
        run(sample_and_hold(1), 1_000),
        run(sample_and_hold(2), 1_000),
    );
    assert_ne!(a, b);
}

/// The first cycle begins when the delay ends: at 100 frames a cycle and a delay of 250 frames the
/// value is the start value (cycle 0's) until frame 250, cycle 0's through frame 350 and cycle 1's
/// after it, whatever phase the clock was at when the delay ended.
#[test]
fn the_cycles_are_counted_from_the_end_of_the_delay() {
    let start = sample_and_hold(8).with_delay(Seconds::new(250.0 / RATE));
    let h = |n: i64| random_of_cycle(n, 8);
    assert_eq!(run(start, 0), h(0));
    assert_eq!(run(start, 249), h(0));
    for frame in [255, 300, 345] {
        assert!((run(start, frame) - h(0)).abs() < 1e-15, "frame {frame}");
    }
    for frame in [355, 400, 445] {
        assert!((run(start, frame) - h(1)).abs() < 1e-15, "frame {frame}");
    }
    for frame in [455, 700] {
        assert!(
            (run(start, frame) - h(2 + (frame as i64 - 450) / 100)).abs() < 1e-15,
            "frame {frame}"
        );
    }
}

/// A clock that runs backward counts negative cycles: 50 frames back at 100 frames a cycle is half
/// a cycle before the start, in cycle -1.
#[test]
fn a_backward_clock_reads_the_negative_cycles() {
    let backward = Lfo::new(
        LfoWave::SampleAndHold { seed: 4 },
        Hz::new(-480.0),
        SampleRate::new(RATE).unwrap(),
    );
    assert!((run(backward, 50) - random_of_cycle(-1, 4)).abs() < 1e-15);
    assert!((run(backward, 150) - random_of_cycle(-2, 4)).abs() < 1e-15);
}

/// A fade-in and a rate that is not finite act on the random waves as on the others.
#[test]
fn the_fade_in_and_a_stopped_clock_apply_to_random_waves() {
    let faded = sample_and_hold(6).with_fade_in(Seconds::new(200.0 / RATE));
    let want = random_of_cycle(0, 6) * 20.0 / 200.0;
    assert!((run(faded, 20) - want).abs() < 1e-15);
    let mut stopped = Lfo::new(
        LfoWave::SmoothRandom { seed: 6 },
        Hz::new(f64::NAN),
        SampleRate::new(RATE).unwrap(),
    );
    stopped.advance(frames(1_000));
    assert_eq!(stopped.value(), LfoWave::SmoothRandom { seed: 6 }.start());
}

/// A jump that falls between two frames corrects both: with the first cycle beginning half a frame
/// after frame 0, the jump to cycle `k` is at frame `100 k + 0.5`, so frame `100 k` is half a
/// frame before it, `blep(-1/2) = 1/8` of the way across, and frame `100 k + 1` half a frame after,
/// `1/8` short of the new value.
#[test]
fn a_jump_between_two_frames_corrects_both_sides() {
    let start = sample_and_hold(13).with_delay(Seconds::new(0.5 / RATE));
    let h = |n: i64| random_of_cycle(n, 13);
    for k in 1..30i64 {
        let jump = h(k) - h(k - 1);
        let before = run(start, (k * 100) as usize);
        let after = run(start, (k * 100 + 1) as usize);
        assert!(
            (before - (h(k - 1) + jump / 8.0)).abs() < 1e-12,
            "before {k}: {before}"
        );
        assert!(
            (after - (h(k) - jump / 8.0)).abs() < 1e-12,
            "after {k}: {after}"
        );
    }
}

/// A delay that ends in a later cycle of the running clock than it began in, with a carry in the
/// phase: the clock is 70 frames in (phase 0.7) with a delay of 130 frames, so it ends 60 frames on at
/// phase 1.3 of the clock, and the first cycle runs from there: frames 131 to 229 read cycle 0.
#[test]
fn a_delay_that_ends_past_a_wrap_of_the_clock_counts_from_its_end() {
    let mut start = sample_and_hold(14);
    start.advance(frames(70));
    let start = start.with_delay(Seconds::new(130.0 / RATE));
    let h = |n: i64| random_of_cycle(n, 14);
    for (frame, cycle) in [(135, 0), (180, 0), (225, 0), (235, 1), (335, 2), (500, 3)] {
        let got = run(start, frame - 70);
        assert!(
            (got - h(cycle)).abs() < 1e-12,
            "frame {frame}: {got} against cycle {cycle}"
        );
    }
}

/// 1 Hz at 64 Hz: 64 frames a cycle and a step of exactly `2^-6`, so a frame count is an exact
/// phase.
fn cycle_of_64(wave: LfoWave) -> Lfo {
    Lfo::new(wave, Hz::new(1.0), SampleRate::new(64.0).unwrap())
}

/// The LFO at `frames` frames, fractions included, from its start.
fn at(mut lfo: Lfo, frames: f64) -> Lfo {
    lfo.locate(frames / 64.0);
    lfo
}

/// A pulse of 12.5, 25, 50 and 75 % of 64 frames is 1 for 8, 16, 32 and 48 frames: 1 inside its
/// width, -1 outside, and halfway across each jump on the frame of it (PolyBLEP).
#[test]
fn a_pulse_is_high_for_exactly_its_part_of_the_cycle() {
    for (width, high) in [
        (PulseWidth::EIGHTH, 8),
        (PulseWidth::QUARTER, 16),
        (PulseWidth::HALF, 32),
        (PulseWidth::THREE_QUARTERS, 48),
    ] {
        let mut lfo = cycle_of_64(LfoWave::Pulse { width });
        for n in 0..192 {
            let frame = n % 64;
            let want = if frame == 0 || frame == high {
                0.0
            } else if frame < high {
                1.0
            } else {
                -1.0
            };
            assert_eq!(lfo.value().get(), want, "{high} of 64, frame {n}");
            lfo.advance(frames(1));
        }
        // Half a frame either side of the falling jump of -2 the PolyBLEP step is `(1/2)^2 / 2` of
        // it.
        let lfo = cycle_of_64(LfoWave::Pulse { width });
        let edge = f64::from(high);
        assert_eq!(at(lfo, edge - 0.5).value().get(), 0.75);
        assert_eq!(at(lfo, edge + 0.5).value().get(), -0.75);
    }
}

/// Sample and hold twice a cycle takes a new value at frames 0 and 32 of 64, and they are the
/// values sample and hold takes cycle by cycle under the same seed.
#[test]
fn sample_and_hold_twice_changes_at_the_start_and_the_middle_of_a_cycle() {
    let once = LfoWave::SampleAndHold { seed: 7 };
    let values: Vec<f64> = (0..6)
        .map(|n| once.value_in_cycle(n, RunningPhase::ZERO).get())
        .collect();
    assert!(values.windows(2).all(|w| w[0] != w[1]), "{values:?}");
    let mut lfo = cycle_of_64(LfoWave::SampleAndHoldTwice { seed: 7 });
    for n in 0..192_usize {
        let half = n / 32;
        if n % 32 != 0 {
            assert_eq!(lfo.value().get(), values[half], "frame {n}");
        } else if n > 0 {
            let midway = (values[half - 1] + values[half]) / 2.0;
            assert!((lfo.value().get() - midway).abs() < 1e-15, "frame {n}");
        }
        lfo.advance(frames(1));
    }
}

/// With two cycles a saw ramps twice and then gives 0: halfway from its last value, 1, on the
/// frame of the stop, and the clock runs on. The count starts at the end of the delay.
#[test]
fn a_count_of_cycles_stops_the_output_after_exactly_that_many() {
    let two = cycle_of_64(LfoWave::Sawtooth).with_cycles(NonZeroU32::new(2).unwrap());
    let delayed = two.with_delay(Seconds::new(10.0 / 64.0));
    for (mut lfo, delay) in [(two, 0), (delayed, 10)] {
        lfo.advance(frames(delay));
        for n in 0..300 {
            let got = lfo.value().get();
            match n {
                0 | 64 => assert!(got.abs() < 1e-15, "frame {n}: {got}"),
                128 => assert!((got - 0.5).abs() < 1e-15, "frame {n}: {got}"),
                n if n < 128 => {
                    assert_eq!(got, 2.0 * f64::from(n % 64) / 64.0 - 1.0, "frame {n}");
                }
                _ => assert_eq!(got, 0.0, "frame {n}"),
            }
            lfo.advance(frames(1));
        }
        assert_eq!(lfo.cycles(), (300 + delay) as f64 / 64.0);
    }
    // Half a frame before the stop: the saw's `63.5 / 32 - 1`, less `(1/2)^2 / 2` of the jump.
    assert!((at(two, 127.5).value().get() - (63.5 / 32.0 - 1.0 - 0.125)).abs() < 1e-15);
    assert!((at(two, 128.5).value().get() - 0.125).abs() < 1e-15);
}

/// A phase that runs backwards stops after the same count.
#[test]
fn a_count_of_cycles_stops_a_phase_that_runs_backwards() {
    let mut lfo = Lfo::new(
        LfoWave::Triangle,
        Hz::new(-1.0),
        SampleRate::new(64.0).unwrap(),
    )
    .with_cycles(NonZeroU32::MIN);
    lfo.advance(frames(48));
    assert_eq!(lfo.value().get(), 1.0);
    lfo.advance(frames(32));
    assert_eq!(lfo.value().get(), 0.0);
}

/// Four levels over 64 frames are 16 frames each, halfway across each jump on its frame, the
/// jump from the last level back to the first included.
#[test]
fn a_step_sequence_holds_each_level_for_its_share_of_the_cycle() {
    let levels = [0.5, -1.0, 0.25, 1.0].map(Bipolar::clamped);
    let mut lfo = cycle_of_64(LfoWave::Sine);
    for n in 0..192_usize {
        let (step, into) = (n / 16 % 4, n % 16);
        let want = if into == 0 {
            (levels[(step + 3) % 4].get() + levels[step].get()) / 2.0
        } else {
            levels[step].get()
        };
        assert_eq!(lfo.stepped(&levels).get(), want, "frame {n}");
        lfo.advance(frames(1));
    }
    let lfo = cycle_of_64(LfoWave::Sine);
    // The jump from 0.5 to -1 is -1.5: an eighth of it either side of the edge at frame 16.
    assert_eq!(at(lfo, 15.5).stepped(&levels).get(), 0.5 - 1.5 * 0.125);
    assert_eq!(at(lfo, 16.5).stepped(&levels).get(), -1.0 + 1.5 * 0.125);
    assert_eq!(lfo.stepped(&[]).get(), 0.0);
    let delayed = lfo.with_delay(Seconds::new(1.0));
    assert_eq!(delayed.stepped(&levels).get(), 0.5);
}

/// A sum of a triangle at the rate and a sine at four times it, each scaled and offset, is that
/// sum of the closed forms at every frame, and after a million cycles too.
#[test]
fn sub_waves_are_summed_at_their_ratios_offsets_and_scales() {
    let waves = [
        SubWave {
            offset: 0.25,
            scale: 0.5,
            ..SubWave::new(LfoWave::Triangle)
        },
        SubWave {
            ratio: FrequencyRatio::new(4.0).unwrap(),
            offset: -0.125,
            scale: 1.5,
            ..SubWave::new(LfoWave::Sine)
        },
    ];
    let want = |frame: usize| {
        let p = (frame % 64) as f64 / 64.0;
        let triangle = if p < 0.25 {
            4.0 * p
        } else if p < 0.75 {
            2.0 - 4.0 * p
        } else {
            4.0 * p - 4.0
        };
        let sine = (core::f64::consts::TAU * 4.0 * p).sin();
        0.25 + 0.5 * triangle - 0.125 + 1.5 * sine
    };
    let mut lfo = cycle_of_64(LfoWave::Square);
    for n in 0..128 {
        assert!((lfo.mix(&waves) - want(n)).abs() < 1e-12, "frame {n}");
        lfo.advance(frames(1));
    }
    lfo.advance(frames(64_000_000 + 5));
    assert!((lfo.mix(&waves) - want(5)).abs() < 1e-12);
    assert_eq!(lfo.mix(&[]), 0.0);
}

/// A ratio that is not whole keeps its own cycles: a sample and hold at 1.5 times the rate
/// changes every `64 / 1.5` frames, and a square at twice the rate jumps every 16 frames,
/// band-limited over its own step: a quarter frame before a jump of -2 is `1 - (3/4)^2` there. The count is of the LFO's cycles, and the delay gives the sum of the start values.
#[test]
fn sub_waves_count_their_own_cycles_under_the_lfos_clock() {
    let values = LfoWave::SampleAndHold { seed: 3 };
    let slow = [SubWave {
        ratio: FrequencyRatio::new(1.5).unwrap(),
        ..SubWave::new(values)
    }];
    let lfo = cycle_of_64(LfoWave::Sine);
    // Positions 0.5, 1.5 and 2.5 of the wave's own cycles.
    for (frame, cycle) in [(64.0 / 3.0, 0), (64.0, 1), (320.0 / 3.0, 2)] {
        let want = values.value_in_cycle(cycle, RunningPhase::ZERO).get();
        assert_eq!(at(lfo, frame).mix(&slow), want, "{frame}");
    }
    let square = [SubWave {
        ratio: FrequencyRatio::OCTAVE,
        ..SubWave::new(LfoWave::Square)
    }];
    for (frame, want) in [(15.0, 1.0), (16.0, 0.0), (17.0, -1.0), (15.75, 0.4375)] {
        assert_eq!(at(lfo, frame).mix(&square), want, "{frame}");
    }
    let one = lfo.with_cycles(NonZeroU32::MIN);
    assert_eq!(at(one, 65.0).mix(&square), 0.0);
    let delayed = lfo.with_delay(Seconds::new(1.0));
    let both = [slow[0], square[0]];
    let start = values.start().get() + 1.0;
    assert_eq!(delayed.mix(&both), start);
}
