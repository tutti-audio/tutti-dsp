use tutti_dsp_delay_line::{DelayTime, LagrangeOrder};
use tutti_units::Phase;

use super::*;
use tutti_dsp_fixtures::{
    assert_tail_covers, channel, dtft_magnitude, impulse, noise, render, tail_stimuli,
};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::{Cents, Db, Feedback, Hz, Seconds};

const RATE: SampleRate = SampleRate::HZ_48000;

fn longest(seconds: f64) -> DelayTime {
    DelayTime::new(Seconds::new(seconds)).unwrap()
}

fn quarter() -> Phase {
    Phase::new(0.25).unwrap()
}

/// A modulated delay in `f64`, whose figures are PASP's up to the position's quantum.
fn build(width: ChannelCount, longest_s: f64, spread: Phase, sweep: &Sweep) -> ModulatedDelay<f64> {
    build_reading(width, longest_s, spread, InterpolationMode::Linear, sweep)
}

fn build_reading(
    width: ChannelCount,
    longest_s: f64,
    spread: Phase,
    mode: InterpolationMode,
    sweep: &Sweep,
) -> ModulatedDelay<f64> {
    ModulatedDelay::new(
        &ModulatedDelayLayout::new(width, RATE, longest(longest_s), Samples::new(240))
            .with_spread(spread)
            .with_interpolation(mode),
        sweep,
    )
}

fn run(delay: &mut ModulatedDelay<f64>, input: &[f64], cut: usize) -> Vec<f64> {
    render(delay.width(), delay.width(), input, cut, |_, block| {
        delay.process(block).unwrap()
    })
}

/// A ramp `x[n] = n` of `frames` frames on each of `width` channels, planar.
fn ramp(width: usize, frames: usize) -> Vec<f64> {
    (0..width)
        .flat_map(|_| (0..frames).map(|n| n as f64))
        .collect()
}

fn sweep(centre: f64, depth: f64, rate: f64, feedback: f64) -> Sweep {
    Sweep {
        centre: Seconds::new(centre),
        depth: Seconds::new(depth),
        rate: Hz::new(rate),
        feedback: Feedback::new(feedback).unwrap(),
    }
}

/// The delay of channel `c` at frame `n` that PASP's law gives: `centre + depth sin(2 pi (rate
/// n / fs + c spread))`, in frames, clamped between none and the line.
fn law(sweep: &Sweep, spread: f64, capacity: f64, c: usize, n: usize) -> f64 {
    let (centre, depth) = (
        sweep.centre.get() * RATE.get(),
        sweep.depth.get() * RATE.get(),
    );
    let phase = sweep.rate.get() * n as f64 / RATE.get() + c as f64 * spread;
    (centre + depth * (core::f64::consts::TAU * phase).sin()).clamp(0.0, capacity)
}

/// A ramp through a linear or cubic read comes out as `n - delay`: both reproduce a line, so the
/// output is the delay law itself, read off the signal, at every frame, on every channel.
#[test]
fn the_delay_follows_the_sine_of_each_channel() {
    let s = sweep(0.002, 0.001, 7.0, 0.0);
    let frames = 6_000;
    for mode in [InterpolationMode::Linear, InterpolationMode::CubicHermite] {
        let mut delay = build_reading(ChannelCount::STEREO, 0.01, quarter(), mode, &s);
        let capacity = delay.capacity().get() as f64;
        let y = run(&mut delay, &ramp(2, frames), 512);
        for c in 0..2 {
            for (n, &y) in channel(&y, ChannelCount::STEREO, c)
                .iter()
                .enumerate()
                .skip(480)
            {
                let d = n as f64 - y;
                let want = law(&s, 0.25, capacity, c, n);
                // The position is kept to a resolution of 2^-32 of a frame.
                assert!(
                    (d - want).abs() < 1e-8,
                    "{mode:?} channel {c} frame {n}: {d} against {want}"
                );
            }
        }
    }
}

/// The two channels of a stereo effect are a quarter cycle apart: channel 1's delay at frame `n` is
/// channel 0's a quarter of a period of the LFO later.
#[test]
fn the_channels_are_a_spread_apart() {
    let s = sweep(0.003, 0.002, 12.0, 0.0);
    let mut delay = build(ChannelCount::STEREO, 0.02, quarter(), &s);
    let y = run(&mut delay, &ramp(2, 8_000), 100);
    let d = |c: usize, n: usize| n as f64 - channel(&y, ChannelCount::STEREO, c)[n];
    // A quarter period of 12 Hz at 48 kHz is 1000 frames.
    for n in 1_500..4_000 {
        assert!((d(1, n) - d(0, n + 1_000)).abs() < 1e-8);
    }
}

/// Any cut of the stream into blocks renders the same bits, with the depth and the feedback in
/// flight from the first frame.
#[test]
fn any_cut_of_the_blocks_renders_the_same_bits() {
    let input = tutti_dsp_fixtures::planar(2, 3_000);
    let from = sweep(0.004, 0.0005, 3.0, 0.2);
    let to = sweep(0.006, 0.003, 9.0, 0.8);
    let mut renders = Vec::new();
    for cut in [1, 7, 64, 1_000, 3_000] {
        let mut delay = build(ChannelCount::STEREO, 0.02, quarter(), &from);
        delay.retarget(&to);
        renders.push(run(&mut delay, &input, cut));
    }
    for (i, other) in renders.iter().enumerate().skip(1) {
        let same = renders[0]
            .iter()
            .zip(other)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "cut {i} differs from cut 0");
    }
}

/// A vibrato of zero swing, and one of zero rate, is a plain delay of the centre: the input comes
/// out 48 frames late (1 ms at 48 kHz), bit for bit, and the pitch does not bend.
#[test]
fn a_vibrato_of_zero_swing_or_rate_is_a_plain_delay() {
    let x = noise(2_000, 7);
    for (swing, hz) in [(0.0, 5.0), (50.0, 0.0), (0.0, 0.0)] {
        for s in [
            Sweep::vibrato(Seconds::new(0.001), Cents::new(swing), Hz::new(hz)).unwrap(),
            Sweep::vibrato_clamped(Seconds::new(0.001), Cents::new(swing), Hz::new(hz)),
        ] {
            let mut delay = build(ChannelCount::MONO, 0.01, Phase::START, &s);
            let y = run(&mut delay, &x, 256);
            assert!(
                y[..48].iter().all(|&v| v == 0.0),
                "{swing} cents at {hz} Hz"
            );
            assert_eq!(&y[48..], &x[..x.len() - 48], "{swing} cents at {hz} Hz");
        }
    }
}

/// The instantaneous pitch of a vibrato is `1 - d(delay)/dt` times the input's (the Doppler
/// relation), for a sine delay. The pitch is read off the output of a tone by the one-coefficient
/// estimator of a sinusoid, `cos w = sum y[n] (y[n-1] + y[n+1]) / (2 sum y[n]^2)` over a window of
/// five cycles, and compared at the window's centre with the derivative of the sine, in closed
/// form.
#[test]
fn a_vibrato_bends_the_pitch_by_one_minus_the_slope_of_the_delay() {
    let (swing, hz) = (200.0, 4.0);
    let s = Sweep::vibrato(Seconds::new(0.006), Cents::new(swing), Hz::new(hz)).unwrap();
    let mut delay = build_reading(
        ChannelCount::MONO,
        0.02,
        Phase::START,
        InterpolationMode::CubicHermite,
        &s,
    );
    let tone = 1_000.0;
    let w0 = core::f64::consts::TAU * tone / RATE.get();
    let frames = 24_000;
    let x: Vec<f64> = (0..frames).map(|n| (w0 * n as f64).sin()).collect();
    let y = run(&mut delay, &x, 256);

    let window = 240;
    let depth = s.depth.get() * RATE.get();
    let slope = |n: f64| {
        depth * core::f64::consts::TAU * hz / RATE.get()
            * (core::f64::consts::TAU * hz * n / RATE.get()).cos()
    };
    let mut worst = 0.0f64;
    let mut peak = 0.0f64;
    for centre in (1_000..frames - 1_000).step_by(97) {
        let span = &y[centre - window / 2..centre + window / 2];
        let num: f64 = (1..span.len() - 1)
            .map(|i| span[i] * (span[i - 1] + span[i + 1]))
            .sum();
        let den: f64 = (1..span.len() - 1).map(|i| span[i] * span[i]).sum();
        let ratio = (num / (2.0 * den)).acos() / w0;
        worst = worst.max((ratio - (1.0 - slope(centre as f64))).abs());
        peak = peak.max(ratio);
    }
    // The pitch swings by +-12%: the estimate follows its slope to under a hundredth of that.
    assert!(
        worst < 1e-3,
        "the pitch is off the Doppler relation by {worst}"
    );
    // The peak rise is the swing the sweep was asked for.
    let rise = Cents::new(swing).to_pitch_ratio();
    assert!((peak - rise).abs() < 1e-3, "peak {peak} against {rise}");
}

/// With a frozen delay of `tau` frames the sum of the direct and the wet signal is the comb
/// `1 + z^-tau`: its notches are at `(2k + 1) fs / (2 tau)` and its peaks, 2, at `k fs / tau`.
#[test]
fn a_flanger_notches_are_the_odd_multiples_of_half_the_delay_frequency() {
    let tau = 48usize;
    let still = Sweep {
        depth: Seconds::ZERO,
        feedback: Feedback::NEUTRAL,
        ..Sweep::FLANGER
    };
    let still = Sweep {
        centre: Seconds::new(tau as f64 / RATE.get()),
        ..still
    };
    let mut delay = build(ChannelCount::MONO, 0.01, Phase::START, &still);
    let frames = 4 * tau;
    let wet = run(&mut delay, &impulse::<f64>(frames), 100);
    let mut sum = wet.clone();
    sum[0] += 1.0;
    let w = |f: f64| core::f64::consts::TAU * f / RATE.get();
    for k in 0..8 {
        let notch = (2 * k + 1) as f64 * RATE.get() / (2.0 * tau as f64);
        assert!(
            dtft_magnitude(&sum, w(notch)) < 1e-9,
            "no notch at {notch} Hz"
        );
        let peak = k as f64 * RATE.get() / tau as f64;
        assert!(
            (dtft_magnitude(&sum, w(peak)) - 2.0).abs() < 1e-9,
            "no peak at {peak} Hz"
        );
    }
}

/// With feedback `g` the wet signal alone is the feedback comb `z^-tau / (1 - g z^-tau)`: its gain is
/// `1 / (1 - g)` at `k fs / tau` and `1 / (1 + g)` at `(2k + 1) fs / (2 tau)`.
#[test]
fn a_flanger_with_feedback_is_a_feedback_comb() {
    let (tau, g) = (48usize, 0.5);
    let s = sweep(tau as f64 / RATE.get(), 0.0, 0.5, g);
    let mut delay = build(ChannelCount::MONO, 0.01, Phase::START, &s);
    let wet = run(&mut delay, &impulse::<f64>(60 * tau), 100);
    let w = |f: f64| core::f64::consts::TAU * f / RATE.get();
    for k in 0..6 {
        let peak = k as f64 * RATE.get() / tau as f64;
        assert!((dtft_magnitude(&wet, w(peak)) - 1.0 / (1.0 - g)).abs() < 1e-9);
        let trough = (2 * k + 1) as f64 * RATE.get() / (2.0 * tau as f64);
        assert!((dtft_magnitude(&wet, w(trough)) - 1.0 / (1.0 + g)).abs() < 1e-9);
    }
}

/// The first echo of a feedback loop is at the delay and each next one a delay later, at `g^k`.
#[test]
fn the_loop_period_is_the_delay() {
    let s = sweep(100.0 / RATE.get(), 0.0, 1.0, 0.5);
    let mut delay = build(ChannelCount::MONO, 0.01, Phase::START, &s);
    let y = run(&mut delay, &impulse::<f64>(500), 64);
    for (n, &y) in y.iter().enumerate() {
        let want = match n {
            100 => 1.0,
            200 => 0.5,
            300 => 0.25,
            400 => 0.125,
            _ => 0.0,
        };
        assert!((y - want).abs() < 1e-12, "frame {n}");
    }
}

/// A sweep that reaches past the line reads the line's length and no further, and a centre
/// retargeted far past it is clamped to it: the delay read off a ramp never exceeds the capacity or
/// goes below none.
#[test]
fn the_delay_never_reads_past_the_capacity() {
    let s = sweep(0.008, 0.005, 3.0, 0.0);
    let mut delay = build(ChannelCount::MONO, 0.01, Phase::START, &s);
    let capacity = delay.capacity().get() as f64;
    assert_eq!(capacity, 480.0);
    let y = run(&mut delay, &ramp(1, 30_000), 333);
    let mut clamped = 0;
    for (n, &y) in y.iter().enumerate().skip(480) {
        let d = n as f64 - y;
        assert!(
            (-1e-8..=capacity + 1e-8).contains(&d),
            "frame {n}: delay {d}"
        );
        assert!((d - law(&s, 0.0, capacity, 0, n)).abs() < 1e-8);
        clamped += usize::from(d > capacity - 1e-6);
    }
    assert!(
        clamped > 100,
        "the sweep never reached the end of the line ({clamped})"
    );

    delay.retarget(&sweep(1.0, 1.0, 3.0, 0.0));
    let y = run(&mut delay, &ramp(1, 30_000), 333);
    for (n, &y) in y.iter().enumerate().skip(480) {
        let d = n as f64 - y;
        assert!(d <= capacity + 1e-8, "frame {n}: delay {d}");
    }
}

/// A centre that is retargeted moves at no more than `DELAY_SLEW` frames of delay per frame and lands
/// on its target.
#[test]
fn a_retargeted_centre_moves_at_the_slew_and_lands() {
    let mut delay = build(
        ChannelCount::MONO,
        0.02,
        Phase::START,
        &sweep(0.002, 0.0, 1.0, 0.0),
    );
    delay.retarget(&sweep(0.006, 0.0, 1.0, 0.0));
    let y = run(&mut delay, &ramp(1, 4_000), 500);
    let d: Vec<f64> = y.iter().enumerate().map(|(n, y)| n as f64 - y).collect();
    for (n, pair) in d.windows(2).enumerate().skip(400) {
        assert!((pair[1] - pair[0]).abs() <= DELAY_SLEW + 1e-8, "frame {n}");
    }
    // 96 to 288 frames at 1/8 a frame is 1 536 steps, and frame `n` is step `n + 1` of them.
    for (n, &d) in d.iter().enumerate().take(1_535).skip(300) {
        assert!(
            (d - (96.0 + DELAY_SLEW * (n + 1) as f64)).abs() < 1e-8,
            "frame {n}"
        );
    }
    assert!((d[1_600] - 288.0).abs() < 1e-8);
    assert!((d[3_999] - 288.0).abs() < 1e-8);
}

/// A feedback that is retargeted arrives in the steps the effect was built with, and then the steady
/// gain of a constant is `1 / (1 - g)`.
#[test]
fn the_feedback_ramps_and_lands() {
    let mut delay = build(
        ChannelCount::MONO,
        0.01,
        Phase::START,
        &sweep(0.001, 0.0, 1.0, 0.0),
    );
    delay.retarget(&sweep(0.001, 0.0, 1.0, 0.5));
    let y = run(&mut delay, &vec![1.0; 2_000], 64);
    assert!((y[1_999] - 2.0).abs() < 1e-9);
    // Before the first echo returns the output is silence or the first copy: no recirculation yet.
    assert_eq!(y[47], 0.0);
    assert_eq!(y[48], 1.0);
}

#[test]
fn a_block_of_another_width_is_refused() {
    let mut delay = build(ChannelCount::STEREO, 0.01, quarter(), &Sweep::DEFAULT);
    let input = [0.0f64; 8];
    let mut output = [0.0f64; 8];
    let mut block = Block::new(
        tutti_buffers::Planes::new(&input, ChannelCount::MONO).unwrap(),
        tutti_buffers::PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    assert!(delay.process(&mut block).is_err());
}

/// A control that is not finite is not taken: the delay keeps what it had.
#[test]
fn a_control_that_is_not_finite_is_not_taken() {
    let s = sweep(0.002, 0.001, 5.0, 0.0);
    let bad = Sweep {
        centre: Seconds::new(f64::NAN),
        depth: Seconds::new(f64::INFINITY),
        rate: Hz::new(f64::NAN),
        feedback: Feedback::NEUTRAL,
    };
    let (mut a, mut b) = (
        build(ChannelCount::MONO, 0.01, Phase::START, &s),
        build(ChannelCount::MONO, 0.01, Phase::START, &s),
    );
    b.retarget(&bad);
    let x = ramp(1, 2_000);
    assert_eq!(run(&mut a, &x, 100), run(&mut b, &x, 100));
}

/// A NaN or an infinity in the input drops the channel's echoes with it after the block: the next
/// block of silence is silent, where without the reset a feedback loop would carry it for ever.
#[test]
fn a_non_finite_input_does_not_latch() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for feedback in [0.0, 0.6] {
            let s = sweep(0.003, 0.001, 4.0, feedback);
            let mut delay = build(ChannelCount::STEREO, 0.01, quarter(), &s);
            let mut poisoned = vec![0.25f64; 2 * 400];
            poisoned[100] = bad;
            let first = run(&mut delay, &poisoned, 400);
            assert!(
                first[..400].iter().any(|y| !y.is_finite()),
                "the block that wrote it is passed on"
            );
            assert!(
                first[400..].iter().all(|y| y.is_finite()),
                "channel 1 never saw it"
            );
            let after = run(&mut delay, &vec![0.0; 2 * 2_000], 400);
            // Channel 1 was clean: its echoes are its own, and only channel 0 is dropped.
            let after = channel(&after, ChannelCount::STEREO, 0);
            let at = after.iter().position(|y| y.to_bits() != 0);
            assert!(
                at.is_none(),
                "{bad} with feedback {feedback} latched at {at:?}: {:?}",
                at.map(|i| after[i])
            );
        }
    }
}

/// The floors the tails are measured at: the usual -60 dB and the -120 dB of a node's idle floor.
const FLOORS: [Db; 2] = [TAIL_FLOOR, Db::new(-120.0)];

/// The tail covers the ring-out: past it, every frame is under the floor of what the render carried,
/// for each read, with and without feedback, with the sweep's own movement and with a depth in flight.
#[test]
fn the_tail_covers_the_ring_out() {
    let settings = [
        sweep(0.002, 0.001, 0.5, 0.0),
        sweep(0.001, 0.0009, 0.5, 0.7),
        sweep(0.010, 0.005, 1.0, 0.9),
        sweep(0.004, 0.003, 30.0, 0.99),
    ];
    for (floor, mode) in FLOORS.into_iter().flat_map(|f| {
        [
            (f, InterpolationMode::Linear),
            (f, InterpolationMode::CubicHermite),
        ]
    }) {
        for s in &settings {
            let mut delay = ModulatedDelay::<f32>::new(
                &ModulatedDelayLayout::new(
                    ChannelCount::STEREO,
                    RATE,
                    longest(0.02),
                    Samples::new(240),
                )
                .with_spread(quarter())
                .with_interpolation(mode),
                s,
            );
            if mode == InterpolationMode::CubicHermite && s.feedback.get() >= 0.8 {
                // A moving cubic read may keep 5/4 of the peak a pass: no figure is proven.
                assert_eq!(delay.tail(floor), Tail::Unknown, "{floor:?} {s:?}");
                continue;
            }
            let Tail::Finite(tail) = delay.tail(floor) else {
                panic!("a sweep rings for ever")
            };
            for (name, input) in tail_stimuli(2_000) {
                delay.reset();
                let frames = input.len() + tail.get() + 4_000;
                let planar: Vec<f32> = (0..2)
                    .flat_map(|_| {
                        input
                            .iter()
                            .copied()
                            .chain(core::iter::repeat_n(0.0, frames - input.len()))
                    })
                    .collect();
                let y = render(
                    ChannelCount::STEREO,
                    ChannelCount::STEREO,
                    &planar,
                    512,
                    |_, b| delay.process(b).unwrap(),
                );
                for c in 0..2 {
                    assert_tail_covers(
                        &format!("{mode:?} {floor:?} {name} {s:?}"),
                        &input,
                        tail.get(),
                        floor,
                        &[channel(&y, ChannelCount::STEREO, c)],
                    );
                }
            }
        }
    }
}

/// A depth and a feedback in flight: the tail is the larger of where each is and where it goes, so
/// it is the target's before the ramp has moved and the old value's after a retarget down, and it
/// covers the ring-out of an input that starts just after the retarget, while the depth is still on
/// its way (it moves at `DELAY_SLEW` frames of delay per frame at most).
#[test]
fn the_tail_covers_the_ring_out_with_the_depth_in_flight() {
    let (small, large) = (
        sweep(0.004, 0.0001, 3.0, 0.2),
        sweep(0.004, 0.006, 3.0, 0.8),
    );
    let tail_of = |d: &ModulatedDelay<f64>| match d.tail(TAIL_FLOOR) {
        Tail::Finite(t) => t.get(),
        other => panic!("{other:?}"),
    };
    let tail_after_ramp = |s: &Sweep| tail_of(&build(ChannelCount::MONO, 0.02, Phase::START, s));
    let (short, long) = (tail_after_ramp(&small), tail_after_ramp(&large));
    assert!(short < long);
    // Up: the target's figure at once.
    let mut up = build(ChannelCount::STEREO, 0.02, quarter(), &small);
    up.retarget(&large);
    assert_eq!(tail_of(&up), long);
    // Down: the figure of where it was, until it has arrived.
    let mut down = build(ChannelCount::STEREO, 0.02, quarter(), &large);
    down.retarget(&small);
    assert_eq!(tail_of(&down), long);
    // The input starts at once, with the depth and the feedback far from the target.
    for floor in FLOORS {
        for (name, input) in tail_stimuli(2_000) {
            let mut delay = ModulatedDelay::<f32>::new(
                &ModulatedDelayLayout::new(
                    ChannelCount::STEREO,
                    RATE,
                    longest(0.02),
                    Samples::new(240),
                )
                .with_spread(quarter()),
                &small,
            );
            delay.retarget(&large);
            let Tail::Finite(tail) = delay.tail(floor) else {
                panic!("a finite tail")
            };
            let frames = input.len() + tail.get() + 4_000;
            let planar: Vec<f32> = (0..2)
                .flat_map(|_| {
                    input
                        .iter()
                        .copied()
                        .chain(core::iter::repeat_n(0.0, frames - input.len()))
                })
                .collect();
            let y = render(
                ChannelCount::STEREO,
                ChannelCount::STEREO,
                &planar,
                512,
                |_, b| delay.process(b).unwrap(),
            );
            for c in 0..2 {
                assert_tail_covers(
                    &format!("in flight, {floor:?}, {name}"),
                    &input,
                    tail.get(),
                    floor,
                    &[channel(&y, ChannelCount::STEREO, c)],
                );
            }
        }
    }
}

/// The ceiling is the tail of the sweep that reaches the line at the greatest feedback: `(1 + trips)
/// (capacity + 3)`, which is the tail of no sweep exceeding it, and with no feedback the line and
/// three frames.
#[test]
fn the_ceiling_is_the_tail_of_the_line_at_the_greatest_feedback() {
    let line = 0.02;
    let capacity = (line * RATE.get()) as usize;
    let delay = build(
        ChannelCount::MONO,
        line,
        Phase::START,
        &sweep(0.002, 0.001, 1.0, 0.0),
    );
    assert_eq!(
        delay.tail_ceiling(Feedback::NEUTRAL, TAIL_FLOOR),
        Tail::Finite(Samples::new(capacity + 3))
    );
    // The same line with the sweep at its limit and the same feedback has that tail.
    for max in [0.0, 0.5, Feedback::MAX_STABLE.get()] {
        let ceiling = delay.tail_ceiling(Feedback::new(max).unwrap(), TAIL_FLOOR);
        let at_limit = build(
            ChannelCount::MONO,
            line,
            Phase::START,
            &sweep(line, line, 1.0, max),
        );
        assert_eq!(ceiling, at_limit.tail(TAIL_FLOOR), "feedback {max}");
        // And no sweep up to it rings longer.
        for s in [
            sweep(0.002, 0.001, 1.0, max),
            sweep(0.01, 0.009, 5.0, max / 2.0),
        ] {
            let own = build(ChannelCount::MONO, line, Phase::START, &s).tail(TAIL_FLOOR);
            assert_eq!(Tail::max(own, ceiling), ceiling, "{s:?}");
        }
    }
}

/// The tail follows where the controls are aimed: a longer delay and more feedback ring longer, and a
/// delay with no feedback rings the longest delay it reaches and a few frames.
#[test]
fn the_tail_is_the_trips_of_the_longest_delay() {
    let delay = build(
        ChannelCount::MONO,
        0.02,
        Phase::START,
        &sweep(0.002, 0.001, 1.0, 0.0),
    );
    // (1 + 0 trips) * (144 + 3).
    assert_eq!(delay.tail(TAIL_FLOOR), Tail::Finite(Samples::new(147)));
    let mut delay = delay;
    delay.retarget(&sweep(0.002, 0.001, 1.0, 0.5));
    let Tail::Finite(more) = delay.tail(TAIL_FLOOR) else {
        panic!()
    };
    assert!(more.get() > 147 * 8, "{more:?}");
    assert_eq!(delay.latency(), Latency::ZERO);
}

/// A deeper floor takes the trips of its depth: with a feedback of one half, a trip of the longest
/// delay (144 frames) and the 3 a read spreads an echo over, the echoes past the `n`th sum to
/// `0.5^n / 0.5` of an input of one sign, so -60 dB is 11 trips after the first echo and -120 dB is 21,
/// and a floor of 0 dB is the first echo alone.
#[test]
fn the_tail_is_the_trips_to_the_floor() {
    let delay = build(
        ChannelCount::MONO,
        0.02,
        Phase::START,
        &sweep(0.002, 0.001, 1.0, 0.5),
    );
    let at = |db: f64| delay.tail(Db::new(db));
    assert_eq!(at(-60.0), Tail::Finite(Samples::new(12 * 147)));
    assert_eq!(at(-120.0), Tail::Finite(Samples::new(22 * 147)));
    assert_eq!(at(0.0), Tail::Finite(Samples::new(147)));
    let ceiling = |db: f64| delay.tail_ceiling(Feedback::new(0.5).unwrap(), Db::new(db));
    assert_eq!(ceiling(-120.0), Tail::Finite(Samples::new(22 * (960 + 3))));
    assert_eq!(
        delay.tail_at(&sweep(0.002, 0.001, 1.0, 0.5), Db::new(-120.0)),
        at(-120.0)
    );
}

/// `tail_at` is the tail after taking the sweep, read without taking it: the figure of the centre,
/// the depth and the feedback it asks for, and of where the ramps are if that is longer. A value that
/// is not finite is not taken, so it asks for what the delay has.
#[test]
fn tail_at_is_the_tail_after_retarget_and_changes_nothing() {
    let (small, large) = (
        sweep(0.004, 0.0001, 3.0, 0.2),
        sweep(0.004, 0.006, 3.0, 0.8),
    );
    let tail_of = |d: &ModulatedDelay<f64>| d.tail(TAIL_FLOOR);
    for (from, to) in [(small, large), (large, small), (small, small)] {
        let mut delay = build(ChannelCount::STEREO, 0.02, quarter(), &from);
        let before = tail_of(&delay);
        let asked = delay.tail_at(&to, TAIL_FLOOR);
        assert_eq!(tail_of(&delay), before, "asking changes nothing");
        delay.retarget(&to);
        assert_eq!(tail_of(&delay), asked);
    }
    // The figure is the oracle's: no feedback is the first echo of the longest reach and 3 frames, at
    // the clamped centre and depth: (0.004 + 0.001) s at 48 kHz is 240 frames.
    let delay = build(
        ChannelCount::MONO,
        0.02,
        Phase::START,
        &sweep(0.0, 0.0, 1.0, 0.0),
    );
    assert_eq!(
        delay.tail_at(&sweep(0.004, 0.001, 1.0, 0.0), TAIL_FLOOR),
        Tail::Finite(Samples::new(240 + 3))
    );
    // A centre that is not finite is not taken.
    let fixed = build(
        ChannelCount::MONO,
        0.02,
        Phase::START,
        &sweep(0.004, 0.001, 1.0, 0.0),
    );
    let mut bad = sweep(0.0, 0.001, 1.0, 0.0);
    bad.centre = Seconds::new(f64::NAN);
    assert_eq!(fixed.tail_at(&bad, TAIL_FLOOR), fixed.tail(TAIL_FLOOR));
}

/// A stereo modulated delay whose feedback ramps over 4800 frames, so the ramp is in flight when an echo
/// returns.
fn slow(sweep: &Sweep) -> ModulatedDelay<f64> {
    ModulatedDelay::new(
        &ModulatedDelayLayout::new(
            ChannelCount::STEREO,
            RATE,
            longest(0.02),
            Samples::new(4_800),
        )
        .with_spread(quarter()),
        sweep,
    )
}

/// `advance(n)` leaves the effect where `n` frames of silence would, as far as its LFOs, its ramps and its
/// lines go: after noise that leaves the lines ringing and a sweep still in flight, `advance(n)` then
/// a block renders the same bits as `n` silent frames then the block, on both channels (whose LFOs sit
/// a quarter turn apart), for `n` before, inside and after the ramps' flight. The feedback ramps over
/// 4800 frames and the depth over 1152, long enough that the echoes (a delay of 96 frames or more
/// after the block starts) read them.
#[test]
fn advance_is_the_silent_frames_it_stands_for() {
    let from = sweep(0.002, 0.001, 7.0, 0.5);
    let to = sweep(0.004, 0.004, 11.0, 0.4);
    let heard = noise(2 * 100, 1);
    let next = noise(2 * 2_000, 2);
    for n in [0usize, 1, 97, 150, 1_000, 48_000, 1_000_003] {
        let mut skipped = slow(&from);
        skipped.jump_to_target();
        skipped.retarget(&to);
        run(&mut skipped, &heard, 100);
        skipped.advance(Samples::new(n));
        let got = run(&mut skipped, &next, 2_000);

        let mut silent = slow(&from);
        silent.jump_to_target();
        silent.retarget(&to);
        run(&mut silent, &heard, 100);
        silent.reset();
        run(&mut silent, &vec![0.0; 2 * n], 4_096);
        let want = run(&mut silent, &next, 2_000);

        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "advance({n})"
        );
        assert!(got.iter().any(|&v| v != 0.0));
    }
}

/// `advance` silences the lines even for no frames, and moves the LFOs: the same noise gives a
/// different output after a different advance.
#[test]
fn advance_silences_the_lines_and_moves_the_sweep() {
    let s = sweep(0.002, 0.001, 7.0, 0.5);
    let heard = noise(2 * 300, 3);
    let mut delay = build(ChannelCount::STEREO, 0.02, quarter(), &s);
    run(&mut delay, &heard, 100);
    delay.advance(Samples::ZERO);
    let silence = run(&mut delay, &vec![0.0; 2 * 500], 500);
    assert!(silence.iter().all(|&v| v == 0.0));

    let probe = noise(2 * 1_000, 4);
    let mut a = build(ChannelCount::STEREO, 0.02, quarter(), &s);
    let mut b = a.clone();
    a.advance(Samples::new(1_000));
    b.advance(Samples::new(2_000));
    assert_ne!(run(&mut a, &probe, 1_000), run(&mut b, &probe, 1_000));
}

/// The tail covers the worst input of peak 1 for a sweep: the input signed as the response of the
/// first frame past the tail to each frame in the `length` before it (a swept delay answers a frame by
/// where the sweep is), at 8 kHz so that the input reaches many echoes. The frame past the tail holds
/// the whole absolute sum of the echoes past it, so a feedback's `1 / (1 - g)` that a step or a burst
/// does not reach is in it.
fn assert_tail_covers_worst_input(mode: InterpolationMode, s: &Sweep, floor: Db, length: usize) {
    let layout = ModulatedDelayLayout::new(
        ChannelCount::MONO,
        SampleRate::new(8_000.0).unwrap(),
        longest(0.02),
        Samples::new(16),
    )
    .with_interpolation(mode);
    let Tail::Finite(tail) = ModulatedDelay::<f32>::new(&layout, s).tail(floor) else {
        panic!("a sweep rings for ever")
    };
    let exercised = tutti_dsp_fixtures::assert_tail_covers_probed_worst_input(
        &format!("{mode:?} {floor:?} {s:?}"),
        tail.get(),
        floor,
        length,
        |x: &[f32]| {
            let mut delay = ModulatedDelay::<f32>::new(&layout, s);
            vec![render(
                ChannelCount::MONO,
                ChannelCount::MONO,
                x,
                512,
                |_, b| delay.process(b).unwrap(),
            )]
        },
    );
    assert!(
        exercised > 0,
        "{mode:?} {s:?}: the probe at the tail is silent"
    );
}

/// A sweep at rest on its centre and one that moves a long way, at the usual floor, for the reads
/// that weigh a frame by a negative weight as well as the linear one.
#[test]
fn the_tail_covers_the_input_signed_to_ring_longest() {
    let (linear, cubic) = (InterpolationMode::Linear, InterpolationMode::CubicHermite);
    assert_tail_covers_worst_input(linear, &sweep(0.002, 0.0, 0.5, 0.7), TAIL_FLOOR, 400);
    assert_tail_covers_worst_input(linear, &sweep(0.002, 0.0018, 40.0, 0.7), TAIL_FLOOR, 600);
    // A depth of 0.0003 s keeps the feedback of the linear case, 0.7; the depth of 0.0018 s rings out to
    // exactly 0 (a word under `negligible`) before the tail at the feedbacks over 0.3, which the probe
    // reports.
    assert_tail_covers_worst_input(cubic, &sweep(0.002, 0.0003, 40.0, 0.7), TAIL_FLOOR, 600);
    assert_tail_covers_worst_input(cubic, &sweep(0.002, 0.0018, 40.0, 0.3), TAIL_FLOOR, 600);
    // A cubic delay at rest is bounded through its response at any feedback.
    assert_tail_covers_worst_input(cubic, &sweep(0.002, 0.0, 0.5, 0.95), TAIL_FLOOR, 600);
}

/// The sweeps whose mean delay is the longest they reach (the depth is a tenth of a frame): the loop
/// takes as long a trip as the figure assumes, so every echo is where the figure puts it and the sum of
/// the echoes past the tail is the whole `g^n / (1 - g)` of the input signed to add them. A figure that
/// counted the trips to the floor of one echo (`g^n`) falls short here by `1 / (1 - g)` at every
/// feedback, as the full-scale step at 48 kHz showed.
#[test]
fn the_tail_of_a_sweep_that_keeps_its_reach_covers_the_input_signed_to_ring_longest() {
    let linear = InterpolationMode::Linear;
    for (s, floor, length) in [
        (sweep(0.004, 0.000_012_5, 40.0, 0.9), TAIL_FLOOR, 1_200),
        (sweep(0.0005, 0.000_012_5, 40.0, 0.99), TAIL_FLOOR, 800),
        (sweep(0.004, 0.000_012_5, 40.0, 0.5), Db::new(-120.0), 600),
    ] {
        assert_tail_covers_worst_input(linear, &s, floor, length);
    }
}

/// The same for the reads that weigh a frame by a negative weight, at the highest feedback a moving
/// figure covers: a pass keeps up to 5/4 of the peak for a cubic read, and 381/256 for the highest
/// Lagrange order, so their `g` is under 0.8 and 0.67 (the cubic case is at 0.69 and order 7 at 0.5, the highest where the
/// probe at the tail is not silent: a higher feedback rings out to exactly 0 before it), where the figure counts the trips of
/// `k (k g)^n / (1 - k g)`. The feedbacks are low enough that the response at the figure is over
/// `negligible` (the line writes a smaller word as 0, and a silent probe proves nothing).
#[test]
fn the_tail_of_a_signed_read_that_keeps_its_reach_covers_the_input_signed_to_ring_longest() {
    let order7 = InterpolationMode::Lagrange(LagrangeOrder::MAX);
    for (mode, s, length) in [
        (
            InterpolationMode::CubicHermite,
            sweep(0.0005, 0.000_012_5, 40.0, 0.69),
            600,
        ),
        (order7, sweep(0.0005, 0.000_012_5, 40.0, 0.5), 300),
    ] {
        assert_tail_covers_worst_input(mode, &s, TAIL_FLOOR, length);
    }
}

/// A read with negative weights keeps up to 5/4 (cubic) of the peak in a pass that moves, so at a
/// feedback of 0.8 and over a moving sweep has no proven ring-out and its tail is unknown, with the depth
/// moving it or a centre on its way, and at the ceiling; the same read at rest on its centre is
/// bounded through its response at any feedback, and a linear read keeps `g` a pass moving or not.
#[test]
fn a_moving_cubic_read_at_high_feedback_has_an_unknown_tail_and_at_rest_or_linear_it_has_not() {
    let cubic = |s: &Sweep| {
        build_reading(
            ChannelCount::MONO,
            0.02,
            Phase::START,
            InterpolationMode::CubicHermite,
            s,
        )
    };
    let linear = |s: &Sweep| {
        build_reading(
            ChannelCount::MONO,
            0.02,
            Phase::START,
            InterpolationMode::Linear,
            s,
        )
    };
    for floor in FLOORS {
        // The depth moves the delay.
        assert_eq!(
            cubic(&sweep(0.004, 0.001, 1.0, 0.8)).tail(floor),
            Tail::Unknown
        );
        assert!(matches!(
            cubic(&sweep(0.004, 0.001, 1.0, 0.79)).tail(floor),
            Tail::Finite(_)
        ));
        // A centre on its way to another moves it with no depth, until it arrives.
        let mut going = cubic(&sweep(0.004, 0.0, 1.0, 0.9));
        assert!(matches!(going.tail(floor), Tail::Finite(_)));
        going.retarget(&sweep(0.006, 0.0, 1.0, 0.9));
        assert_eq!(going.tail(floor), Tail::Unknown);
        going.jump_to_target();
        assert!(matches!(going.tail(floor), Tail::Finite(_)));
        // The ceiling moves it too.
        assert_eq!(
            cubic(&sweep(0.004, 0.0, 1.0, 0.0)).tail_ceiling(Feedback::new(0.9).unwrap(), floor),
            Tail::Unknown
        );
        // A linear read is bounded at every feedback.
        assert!(matches!(
            linear(&sweep(0.004, 0.001, 1.0, 0.99)).tail(floor),
            Tail::Finite(_)
        ));
    }
}

/// A modulated delay in `f32` at 48 kHz on a line of 20 ms, read as `mode`, fed `burst` frames of
/// noise of full scale and then silence in blocks of 64 until it `is_at_rest`: the frames of silence
/// it took, which is the landing time, and the delay at rest.
fn ring_to_rest(
    mode: InterpolationMode,
    s: &Sweep,
    burst: usize,
    limit: usize,
) -> (usize, ModulatedDelay<f32>) {
    let layout =
        ModulatedDelayLayout::new(ChannelCount::MONO, RATE, longest(0.02), Samples::new(240))
            .with_interpolation(mode);
    let mut delay = ModulatedDelay::<f32>::new(&layout, s);
    assert!(delay.is_at_rest(), "a new delay is at rest");
    let heard: Vec<f32> = noise(burst, 7).iter().map(|&v| v as f32).collect();
    let process = |delay: &mut ModulatedDelay<f32>, x: &[f32]| {
        render(ChannelCount::MONO, ChannelCount::MONO, x, 64, |_, b| {
            delay.process(b).unwrap();
        })
    };
    process(&mut delay, &heard);
    assert!(
        !delay.is_at_rest(),
        "a delay that has just heard noise rings"
    );
    let mut frames = 0;
    while !delay.is_at_rest() {
        assert!(
            frames < limit,
            "{mode:?} {s:?} is still ringing after {frames} frames"
        );
        process(&mut delay, &[0.0f32; 64]);
        frames += 64;
    }
    (frames, delay)
}

/// The ring of a sweep that is on reaches exact rest, at every feedback up to the highest, for the
/// cubic read as for the linear one, under flush-to-zero: the line writes a word under `negligible` as 0,
/// where a loop through an interpolated read near the smallest normal float would go on turning. The
/// frames it takes are within the trips that bring the peak to `negligible` (1e-19 in `f32`), `ln
/// 1e-19 / ln g`, at the longest delay a trip may take (the sweep's reach and the read's three
/// frames) and the line's length once more; the shorter delays of the sweep make it sooner (the cubic read
/// at 0.8, 0.9 and 0.99 lands in 127, 268 and 2462 trips of the 288 frames of the reach, 0.8, 1.6 and
/// 14.8 s at 48 kHz). Once at rest, silent input gives exactly 0 and the delay stays at rest.
#[test]
fn a_ring_with_the_sweep_on_reaches_exact_rest_at_every_feedback() {
    flush_denormals::with_no_denormals(|| {
        let reach = 288 + 3;
        for mode in [InterpolationMode::Linear, InterpolationMode::CubicHermite] {
            for g in [0.5, 0.8, 0.9, Feedback::MAX_STABLE.get()] {
                let s = sweep(0.004, 0.002, 1.0, g);
                let trips = (f64::from(1e-19f32).ln() / g.ln()).ceil() as usize;
                let bound = trips * reach + 960 + 8;
                let (frames, mut delay) = ring_to_rest(mode, &s, 1_000, bound);
                assert!(frames <= bound, "{mode:?} {g}: {frames} against {bound}");
                let silence = render(
                    ChannelCount::MONO,
                    ChannelCount::MONO,
                    &[0.0f32; 4_000],
                    64,
                    |_, b| {
                        delay.process(b).unwrap();
                    },
                );
                assert!(silence.iter().all(|&y| y.to_bits() == 0), "{mode:?} {g}");
                assert!(delay.is_at_rest());
            }
        }
    });
}

/// A delay that skipped the silence after the ring (its phases moved by `advance`) gives the bits of
/// one that ran it, once sound returns: at rest, the silence it did not run would have left every line
/// as it is, and `advance` puts the sweep, the centre, the depth and the feedback where the frames would.
#[test]
fn a_skipped_ring_gives_the_bits_of_one_that_ran_the_silence() {
    flush_denormals::with_no_denormals(|| {
        for mode in [InterpolationMode::Linear, InterpolationMode::CubicHermite] {
            let s = sweep(0.004, 0.002, 3.0, 0.9);
            let (_, mut ran) = ring_to_rest(mode, &s, 1_000, 1_000_000);
            let mut skipped = ran.clone();
            let gap = 12_345;
            render(
                ChannelCount::MONO,
                ChannelCount::MONO,
                &vec![0.0f32; gap],
                64,
                |_, b| {
                    ran.process(b).unwrap();
                },
            );
            skipped.advance(Samples::new(gap));
            let back: Vec<f32> = noise(3_000, 9).iter().map(|&v| v as f32).collect();
            let (a, b) = (
                render(
                    ChannelCount::MONO,
                    ChannelCount::MONO,
                    &back,
                    100,
                    |_, blk| {
                        ran.process(blk).unwrap();
                    },
                ),
                render(
                    ChannelCount::MONO,
                    ChannelCount::MONO,
                    &back,
                    100,
                    |_, blk| {
                        skipped.process(blk).unwrap();
                    },
                ),
            );
            assert!(
                a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{mode:?}"
            );
        }
    });
}

/// A delay is at rest when its lines hold only zeros and not before: a nonzero word fed to a line
/// that was at rest ends it, a channel at rest does not make the delay so, and `reset` restores it.
#[test]
fn a_delay_is_at_rest_when_every_line_is() {
    let layout =
        ModulatedDelayLayout::new(ChannelCount::STEREO, RATE, longest(0.02), Samples::new(240));
    let mut delay = ModulatedDelay::<f32>::new(&layout, &Sweep::DEFAULT);
    assert!(delay.is_at_rest());
    // Sound in the left channel only.
    let mut x = vec![0.0f32; 2 * 64];
    x[3] = 0.5;
    render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        &x,
        64,
        |_, b| {
            delay.process(b).unwrap();
        },
    );
    assert!(!delay.is_at_rest());
    delay.reset();
    assert!(delay.is_at_rest());
}
