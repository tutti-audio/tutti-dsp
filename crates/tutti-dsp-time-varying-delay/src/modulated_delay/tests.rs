use tutti_dsp_delay_line::{
    DelayTime, LagrangeOrder, echo_train_to_input, echo_train_to_input_moving,
};
use tutti_units::Phase;

use super::*;
use tutti_dsp_fixtures::{
    assert_tail_covers, channel, dtft_magnitude, impulse, noise, render, tail_stimuli,
};
use tutti_dsp_interpolation::{Modulation, Offset};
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
fn fresh_delay(
    width: ChannelCount,
    longest_s: f64,
    spread: Phase,
    sweep: &Sweep,
) -> ModulatedDelay<f64> {
    fresh_delay_reading(width, longest_s, spread, InterpolationMode::Linear, sweep)
}

fn fresh_delay_reading(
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

/// Signals of zeros: nothing drives the controls.
fn silent<F: Float>(zeros: &[F]) -> ModulatedDelaySignals<'_, F> {
    let none = Modulation {
        law: Offset::Linear,
        frames: zeros,
    };
    ModulatedDelaySignals {
        centre: none,
        depth: none,
        rate: none,
        feedback: none,
    }
}

/// Runs `block` with nothing driving the controls.
fn undriven<F: Float>(delay: &mut ModulatedDelay<F>, block: &mut Block<'_, F>) {
    let zeros = vec![F::ZERO; block.frames().get()];
    delay.process(silent(&zeros), block).unwrap();
}

fn run(delay: &mut ModulatedDelay<f64>, input: &[f64], cut: usize) -> Vec<f64> {
    render(delay.width(), delay.width(), input, cut, |_, block| {
        undriven(delay, block);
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
fn expected_delay(sweep: &Sweep, spread: f64, capacity: f64, c: usize, n: usize) -> f64 {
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
        let mut delay = fresh_delay_reading(ChannelCount::STEREO, 0.01, quarter(), mode, &s);
        let capacity = delay.capacity().get() as f64;
        let y = run(&mut delay, &ramp(2, frames), 512);
        for c in 0..2 {
            for (n, &y) in channel(&y, ChannelCount::STEREO, c)
                .iter()
                .enumerate()
                .skip(480)
            {
                let d = n as f64 - y;
                let want = expected_delay(&s, 0.25, capacity, c, n);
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
    let mut delay = fresh_delay(ChannelCount::STEREO, 0.02, quarter(), &s);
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
        let mut delay = fresh_delay(ChannelCount::STEREO, 0.02, quarter(), &from);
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
            let mut delay = fresh_delay(ChannelCount::MONO, 0.01, Phase::START, &s);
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
    let mut delay = fresh_delay_reading(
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
    let mut delay = fresh_delay(ChannelCount::MONO, 0.01, Phase::START, &still);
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
    let mut delay = fresh_delay(ChannelCount::MONO, 0.01, Phase::START, &s);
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
    let mut delay = fresh_delay(ChannelCount::MONO, 0.01, Phase::START, &s);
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
    let mut delay = fresh_delay(ChannelCount::MONO, 0.01, Phase::START, &s);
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
        assert!((d - expected_delay(&s, 0.0, capacity, 0, n)).abs() < 1e-8);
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
    let mut delay = fresh_delay(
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
    let mut delay = fresh_delay(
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
    let mut delay = fresh_delay(ChannelCount::STEREO, 0.01, quarter(), &Sweep::DEFAULT);
    let input = [0.0f64; 8];
    let mut output = [0.0f64; 8];
    let mut block = Block::new(
        tutti_buffers::Planes::new(&input, ChannelCount::MONO).unwrap(),
        tutti_buffers::PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    assert!(delay.process(silent(&[0.0; 8]), &mut block).is_err());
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
        fresh_delay(ChannelCount::MONO, 0.01, Phase::START, &s),
        fresh_delay(ChannelCount::MONO, 0.01, Phase::START, &s),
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
            let mut delay = fresh_delay(ChannelCount::STEREO, 0.01, quarter(), &s);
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
            let Tail::Finite(tail) = delay.tail(floor) else {
                panic!("a sweep rings for ever")
            };
            // A limited loop's figure can be millions of frames. Such a ring is asked for more than
            // the figure says: under the floor from twice the plain loop's figure on, and rendered
            // that far.
            let far = if mode == InterpolationMode::CubicHermite && s.feedback.get() > 0.75 {
                let reach = (s.centre.get() + s.depth.get()) * RATE.get();
                let plain = echo_train_to_input(reach, 3, 2, s.feedback.get(), floor);
                Samples::new(tail.get().min(2 * plain.get()))
            } else {
                tail
            };
            for (name, input) in tail_stimuli(2_000) {
                delay.reset();
                let frames = input.len() + far.get() + 4_000;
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
                    |_, b| undriven(&mut delay, b),
                );
                for c in 0..2 {
                    assert_tail_covers(
                        &format!("{mode:?} {floor:?} {name} {s:?}"),
                        &input,
                        far.get(),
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
    let tail_after_ramp =
        |s: &Sweep| tail_of(&fresh_delay(ChannelCount::MONO, 0.02, Phase::START, s));
    let (short, long) = (tail_after_ramp(&small), tail_after_ramp(&large));
    assert!(short < long);
    // Up: the target's figure at once.
    let mut up = fresh_delay(ChannelCount::STEREO, 0.02, quarter(), &small);
    up.retarget(&large);
    assert_eq!(tail_of(&up), long);
    // Down: the figure of where it was, until it has arrived.
    let mut down = fresh_delay(ChannelCount::STEREO, 0.02, quarter(), &large);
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
                |_, b| undriven(&mut delay, b),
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
    let delay = fresh_delay(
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
        let at_limit = fresh_delay(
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
            let own = fresh_delay(ChannelCount::MONO, line, Phase::START, &s).tail(TAIL_FLOOR);
            assert_eq!(Tail::max(own, ceiling), ceiling, "{s:?}");
        }
    }
}

/// The tail follows where the controls are aimed: a longer delay and more feedback ring longer, and a
/// delay with no feedback rings the longest delay it reaches and a few frames.
#[test]
fn the_tail_is_the_trips_of_the_longest_delay() {
    let delay = fresh_delay(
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
/// and a floor of 0 dB still counts echoes: the echoes past the first trip add to the input's peak.
#[test]
fn the_tail_is_the_trips_to_the_floor() {
    let delay = fresh_delay(
        ChannelCount::MONO,
        0.02,
        Phase::START,
        &sweep(0.002, 0.001, 1.0, 0.5),
    );
    let tail_to = |db: f64| delay.tail(Db::new(db));
    assert_eq!(tail_to(-60.0), Tail::Finite(Samples::new(12 * 147)));
    assert_eq!(tail_to(-120.0), Tail::Finite(Samples::new(22 * 147)));
    assert_eq!(tail_to(0.0), Tail::Finite(Samples::new(2 * 147)));
    let ceiling = |db: f64| delay.tail_ceiling(Feedback::new(0.5).unwrap(), Db::new(db));
    assert_eq!(ceiling(-120.0), Tail::Finite(Samples::new(22 * (960 + 3))));
    assert_eq!(
        delay.tail_at(&sweep(0.002, 0.001, 1.0, 0.5), Db::new(-120.0)),
        tail_to(-120.0)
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
        let mut delay = fresh_delay(ChannelCount::STEREO, 0.02, quarter(), &from);
        let before = tail_of(&delay);
        let asked = delay.tail_at(&to, TAIL_FLOOR);
        assert_eq!(tail_of(&delay), before, "asking changes nothing");
        delay.retarget(&to);
        assert_eq!(tail_of(&delay), asked);
    }
    // The figure is the oracle's: no feedback is the first echo of the longest reach and 3 frames, at
    // the clamped centre and depth: (0.004 + 0.001) s at 48 kHz is 240 frames.
    let delay = fresh_delay(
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
    let fixed = fresh_delay(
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
    for n in [1usize, 97, 150, 1_000, 48_000, 1_000_003] {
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
        silent.silence();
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

/// `advance` silences the lines even for one frame, and moves the LFOs: the same noise gives a
/// different output after a different advance.
#[test]
fn advance_silences_the_lines_and_moves_the_sweep() {
    let s = sweep(0.002, 0.001, 7.0, 0.5);
    let heard = noise(2 * 300, 3);
    let mut delay = fresh_delay(ChannelCount::STEREO, 0.02, quarter(), &s);
    run(&mut delay, &heard, 100);
    delay.advance(Samples::new(1));
    let silence = run(&mut delay, &vec![0.0; 2 * 500], 500);
    assert!(silence.iter().all(|&v| v == 0.0));

    let probe = noise(2 * 1_000, 4);
    let mut a = fresh_delay(ChannelCount::STEREO, 0.02, quarter(), &s);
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
                |_, b| undriven(&mut delay, b),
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
    // A cubic delay at rest is bounded through its response up to the feedback where the limit can
    // act. Past it the limit's figure is far longer than the ring, so the probe at it is silent.
    assert_tail_covers_worst_input(cubic, &sweep(0.002, 0.0, 0.5, 0.75), TAIL_FLOOR, 600);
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

/// The figure of a limited loop of `trip` frames and three at feedback `gain`: `(1 + n)(trip + 3 +
/// 1288)` for the least `n` with `1.25 p^n / (1 - p)` at `floor`, `p = (3 + g) / 4`.
fn limited(trip: usize, gain: f64, floor: Db) -> Tail {
    let p = (3.0 + gain) / 4.0;
    let level = floor.to_amplitude().get();
    let n = ((level * (1.0 - p) / 1.25).ln() / p.ln()).ceil() as usize;
    Tail::Finite(Samples::new((n + 1) * (trip + 3 + 1_288)))
}

/// A cubic read past a feedback of 0.75 feeds back through its limit, and its figure is the
/// limit's, finite with the depth moving the delay, a centre on its way, at rest and at the
/// ceiling. At 0.75 and under, and through a linear read at any feedback, the figures are the plain
/// loop's: a resting read's through its response, a moving one's through its weights.
#[test]
fn a_cubic_read_at_high_feedback_has_the_figure_of_its_limit() {
    let cubic = |s: &Sweep| {
        fresh_delay_reading(
            ChannelCount::MONO,
            0.02,
            Phase::START,
            InterpolationMode::CubicHermite,
            s,
        )
    };
    let linear = |s: &Sweep| {
        fresh_delay_reading(
            ChannelCount::MONO,
            0.02,
            Phase::START,
            InterpolationMode::Linear,
            s,
        )
    };
    for floor in FLOORS {
        // The depth moves the delay: 192 frames of centre and 48 of depth.
        assert_eq!(
            cubic(&sweep(0.004, 0.001, 1.0, 0.8)).tail(floor),
            limited(240, 0.8, floor)
        );
        assert_eq!(
            cubic(&sweep(0.004, 0.001, 1.0, 0.75)).tail(floor),
            echo_train_to_input_moving(240.0, 3, 4, 0.75, floor)
        );
        // At rest too, and with a centre on its way to another.
        let mut going = cubic(&sweep(0.004, 0.0, 1.0, 0.9));
        assert_eq!(going.tail(floor), limited(192, 0.9, floor));
        let away = sweep(0.008, 0.0, 1.0, 0.9);
        assert_eq!(going.tail_at(&away, floor), limited(384, 0.9, floor));
        going.retarget(&away);
        assert_eq!(going.tail(floor), limited(384, 0.9, floor));
        // At 0.75 a delay at rest is the plain loop's figure, and a moving one's is longer.
        let mut low = cubic(&sweep(0.004, 0.0, 1.0, 0.75));
        let rest = Tail::Finite(echo_train_to_input(192.0, 3, 4, 0.75, floor));
        assert_eq!(low.tail(floor), rest);
        low.retarget(&sweep(0.008, 0.0, 1.0, 0.75));
        assert_eq!(
            low.tail(floor),
            echo_train_to_input_moving(384.0, 3, 4, 0.75, floor)
        );
        // A linear read is never limited.
        let line = 960;
        assert_eq!(
            linear(&sweep(0.004, 0.001, 1.0, 0.9)).tail(floor),
            Tail::Finite(echo_train_to_input(240.0, 3, 2, 0.9, floor))
        );
        assert_eq!(
            linear(&Sweep::DEFAULT).tail_ceiling(Feedback::MAX_STABLE, floor),
            Tail::Finite(echo_train_to_input(line as f64, 3, 2, 0.99, floor))
        );
        assert_eq!(
            cubic(&Sweep::DEFAULT).tail_ceiling(Feedback::MAX_STABLE, floor),
            limited(line, 0.99, floor)
        );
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
            undriven(delay, b);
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
                        undriven(&mut delay, b);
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
                    undriven(&mut ran, b);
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
                        undriven(&mut ran, blk);
                    },
                ),
                render(
                    ChannelCount::MONO,
                    ChannelCount::MONO,
                    &back,
                    100,
                    |_, blk| {
                        undriven(&mut skipped, blk);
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
            undriven(&mut delay, b);
        },
    );
    assert!(!delay.is_at_rest());
    delay.reset();
    assert!(delay.is_at_rest());
}

// The per-frame offsets.

/// One offset per frame for each control, with its law.
struct Drive<F> {
    centre: (Offset, Vec<F>),
    depth: (Offset, Vec<F>),
    rate: (Offset, Vec<F>),
    feedback: (Offset, Vec<F>),
}

impl<F: Float> Drive<F> {
    fn zeros(frames: usize) -> Self {
        let none = || (Offset::Linear, vec![F::ZERO; frames]);
        Self {
            centre: none(),
            depth: none(),
            rate: none(),
            feedback: none(),
        }
    }

    fn signals(&self, at: core::ops::Range<usize>) -> ModulatedDelaySignals<'_, F> {
        fn modulation<F>(
            signal: &(Offset, Vec<F>),
            at: core::ops::Range<usize>,
        ) -> Modulation<'_, F> {
            Modulation {
                law: signal.0,
                frames: &signal.1[at],
            }
        }
        ModulatedDelaySignals {
            centre: modulation(&self.centre, at.clone()),
            depth: modulation(&self.depth, at.clone()),
            rate: modulation(&self.rate, at.clone()),
            feedback: modulation(&self.feedback, at),
        }
    }

    /// The planar `input` through `delay`, driven, `cut` frames a call.
    fn run(&self, delay: &mut ModulatedDelay<F>, input: &[F], cut: usize) -> Vec<F> {
        render(delay.width(), delay.width(), input, cut, |at, block| {
            delay.process(self.signals(at), block).unwrap();
        })
    }
}

/// `frames` frames of seconds, at the rate.
fn secs(frames: f64) -> f64 {
    frames / RATE.get()
}

fn assert_same_bits<F: Float>(a: &[F], b: &[F], what: &str) {
    assert_eq!(a.len(), b.len());
    let differs = a
        .iter()
        .zip(b)
        .position(|(&a, &b)| Into::<f64>::into(a).to_bits() != Into::<f64>::into(b).to_bits());
    assert_eq!(differs, None, "{what}: the first frame that differs");
}

/// The centre's offset is added by its law to the centre's seconds at its frame alone: read off a
/// ramp, the delay at frame `n` is `100 + k(n)` frames in the linear law and `100 * 2^o(n)` in
/// octaves.
#[test]
fn a_centre_offset_follows_its_law_at_each_frame() {
    let s = sweep(secs(100.0), 0.0, 1.0, 0.0);
    let frames = 1_000;
    let linear = |n: usize| (n % 11) as f64 - 5.0 + 0.25;
    let octaves = |n: usize| (n % 3) as f64 - 1.0;
    let laws: [(Offset, Vec<f64>, Vec<f64>); 2] = [
        (
            Offset::Linear,
            (0..frames).map(|n| secs(linear(n))).collect(),
            (0..frames).map(|n| 100.0 + linear(n)).collect(),
        ),
        (
            Offset::Octaves,
            (0..frames).map(octaves).collect(),
            (0..frames).map(|n| 100.0 * 2f64.powf(octaves(n))).collect(),
        ),
    ];
    for (law, offsets, want) in laws {
        let mut drive = Drive::zeros(frames);
        drive.centre = (law, offsets);
        let mut delay = fresh_delay(ChannelCount::STEREO, 0.01, quarter(), &s);
        let y = drive.run(&mut delay, &ramp(2, frames), 300);
        for c in 0..2 {
            for (n, &y) in channel(&y, ChannelCount::STEREO, c)
                .iter()
                .enumerate()
                .skip(200)
            {
                let d = n as f64 - y;
                assert!((d - want[n]).abs() < 1e-8, "{law:?} {c} {n}: {d}");
            }
        }
    }
}

/// The depth's offset is added to the depth under the sine, each frame and each channel:
/// `200 + (50 + k(n)) sin(2 pi (7 n / fs + c / 4))`.
#[test]
fn a_depth_offset_is_added_to_the_depth_of_each_frame() {
    let s = sweep(secs(200.0), secs(50.0), 7.0, 0.0);
    let frames = 6_000;
    let k = |n: usize| (n % 13) as f64 - 6.0;
    let mut drive = Drive::zeros(frames);
    drive.depth.1 = (0..frames).map(|n| secs(k(n))).collect();
    let mut delay = fresh_delay(ChannelCount::STEREO, 0.01, quarter(), &s);
    let y = drive.run(&mut delay, &ramp(2, frames), 512);
    for c in 0..2 {
        for (n, &y) in channel(&y, ChannelCount::STEREO, c)
            .iter()
            .enumerate()
            .skip(400)
        {
            let phase = 7.0 * n as f64 / RATE.get() + c as f64 * 0.25;
            let want = 200.0 + (50.0 + k(n)) * (core::f64::consts::TAU * phase).sin();
            let d = n as f64 - y;
            assert!((d - want).abs() < 1e-8, "{c} {n}: {d} against {want}");
        }
    }
}

/// The rate's offset moves the step of each frame, so the phase at a frame is the sum of the steps
/// of the frames before it, on every channel; and a later call whose offsets are zero runs on from
/// there at the control's own rate.
#[test]
fn the_phase_is_the_sum_of_the_rates_of_the_frames_before() {
    let (centre, depth, rate) = (200.0, 100.0, 40.0);
    let s = sweep(secs(centre), secs(depth), rate, 0.0);
    let (driven, frames) = (3_000, 5_000);
    let octaves = |n: usize| {
        if n < driven {
            ((n / 700) % 3) as f64 - 1.0
        } else {
            0.0
        }
    };
    let mut drive = Drive::zeros(frames);
    drive.rate = (Offset::Octaves, (0..frames).map(octaves).collect());
    let mut delay = fresh_delay(ChannelCount::STEREO, 0.01, quarter(), &s);
    // Calls of 1 000 frames: the last two have only zeros and take the loop with no signal.
    let y = drive.run(&mut delay, &ramp(2, frames), 1_000);
    let mut phases = vec![0.0f64; frames];
    for n in 1..frames {
        phases[n] = phases[n - 1] + rate * 2f64.powf(octaves(n - 1)) / RATE.get();
    }
    for c in 0..2 {
        for (n, &y) in channel(&y, ChannelCount::STEREO, c)
            .iter()
            .enumerate()
            .skip(400)
        {
            let phase = phases[n] + c as f64 * 0.25;
            let want = centre + depth * (core::f64::consts::TAU * phase).sin();
            let d = n as f64 - y;
            assert!((d - want).abs() < 1e-7, "{c} {n}: {d} against {want}");
        }
    }
}

/// The feedback's offset is added to the feedback of the frame that writes the echo: with the
/// centre at 100 frames the impulse comes back at 200 scaled by the feedback of frame 100, at 300
/// by that of frames 100 and 200.
#[test]
fn a_feedback_offset_is_the_feedback_of_the_frame_that_writes_the_echo() {
    let s = sweep(secs(100.0), 0.0, 1.0, 0.5);
    let mut drive = Drive::zeros(500);
    drive.feedback.1[100] = 0.25;
    drive.feedback.1[200] = -0.375;
    drive.feedback.1[300] = 0.125;
    // Frames that write no echo.
    drive.feedback.1[150] = 0.4;
    drive.feedback.1[301] = -0.5;
    let mut delay = fresh_delay(ChannelCount::MONO, 0.01, Phase::START, &s);
    let y = drive.run(&mut delay, &impulse::<f64>(500), 64);
    let want = [1.0, 0.75, 0.75 * 0.125, 0.75 * 0.125 * 0.625];
    for (k, want) in want.into_iter().enumerate() {
        let n = 100 * (k + 1);
        assert!((y[n] - want).abs() < 1e-12, "frame {n}: {}", y[n]);
    }
}

/// An offset moves the sweep by the sum's clamp: the centre and the depth stay in the line, and
/// the feedback in `0..=0.99`.
#[test]
fn a_sum_past_either_end_is_clamped() {
    let s = sweep(secs(100.0), secs(20.0), 70.0, 0.5);
    let frames = 3_000;
    let delays = |drive: &Drive<f64>| -> Vec<f64> {
        let mut delay = fresh_delay(
            ChannelCount::MONO,
            0.01,
            Phase::START,
            &sweep(secs(100.0), secs(20.0), 70.0, 0.0),
        );
        let y = drive.run(&mut delay, &ramp(1, frames), 256);
        y.iter().enumerate().map(|(n, y)| n as f64 - y).collect()
    };
    let sine = |n: usize| (core::f64::consts::TAU * 70.0 * n as f64 / RATE.get()).sin();
    let check = |drive: &Drive<f64>, want: &dyn Fn(usize) -> f64, what: &str| {
        for (n, d) in delays(drive).into_iter().enumerate().skip(600) {
            assert!(
                (d - want(n)).abs() < 1e-8,
                "{what} {n}: {d} against {}",
                want(n)
            );
        }
    };
    let constant = |x: f64| vec![x; frames];

    // The line is 480 frames. A depth of 20 does not take the centre at an end back inside it.
    let mut drive = Drive::zeros(frames);
    drive.centre.1 = constant(1e9);
    check(
        &drive,
        &|n| (480.0 + 20.0 * sine(n)).min(480.0),
        "centre high",
    );
    drive.centre.1 = constant(-1e9);
    check(&drive, &|n| (20.0 * sine(n)).max(0.0), "centre low");

    let mut drive = Drive::zeros(frames);
    drive.depth.1 = constant(-1e9);
    check(&drive, &|_| 100.0, "depth low");
    drive.depth.1 = constant(1e9);
    check(
        &drive,
        &|n| (100.0 + 480.0 * sine(n)).clamp(0.0, 480.0),
        "depth high",
    );

    for (offset, gain) in [(10.0, Feedback::MAX_STABLE.get()), (-10.0, 0.0)] {
        let mut drive = Drive::zeros(500);
        drive.feedback.1 = vec![offset; 500];
        let mut delay = fresh_delay(
            ChannelCount::MONO,
            0.01,
            Phase::START,
            &sweep(secs(100.0), 0.0, 1.0, s.feedback.get()),
        );
        let y = drive.run(&mut delay, &impulse::<f64>(500), 64);
        assert_eq!(y[200], gain, "feedback {offset}");
    }
}

/// A rate offset past either end runs the LFO at half a cycle a frame and no more: the same bits
/// as the offset that reaches the end exactly, and a sine read at every half cycle stays on the
/// centre.
#[test]
fn a_rate_sum_past_either_end_is_clamped() {
    let base = 40.0;
    let s = sweep(secs(200.0), secs(100.0), base, 0.0);
    let frames = 2_000;
    let render_with = |offset: f64| {
        let mut drive = Drive::zeros(frames);
        drive.rate.1 = vec![offset; frames];
        let mut delay = fresh_delay(ChannelCount::MONO, 0.01, Phase::START, &s);
        drive.run(&mut delay, &ramp(1, frames), 256)
    };
    for (far, end) in [(1e12, 24_000.0 - base), (-1e12, -24_000.0 - base)] {
        let y = render_with(far);
        assert_same_bits(&y, &render_with(end), "past the end");
        for (n, y) in y.iter().enumerate().skip(400) {
            assert!((n as f64 - y - 200.0).abs() < 1e-6, "{far} {n}");
        }
    }
}

/// Offsets of every control that vary, with stretches of zeros, over `frames` frames.
fn moving<F: Float>(frames: usize) -> Drive<F> {
    let wave = |n: usize, period: usize, size: f64| {
        if (700..1_100).contains(&n) {
            F::ZERO
        } else {
            F::from_design(((n % period) as f64 / period as f64 - 0.5) * size)
        }
    };
    Drive {
        centre: (
            Offset::Linear,
            (0..frames).map(|n| wave(n, 97, 0.002)).collect(),
        ),
        depth: (
            Offset::Linear,
            (0..frames).map(|n| wave(n, 131, 0.001)).collect(),
        ),
        rate: (
            Offset::Octaves,
            (0..frames).map(|n| wave(n, 53, 3.0)).collect(),
        ),
        feedback: (
            Offset::Linear,
            (0..frames).map(|n| wave(n, 71, 0.6)).collect(),
        ),
    }
}

/// Where the stream is cut into blocks changes no bit, with every control driven and ramps in
/// flight, whether a block is all zeros or not.
#[test]
fn any_cut_of_a_driven_stream_renders_the_same_bits() {
    let frames = 3_000;
    let input = tutti_dsp_fixtures::planar(2, frames);
    let drive = moving::<f64>(frames);
    let render_cut = |cut: usize| {
        let mut delay = fresh_delay_reading(
            ChannelCount::STEREO,
            0.02,
            quarter(),
            InterpolationMode::CubicHermite,
            &sweep(0.004, 0.0005, 3.0, 0.2),
        );
        delay.retarget(&sweep(0.006, 0.003, 9.0, 0.8));
        drive.run(&mut delay, &input, cut)
    };
    let whole = render_cut(frames);
    for cut in [1, 17, 64, 512] {
        assert_same_bits(&render_cut(cut), &whole, &format!("cut {cut}"));
    }
}

/// A frame that is not finite is an offset of 0, for every control.
#[test]
fn a_frame_that_is_not_finite_is_an_offset_of_zero() {
    let frames = 2_000;
    let input = tutti_dsp_fixtures::planar(2, frames);
    let s = sweep(0.004, 0.002, 7.0, 0.5);
    let render_drive = |drive: &Drive<f64>| {
        let mut delay = fresh_delay(ChannelCount::STEREO, 0.02, quarter(), &s);
        drive.run(&mut delay, &input, 300)
    };
    let (mut bad, mut zeroed) = (moving::<f64>(frames), moving::<f64>(frames));
    for (signal, other) in [
        (&mut bad.centre, &mut zeroed.centre),
        (&mut bad.depth, &mut zeroed.depth),
        (&mut bad.rate, &mut zeroed.rate),
        (&mut bad.feedback, &mut zeroed.feedback),
    ] {
        for n in (5..frames).step_by(7) {
            signal.1[n] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY][n % 3];
            other.1[n] = 0.0;
        }
    }
    assert_same_bits(&render_drive(&bad), &render_drive(&zeroed), "not finite");
}

/// A frame that is not finite moves nothing and is not zero, so a signal of them takes the
/// per-frame loop to the same figures as the loop that reads no signal: the same bits, with ramps
/// in flight, in both floats.
#[test]
fn the_per_frame_loop_at_offsets_of_zero_gives_the_bits_of_the_loop_with_no_signal() {
    fn check<F: Float>(mode: InterpolationMode) {
        let frames = 3_000;
        let input: Vec<F> = tutti_dsp_fixtures::planar(2, frames)
            .iter()
            .map(|&v: &f64| F::from_design(v))
            .collect();
        let zeros = Drive::<F>::zeros(frames);
        let mut nans = Drive::<F>::zeros(frames);
        for signal in [
            &mut nans.centre,
            &mut nans.depth,
            &mut nans.rate,
            &mut nans.feedback,
        ] {
            signal.1.fill(F::from_design(f64::NAN));
        }
        let render_drive = |drive: &Drive<F>| {
            let mut delay = ModulatedDelay::<F>::new(
                &ModulatedDelayLayout::new(
                    ChannelCount::STEREO,
                    RATE,
                    longest(0.02),
                    Samples::new(2_000),
                )
                .with_spread(quarter())
                .with_interpolation(mode),
                &sweep(0.004, 0.0005, 3.0, 0.99),
            );
            delay.retarget(&sweep(0.006, 0.003, 9.0, 0.1));
            drive.run(&mut delay, &input, 333)
        };
        assert_same_bits(&render_drive(&nans), &render_drive(&zeros), "the two loops");
    }
    for mode in [InterpolationMode::Linear, InterpolationMode::CubicHermite] {
        check::<f32>(mode);
        check::<f64>(mode);
    }
}

/// A signal shorter than the block is refused for each control, naming both lengths, and nothing
/// runs: the output is as it was and the delay renders what one never asked renders.
#[test]
fn a_signal_shorter_than_the_block_is_refused() {
    let s = sweep(0.002, 0.001, 7.0, 0.5);
    let input = [0.5f64; 32];
    for short in 0..4 {
        let mut drive = Drive::<f64>::zeros(32);
        for (i, signal) in [
            &mut drive.centre,
            &mut drive.depth,
            &mut drive.rate,
            &mut drive.feedback,
        ]
        .into_iter()
        .enumerate()
        {
            signal.1.fill(0.001);
            if i == short {
                signal.1.truncate(31);
            }
        }
        let mut delay = fresh_delay(ChannelCount::MONO, 0.01, Phase::START, &s);
        let mut output = [9.0f64; 32];
        let mut block = Block::new(
            tutti_buffers::Planes::new(&input, ChannelCount::MONO).unwrap(),
            tutti_buffers::PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
        )
        .unwrap();
        let signals = ModulatedDelaySignals {
            centre: Modulation {
                law: Offset::Linear,
                frames: &drive.centre.1,
            },
            depth: Modulation {
                law: Offset::Linear,
                frames: &drive.depth.1,
            },
            rate: Modulation {
                law: Offset::Linear,
                frames: &drive.rate.1,
            },
            feedback: Modulation {
                law: Offset::Linear,
                frames: &drive.feedback.1,
            },
        };
        assert_eq!(
            delay.process(signals, &mut block),
            Err(BlockMismatch::Frames {
                expected: Samples::new(32),
                found: Samples::new(31),
            }),
            "control {short}"
        );
        assert_eq!(output, [9.0; 32]);
        let mut fresh = fresh_delay(ChannelCount::MONO, 0.01, Phase::START, &s);
        assert_same_bits(
            &run(&mut delay, &ramp(1, 500), 100),
            &run(&mut fresh, &ramp(1, 500), 100),
            "after a refusal",
        );
    }
}

/// `advance` after driven frames stands for silent frames of offsets of zero: the LFOs run on at
/// the control's rate from where the offsets left them.
#[test]
fn advance_after_driven_frames_is_the_silent_frames_it_stands_for() {
    let s = sweep(0.002, 0.001, 7.0, 0.5);
    let drive = moving::<f64>(1_000);
    let heard = noise(2 * 1_000, 1);
    let next = noise(2 * 2_000, 2);
    for n in [1usize, 97, 48_000] {
        let mut skipped = fresh_delay(ChannelCount::STEREO, 0.02, quarter(), &s);
        drive.run(&mut skipped, &heard, 1_000);
        let mut silent = skipped.clone();
        skipped.advance(Samples::new(n));
        silent.reset();
        run(&mut silent, &vec![0.0; 2 * n], 4_096);
        assert_same_bits(
            &run(&mut skipped, &next, 2_000),
            &run(&mut silent, &next, 2_000),
            &format!("advance({n})"),
        );
    }
}

/// A delay at 8 kHz on a line of 8 frames, short enough to ring out in a test.
fn short_line(mode: InterpolationMode, s: &Sweep) -> ModulatedDelay<f64> {
    ModulatedDelay::new(
        &ModulatedDelayLayout::new(
            ChannelCount::MONO,
            SampleRate::new(8_000.0).unwrap(),
            longest(0.001),
            Samples::new(16),
        )
        .with_interpolation(mode),
        s,
    )
}

fn finite(tail: Tail) -> usize {
    match tail {
        Tail::Finite(frames) => frames.get(),
        other => panic!("{other:?}"),
    }
}

/// While the offsets drive the delay the tail is the worst any offsets reach, finite for every
/// read. It covers an input of one sign with the delay at the longest and the feedback at its
/// highest, the offsets still on after the input stops.
#[test]
fn the_tail_while_driven_covers_every_offset() {
    let s = sweep(0.0005, 0.0, 1.0, 0.0);
    for floor in FLOORS {
        let mut delay = short_line(InterpolationMode::Linear, &s);
        let (heard, frames) = (4_000, 40_000);
        let mut drive = Drive::zeros(frames);
        drive.centre.1.fill(1.0);
        drive.feedback.1.fill(1.0);
        let mut input = vec![0.0f64; frames];
        input[..heard].fill(1.0);
        let y = drive.run(&mut delay, &input, 512);
        let tail = delay.tail(floor);
        assert_eq!(tail, delay.tail_ceiling(Feedback::MAX_STABLE, floor));
        assert_eq!(delay.tail_at(&Sweep::DEFAULT, floor), tail);
        let tail = finite(tail);
        assert!(heard + tail < frames);
        assert_tail_covers("driven", &input[..heard], tail, floor, &[&y]);

        // A line of 8 frames. The cubic loop has rung down long before its figure.
        let mut cubic = short_line(InterpolationMode::CubicHermite, &s);
        let y = drive.run(&mut cubic, &input, 512);
        assert_eq!(cubic.tail(floor), limited(8, 0.99, floor));
        assert_tail_covers("driven cubic", &input[..heard], 20_000, floor, &[&y]);
    }
}

/// What a driven call fed into the lines at a high feedback is still there when the offsets stop:
/// the figure counts its trips at that feedback until the lines are silent. The sweep's own
/// figure, at its feedback of 0.9, is shorter than the ring-out.
#[test]
fn the_tail_after_driven_frames_covers_what_they_fed_the_lines() {
    // A delay of 80 frames: a trip of the figure is 83, so its slack is small.
    let s = sweep(0.01, 0.0, 1.0, 0.9);
    for floor in FLOORS {
        let mut delay = ModulatedDelay::<f64>::new(
            &ModulatedDelayLayout::new(
                ChannelCount::MONO,
                SampleRate::new(8_000.0).unwrap(),
                longest(0.01),
                Samples::new(16),
            ),
            &s,
        );
        let own = finite(delay.tail(floor));
        let heard = 40_000;
        let mut drive = Drive::zeros(heard);
        drive.feedback.1.fill(1.0);
        let input = vec![1.0f64; heard];
        drive.run(&mut delay, &input, 512);
        // The first quiet call: the node reads the tail after it.
        let quiet = run(&mut delay, &[0.0; 64], 64);
        let tail = finite(delay.tail(floor));
        let rest = run(&mut delay, &vec![0.0; tail + 1_000], 512);
        let after: Vec<f64> = input.iter().copied().chain(quiet).chain(rest).collect();
        assert_tail_covers("after driven", &input, tail, floor, &[&after[..]]);
        let level = floor.to_amplitude().get();
        assert!(
            after[heard + own..].iter().any(|y| y.abs() > level),
            "the sweep's own figure, {own} frames, would cover it: the case shows nothing"
        );
        // A silenced line carries none of it.
        delay.reset();
        assert_eq!(finite(delay.tail(floor)), own);
    }
}

/// A cubic read at rest at a low feedback is bounded through its response; after driven frames that
/// fed its lines at a high one, the figure is the limit's at that feedback until they are silent:
/// by `reset`, by `advance`, or by running to exact rest. The trip is the 4 frames the delay is
/// now, not the line's 8 that the signal reached.
#[test]
fn what_driven_frames_fed_is_forgotten_when_the_lines_are_silent() {
    let s = sweep(0.0005, 0.0, 1.0, 0.5);
    let driven = || {
        let mut delay = short_line(InterpolationMode::CubicHermite, &s);
        let own = delay.tail(TAIL_FLOOR);
        let mut drive = Drive::zeros(64);
        drive.centre.1.fill(secs(1.0));
        drive.feedback.1.fill(1.0);
        drive.run(&mut delay, &[0.5; 64], 64);
        run(&mut delay, &[0.0; 1], 1);
        assert_eq!(delay.tail(TAIL_FLOOR), limited(4, 0.99, TAIL_FLOOR));
        assert_eq!(
            own,
            Tail::Finite(echo_train_to_input(4.0, 3, 4, 0.5, TAIL_FLOOR))
        );
        (delay, own)
    };
    let (mut delay, own) = driven();
    delay.reset();
    assert_eq!(delay.tail(TAIL_FLOOR), own);
    let (mut delay, own) = driven();
    delay.advance(Samples::ZERO);
    assert_eq!(delay.tail(TAIL_FLOOR), limited(4, 0.99, TAIL_FLOOR));
    delay.advance(Samples::new(1));
    assert_eq!(delay.tail(TAIL_FLOOR), own);
    let (mut delay, own) = driven();
    while !delay.is_at_rest() {
        run(&mut delay, &[0.0; 512], 512);
    }
    run(&mut delay, &[0.0; 1], 1);
    assert_eq!(delay.tail(TAIL_FLOOR), own);
}

/// `advance` over no frames is no call at all: a delay whose lines ring, with a sweep in flight,
/// then renders the bits of one that was not advanced.
#[test]
fn advance_over_no_frames_changes_nothing() {
    let mut delay = slow(&sweep(0.002, 0.001, 7.0, 0.5));
    delay.jump_to_target();
    delay.retarget(&sweep(0.004, 0.004, 11.0, 0.4));
    run(&mut delay, &noise(2 * 100, 1), 100);
    let mut advanced = delay.clone();
    advanced.advance(Samples::ZERO);
    let next = noise(2 * 2_000, 2);
    let want = run(&mut delay, &next, 2_000);
    let got = run(&mut advanced, &next, 2_000);
    assert!(
        got.iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

/// `locate(x)` puts each channel's LFO where running to `x` cycles does, its spread with it, and
/// keeps what the lines hold. The lines are filled with no depth, so their contents do not depend
/// on the phase; then the depth comes in on a delay located there and on one that ran there.
#[test]
fn locate_puts_the_sweep_at_a_position_and_keeps_the_lines_and_the_spread() {
    // 750 Hz at 48 kHz is 64 frames a cycle, so 208 frames are 3.25 cycles exactly.
    let still = sweep(0.002, 0.0, 750.0, 0.5);
    let swung = sweep(0.002, 0.001, 750.0, 0.5);
    let fresh = || fresh_delay(ChannelCount::STEREO, 0.01, quarter(), &still);
    // Both channels hear the same, so only their spread can set them apart.
    let fill: Vec<f64> = noise(208, 1).repeat(2);
    let next: Vec<f64> = noise(500, 2).repeat(2);

    let mut located = fresh();
    located.locate(0.7);
    run(&mut located, &fill, 208);
    located.locate(3.25);
    let mut ran = fresh();
    run(&mut ran, &fill, 208);

    let heard = |delay: &mut ModulatedDelay<f64>| {
        delay.retarget(&swung);
        delay.jump_to_target();
        run(delay, &next, 500)
    };
    let (got, want) = (heard(&mut located), heard(&mut ran));
    let bits = |y: &[f64]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got), bits(&want));
    assert_ne!(bits(&got[..500]), bits(&got[500..]), "the channel spread");
}

/// A stereo output of `input` run a frame at a time, `before` called with each frame's number.
fn stepped(
    delay: &mut ModulatedDelay<f64>,
    input: &[f64],
    mut before: impl FnMut(&mut ModulatedDelay<f64>, usize),
) -> Vec<u64> {
    input
        .iter()
        .enumerate()
        .flat_map(|(n, &x)| {
            before(delay, n);
            let y = run(delay, &[x, x], 1);
            [y[0].to_bits(), y[1].to_bits()]
        })
        .collect()
}

/// Following every frame, each channel's sweep reads each position given, its spread with it, to
/// the bit of a `locate` whose glide is ended.
#[test]
fn following_every_frame_reads_the_sweep_at_each_position() {
    let fresh = || {
        let swung = sweep(0.002, 0.001, 100.0, 0.3);
        fresh_delay(ChannelCount::STEREO, 0.01, quarter(), &swung)
    };
    let at = |n: usize| (n * n % 977) as f64 / 977.0;
    let x = noise(600, 1);
    let got = stepped(&mut fresh(), &x, |d, n| d.follow(at(n)));
    let want = stepped(&mut fresh(), &x, |d, n| {
        d.locate(at(n));
        d.jump_to_target();
    });
    assert_eq!(got, want);
    assert_ne!(got, stepped(&mut fresh(), &x, |_, _| {}));
}

/// Controls on their ramps go on as they do with no `follow`.
#[test]
fn following_leaves_the_controls_on_their_ramps() {
    // 750 Hz at 48 kHz is 64 frames a cycle, so each position is exact.
    let start = || {
        let from = sweep(0.002, 0.0005, 750.0, 0.1);
        let mut d = fresh_delay(ChannelCount::STEREO, 0.01, quarter(), &from);
        d.retarget(&sweep(0.003, 0.001, 750.0, 0.6));
        d
    };
    let x = noise(600, 1);
    let followed = stepped(&mut start(), &x, |d, n| d.follow(n as f64 / 64.0));
    assert_eq!(followed, stepped(&mut start(), &x, |_, _| {}));
}

/// A glide of a `locate` in flight ends where it would with no `follow`.
#[test]
fn following_leaves_a_glide_in_flight() {
    let start = || {
        let swung = sweep(0.002, 0.001, 750.0, 0.3);
        let mut d = fresh_delay(ChannelCount::STEREO, 0.01, quarter(), &swung);
        d.locate(0.5);
        d
    };
    let x = noise(1_200, 1);
    let followed = stepped(&mut start(), &x, |d, n| d.follow(0.5 + n as f64 / 64.0));
    assert_eq!(followed, stepped(&mut start(), &x, |_, _| {}));
}

/// The largest step of a 997 Hz sine through a sweep of 1 ms either side of 3 ms at 3 Hz, located
/// half a cycle and more away every `every` blocks, and the input's largest step. `drive` is a
/// centre offset in seconds of every frame.
fn largest_step(every: Option<usize>, drive: f64) -> (f64, f64) {
    let line = DelayTime::new(Seconds::new(0.01)).unwrap();
    let layout = ModulatedDelayLayout::new(ChannelCount::MONO, RATE, line, Samples::new(16));
    let mut delay = ModulatedDelay::<f64>::new(&layout, &sweep(0.003, 0.001, 3.0, 0.0));
    let x = tutti_dsp_fixtures::sine(9_600, Hz::new(997.0), RATE);
    let mut y = vec![0.0; x.len()];
    for (block, (x, y)) in x.chunks(48).zip(y.chunks_mut(48)).enumerate() {
        if let Some(every) = every
            && block % every == 0
            && block > 10
        {
            delay.locate(block as f64 * 0.37 + 0.5);
        }
        let zeros = [0.0f64; 48];
        let centre = [drive; 48];
        let still = Modulation {
            law: Offset::Linear,
            frames: &zeros,
        };
        let signals = ModulatedDelaySignals {
            centre: Modulation {
                law: Offset::Linear,
                frames: &centre,
            },
            depth: still,
            rate: still,
            feedback: still,
        };
        let mut b = Block::new(Planes::mono(x), PlanesMut::mono(y)).unwrap();
        delay.process(signals, &mut b).unwrap();
    }
    let step = |y: &[f64]| y.windows(2).fold(0.0f64, |m, w| m.max((w[1] - w[0]).abs()));
    // Past the longest delay, where the line is full.
    (step(&y[480..]), step(&x))
}

/// A locate does not jump the read: it moves over the line at no more than `DELAY_SLEW` frames a
/// frame on top of the sweep, so with a linear read the output steps at most
/// `1 + DELAY_SLEW + s` times the input's largest step, `s = 2 pi 3 48 / 48000` the sweep's speed.
#[test]
fn a_locate_moves_the_read_no_faster_than_the_stated_bound() {
    let sweep_speed = core::f64::consts::TAU * 3.0 * 48.0 / 48_000.0;
    for drive in [0.0, 0.0005] {
        let (still, input) = largest_step(None, drive);
        let bound = (1.0 + tutti_dsp_delay_line::DELAY_SLEW + sweep_speed) * input;
        for every in [3, 7, 50] {
            let (located, _) = largest_step(Some(every), drive);
            assert!(
                located <= bound,
                "{every} {drive}: {located} over {bound}, {still} without"
            );
        }
    }
}

/// `locate`'s bound, read off the delay itself: a ramp `x[n] = n` read linearly gives `n - d`, so
/// a frame's step is 1 less the delay's. Over 10 ms of depth about 15 ms, the widest jumps (the
/// wave's trough to its peak and back), again in mid-glide and twice in a frame, the delay moves at
/// most `s + DELAY_SLEW` frames a frame, `s = D 2 sin(pi rate / fs)` the sweep's own step. With
/// the sweep still both ends of the bound are reached.
#[test]
fn a_locate_moves_the_delay_no_further_than_the_stated_bound() {
    let slew = tutti_dsp_delay_line::DELAY_SLEW;
    let depth = 480.0;
    // The glide of an offset of 2 over 480 frames of depth.
    let n = 7_680;
    for rate in [0.0, 1.0, -20.0, 1_000.0, 24_000.0] {
        let line = DelayTime::new(Seconds::new(0.03)).unwrap();
        let layout = ModulatedDelayLayout::new(ChannelCount::MONO, RATE, line, Samples::new(16));
        let settings = sweep(0.015, 0.01, rate, 0.0);
        let mut delay = ModulatedDelay::<f64>::new(&layout, &settings);
        let own = depth * 2.0 * (core::f64::consts::PI * f64::abs(rate) / RATE.get()).sin();
        let jumps = [
            (2_000, 0.75),
            (2_000 + n + 10, 0.25),
            (2_000 + 2 * n + 20, 0.75),
            (2_000 + 2 * n + 20 + n / 3, 0.25),
            (2_000 + 2 * n + 20 + n / 3, 0.75),
            (2_000 + 2 * n + 21 + n / 3, 0.25),
        ];
        let (mut last, mut least, mut most) = (0.0, f64::MAX, f64::MIN);
        for frame in 0..2_000 + 4 * n {
            for &(_, to) in jumps.iter().filter(|(at, _)| *at == frame) {
                delay.locate(to);
            }
            let y = run(&mut delay, &[frame as f64], 1)[0];
            // Past the longest delay, where the line is full.
            if frame > 1_500 {
                let moved = 1.0 - (y - last);
                least = least.min(moved);
                most = most.max(moved);
            }
            last = y;
        }
        let bound = own + slew + 1e-6;
        assert!(
            -bound <= least && most <= bound,
            "rate {rate}: {least}..{most} past {bound}"
        );
        if rate == 0.0 {
            assert!(
                most > 0.999 * slew && least < -0.999 * slew,
                "{least}..{most}"
            );
        }
    }
}

/// After the glide the delay is that of the new position, exactly, in each channel: 2 of offset on
/// 48 frames of depth is at most 768 frames.
#[test]
fn after_the_glide_the_delay_is_at_the_new_position() {
    let swung = sweep(0.002, 0.001, 750.0, 0.0);
    let fresh = || fresh_delay(ChannelCount::STEREO, 0.01, quarter(), &swung);
    let fill: Vec<f64> = noise(208, 1).repeat(2);
    let glide: Vec<f64> = noise(768, 3).repeat(2);
    let next: Vec<f64> = noise(500, 2).repeat(2);

    let mut located = fresh();
    run(&mut located, &fill, 208);
    located.locate(3.5);
    let mut aligned = fresh();
    run(&mut aligned, &fill, 208);
    aligned.locate(3.5);
    aligned.jump_to_target();

    // Same lines, the same position, reached by a glide and at once.
    let during = (
        run(&mut located, &glide, 768),
        run(&mut aligned, &glide, 768),
    );
    assert_ne!(during.0, during.1);
    let bits = |y: &[f64]| y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&run(&mut located, &next, 500)),
        bits(&run(&mut aligned, &next, 500))
    );
}

/// A burst of noise into a delay swept at an audio rate, then `frames` frames of silence: the peak
/// of the output while the input ran and over the last 500 frames.
fn burst_and_ring(mode: InterpolationMode, s: &Sweep, frames: usize) -> (f64, f64) {
    let mut delay = fresh_delay_reading(ChannelCount::MONO, 0.001, Phase::START, mode, s);
    delay.locate(0.25);
    delay.jump_to_target();
    let mut x = noise(64, 3);
    x.resize(64 + frames, 0.0);
    let out = run(&mut delay, &x, 64);
    let peak = |y: &[f64]| y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    (peak(&out[..64]), peak(&out[out.len() - 500..]))
}

/// A cubic read swept at half the sample rate with a feedback of 0.85 and at a twentieth of it
/// with 0.99, sweeps a plain cubic loop grows without limit through: the limited loop falls. At 0.85
/// it is under the floor past its figure. At 0.99 its figure is millions of frames and it falls
/// slowly, a pass of the limit's window losing as little as a quarter of a percent: ten seconds on
/// it is under half of what it was.
#[test]
fn a_cubic_read_swept_fast_at_a_high_feedback_does_not_grow() {
    let frames = 1.0 / RATE.get();
    let (input, late) = burst_and_ring(
        InterpolationMode::CubicHermite,
        &sweep(9.0 * frames, 5.0 * frames, 2_400.0, 0.99),
        480_000,
    );
    assert!(late < 0.6 * input, "{input} then {late}");

    let s = sweep(6.0 * frames, 1.5 * frames, 24_000.0, 0.85);
    let mut delay = fresh_delay_reading(
        ChannelCount::MONO,
        0.001,
        Phase::START,
        InterpolationMode::CubicHermite,
        &s,
    );
    delay.locate(0.25);
    delay.jump_to_target();
    let Tail::Finite(tail) = delay.tail(TAIL_FLOOR) else {
        panic!("finite")
    };
    let mut x = noise(64, 3);
    x.resize(64 + tail.get() + 500, 0.0);
    let out = run(&mut delay, &x, 64);
    assert_tail_covers("24 kHz", &x[..64], tail.get(), TAIL_FLOOR, &[&out]);
}

/// The figure covers the audio-rate sweeps either side of the feedback where the limit can act: at
/// 0.75, where it is the plain moving read's, and at 0.79, where it is the limit's.
#[test]
fn a_cubic_read_swept_fast_is_covered() {
    let frames = 1.0 / RATE.get();
    for (rate, feedback) in [
        (24_000.0, 0.75),
        (2_400.0, 0.75),
        (24_000.0, 0.79),
        (2_400.0, 0.79),
    ] {
        let s = sweep(6.0 * frames, 1.5 * frames, rate, feedback);
        let mut delay = fresh_delay_reading(
            ChannelCount::MONO,
            0.001,
            Phase::START,
            InterpolationMode::CubicHermite,
            &s,
        );
        delay.locate(0.25);
        delay.jump_to_target();
        let Tail::Finite(tail) = delay.tail(TAIL_FLOOR) else {
            panic!("finite");
        };
        let mut x = noise(64, 3);
        x.resize(64 + tail.get() + 500, 0.0);
        let out = run(&mut delay, &x, 64);
        assert_tail_covers(
            &format!("{rate} Hz"),
            &x[..64],
            tail.get(),
            TAIL_FLOOR,
            &[&out],
        );
    }
}

/// A loop filled at a high feedback holds more than the input's peak; the ramp to a lower one does
/// not take that out, so the tail after it still counts from it.
#[test]
fn the_tail_counts_what_an_earlier_higher_feedback_left_in_the_lines() {
    let floor = TAIL_FLOOR.to_amplitude().get();
    // A centre of 100 frames, which the input's echoes add at.
    let at = |feedback: f64| sweep(100.0 / RATE.get(), 0.0, 0.0, feedback);
    for (high, low) in [(0.99, 0.5), (0.9, 0.5)] {
        let mut delay = fresh_delay(ChannelCount::MONO, 0.01, quarter(), &at(high));
        run(&mut delay, &vec![1.0; 100_000], 512);
        delay.retarget(&at(low));
        // The ramp ends, the input still on.
        run(&mut delay, &[1.0; 241], 512);
        let tail = delay.tail(TAIL_FLOOR).samples().unwrap().get();
        let out = run(&mut delay, &vec![0.0; 4 * tail], 512);
        let last = out
            .iter()
            .rposition(|y| y.abs() > floor)
            .map_or(0, |i| i + 1);
        assert!(last <= tail, "{high} to {low}: {last} against {tail}");
        // One block of silence, at whose end the lines are at rest; then input again.
        run(&mut delay, &vec![0.0; 1_000_000], 1_000_000);
        assert!(delay.is_at_rest());
        let fresh = fresh_delay(ChannelCount::MONO, 0.01, quarter(), &at(low));
        assert_eq!(delay.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
        run(&mut delay, &[1.0; 8], 8);
        assert_eq!(delay.tail(TAIL_FLOOR), fresh.tail(TAIL_FLOOR));
    }
}

/// A centre or a depth that moved while the loop rang: what it left is counted as of a moving read,
/// which a cubic one bounds through the sum of its weights, until the lines are silent.
#[test]
fn the_tail_of_a_sweep_that_has_stopped_is_still_that_of_a_moving_read() {
    let still = sweep(100.0 / RATE.get(), 0.0, 0.0, 0.7);
    for moved in [
        sweep(50.0 / RATE.get(), 0.0, 0.0, 0.7),
        sweep(100.0 / RATE.get(), 10.0 / RATE.get(), 1.0, 0.7),
    ] {
        let make = || {
            fresh_delay_reading(
                ChannelCount::MONO,
                0.01,
                quarter(),
                InterpolationMode::CubicHermite,
                &still,
            )
        };
        let rest = make().tail(TAIL_FLOOR);
        let mut delay = make();
        run(&mut delay, &vec![1.0; 1_000], 512);
        delay.retarget(&moved);
        run(&mut delay, &vec![1.0; 1_000], 512);
        delay.retarget(&still);
        run(&mut delay, &vec![1.0; 1_000], 512);
        assert!(
            delay.tail(TAIL_FLOOR).samples() > rest.samples(),
            "{moved:?}"
        );
        run(&mut delay, &vec![0.0; 1_000_000], 4_096);
        assert_eq!(delay.tail(TAIL_FLOOR), rest);
    }
}

/// A centre moved further off and back in silence: the echoes went round slowly meanwhile, and
/// still sound after as many short passes as a delay that stayed near would need.
#[test]
fn the_tail_counts_a_delay_that_was_longer_for_a_while() {
    let near = sweep(0.001, 0.000_2, 0.7, 0.97);
    let far = sweep(0.09, 0.000_2, 0.7, 0.97);
    let mut delay = fresh_delay(ChannelCount::MONO, 0.1, quarter(), &near);
    let loud: Vec<f64> = (0..4_800)
        .map(|i| if (i / 20) % 2 == 0 { 1.0 } else { -0.7 })
        .collect();
    run(&mut delay, &loud, 64);
    delay.retarget(&far);
    run(&mut delay, &[0.0; 48_000], 64);
    delay.retarget(&near);
    // As a skipper asks, which counts from the change.
    let mut silent = 0;
    loop {
        run(&mut delay, &[0.0; 64], 64);
        silent += 64;
        let tail = delay.tail(TAIL_FLOOR).samples().unwrap().get();
        if !StatefulProcessor::is_ramping(&delay) && tail <= silent {
            break;
        }
    }
    let after = run(&mut delay, &[0.0; 100_000], 64);
    let most = after.iter().fold(0.0f64, |most, y| most.max(y.abs()));
    assert!(
        most <= TAIL_FLOOR.to_amplitude().get(),
        "{most} after {silent}"
    );
}

/// A long delay made short while its input is silent: the figure counts the silent frames up to the
/// end of the slew and passes of the short delay, not passes of the long one.
#[test]
fn the_tail_after_a_delay_is_made_short_counts_the_silent_frames_and_short_passes() {
    let (long, short) = (sweep(0.01, 0.0, 1.0, 0.5), sweep(0.000_5, 0.0, 1.0, 0.5));
    let layout =
        ModulatedDelayLayout::new(ChannelCount::MONO, RATE, longest(0.02), Samples::new(16));
    let whole = finite(ModulatedDelay::<f64>::new(&layout, &long).tail(TAIL_FLOOR));
    let mut delay = ModulatedDelay::<f64>::new(&layout, &long);
    let heard = 64;
    let mut out = run(&mut delay, &vec![1.0; heard], 64);
    out.extend(run(&mut delay, &[0.0; 300], 64));
    delay.retarget(&short);
    // One figure from the slew's first block on.
    let mut figures = Vec::new();
    for _ in 0..80 {
        out.extend(run(&mut delay, &[0.0; 64], 64));
        figures.push(finite(delay.tail(TAIL_FLOOR)));
    }
    assert_eq!(figures, vec![figures[0]; figures.len()]);
    let tail = finite(delay.tail(TAIL_FLOOR));
    assert!(tail > 300 && tail < whole, "{tail} against {whole}");
    out.extend(run(&mut delay, &vec![0.0; tail + 1_000], 64));
    assert_tail_covers("made short", &vec![1.0; heard], tail, TAIL_FLOOR, &[&out]);
}

/// A long delay jumped to a short one, with no glide: once new sound has gone in, the figure is for
/// echoes at the short delay.
#[test]
fn sound_after_a_jump_to_a_short_delay_has_the_figure_of_the_short_one() {
    let (long, short) = (sweep(0.01, 0.0, 1.0, 0.5), sweep(0.000_5, 0.0, 1.0, 0.5));
    let layout =
        ModulatedDelayLayout::new(ChannelCount::MONO, RATE, longest(0.02), Samples::new(16));
    let whole = finite(ModulatedDelay::<f64>::new(&layout, &long).tail(TAIL_FLOOR));
    let mut delay = ModulatedDelay::<f64>::new(&layout, &long);
    run(&mut delay, &[1.0; 64], 64);
    delay.retarget(&short);
    delay.jump_to_target();
    let mut out = run(&mut delay, &[1.0; 64], 64);
    let tail = finite(delay.tail(TAIL_FLOOR));
    assert!(tail < whole / 4, "{tail} against {whole}");
    out.extend(run(&mut delay, &vec![0.0; tail + 1_000], 64));
    assert_tail_covers("jumped", &[1.0; 64], tail, TAIL_FLOOR, &[&out]);
}

/// New sound starts the count of silent frames again: after much silence, a slew made with sound
/// going in has the figure of one made after none.
#[test]
fn new_sound_starts_the_count_of_silent_frames_again() {
    let (long, short) = (sweep(0.01, 0.0, 1.0, 0.5), sweep(0.000_5, 0.0, 1.0, 0.5));
    let layout =
        ModulatedDelayLayout::new(ChannelCount::MONO, RATE, longest(0.02), Samples::new(16));
    let after_silence = |frames: usize| {
        let mut delay = ModulatedDelay::<f64>::new(&layout, &long);
        run(&mut delay, &[1.0; 64], 64);
        run(&mut delay, &vec![0.0; frames], 64);
        run(&mut delay, &[1.0; 64], 64);
        delay.retarget(&short);
        run(&mut delay, &vec![1.0; 5_000], 64);
        run(&mut delay, &[0.0; 64], 64);
        finite(delay.tail(TAIL_FLOOR))
    };
    assert_eq!(after_silence(3_200), after_silence(0));
}
