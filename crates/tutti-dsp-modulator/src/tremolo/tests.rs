use super::*;
use core::f64::consts::TAU;
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{channel, noise, render};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Db;

const RATE: SampleRate = SampleRate::HZ_48000;

fn depth(d: f64) -> Bipolar {
    Bipolar::new(d).unwrap()
}

fn controls(rate: f64, d: f64) -> TremoloControls {
    TremoloControls {
        rate: Hz::new(rate),
        depth: depth(d),
    }
}

fn tremolo(width: ChannelCount, wave: LfoWave, controls: &TremoloControls) -> Tremolo {
    Tremolo::new(width, RATE, wave, controls, Samples::new(16))
}

/// The gain of a sine at `rate` hertz at frame `n`: `1 - d (1 - sin(2 pi rate n / fs)) / 2`.
fn sine_gain(d: f64, rate: f64, n: usize) -> f64 {
    1.0 - d * (1.0 - (TAU * rate * n as f64 / 48_000.0).sin()) / 2.0
}

/// The output envelope of a constant input of 1 is `1 - depth (1 - u) / 2` with the sine `u` at each
/// frame: the LFO's closed form, whatever the frame.
#[test]
fn a_sine_tremolo_scales_by_one_minus_half_the_depth_times_one_minus_the_wave() {
    let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(100.0, 0.8));
    let y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 2_000],
        2_000,
        |_, b| t.process(b).unwrap(),
    );
    for (n, &y) in y.iter().enumerate() {
        assert!((y - sine_gain(0.8, 100.0, n)).abs() < 1e-12, "frame {n}");
    }
}

/// At full depth the gain swings from unity at the wave's peak (a quarter cycle) to silence at its
/// trough (three quarters), and starts at the middle of the swing, where the wave is zero.
#[test]
fn full_depth_swings_between_unity_and_silence() {
    // 100 Hz at 48 kHz is 480 frames a cycle.
    let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(100.0, 1.0));
    let y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 480],
        480,
        |_, b| t.process(b).unwrap(),
    );
    assert!((y[0] - 0.5).abs() < 1e-12);
    assert!((y[120] - 1.0).abs() < 1e-12);
    assert!(y[360].abs() < 1e-12);
    let (lo, hi) = y
        .iter()
        .fold((1.0f64, 0.0f64), |(lo, hi), &g| (lo.min(g), hi.max(g)));
    assert!(lo >= -1e-12 && hi <= 1.0 + 1e-12);
}

/// The triangle is 0, 1, 0, -1 at the quarters of its cycle.
#[test]
fn a_triangle_tremolo_follows_the_triangle() {
    let mut t = tremolo(ChannelCount::MONO, LfoWave::Triangle, &controls(100.0, 0.6));
    let y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 480],
        480,
        |_, b| t.process(b).unwrap(),
    );
    for (frame, u) in [
        (0, 0.0),
        (120, 1.0),
        (240, 0.0),
        (360, -1.0),
        (60, 0.5),
        (420, -0.5),
    ] {
        let want = 1.0 - 0.6 * (1.0 - u) / 2.0;
        assert!(
            (y[frame] - want).abs() < 1e-12,
            "frame {frame}: {} against {want}",
            y[frame]
        );
    }
}

#[test]
fn depth_zero_passes_the_input_unchanged() {
    let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(7.0, 0.0));
    let x = tutti_dsp_fixtures::noise(1_000, 3);
    let y = render(ChannelCount::MONO, ChannelCount::MONO, &x, 1_000, |_, b| {
        t.process(b).unwrap()
    });
    assert_eq!(y, x);
}

/// Every channel is scaled by the same gain, each from the same phase.
#[test]
fn every_channel_has_the_same_gain() {
    let mut t = tremolo(ChannelCount::STEREO, LfoWave::Sine, &controls(30.0, 0.7));
    let y = render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        &[1.0f64; 2 * 300],
        300,
        |_, b| t.process(b).unwrap(),
    );
    assert_eq!(
        channel(&y, ChannelCount::STEREO, 0),
        channel(&y, ChannelCount::STEREO, 1)
    );
    assert!((y[100] - sine_gain(0.7, 30.0, 100)).abs() < 1e-12);
}

/// Any cut of the stream into blocks gives the bits of one call, with a retarget at a frame the cuts
/// share (frame 100, which every cut that divides 100 starts a block at) and the depth ramp still in
/// flight at the cut.
#[test]
fn any_cut_into_blocks_renders_the_same_bits() {
    let x = tutti_dsp_fixtures::planar(2, 200);
    let run = |cut: usize| {
        let mut t = Tremolo::new(
            ChannelCount::STEREO,
            RATE,
            LfoWave::Sine,
            &controls(5.0, 0.2),
            Samples::new(200),
        );
        render(
            ChannelCount::STEREO,
            ChannelCount::STEREO,
            &x,
            cut,
            |frames, b| {
                if frames.start == 100 {
                    t.retarget(&controls(9.0, 1.0));
                }
                t.process(b).unwrap();
            },
        )
    };
    // Two calls with the retarget between them.
    let whole = run(100);
    for cut in [1, 2, 4, 5, 10, 20, 25, 50] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
}

/// Aiming again at the depth already the target, before every block, leaves the ramp: it lands at
/// frame `steps`, and a retarget that restarted it each block would still be short of the target.
#[test]
fn a_depth_sent_again_every_block_lands_in_the_steps() {
    let mut t = Tremolo::new(
        ChannelCount::MONO,
        RATE,
        LfoWave::Sine,
        &controls(100.0, 0.0),
        Samples::new(64),
    );
    let y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 128],
        16,
        |_, b| {
            t.retarget(&controls(100.0, 1.0));
            t.process(b).unwrap();
        },
    );
    for (n, &y) in y.iter().enumerate().skip(63) {
        assert!((y - sine_gain(1.0, 100.0, n)).abs() < 1e-12, "frame {n}");
    }
}

/// A depth that is NaN is refused by the bipolar range, and a rate that is not finite is not taken:
/// neither leaves a NaN in the output.
#[test]
fn a_non_finite_control_is_not_taken() {
    assert!(Bipolar::new(f64::NAN).is_none());
    let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(100.0, 1.0));
    t.retarget(&controls(f64::INFINITY, 1.0));
    let y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 480],
        480,
        |_, b| {
            t.process(b).unwrap();
        },
    );
    assert!(y.iter().all(|y| y.is_finite()));
    assert!((y[120] - 1.0).abs() < 1e-12);
}

/// A new depth is a line over the `steps` it was built with: step `k` of `n` at frame `k - 1`, and the
/// target from step `n` on.
#[test]
fn a_new_depth_ramps_in_a_line_and_lands() {
    let mut t = Tremolo::new(
        ChannelCount::MONO,
        RATE,
        LfoWave::Sine,
        &controls(100.0, 0.2),
        Samples::new(8),
    );
    t.retarget(&controls(100.0, 1.0));
    let y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 64],
        64,
        |_, b| t.process(b).unwrap(),
    );
    for (n, &y) in y.iter().enumerate() {
        let d = 0.2 + 0.8 * ((n + 1).min(8) as f64) / 8.0;
        assert!((y - sine_gain(d, 100.0, n)).abs() < 1e-12, "frame {n}");
    }
}

/// A new rate keeps the phase: the wave is at `r0 * 100 + r1 * (n - 100)` cycles' worth of frames.
#[test]
fn a_new_rate_keeps_the_phase() {
    let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(40.0, 1.0));
    let first = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 100],
        100,
        |_, b| t.process(b).unwrap(),
    );
    t.retarget(&controls(90.0, 1.0));
    let second = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 100],
        100,
        |_, b| t.process(b).unwrap(),
    );
    let cycles = |n: usize| {
        if n < 100 {
            40.0 * n as f64 / 48_000.0
        } else {
            (40.0 * 100.0 + 90.0 * (n - 100) as f64) / 48_000.0
        }
    };
    for (n, &y) in first.iter().chain(&second).enumerate() {
        let want = 1.0 - (1.0 - (TAU * cycles(n)).sin()) / 2.0;
        assert!((y - want).abs() < 1e-9, "frame {n}");
    }
}

#[test]
fn reset_puts_the_wave_back_at_its_start() {
    let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(100.0, 1.0));
    let first = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 200],
        200,
        |_, b| t.process(b).unwrap(),
    );
    t.reset();
    let again = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 200],
        200,
        |_, b| t.process(b).unwrap(),
    );
    assert_eq!(first, again);
}

/// A reset after a retarget is a fresh tremolo at the new rate: the wave starts over at the new rate.
#[test]
fn reset_after_a_retarget_is_fresh_at_the_new_rate() {
    let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(40.0, 1.0));
    t.retarget(&controls(90.0, 1.0));
    t.jump_to_target();
    let _ = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 123],
        123,
        |_, b| {
            t.process(b).unwrap();
        },
    );
    t.reset();
    let again = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 200],
        200,
        |_, b| {
            t.process(b).unwrap();
        },
    );
    let mut fresh = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(90.0, 1.0));
    let want = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 200],
        200,
        |_, b| {
            fresh.process(b).unwrap();
        },
    );
    assert_eq!(again, want);
}

/// A NaN in the input is the one frame it is: the gain has no memory to latch it in.
#[test]
fn a_nan_does_not_latch() {
    let mut x = vec![1.0f64; 100];
    x[10] = f64::NAN;
    let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(5.0, 0.5));
    let y = render(ChannelCount::MONO, ChannelCount::MONO, &x, 100, |_, b| {
        t.process(b).unwrap()
    });
    assert!(y[10].is_nan());
    assert!(y.iter().enumerate().all(|(n, y)| n == 10 || y.is_finite()));
}

#[test]
fn a_block_of_another_width_is_refused() {
    let mut t = tremolo(ChannelCount::STEREO, LfoWave::Sine, &controls(5.0, 0.5));
    let input = [1.0f32; 8];
    let mut output = [7.0f32; 8];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    assert!(t.process(&mut block).is_err());
    assert_eq!(output, [7.0; 8]);
}

#[test]
fn it_has_no_latency_and_no_tail() {
    let t = tremolo(ChannelCount::MONO, LfoWave::Sine, &TremoloControls::DEFAULT);
    assert_eq!(t.latency(), Latency::ZERO);
    assert_eq!(
        (t.tail(TAIL_FLOOR), t.tail(Db::new(-120.0))),
        (Tail::None, Tail::None)
    );
}

/// A rate that is not finite is not taken, and the LFO runs on at the one it had.
#[test]
fn a_rate_that_is_not_finite_is_not_taken() {
    let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(100.0, 1.0));
    t.retarget(&TremoloControls {
        rate: Hz::new(f64::NAN),
        depth: depth(1.0),
    });
    let y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 480],
        480,
        |_, b| t.process(b).unwrap(),
    );
    assert!((y[120] - 1.0).abs() < 1e-12);
}

/// A negative depth swings the other way: `g = 1 - |d| (1 + u) / 2`, unity at the wave's trough and
/// `1 - |d|` at its peak.
#[test]
fn a_negative_depth_swings_the_gain_the_other_way() {
    let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(100.0, -0.8));
    let y = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 960],
        960,
        |_, b| t.process(b).unwrap(),
    );
    for (n, &y) in y.iter().enumerate() {
        let u = (TAU * 100.0 * n as f64 / 48_000.0).sin();
        assert!(
            (y - (1.0 - 0.8 * (1.0 + u) / 2.0)).abs() < 1e-12,
            "frame {n}"
        );
    }
    // The peak (frame 120) is the low point and the trough (frame 360) is unity.
    assert!((y[120] - 0.2).abs() < 1e-12 && (y[360] - 1.0).abs() < 1e-12);
}

/// A square wave switches the gain between unity (the first half cycle, `u = 1`) and `1 - d` (the
/// second), a saw ramps it, and the falling saw is the rising saw's mirror in the wave: away from the
/// jumps the gain is the closed form `1 - d (1 - u) / 2`.
#[test]
fn a_square_and_the_saws_are_read_as_their_waves() {
    // 100 Hz at 48 kHz is 480 frames a cycle; frames 100 and 300 are far from every jump.
    let expect = |wave: LfoWave, u100: f64, u300: f64| {
        let mut t = tremolo(ChannelCount::MONO, wave, &controls(100.0, 0.6));
        let y = render(
            ChannelCount::MONO,
            ChannelCount::MONO,
            &[1.0f64; 480],
            480,
            |_, b| t.process(b).unwrap(),
        );
        for (n, u) in [(100, u100), (300, u300)] {
            let want = 1.0 - 0.6 * (1.0 - u) / 2.0;
            assert!((y[n] - want).abs() < 1e-12, "{wave:?} at {n}: {}", y[n]);
        }
    };
    expect(LfoWave::Square, 1.0, -1.0);
    // The rising saw is `2 p - 1`: p = 100/480 and 300/480.
    expect(
        LfoWave::Sawtooth,
        2.0 * 100.0 / 480.0 - 1.0,
        2.0 * 300.0 / 480.0 - 1.0,
    );
    expect(
        LfoWave::SawtoothDown,
        1.0 - 2.0 * 100.0 / 480.0,
        1.0 - 2.0 * 300.0 / 480.0,
    );
}

/// `advance(n)` leaves the LFO and the depth ramp where `n` frames of processing would, bit for bit,
/// whatever the input of those frames: `advance(n)` then a block renders the same bits as a block of
/// `n` frames then the block, at every `n` before, inside and after the depth's flight, on both waves
/// and with the depth ramp still moving (4800 steps).
#[test]
fn advance_is_the_frames_it_stands_for() {
    let heard = noise(100, 1);
    let next = noise(2_000, 2);
    for wave in [LfoWave::Sine, LfoWave::Triangle] {
        for n in [0usize, 1, 97, 1_000, 4_800, 48_000, 1_000_003] {
            let make = || {
                let mut t = Tremolo::new(
                    ChannelCount::MONO,
                    RATE,
                    wave,
                    &controls(7.3, 0.2),
                    Samples::new(4_800),
                );
                t.retarget(&controls(11.0, 0.9));
                t
            };
            let play = |t: &mut Tremolo, x: &[f64]| {
                render(
                    ChannelCount::MONO,
                    ChannelCount::MONO,
                    x,
                    x.len().max(1),
                    |_, b| t.process(b).unwrap(),
                )
            };
            let mut skipped = make();
            play(&mut skipped, &heard);
            skipped.advance(Samples::new(n));
            let got = play(&mut skipped, &next);

            let mut run = make();
            play(&mut run, &heard);
            play(&mut run, &vec![1.0; n]);
            let want = play(&mut run, &next);

            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{wave:?} advance({n})"
            );
        }
    }
}
