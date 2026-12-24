use super::*;
use core::f64::consts::TAU;
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{channel, noise, render};
use tutti_dsp_interpolation::Offset;
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Db;

const RATE: SampleRate = SampleRate::HZ_48000;

/// `process` with signals of zeros: the controls alone.
trait Still {
    fn still<F: Float>(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch>;
}

impl Still for Tremolo {
    fn still<F: Float>(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let zeros = vec![F::ZERO; block.frames().get()];
        let rate = Modulation {
            law: Offset::Octaves,
            frames: &zeros,
        };
        let depth = Modulation {
            law: Offset::Linear,
            frames: &zeros,
        };
        self.process(TremoloSignals { rate, depth }, block)
    }
}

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
        |_, b| t.still(b).unwrap(),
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
        |_, b| t.still(b).unwrap(),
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
        |_, b| t.still(b).unwrap(),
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
        t.still(b).unwrap()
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
        |_, b| t.still(b).unwrap(),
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
                t.still(b).unwrap();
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
            t.still(b).unwrap();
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
            t.still(b).unwrap();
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
        |_, b| t.still(b).unwrap(),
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
        |_, b| t.still(b).unwrap(),
    );
    t.retarget(&controls(90.0, 1.0));
    let second = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 100],
        100,
        |_, b| t.still(b).unwrap(),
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
fn restart_puts_the_wave_back_at_its_start() {
    let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(100.0, 1.0));
    let first = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 200],
        200,
        |_, b| t.still(b).unwrap(),
    );
    t.restart();
    let again = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 200],
        200,
        |_, b| t.still(b).unwrap(),
    );
    assert_eq!(first, again);
}

/// A restart after a retarget is a fresh tremolo at the new rate: the wave starts over at the new rate.
#[test]
fn restart_after_a_retarget_is_fresh_at_the_new_rate() {
    let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(40.0, 1.0));
    t.retarget(&controls(90.0, 1.0));
    t.jump_to_target();
    let _ = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 123],
        123,
        |_, b| {
            t.still(b).unwrap();
        },
    );
    t.restart();
    let again = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 200],
        200,
        |_, b| {
            t.still(b).unwrap();
        },
    );
    let mut fresh = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(90.0, 1.0));
    let want = render(
        ChannelCount::MONO,
        ChannelCount::MONO,
        &[1.0f64; 200],
        200,
        |_, b| {
            fresh.still(b).unwrap();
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
        t.still(b).unwrap()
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
    assert!(t.still(&mut block).is_err());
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
        |_, b| t.still(b).unwrap(),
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
        |_, b| t.still(b).unwrap(),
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
            |_, b| t.still(b).unwrap(),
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
            let fresh_tremolo = || {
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
                    |_, b| t.still(b).unwrap(),
                )
            };
            let mut skipped = fresh_tremolo();
            play(&mut skipped, &heard);
            skipped.advance(Samples::new(n));
            let got = play(&mut skipped, &next);

            let mut run = fresh_tremolo();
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

/// One call on a mono block of ones, so the output is the gain, with `rate` (in octaves) and
/// `depth` as the offsets.
fn gain(t: &mut Tremolo, rate: &[f64], depth: &[f64]) -> Vec<f64> {
    let w = ChannelCount::MONO;
    render(w, w, &vec![1.0; rate.len()], rate.len(), |_, b| {
        let rate = Modulation {
            law: Offset::Octaves,
            frames: rate,
        };
        let depth = Modulation {
            law: Offset::Linear,
            frames: depth,
        };
        t.process(TremoloSignals { rate, depth }, b).unwrap();
    })
}

/// `1 - (|d| - d sin(2 pi p)) / 2` at each frame, `p` the sum of the steps of the frames before it,
/// for the rate in hertz and the depth of each frame.
fn gains_of_frames(frames: impl IntoIterator<Item = (f64, f64)>) -> Vec<f64> {
    let mut phase = 0.0f64;
    frames
        .into_iter()
        .map(|(rate, d)| {
            let u = (core::f64::consts::TAU * phase).sin();
            phase = (phase + rate / RATE.get()).rem_euclid(1.0);
            1.0 - (d.abs() - d * u) * 0.5
        })
        .collect()
}

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (n, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() < 1e-9, "frame {n}: {a} for {b}");
    }
}

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|x| x.to_bits()).collect()
}

fn moving(frames: usize, amount: f64) -> Vec<f64> {
    (0..frames)
        .map(|n| amount * (n as f64 * 0.013).sin())
        .collect()
}

fn sine_tremolo(rate: f64, d: f64) -> Tremolo {
    tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(rate, d))
}

#[test]
fn every_frame_of_the_offsets_follows_its_law() {
    let (rates, depths) = (moving(900, 1.0), moving(900, 0.4));
    let y = gain(&mut sine_tremolo(200.0, 0.5), &rates, &depths);
    let want = gains_of_frames(
        rates
            .iter()
            .zip(&depths)
            .map(|(r, d)| (200.0 * r.exp2(), 0.5 + d)),
    );
    assert_close(&y, &want);
}

/// A step of an octave at frame 100: the wave runs at 1 kHz up to there and at 2 kHz from there,
/// with no jump.
#[test]
fn a_step_of_the_rate_offset_bends_the_phase_at_its_frame() {
    let rates: Vec<f64> = (0..300).map(|n| f64::from(u8::from(n >= 100))).collect();
    let y = gain(&mut sine_tremolo(1_000.0, 1.0), &rates, &[0.0; 300]);
    let want: Vec<f64> = (0..300)
        .map(|n| {
            let cycles = if n <= 100 {
                n as f64 / 48.0
            } else {
                100.0 / 48.0 + (n - 100) as f64 / 24.0
            };
            0.5 + 0.5 * (core::f64::consts::TAU * cycles).sin()
        })
        .collect();
    assert_close(&y, &want);
}

/// The depth offset is added to the depth where its ramp is, and is not ramped itself: at rate 0 the
/// wave is 0 and the gain is `1 - d / 2`.
#[test]
fn the_depth_offset_is_added_to_the_ramp_and_is_not_smoothed() {
    let mut t = Tremolo::new(
        ChannelCount::MONO,
        RATE,
        LfoWave::Sine,
        &controls(0.0, 0.0),
        Samples::new(8),
    );
    t.retarget(&controls(0.0, 0.8));
    let offsets: Vec<f64> = (0..16).map(|n| if n < 4 { 0.0 } else { 0.1 }).collect();
    let y = gain(&mut t, &[0.0; 16], &offsets);
    let want: Vec<f64> = offsets
        .iter()
        .enumerate()
        .map(|(n, o)| 1.0 - (0.1 * (n + 1).min(8) as f64 + o) / 2.0)
        .collect();
    assert_close(&y, &want);
}

#[test]
fn a_frame_that_is_not_finite_is_the_control() {
    let bad = [
        1.0,
        f64::NAN,
        f64::INFINITY,
        1.0,
        f64::NEG_INFINITY,
        1.0,
        0.0,
    ];
    let depths = [
        f64::NAN,
        0.25,
        f64::NEG_INFINITY,
        0.25,
        f64::INFINITY,
        0.25,
        0.0,
    ];
    let y = gain(&mut sine_tremolo(3_000.0, 0.5), &bad, &depths);
    let want = [
        (6e3, 0.5),
        (3e3, 0.75),
        (3e3, 0.5),
        (6e3, 0.75),
        (3e3, 0.5),
        (6e3, 0.75),
        (3e3, 0.5),
    ];
    assert_close(&y, &gains_of_frames(want));
}

/// The depth's sum is clamped into `-1..=1` and the rate's into half the sample rate either way.
#[test]
fn the_sums_are_clamped_at_both_ends() {
    for (offset, clamped) in [(5.0, 1.0), (-5.0, -1.0)] {
        let y = gain(&mut sine_tremolo(1_000.0, 0.5), &[0.0; 96], &[offset; 96]);
        assert_close(&y, &gains_of_frames([(1_000.0, clamped); 96]));
    }
    // The first frame leaves the phase at an eighth of a cycle; 8 kHz in octaves of -30 kHz would be
    // another wave than half the sample rate.
    for rate in [6_000.0, -6_000.0] {
        let mut rates = [3.0; 9];
        rates[0] = 0.0;
        let y = gain(&mut sine_tremolo(rate, 1.0), &rates, &[0.0; 9]);
        let top = 24_000.0f64.copysign(rate);
        let mut want = [(top, 1.0); 9];
        want[0] = (rate, 1.0);
        assert_close(&y, &gains_of_frames(want));
    }
}

#[test]
fn a_signal_shorter_than_the_block_is_refused_and_nothing_runs() {
    let mut t = sine_tremolo(1_000.0, 0.5);
    let input = [1.0f64; 8];
    let mut output = [7.0f64; 8];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    let want = Err(BlockMismatch::Frames {
        expected: Samples::new(8),
        found: Samples::new(7),
    });
    for (rate_len, depth_len) in [(7, 8), (8, 7)] {
        for value in [0.0, 0.5] {
            let (r, d) = (vec![value; rate_len], vec![value; depth_len]);
            let signals = TremoloSignals {
                rate: Modulation {
                    law: Offset::Octaves,
                    frames: &r,
                },
                depth: Modulation {
                    law: Offset::Linear,
                    frames: &d,
                },
            };
            assert_eq!(t.process(signals, &mut block), want);
        }
    }
    assert_eq!(output, [7.0; 8]);
    assert_eq!(
        gain(&mut t, &[0.0; 8], &[0.0; 8]),
        gain(&mut sine_tremolo(1_000.0, 0.5), &[0.0; 8], &[0.0; 8])
    );
}

/// Both channels take each frame's gain, and every cut gives the same bits, through a depth ramp.
#[test]
fn any_cut_of_moving_offsets_renders_the_same_bits_and_the_channels_agree() {
    let w = ChannelCount::STEREO;
    let x = vec![1.0f64; 2 * 1_536];
    let (rates, depths) = (moving(1_536, 1.0), moving(1_536, 0.4));
    let run = |cut: usize| {
        let mut t = Tremolo::new(
            w,
            RATE,
            LfoWave::Sine,
            &controls(300.0, 0.0),
            Samples::new(700),
        );
        t.retarget(&controls(300.0, 0.6));
        render(w, w, &x, cut, |frames, b| {
            let rate = Modulation {
                law: Offset::Octaves,
                frames: &rates[frames.clone()],
            };
            let depth = Modulation {
                law: Offset::Linear,
                frames: &depths[frames],
            };
            t.process(TremoloSignals { rate, depth }, b).unwrap();
        })
    };
    let whole = run(1_536);
    assert_eq!(channel(&whole, w, 0), channel(&whole, w, 1));
    let want = gains_of_frames(
        rates
            .iter()
            .zip(&depths)
            .enumerate()
            .map(|(n, (r, d))| (300.0 * r.exp2(), 0.6 * (n + 1).min(700) as f64 / 700.0 + d)),
    );
    assert_close(channel(&whole, w, 1), &want);
    for cut in [1, 17, 64, 512] {
        assert_eq!(bits(&run(cut)), bits(&whole), "cut {cut}");
    }
}

/// A NaN frame moves nothing and takes the call to the loop that reads the signals: its bits are
/// those of the loop that reads none.
#[test]
fn the_loop_with_a_signal_and_the_loop_without_give_the_same_bits() {
    let zeros = [0.0; 500];
    let mut nans = zeros;
    nans[499] = f64::NAN;
    for wave in [LfoWave::Sine, LfoWave::Square, LfoWave::Sawtooth] {
        let mut a = tremolo(ChannelCount::MONO, wave, &controls(1_234.5, 0.0));
        a.retarget(&controls(1_234.5, -0.7));
        let mut b = a.clone();
        for round in 0..3 {
            let (rate, depth) = if round == 1 {
                (&nans, &zeros)
            } else {
                (&zeros, &nans)
            };
            assert_eq!(
                bits(&gain(&mut a, &zeros, &zeros)),
                bits(&gain(&mut b, rate, depth))
            );
        }
    }
}

/// After a call with offsets the wave runs on at the control's rate, with signals of zeros and
/// through [`Tremolo::advance`].
#[test]
fn after_a_moving_offset_the_wave_is_at_the_control_again() {
    let mut rates = moving(100, 1.0);
    rates.resize(300, 0.0);
    let zeros = [0.0; 300];
    let whole = gain(&mut sine_tremolo(1_000.0, 0.5), &rates, &zeros);
    let mut t = sine_tremolo(1_000.0, 0.5);
    let _ = gain(&mut t, &rates[..100], &zeros[..100]);
    let mut skipped = t.clone();
    assert_eq!(
        bits(&gain(&mut t, &rates[100..], &zeros[100..])),
        bits(&whole[100..])
    );
    skipped.advance(Samples::new(150));
    assert_eq!(
        bits(&gain(&mut skipped, &rates[250..], &zeros[250..])),
        bits(&whole[250..])
    );
}

/// Once its glide of 10 ms is over, `locate(x)` has put the LFO where running to `x` cycles does,
/// and it leaves the depth's controls where they were.
#[test]
fn locate_puts_the_wave_at_a_position_and_leaves_the_depth() {
    // 750 Hz at 48 kHz is 64 frames a cycle, so 208 frames are 3.25 cycles exactly.
    let fresh = || {
        let w = ChannelCount::MONO;
        Tremolo::new(
            w,
            RATE,
            LfoWave::Sine,
            &controls(750.0, 0.2),
            Samples::new(32),
        )
    };
    let next = noise(500, 2);
    let play = |t: &mut Tremolo, x: &[f64]| {
        let w = ChannelCount::MONO;
        render(w, w, x, x.len(), |_, b| t.still(b).unwrap())
    };
    let mut located = fresh();
    play(&mut located, &noise(37, 1));
    located.retarget(&controls(750.0, 0.9));
    located.locate(3.25);
    let mut run = fresh();
    play(&mut run, &noise(208, 1));
    run.retarget(&controls(750.0, 0.9));
    // 480 frames of glide.
    let glide = noise(480, 3);
    play(&mut located, &glide);
    play(&mut run, &glide);
    assert_eq!(
        bits(&play(&mut located, &next)),
        bits(&play(&mut run, &next))
    );
}

/// The gain over `frames` frames of a source of ones, `before` called with each frame's number.
fn stepped(
    t: &mut Tremolo,
    frames: usize,
    mut before: impl FnMut(&mut Tremolo, usize),
) -> Vec<f64> {
    let w = ChannelCount::MONO;
    (0..frames)
        .map(|n| {
            before(t, n);
            render(w, w, &[1.0f64], 1, |_, b| t.still(b).unwrap())[0]
        })
        .collect()
}

/// Following every frame, the wave reads each position given, to the bit of a `locate` whose glide
/// is ended.
#[test]
fn following_every_frame_reads_the_wave_at_each_position() {
    let fresh = || tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(100.0, 0.8));
    // Positions the LFO's own rate does not give.
    let at = |n: usize| (n * n % 977) as f64 / 977.0;
    let got = stepped(&mut fresh(), 400, |t, n| t.follow(at(n)));
    let want = stepped(&mut fresh(), 400, |t, n| {
        t.locate(at(n));
        t.jump_to_target();
    });
    assert_eq!(bits(&got), bits(&want));
    for (n, &y) in got.iter().enumerate() {
        let gain = 1.0 - 0.8 * (1.0 - (TAU * at(n)).sin()) / 2.0;
        assert!((y - gain).abs() < 1e-12, "frame {n}: {y}");
    }
}

/// A depth on its ramp goes on as it does with no `follow`.
#[test]
fn following_leaves_the_depth_on_its_ramp() {
    // 750 Hz at 48 kHz is 64 frames a cycle, so each position is exact.
    let start = || {
        let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(750.0, 0.2));
        t.retarget(&controls(750.0, 0.9));
        t
    };
    let followed = stepped(&mut start(), 64, |t, n| t.follow(n as f64 / 64.0));
    let ran = stepped(&mut start(), 64, |_, _| {});
    assert_eq!(bits(&followed), bits(&ran));
}

/// A glide of a `locate` in flight ends where it would with no `follow`.
#[test]
fn following_leaves_a_glide_in_flight() {
    let start = || {
        let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(750.0, 0.9));
        t.locate(0.25);
        t
    };
    let followed = stepped(&mut start(), 600, |t, n| t.follow(0.25 + n as f64 / 64.0));
    let ran = stepped(&mut start(), 600, |_, _| {});
    assert_eq!(bits(&followed), bits(&ran));
}

/// The largest step from one frame to the next of the gain, over 100 ms of a tremolo of `wave` at
/// 5 Hz and full depth that is located half a cycle and more away every `every` frames. `drive`
/// is a depth offset of every frame.
fn largest_step(wave: LfoWave, every: Option<usize>, drive: f64) -> f64 {
    let mut t = tremolo(ChannelCount::MONO, wave, &controls(5.0, 1.0));
    let mut y = Vec::new();
    for block in 0..100 {
        if let Some(every) = every
            && block % every == 0
            && block > 0
        {
            t.locate(block as f64 * 0.37 + 0.5);
        }
        let zeros = [0.0f64; 48];
        let depths = [drive; 48];
        let signals = TremoloSignals {
            rate: Modulation {
                law: Offset::Octaves,
                frames: &zeros,
            },
            depth: Modulation {
                law: Offset::Linear,
                frames: &depths,
            },
        };
        let mut out = [0.0f64; 48];
        let ones = [1.0f64; 48];
        let mut b = Block::new(Planes::mono(&ones), PlanesMut::mono(&mut out)).unwrap();
        t.process(signals, &mut b).unwrap();
        y.extend_from_slice(&out);
    }
    y.windows(2).fold(0.0, |m, w| m.max((w[1] - w[0]).abs()))
}

/// A locate does not step the gain: whatever the moment, a glide in flight included, the largest
/// step is the wave's own and `|depth| / n` more, `n` the 480 frames of the glide.
#[test]
fn a_locate_moves_the_gain_no_faster_than_the_stated_bound() {
    for wave in [LfoWave::Sine, LfoWave::Triangle] {
        for drive in [0.0, -0.2] {
            let still = largest_step(wave, None, drive);
            for every in [3, 7, 25] {
                let located = largest_step(wave, Some(every), drive);
                assert!(
                    located <= still + 1.0 / 480.0 + 1e-12,
                    "{wave:?} {every} {drive}: {located} against {still}"
                );
                assert!(located > still, "the locates were heard");
            }
        }
    }
}

/// During the glide the gain is that of the new wave and the old position's distance from it,
/// falling in a line over 480 frames; the depth's ramp runs as it did. `jump_to_target` ends it.
#[test]
fn the_glide_falls_in_a_line_from_where_the_wave_was() {
    // 100 Hz is 480 frames a cycle: 120 frames in, the sine is at its peak.
    let fresh = || tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(100.0, 1.0));
    let play = |t: &mut Tremolo, frames: usize| {
        let w = ChannelCount::MONO;
        render(w, w, &vec![1.0f64; frames], frames, |_, b| {
            t.still(b).unwrap()
        })
    };
    let mut t = fresh();
    play(&mut t, 120);
    // To the trough: the offset is 1 - -1.
    t.locate(0.75);
    let y = play(&mut t, 600);
    for (n, &y) in y.iter().enumerate() {
        let wave = (TAU * (0.75 + n as f64 / 480.0)).sin();
        let offset = 2.0 * (1.0 - (n + 1) as f64 / 480.0).max(0.0);
        let u = (wave + offset).clamp(-1.0, 1.0);
        assert!((y - (1.0 - (1.0 - u) / 2.0)).abs() < 1e-9, "frame {n}: {y}");
    }
    let mut jumped = fresh();
    play(&mut jumped, 120);
    jumped.locate(0.75);
    jumped.jump_to_target();
    assert!(play(&mut jumped, 1)[0].abs() < 1e-12);
}

/// `advance` moves a glide as the frames do.
#[test]
fn advance_moves_a_glide_as_processing_does() {
    let start = || {
        let mut t = tremolo(ChannelCount::MONO, LfoWave::Sine, &controls(100.0, 1.0));
        t.locate(0.25);
        t
    };
    let play = |t: &mut Tremolo, frames: usize| {
        let w = ChannelCount::MONO;
        render(w, w, &vec![1.0f64; frames], frames, |_, b| {
            t.still(b).unwrap()
        })
    };
    let mut ran = start();
    play(&mut ran, 200);
    let mut advanced = start();
    advanced.advance(Samples::new(200));
    assert_eq!(bits(&play(&mut advanced, 400)), bits(&play(&mut ran, 400)));
}
