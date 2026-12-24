use super::*;
use core::f64::consts::{FRAC_PI_4, TAU};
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

impl Still for AutoPan {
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
        self.process(AutoPanSignals { rate, depth }, block)
    }
}
const STEREO: ChannelCount = ChannelCount::STEREO;

fn controls(rate: f64, d: f64) -> AutoPanControls {
    AutoPanControls {
        rate: Hz::new(rate),
        depth: Bipolar::new(d).unwrap(),
    }
}

fn pan(wave: LfoWave, controls: &AutoPanControls) -> AutoPan {
    AutoPan::new(RATE, wave, controls, Samples::new(16))
}

/// A source in both channels: the left and right outputs of each frame.
fn gains(pan: &mut AutoPan, frames: usize) -> (Vec<f64>, Vec<f64>) {
    let y = render(STEREO, STEREO, &vec![1.0f64; 2 * frames], frames, |_, b| {
        pan.still(b).unwrap()
    });
    (
        channel(&y, STEREO, 0).to_vec(),
        channel(&y, STEREO, 1).to_vec(),
    )
}

/// The left and right gains over `frames` frames, `before` called with each frame's number.
fn stepped(
    pan: &mut AutoPan,
    frames: usize,
    mut before: impl FnMut(&mut AutoPan, usize),
) -> Vec<u64> {
    (0..frames)
        .flat_map(|n| {
            before(pan, n);
            let (left, right) = gains(pan, 1);
            [left[0].to_bits(), right[0].to_bits()]
        })
        .collect()
}

/// Following every frame, the wave reads each position given, to the bit of a `locate` whose glide
/// is ended.
#[test]
fn following_every_frame_reads_the_wave_at_each_position() {
    let fresh = || pan(LfoWave::Sine, &controls(100.0, 0.8));
    let at = |n: usize| (n * n % 977) as f64 / 977.0;
    let got = stepped(&mut fresh(), 400, |p, n| p.follow(at(n)));
    let want = stepped(&mut fresh(), 400, |p, n| {
        p.locate(at(n));
        p.jump_to_target();
    });
    assert_eq!(got, want);
    // The wave moved: the gains are not those of the LFO run on at its rate.
    assert_ne!(got, stepped(&mut fresh(), 400, |_, _| {}));
}

/// A depth on its ramp goes on as it does with no `follow`.
#[test]
fn following_leaves_the_depth_on_its_ramp() {
    // 750 Hz at 48 kHz is 64 frames a cycle, so each position is exact.
    let start = || {
        let mut p = pan(LfoWave::Sine, &controls(750.0, 0.2));
        p.retarget(&controls(750.0, 0.9));
        p
    };
    let followed = stepped(&mut start(), 64, |p, n| p.follow(n as f64 / 64.0));
    assert_eq!(followed, stepped(&mut start(), 64, |_, _| {}));
}

/// A glide of a `locate` in flight ends where it would with no `follow`.
#[test]
fn following_leaves_a_glide_in_flight() {
    let start = || {
        let mut p = pan(LfoWave::Sine, &controls(750.0, 0.9));
        p.locate(0.25);
        p
    };
    let followed = stepped(&mut start(), 600, |p, n| p.follow(0.25 + n as f64 / 64.0));
    assert_eq!(followed, stepped(&mut start(), 600, |_, _| {}));
}

/// The equal-power law: the squares of the two gains sum to 1 at every frame of every sweep, at
/// any depth, so the power of a source in both channels does not move.
#[test]
fn the_gains_keep_constant_power_across_the_sweep() {
    for wave in [LfoWave::Sine, LfoWave::Triangle] {
        for d in [0.0, 0.3, 1.0] {
            let (l, r) = gains(&mut pan(wave, &controls(37.0, d)), 4_000);
            for (n, (l, r)) in l.iter().zip(&r).enumerate() {
                assert!(
                    (l * l + r * r - 1.0).abs() < 1e-12,
                    "{wave:?} depth {d} frame {n}"
                );
            }
        }
    }
}

/// The gains are `cos` and `sin` of `pi/4 (1 + d u)` for the sine `u` at each frame.
#[test]
fn the_gains_are_the_cosine_and_sine_of_the_position() {
    let (l, r) = gains(&mut pan(LfoWave::Sine, &controls(100.0, 0.6)), 480);
    for n in 0..480 {
        let u = (TAU * 100.0 * n as f64 / 48_000.0).sin();
        let theta = FRAC_PI_4 * (1.0 + 0.6 * u);
        assert!(
            (l[n] - theta.cos()).abs() < 1e-12 && (r[n] - theta.sin()).abs() < 1e-12,
            "frame {n}"
        );
    }
}

/// At the centre each side is the square root of one half, -3 dB; at the ends of a full sweep the
/// source is entirely in one channel.
#[test]
fn the_centre_is_minus_three_decibels_and_the_ends_are_hard() {
    let (l, r) = gains(&mut pan(LfoWave::Sine, &controls(100.0, 1.0)), 480);
    let half = 0.5f64.sqrt();
    assert!((l[0] - half).abs() < 1e-12 && (r[0] - half).abs() < 1e-12);
    // A quarter cycle in the position is 1: hard right; three quarters in, hard left.
    assert!(l[120].abs() < 1e-12 && (r[120] - 1.0).abs() < 1e-12);
    assert!((l[360] - 1.0).abs() < 1e-12 && r[360].abs() < 1e-12);
}

/// Depth 0 holds the centre.
#[test]
fn depth_zero_holds_the_centre() {
    let (l, r) = gains(&mut pan(LfoWave::Sine, &controls(5.0, 0.0)), 300);
    let half = 0.5f64.sqrt();
    assert!(l.iter().chain(&r).all(|g| (g - half).abs() < 1e-12));
}

/// Each channel is scaled by its own gain: a signal in the left alone has nothing in the right.
#[test]
fn a_channel_is_scaled_by_its_own_gain() {
    let mut p = pan(LfoWave::Sine, &controls(100.0, 1.0));
    let mut x = vec![0.0f64; 2 * 480];
    x[..480].fill(1.0);
    let y = render(STEREO, STEREO, &x, 480, |_, b| p.still(b).unwrap());
    assert!(channel(&y, STEREO, 1).iter().all(|&v| v == 0.0));
    assert!((channel(&y, STEREO, 0)[360] - 1.0).abs() < 1e-12);
}

/// Any cut gives the bits of one call, with a retarget at a frame the cuts share (frame 100) and the
/// depth ramp still in flight at the cut.
#[test]
fn any_cut_into_blocks_renders_the_same_bits() {
    let x = tutti_dsp_fixtures::planar(2, 200);
    let run = |cut: usize| {
        let mut p = AutoPan::new(
            RATE,
            LfoWave::Triangle,
            &controls(9.0, 0.2),
            Samples::new(200),
        );
        render(STEREO, STEREO, &x, cut, |frames, b| {
            if frames.start == 100 {
                p.retarget(&controls(13.0, 1.0));
            }
            p.still(b).unwrap();
        })
    };
    // Two calls with the retarget between them.
    let whole = run(100);
    for cut in [1, 2, 4, 5, 10, 20, 25, 50] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
}

/// A depth sent again before every block is the target already set, so the ramp lands in `steps`.
#[test]
fn a_depth_sent_again_every_block_lands_in_the_steps() {
    let mut p = AutoPan::new(RATE, LfoWave::Sine, &controls(100.0, 0.0), Samples::new(64));
    let y = render(STEREO, STEREO, &vec![1.0f64; 2 * 128], 16, |_, b| {
        p.retarget(&controls(100.0, 1.0));
        p.still(b).unwrap();
    });
    for n in 63..128 {
        let u = (TAU * 100.0 * n as f64 / 48_000.0).sin();
        let theta = FRAC_PI_4 * (1.0 + u);
        assert!(
            (channel(&y, STEREO, 0)[n] - theta.cos()).abs() < 1e-12,
            "frame {n}"
        );
    }
}

/// A rate that is not finite is not taken: the LFO runs on at the one it had.
#[test]
fn a_rate_that_is_not_finite_is_not_taken() {
    let mut p = pan(LfoWave::Sine, &controls(100.0, 1.0));
    for rate in [f64::NAN, f64::INFINITY] {
        p.retarget(&controls(rate, 1.0));
    }
    let (_, r) = gains(&mut p, 480);
    // A quarter of a cycle of the 100 Hz it had: hard right.
    assert!((r[120] - 1.0).abs() < 1e-12);
}

/// A restart after a retarget is a fresh auto-pan at the new rate.
#[test]
fn restart_after_a_retarget_is_fresh_at_the_new_rate() {
    let mut p = pan(LfoWave::Sine, &controls(40.0, 1.0));
    p.retarget(&controls(90.0, 1.0));
    let _ = gains(&mut p, 123);
    p.restart();
    let mut fresh = pan(LfoWave::Sine, &controls(90.0, 1.0));
    assert_eq!(gains(&mut p, 200), gains(&mut fresh, 200));
}

/// A new depth is a line over the `steps` and lands on its target.
#[test]
fn a_new_depth_ramps_in_a_line_and_lands() {
    let mut p = AutoPan::new(RATE, LfoWave::Sine, &controls(100.0, 0.0), Samples::new(8));
    p.retarget(&controls(100.0, 1.0));
    let (l, r) = gains(&mut p, 64);
    for n in 0..64 {
        let d = ((n + 1).min(8) as f64) / 8.0;
        let u = (TAU * 100.0 * n as f64 / 48_000.0).sin();
        let theta = FRAC_PI_4 * (1.0 + d * u);
        assert!(
            (l[n] - theta.cos()).abs() < 1e-12 && (r[n] - theta.sin()).abs() < 1e-12,
            "frame {n}"
        );
    }
}

#[test]
fn restart_puts_the_wave_back_at_the_centre() {
    let mut p = pan(LfoWave::Sine, &controls(100.0, 1.0));
    let first = gains(&mut p, 200);
    p.restart();
    assert_eq!(gains(&mut p, 200), first);
}

#[test]
fn a_block_that_is_not_stereo_is_refused() {
    let mut p = pan(LfoWave::Sine, &AutoPanControls::DEFAULT);
    let input = [1.0f32; 8];
    let mut output = [7.0f32; 8];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::MONO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
    )
    .unwrap();
    assert!(p.still(&mut block).is_err());
    assert_eq!(output, [7.0; 8]);
}

#[test]
fn it_has_no_latency_and_no_tail() {
    let p = pan(LfoWave::Sine, &AutoPanControls::DEFAULT);
    assert_eq!(
        (p.latency(), p.tail(TAIL_FLOOR), p.tail(Db::new(-120.0))),
        (Latency::ZERO, Tail::None, Tail::None)
    );
}

/// The `f32` pair keeps constant power to the precision of the float.
#[test]
fn constant_power_holds_in_f32() {
    let mut p = pan(LfoWave::Sine, &controls(11.0, 1.0));
    let y = render(STEREO, STEREO, &vec![1.0f32; 2 * 2_000], 256, |_, b| {
        p.still(b).unwrap()
    });
    let (l, r) = (channel(&y, STEREO, 0), channel(&y, STEREO, 1));
    assert!(
        l.iter()
            .zip(r)
            .all(|(l, r)| (l * l + r * r - 1.0).abs() < 2e-6)
    );
}

/// A negative depth sweeps the opposite way: the left gain of `-d` is the right gain of `d`.
#[test]
fn a_negative_depth_sweeps_the_opposite_way() {
    let (l, r) = gains(&mut pan(LfoWave::Sine, &controls(100.0, 0.7)), 480);
    let (l2, r2) = gains(&mut pan(LfoWave::Sine, &controls(100.0, -0.7)), 480);
    for n in 0..480 {
        assert!(
            (l[n] - r2[n]).abs() < 1e-12 && (r[n] - l2[n]).abs() < 1e-12,
            "frame {n}"
        );
    }
    // A quarter cycle in, the sine is at its peak: depth -1 puts the source hard left.
    let (left, right) = gains(&mut pan(LfoWave::Sine, &controls(100.0, -1.0)), 121);
    assert!((left[120] - 1.0).abs() < 1e-12 && right[120].abs() < 1e-12);
}

/// A saw sweeps the position linearly with the phase: `p = d (2 phase - 1)`, so a quarter cycle in,
/// the position is `-1/2` and the gains `cos` and `sin` of `pi/4 (1 + p)`.
#[test]
fn a_saw_sweeps_the_position_with_the_phase() {
    let (l, r) = gains(&mut pan(LfoWave::Sawtooth, &controls(100.0, 1.0)), 481);
    let theta = FRAC_PI_4 * 0.5;
    assert!((l[120] - theta.cos()).abs() < 1e-12 && (r[120] - theta.sin()).abs() < 1e-12);
}

/// `advance(n)` leaves the LFO and the depth ramp where `n` frames of processing would, bit for bit,
/// whatever the input of those frames: `advance(n)` then a block renders the same bits as a block of
/// `n` frames then the block, at every `n` before, inside and after the depth's flight, on both waves
/// and with the depth ramp still moving (4800 steps).
#[test]
fn advance_is_the_frames_it_stands_for() {
    let heard = noise(2 * 100, 1);
    let next = noise(2 * 2_000, 2);
    for wave in [LfoWave::Sine, LfoWave::Triangle] {
        for n in [0usize, 1, 97, 1_000, 4_800, 48_000, 1_000_003] {
            let fresh_auto_pan = || {
                let mut p = AutoPan::new(RATE, wave, &controls(0.7, 0.2), Samples::new(4_800));
                p.retarget(&controls(1.9, 0.9));
                p
            };
            let play = |p: &mut AutoPan, x: &[f64]| {
                render(STEREO, STEREO, x, (x.len() / 2).max(1), |_, b| {
                    p.still(b).unwrap()
                })
            };
            let mut skipped = fresh_auto_pan();
            play(&mut skipped, &heard);
            skipped.advance(Samples::new(n));
            let got = play(&mut skipped, &next);

            let mut run = fresh_auto_pan();
            play(&mut run, &heard);
            play(&mut run, &vec![1.0; 2 * n]);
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

/// One call on a stereo block of ones, so the two channels are the two gains, with `rate` (in
/// octaves) and `depth` as the offsets.
fn driven(p: &mut AutoPan, rate: &[f64], depth: &[f64]) -> Vec<f64> {
    render(
        STEREO,
        STEREO,
        &vec![1.0; 2 * rate.len()],
        rate.len(),
        |_, b| {
            let rate = Modulation {
                law: Offset::Octaves,
                frames: rate,
            };
            let depth = Modulation {
                law: Offset::Linear,
                frames: depth,
            };
            p.process(AutoPanSignals { rate, depth }, b).unwrap();
        },
    )
}

/// `cos` and `sin` of `pi/4 (1 + d sin(2 pi p))` at each frame, `p` the sum of the steps of the
/// frames before it, for the rate in hertz and the depth of each frame: the left channel, then the
/// right.
fn pan_of_frames(frames: impl IntoIterator<Item = (f64, f64)>) -> Vec<f64> {
    let mut phase = 0.0f64;
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for (rate, d) in frames {
        let theta = FRAC_PI_4 * (1.0 + d * (TAU * phase).sin());
        phase = (phase + rate / RATE.get()).rem_euclid(1.0);
        left.push(theta.cos());
        right.push(theta.sin());
    }
    left.extend(right);
    left
}

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (n, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() < 1e-9, "sample {n}: {a} for {b}");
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

fn sine_pan(rate: f64, d: f64) -> AutoPan {
    pan(LfoWave::Sine, &controls(rate, d))
}

#[test]
fn every_frame_of_the_offsets_follows_its_law() {
    let (rates, depths) = (moving(900, 1.0), moving(900, 0.4));
    let y = driven(&mut sine_pan(200.0, 0.5), &rates, &depths);
    let want = pan_of_frames(
        rates
            .iter()
            .zip(&depths)
            .map(|(r, d)| (200.0 * r.exp2(), 0.5 + d)),
    );
    assert_close(&y, &want);
}

/// The depth offset is added to the depth where its ramp is, and is not ramped itself.
#[test]
fn the_depth_offset_is_added_to_the_ramp_and_is_not_smoothed() {
    let mut p = AutoPan::new(
        RATE,
        LfoWave::Sine,
        &controls(1_000.0, 0.0),
        Samples::new(8),
    );
    p.retarget(&controls(1_000.0, 0.8));
    let offsets: Vec<f64> = (0..16).map(|n| if n < 4 { 0.0 } else { 0.1 }).collect();
    let y = driven(&mut p, &[0.0; 16], &offsets);
    let want = pan_of_frames(
        offsets
            .iter()
            .enumerate()
            .map(|(n, o)| (1_000.0, 0.1 * (n + 1).min(8) as f64 + o)),
    );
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
    let y = driven(&mut sine_pan(3_000.0, 0.5), &bad, &depths);
    let want = [
        (6e3, 0.5),
        (3e3, 0.75),
        (3e3, 0.5),
        (6e3, 0.75),
        (3e3, 0.5),
        (6e3, 0.75),
        (3e3, 0.5),
    ];
    assert_close(&y, &pan_of_frames(want));
}

/// The depth's sum is clamped into `-1..=1` and the rate's into half the sample rate either way.
#[test]
fn the_sums_are_clamped_at_both_ends() {
    for (offset, clamped) in [(5.0, 1.0), (-5.0, -1.0)] {
        let y = driven(&mut sine_pan(1_000.0, 0.5), &[0.0; 96], &[offset; 96]);
        assert_close(&y, &pan_of_frames([(1_000.0, clamped); 96]));
    }
    for rate in [6_000.0, -6_000.0] {
        let mut rates = [3.0; 9];
        rates[0] = 0.0;
        let y = driven(&mut sine_pan(rate, 1.0), &rates, &[0.0; 9]);
        let top = 24_000.0f64.copysign(rate);
        let mut want = [(top, 1.0); 9];
        want[0] = (rate, 1.0);
        assert_close(&y, &pan_of_frames(want));
    }
}

#[test]
fn a_signal_shorter_than_the_block_is_refused_and_nothing_runs() {
    let mut p = sine_pan(1_000.0, 0.5);
    let input = [1.0f64; 16];
    let mut output = [7.0f64; 16];
    let mut block = Block::new(
        Planes::new(&input, STEREO).unwrap(),
        PlanesMut::new(&mut output, STEREO).unwrap(),
    )
    .unwrap();
    let want = Err(BlockMismatch::Frames {
        expected: Samples::new(8),
        found: Samples::new(7),
    });
    for (rate_len, depth_len) in [(7, 8), (8, 7)] {
        for value in [0.0, 0.5] {
            let (r, d) = (vec![value; rate_len], vec![value; depth_len]);
            let signals = AutoPanSignals {
                rate: Modulation {
                    law: Offset::Octaves,
                    frames: &r,
                },
                depth: Modulation {
                    law: Offset::Linear,
                    frames: &d,
                },
            };
            assert_eq!(p.process(signals, &mut block), want);
        }
    }
    assert_eq!(output, [7.0; 16]);
    assert_eq!(
        driven(&mut p, &[0.0; 8], &[0.0; 8]),
        driven(&mut sine_pan(1_000.0, 0.5), &[0.0; 8], &[0.0; 8])
    );
}

#[test]
fn any_cut_of_moving_offsets_renders_the_same_bits() {
    let x = vec![1.0f64; 2 * 1_536];
    let (rates, depths) = (moving(1_536, 1.0), moving(1_536, 0.4));
    let run = |cut: usize| {
        let mut p = AutoPan::new(
            RATE,
            LfoWave::Sine,
            &controls(300.0, 0.0),
            Samples::new(700),
        );
        p.retarget(&controls(300.0, 0.6));
        render(STEREO, STEREO, &x, cut, |frames, b| {
            let rate = Modulation {
                law: Offset::Octaves,
                frames: &rates[frames.clone()],
            };
            let depth = Modulation {
                law: Offset::Linear,
                frames: &depths[frames],
            };
            p.process(AutoPanSignals { rate, depth }, b).unwrap();
        })
    };
    let whole = run(1_536);
    let want = pan_of_frames(
        rates
            .iter()
            .zip(&depths)
            .enumerate()
            .map(|(n, (r, d))| (300.0 * r.exp2(), 0.6 * (n + 1).min(700) as f64 / 700.0 + d)),
    );
    assert_close(&whole, &want);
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
        let mut a = pan(wave, &controls(1_234.5, 0.0));
        a.retarget(&controls(1_234.5, -0.7));
        let mut b = a.clone();
        for round in 0..3 {
            let (rate, depth) = if round == 1 {
                (&nans, &zeros)
            } else {
                (&zeros, &nans)
            };
            assert_eq!(
                bits(&driven(&mut a, &zeros, &zeros)),
                bits(&driven(&mut b, rate, depth))
            );
        }
    }
}

/// After a call with offsets the wave runs on at the control's rate, with signals of zeros and
/// through [`AutoPan::advance`].
#[test]
fn after_a_moving_offset_the_wave_is_at_the_control_again() {
    let mut rates = moving(100, 1.0);
    rates.resize(300, 0.0);
    let zeros = [0.0; 300];
    let mut t = sine_pan(1_000.0, 0.5);
    let _ = driven(&mut t, &rates[..100], &zeros[..100]);
    let mut skipped = t.clone();
    let mut run = t.clone();
    let rest = driven(&mut t, &rates[100..], &zeros[100..]);
    // The control's rate alone from frame 100.
    let want = pan_of_frames(rates.iter().map(|r| (1_000.0 * r.exp2(), 0.5)));
    assert_close(&rest[..200], &want[100..300]);
    skipped.advance(Samples::new(150));
    let _ = driven(&mut run, &zeros[..150], &zeros[..150]);
    assert_eq!(
        bits(&driven(&mut skipped, &zeros[..50], &zeros[..50])),
        bits(&driven(&mut run, &zeros[..50], &zeros[..50]))
    );
}

/// Once its glide of 10 ms is over, `locate(x)` has put the LFO where running to `x` cycles does,
/// and it leaves the depth's controls where they were.
#[test]
fn locate_puts_the_sweep_at_a_position_and_leaves_the_depth() {
    // 750 Hz at 48 kHz is 64 frames a cycle, so 208 frames are 3.25 cycles exactly.
    let fresh = || pan(LfoWave::Sine, &controls(750.0, 0.2));
    let mut located = fresh();
    gains(&mut located, 37);
    located.retarget(&controls(750.0, 0.9));
    located.locate(3.25);
    let mut run = fresh();
    gains(&mut run, 208);
    run.retarget(&controls(750.0, 0.9));
    // 480 frames of glide.
    gains(&mut located, 480);
    gains(&mut run, 480);
    let (got, want) = (gains(&mut located, 500), gains(&mut run, 500));
    assert_eq!(bits(&got.0), bits(&want.0));
    assert_eq!(bits(&got.1), bits(&want.1));
}

/// A locate does not step either gain: the largest step is the sweep's own and `pi |depth| / (2 n)`
/// more, `n` the 480 frames of the glide, though the position asked for is across the field.
#[test]
fn a_locate_moves_the_gains_no_faster_than_the_stated_bound() {
    let largest = |every: Option<usize>| {
        let mut p = pan(LfoWave::Sine, &controls(5.0, 1.0));
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for block in 0..100 {
            if let Some(every) = every
                && block % every == 0
                && block > 0
            {
                p.locate(block as f64 * 0.37 + 0.5);
            }
            let (l, r) = gains(&mut p, 48);
            left.extend(l);
            right.extend(r);
        }
        let step = |y: &[f64]| y.windows(2).fold(0.0f64, |m, w| m.max((w[1] - w[0]).abs()));
        step(&left).max(step(&right))
    };
    let still = largest(None);
    for every in [3, 7, 25] {
        let located = largest(Some(every));
        assert!(
            located <= still + core::f64::consts::PI / 960.0,
            "{every}: {located} against {still}"
        );
        assert!(located > still, "the locates were heard");
    }
}
