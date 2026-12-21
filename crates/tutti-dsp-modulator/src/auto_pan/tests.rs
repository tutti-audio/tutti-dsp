use super::*;
use core::f64::consts::{FRAC_PI_4, TAU};
use tutti_buffers::{Planes, PlanesMut};
use tutti_dsp_fixtures::{channel, noise, render};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_units::Db;

const RATE: SampleRate = SampleRate::HZ_48000;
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
        pan.process(b).unwrap()
    });
    (
        channel(&y, STEREO, 0).to_vec(),
        channel(&y, STEREO, 1).to_vec(),
    )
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
    let y = render(STEREO, STEREO, &x, 480, |_, b| p.process(b).unwrap());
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
            p.process(b).unwrap();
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
        p.process(b).unwrap();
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

/// A reset after a retarget is a fresh auto-pan at the new rate.
#[test]
fn reset_after_a_retarget_is_fresh_at_the_new_rate() {
    let mut p = pan(LfoWave::Sine, &controls(40.0, 1.0));
    p.retarget(&controls(90.0, 1.0));
    let _ = gains(&mut p, 123);
    p.reset();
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
fn reset_puts_the_wave_back_at_the_centre() {
    let mut p = pan(LfoWave::Sine, &controls(100.0, 1.0));
    let first = gains(&mut p, 200);
    p.reset();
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
    assert!(p.process(&mut block).is_err());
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
        p.process(b).unwrap()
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
            let make = || {
                let mut p = AutoPan::new(RATE, wave, &controls(0.7, 0.2), Samples::new(4_800));
                p.retarget(&controls(1.9, 0.9));
                p
            };
            let play = |p: &mut AutoPan, x: &[f64]| {
                render(STEREO, STEREO, x, (x.len() / 2).max(1), |_, b| {
                    p.process(b).unwrap()
                })
            };
            let mut skipped = make();
            play(&mut skipped, &heard);
            skipped.advance(Samples::new(n));
            let got = play(&mut skipped, &next);

            let mut run = make();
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
