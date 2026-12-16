use super::*;
use crate::testing::{channel, render};
use core::f64::consts::{FRAC_PI_4, TAU};
use tutti_buffers::{Planes, PlanesMut};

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
    let y = render(STEREO, &vec![1.0f64; 2 * frames], frames, |b| {
        pan.process(b)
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
    let y = render(STEREO, &x, 480, |b| p.process(b));
    assert!(channel(&y, STEREO, 1).iter().all(|&v| v == 0.0));
    assert!((channel(&y, STEREO, 0)[360] - 1.0).abs() < 1e-12);
}

#[test]
fn any_cut_into_blocks_renders_the_same_bits() {
    let x = tutti_dsp_fixtures::planar(2, 1_024);
    let run = |cut: usize| {
        let mut p = pan(LfoWave::Triangle, &controls(9.0, 0.8));
        render(STEREO, &x, cut, |b| p.process(b))
    };
    let whole = run(1_024);
    for cut in [1, 7, 64, 100, 512] {
        assert_eq!(run(cut), whole, "cut {cut}");
    }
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
    assert_eq!((p.latency(), p.tail()), (Latency::ZERO, Tail::None));
}

/// The `f32` pair keeps constant power to the precision of the float.
#[test]
fn constant_power_holds_in_f32() {
    let mut p = pan(LfoWave::Sine, &controls(11.0, 1.0));
    let y = render(STEREO, &vec![1.0f32; 2 * 2_000], 256, |b| p.process(b));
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
