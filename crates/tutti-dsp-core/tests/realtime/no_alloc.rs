//! The per-block and per-sample paths of the crate allocate nothing: the checks, the ramp and its
//! block, the one-pole and follower steps, the oscillator, the key, the Newton solve and the level.

use assert_no_alloc::assert_no_alloc;
use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
use tutti_dsp_core::{
    COEFF_INTERVAL, Follower, GAIN_RAMP, Oscillator, OscillatorStep, OscillatorWave, Pole, Ramp,
    Smoothed, Steps, all_finite, expect_key, expect_output, expect_widths, key_levels, newton,
    newton_warm, rms, tick_channels,
};
use tutti_units::{Hz, SampleRate, Samples, Seconds};

const RATE: SampleRate = SampleRate::HZ_48000;
const FRAMES: usize = 64;

#[test]
fn a_block_is_checked_and_run_without_allocating() {
    let input: Vec<f32> = (0..2 * FRAMES).map(|i| i as f32).collect();
    let mut output = vec![0.0f32; 2 * FRAMES];
    let key = vec![0.5f32; FRAMES];
    let mut block = Block::new(
        Planes::new(&input, ChannelCount::STEREO).unwrap(),
        PlanesMut::new(&mut output, ChannelCount::STEREO).unwrap(),
    )
    .unwrap();
    let key = Planes::new(&key, ChannelCount::MONO).unwrap();
    let mut states = [0.0f32; 2];
    assert_no_alloc(|| {
        for _ in 0..100 {
            expect_widths(&mut block, ChannelCount::STEREO, ChannelCount::STEREO).unwrap();
            expect_output(&mut block, ChannelCount::STEREO).unwrap();
            expect_key(&block, &key).unwrap();
            tick_channels(&mut block, &mut states, |sum, x| {
                *sum += x;
                *sum
            })
            .unwrap();
            // A refused block is an error value, not an allocation.
            assert!(expect_widths(&mut block, ChannelCount::MONO, ChannelCount::MONO).is_err());
        }
    });
    assert!(all_finite(&states));
}

#[test]
fn a_ramp_is_read_a_block_at_a_time_without_allocating() {
    let steps = GAIN_RAMP.to_samples_ceil(RATE);
    let mut gain = Ramp::new(0.0f32).steps(steps);
    let mut out = [0.0f32; FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            gain.retarget_by(if round % 2 == 0 { 1.0 } else { 0.25 }, Steps::Fixed(steps));
            for (y, g) in out.iter_mut().zip(gain.block(Samples::new(FRAMES))) {
                *y = g;
            }
            gain.advance(COEFF_INTERVAL);
        }
    });
    assert!(out.iter().all(|y| (0.0..=1.0).contains(y)));
}

#[test]
fn smoothing_and_following_step_without_allocating() {
    let pole = Pole::<f32>::of(Seconds::new(0.01), RATE);
    let follower = Follower::<f32>::of(Seconds::new(0.001), Seconds::new(0.1), RATE);
    let mut smoothed = Smoothed::ZERO;
    let mut followed = Smoothed::ZERO;
    assert_no_alloc(|| {
        for i in 0..10_000 {
            let target = if (i / 500) % 2 == 0 { 1.0 } else { 0.0 };
            pole.step(&mut smoothed, target);
            follower.step(&mut followed, target);
        }
    });
    assert!(smoothed.get() > 0.0 && followed.get() > 0.0);
}

#[test]
fn an_oscillator_ticks_without_allocating() {
    let mut oscillators = [
        Oscillator::new(OscillatorWave::Sine),
        Oscillator::new(OscillatorWave::Saw),
        Oscillator::new(OscillatorWave::Square),
        Oscillator::new(OscillatorWave::Triangle),
    ];
    let step = OscillatorStep::<f32>::new(Hz::new(1_234.5), RATE);
    let mut peak = 0.0f32;
    assert_no_alloc(|| {
        for osc in &mut oscillators {
            for _ in 0..4_800 {
                peak = peak.max(osc.tick(step).abs());
            }
        }
    });
    assert!(peak > 0.9 && peak < 1.1, "{peak}");
}

#[test]
fn the_key_the_solve_and_the_level_run_without_allocating() {
    let planes: Vec<f32> = (0..2 * FRAMES).map(|i| (i as f32 * 0.1).sin()).collect();
    let key = Planes::new(&planes, ChannelCount::STEREO).unwrap();
    let mut levels = [0.0f32; FRAMES];
    let mut root = 0.0f64;
    let mut level = 0.0;
    assert_no_alloc(|| {
        for _ in 0..100 {
            key_levels(&key, 0..FRAMES, &mut levels);
            root = newton::<f64, 3>(|u| (u * u - 2.0, 2.0 * u), 1.5);
            root += newton_warm::<f64, 2>(|u| (u * u - 2.0, 2.0 * u), 1.5, root) - root;
            level = rms(&planes).get();
        }
    });
    assert!((root - core::f64::consts::SQRT_2).abs() < 1e-3);
    assert!(level > 0.0 && levels.iter().all(|&l| l >= 0.0));
}
