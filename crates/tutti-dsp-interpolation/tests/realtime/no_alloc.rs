//! A ramp is retargeted and read a block at a time, and the interpolation is evaluated, without
//! allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_interpolation::{Ramp, Steps, WindowedSinc, cubic_hermite, lerp};
use tutti_dsp_window::CosineWindow;
use tutti_units::{SampleRate, Samples, Seconds};

const FRAMES: usize = 64;

#[test]
fn a_ramp_is_read_a_block_at_a_time_without_allocating() {
    let steps = Seconds::new(0.005).to_samples_ceil(SampleRate::HZ_48000);
    let mut gain = Ramp::new(0.0f32).steps(steps);
    let mut out = [0.0f32; FRAMES];
    assert_no_alloc(|| {
        for round in 0..100 {
            gain.retarget_by(if round % 2 == 0 { 1.0 } else { 0.25 }, Steps::Fixed(steps));
            for (y, g) in out.iter_mut().zip(gain.block(Samples::new(FRAMES))) {
                *y = g;
            }
            gain.advance(Samples::new(16));
        }
    });
    assert!(out.iter().all(|y| (0.0..=1.0).contains(y)));
}

#[test]
fn the_interpolation_runs_without_allocating() {
    let mut sum = 0.0f32;
    assert_no_alloc(|| {
        for i in 0..1000 {
            let t = (i % 100) as f32 / 100.0;
            sum += lerp(0.0, 1.0, t) + cubic_hermite(0.0, 1.0, 2.0, 3.0, t);
        }
    });
    assert!(sum > 0.0);
}

#[test]
fn the_windowed_sinc_is_evaluated_without_allocating() {
    let kernel = WindowedSinc::new(0.95, 16.0, CosineWindow::BLACKMAN).unwrap();
    let mut sum = 0.0f64;
    assert_no_alloc(|| {
        for i in 0..1000 {
            sum += kernel.weight(f64::from(i) * 0.037 - 18.0);
        }
    });
    assert!(sum.is_finite());
}
