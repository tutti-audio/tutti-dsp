//! A ramp is retargeted and read a block at a time, and the interpolation is evaluated, without
//! allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_interpolation::{
    Breakpoint, BreakpointCurve, Law, Lerp, Position, Ramp, Steps, WindowedSinc, cubic_hermite,
    lagrange, lerp,
};
use tutti_dsp_window::CosineWindow;
use tutti_units::{Beat, ReadPosition, SampleRate, Samples, Seconds};

const FRAMES: usize = 64;

#[test]
fn a_ramp_is_read_a_block_at_a_time_without_allocating() {
    let steps = Seconds::new(0.005).to_samples_ceil(SampleRate::HZ_48000);
    let mut gain = Ramp::new(0.0f32).with_steps(steps);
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
            sum += lerp(0.0, 1.0, t)
                + cubic_hermite(0.0, 1.0, 2.0, 3.0, t)
                + lagrange::<f32, 8>(t + 3.0)[2];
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

#[test]
fn every_way_to_retarget_a_ramp_runs_without_allocating() {
    let steps = Samples::new(64);
    let mut position = Ramp::new(Position::new(ReadPosition::new(100 << 32))).with_steps(steps);
    let mut gain = Ramp::new(0.0f64).with_steps(steps);
    let mut sum = 0.0f64;
    assert_no_alloc(|| {
        for round in 0..100u64 {
            let to = Position::new(ReadPosition::new((100 + round % 7 * 9) << 32));
            position.retarget_by(to, Steps::Rate(0.5));
            position.retarget_in(to, steps);
            let g = [0.0, 1.0, f64::NAN, f64::INFINITY, 0.5][round as usize % 5];
            gain.retarget(g);
            gain.retarget_in(g, Samples::new(8));
            gain.retarget_by(g, Steps::Rate(0.25));
            sum += gain.block(Samples::new(FRAMES)).sum::<f64>();
            sum += position.block(Samples::new(FRAMES)).count() as f64;
            gain.advance(Samples::new(3));
            if round % 10 == 0 {
                gain.jump_to_target();
            }
            sum += gain.target() + gain.value_at(Samples::new(2)) + gain.now();
            sum += 1.0f64.distance(&gain.target());
        }
    });
    assert!(sum.is_finite());
}

#[test]
fn a_curve_is_read_without_allocating() {
    let points = (0..1000)
        .map(|i| Breakpoint {
            at: Beat::new(f64::from(i)),
            value: f64::from(i % 3),
            to_next: Law::Smootherstep,
        })
        .collect::<Vec<_>>();
    let curve = BreakpointCurve::try_from(points).unwrap();
    let mut sum = 0.0;
    assert_no_alloc(|| {
        let mut hint = 0;
        for i in 0..4000 {
            // Forwards, with a leap and a return now and then.
            let beat = Beat::new(f64::from(i % 1100) * if i % 7 == 0 { 0.5 } else { 1.0 });
            sum += curve.value_at(beat, &mut hint);
            sum += curve.next_point_after(beat).map_or(0.0, Beat::get);
        }
    });
    assert!(sum > 0.0);
}
