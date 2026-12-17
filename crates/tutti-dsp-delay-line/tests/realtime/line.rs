//! A delay line pushes, reads and ticks without allocating.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_delay_line::{DelayLine, InterpolationMode, LagrangeOrder};
use tutti_units::{ReadPosition, Samples};

/// Every mode reads, and `tick` runs its feedback loop, over a delay that moves, without an
/// allocation; a non-finite frame is found and the reset that follows allocates nothing.
#[test]
fn a_line_runs_every_mode_without_allocating() {
    let mut line = DelayLine::<f32>::new(Samples::new(1_000));
    let mut sum = 0.0f32;
    assert_no_alloc(|| {
        for mode in [
            InterpolationMode::Nearest,
            InterpolationMode::Linear,
            InterpolationMode::CubicHermite,
            InterpolationMode::Lagrange(LagrangeOrder::MID),
            InterpolationMode::Lagrange(LagrangeOrder::new(7).unwrap()),
        ] {
            for i in 0..2_000u64 {
                let delay = ReadPosition::new(i * 0x1234_5678 % (1_200 << 32));
                sum += line.tick((i % 7) as f32 * 0.1, delay, 0.5, mode);
                sum += line.read(delay, mode);
                sum += line.loop_tap(delay, mode);
                sum += line.read_whole(Samples::new(i as usize % 1_200));
                sum += f32::from(u8::from(line.is_finite()));
                let _ = line.capacity();
            }
        }
        line.add(Samples::new(3), 0.25);
        line.push(f32::NAN);
        assert!(!line.is_finite());
        line.reset();
    });
    assert!(sum.is_finite() && line.is_finite());
}
