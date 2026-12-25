use alloc::vec::Vec;
use tutti_dsp_fixtures::noise;

use super::*;

/// The mean of a window of `length` against the sum of the window taken afresh, over noise whose
/// values span twelve decades, for millions of frames: a sum that added and subtracted would keep the
/// error of every large value it ever took.
#[test]
fn the_mean_does_not_drift() {
    const FRAMES: usize = 4_000_000;
    let length = 241;
    let mut ramp = GainRamp::<f32>::new(length);
    let values: Vec<f32> = noise(65_536, 11)
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            // A loud stretch, then a quiet one a million times smaller.
            let scale = if (i / 4_096) % 2 == 0 { 1.0e6 } else { 1.0e-6 };
            (v.abs() as f32 + 0.01) * scale
        })
        .collect();
    let at = |i: usize| values[i % values.len()];
    for i in 0..FRAMES {
        let got = ramp.push(at(i), f32::MAX);
        if i >= length && i % 4_099 == 0 {
            let want: f64 =
                (i + 1 - length..=i).map(|k| f64::from(at(k))).sum::<f64>() / length as f64;
            let off = (f64::from(got) - want).abs() / want;
            assert!(
                off <= f64::from(f32::EPSILON),
                "frame {i}: {got} against {want}"
            );
        }
    }
}

/// The mean of equal values can round above them (`0.1` three times over 3 in `f64`): the ramp is
/// never above the target of the frame `length - 1` before.
#[test]
fn the_ramp_is_never_above_the_delayed_target() {
    let mean = (0.1f64 + 0.1 + 0.1) / 3.0;
    assert!(mean > 0.1, "the mean of equal values rounds up: {mean}");
    let mut ramp = GainRamp::<f64>::new(3);
    for i in 0..12 {
        let got = ramp.push(0.1, 0.1);
        assert!(got <= 0.1, "frame {i}: {got}");
    }
}

/// Two ramps that saw different frames before the same window give the same bits from then on,
/// wherever their blocks fall: a mean of the window and of nothing else.
#[test]
fn the_mean_is_of_the_window_alone() {
    let length = 49;
    // Gains as a release makes them, none with a short mantissa.
    let values: Vec<f64> = noise(400, 5)
        .iter()
        .map(|&v| 0.2 + 0.77 * v.abs())
        .collect();
    for earlier in 1..length {
        let mut moved = GainRamp::<f64>::new(length);
        for &v in &noise(earlier, 6) {
            moved.push(v.abs() + 0.01, f64::MAX);
        }
        let mut fresh = GainRamp::<f64>::new(length);
        for (i, &v) in values.iter().enumerate() {
            let (a, b) = (moved.push(v, f64::MAX), fresh.push(v, f64::MAX));
            if i + 1 >= length {
                assert_eq!(a.to_bits(), b.to_bits(), "{earlier} earlier, frame {i}");
            }
        }
    }
}
