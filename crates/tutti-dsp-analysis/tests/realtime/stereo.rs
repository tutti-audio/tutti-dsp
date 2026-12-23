//! The stereo reading of a block allocates nothing: it reads two slices and returns a value.

use assert_no_alloc::assert_no_alloc;
use tutti_dsp_analysis::{StereoReading, StereoSums, stereo_reading};

#[test]
fn the_stereo_reading_of_a_block_runs_without_allocating() {
    let left: Vec<f32> = (0..512).map(|n| (n as f32 * 0.05).sin()).collect();
    let right: Vec<f32> = (0..512).map(|n| (n as f32 * 0.05 + 0.5).sin()).collect();
    let mut poisoned = left.clone();
    poisoned[7] = f32::NAN;
    let mut total = 0.0f64;
    assert_no_alloc(|| {
        for _ in 0..10 {
            let reading = stereo_reading(&left, &right).unwrap();
            total += reading.correlation.get() + reading.mid.get();
            // The neutral reading of a poisoned block and the refusal of a short one cost nothing.
            assert_eq!(
                stereo_reading(&poisoned, &right).unwrap(),
                StereoReading::NEUTRAL
            );
            assert!(stereo_reading(&left[..10], &right).is_err());
            total += StereoSums::new(&left, &right).unwrap().reading().side.get();
        }
    });
    assert!(total > 0.0);
}
