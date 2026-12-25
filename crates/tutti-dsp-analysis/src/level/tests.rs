use super::*;
use core::f64::consts::TAU;

/// A whole number of periods of a full-scale sine has mean square 1/2, so RMS `1/sqrt(2)`.
#[test]
fn a_full_scale_sine_reads_one_over_root_two() {
    let n = 4800;
    let sine: Vec<f64> = (0..n)
        .map(|i| Real::sin(TAU * 10.0 * i as f64 / n as f64))
        .collect();
    let got = rms(&sine).get();
    assert!(
        (got - core::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6,
        "{got}"
    );
}

/// A constant block reads its magnitude, whatever its sign.
#[test]
fn a_constant_reads_its_magnitude() {
    assert_eq!(rms(&[0.5f32; 100]), Amplitude::clamped(0.5));
    assert_eq!(rms(&[-0.25f32; 7]), Amplitude::clamped(0.25));
}

/// There is nothing to average, and no level.
#[test]
fn an_empty_block_is_silent() {
    assert_eq!(rms::<f32>(&[]), Amplitude::SILENT);
}

/// The squares sum in `f64`: a million samples of `0.1f32` read `0.1f32`'s own value, where an
/// `f32` running total would have lost its low bits to the sum (and read 0.1 to about 1e-4).
#[test]
fn a_long_block_does_not_lose_its_low_bits_to_the_total() {
    let got = rms(&vec![0.1f32; 1_000_000]).get();
    assert!((got - f64::from(0.1f32)).abs() < 1e-12, "{got}");
}

/// An amplitude is never NaN or infinite: a NaN in the block reads as silence and an infinity as
/// the largest amplitude.
#[test]
fn a_non_finite_sample_reads_as_silence_or_the_largest_amplitude() {
    assert_eq!(rms(&[0.5f32, f32::NAN]), Amplitude::SILENT);
    assert_eq!(rms(&[0.5f32, f32::INFINITY]), Amplitude::MAX);
}

/// Every sample counts once, wherever it is and however long the block: one full-scale sample
/// among `n - 1` zeros reads `sqrt(1 / n)`.
#[test]
fn every_position_of_every_length_is_counted() {
    for n in 1..=40usize {
        for at in 0..n {
            let mut x = vec![0.0f32; n];
            x[at] = -1.0;
            let want = Amplitude::clamped(Real::sqrt(1.0 / n as f64));
            assert_eq!(rms(&x), want, "sample {at} of {n}");
        }
    }
}
