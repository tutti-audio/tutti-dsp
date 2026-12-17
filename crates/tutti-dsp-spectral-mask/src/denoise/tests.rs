use tutti_dsp_fixtures::noise;
use tutti_spectrum::{ColumnCount, Complex, GridError};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;

fn rule(over: f64, floor: f64) -> SpectralSubtraction {
    SpectralSubtraction::new(
        OverSubtraction::new(over).unwrap(),
        SpectralFloor::new(floor).unwrap(),
    )
}

/// Boll's gain `1 - alpha N / X` at chosen ratios of signal to noise, by hand.
#[test]
fn the_gain_is_bolls_at_chosen_snrs() {
    // alpha = 1: X/N = 2 -> 1/2, 4 -> 3/4, 10 -> 9/10.
    let plain = rule(1.0, 0.0);
    for (ratio, gain) in [(2.0, 0.5), (4.0, 0.75), (10.0, 0.9), (1.0, 0.0)] {
        assert!(
            (plain.gain(ratio * 3.0, 3.0) - gain).abs() < 1e-12,
            "ratio {ratio}"
        );
    }
    // alpha = 2: X/N = 4 -> 1/2, 10 -> 4/5; at X/N = 2 the subtraction takes it all.
    let twice = rule(2.0, 0.0);
    for (ratio, gain) in [(4.0, 0.5), (10.0, 0.8), (2.0, 0.0), (1.0, 0.0)] {
        assert!(
            (twice.gain(ratio * 0.5, 0.5) - gain).abs() < 1e-12,
            "ratio {ratio}"
        );
    }
}

/// The gain is never below the floor, whatever the noise and signal, and never above 1.
#[test]
fn the_floor_is_never_crossed_and_the_gain_stays_in_0_to_1() {
    let draws = noise(2 * 512, 9);
    for (over, floor) in [(1.0, 0.0), (2.0, 0.1), (5.0, 0.5), (20.0, 1.0), (3.0, 0.02)] {
        let rule = rule(over, floor);
        for pair in draws.as_chunks::<2>().0 {
            let (x, n) = (pair[0].abs() * 4.0, pair[1].abs());
            let gain = rule.gain(x, n);
            assert!(
                (floor..=1.0).contains(&gain),
                "{over} {floor}: {gain} at {x}, {n}"
            );
        }
        // The extremes: no signal sits on the floor, no noise is untouched.
        assert_eq!(rule.gain(0.0, 1.0), floor);
        assert_eq!(rule.gain(1e300, 1.0), 1.0 - 0.0f64.max(over * 1e-300));
    }
}

/// With no noise every gain is 1, a silent bin included.
#[test]
fn no_noise_is_unit_gain() {
    let mut rule = rule(4.0, 0.3);
    let noisy = [0.0f32, 0.5, 3.0, 1e6];
    let mut gains = [0.0f32; 4];
    rule.gains(
        Spectrum::new(&noisy),
        NoiseProfile::<f32>::silent(ColumnCount::new(4)).as_spectrum(),
        SpectrumMut::new(&mut gains),
    )
    .unwrap();
    assert_eq!(gains, [1.0; 4]);
}

/// The frame call is the scalar gain at each bin, in both floats.
#[test]
fn a_frame_of_gains_is_the_gain_of_each_bin() {
    let mut r = rule(1.5, 0.05);
    let (noisy, noise) = ([4.0f64, 0.3, 0.0, 9.0], [1.0f64, 1.0, 1.0, 0.0]);
    let mut gains = [0.0f64; 4];
    r.gains(
        Spectrum::new(&noisy),
        Spectrum::new(&noise),
        SpectrumMut::new(&mut gains),
    )
    .unwrap();
    assert_eq!(gains, [1.0 - 1.5 / 4.0, 0.05, 0.05, 1.0]);
    let (noisy, noise) = ([4.0f32, 0.3], [1.0f32, 1.0]);
    let mut gains = [0.0f32; 2];
    r.gains(
        Spectrum::new(&noisy),
        Spectrum::new(&noise),
        SpectrumMut::new(&mut gains),
    )
    .unwrap();
    assert_eq!(gains, [0.625, 0.05]);
}

/// A wrong shape or a value that is no magnitude is a named error, and nothing is written.
#[test]
fn a_bad_frame_is_a_named_error() {
    let mut r = SpectralSubtraction::default();
    let mut gains = [7.0f64; 3];
    let wrong = r.gains(
        Spectrum::new(&[1.0; 3]),
        Spectrum::new(&[1.0; 2]),
        SpectrumMut::new(&mut gains),
    );
    assert!(matches!(
        wrong,
        Err(MaskError::Shape(GridError::Width {
            expected: 3,
            found: 2,
            ..
        }))
    ));
    let nan = r.gains(
        Spectrum::new(&[1.0, f64::NAN, 1.0]),
        Spectrum::new(&[1.0; 3]),
        SpectrumMut::new(&mut gains),
    );
    assert_eq!(nan, Err(MaskError::NotAMagnitude { frame: 0, bin: 1 }));
    let negative = r.gains(
        Spectrum::new(&[1.0; 3]),
        Spectrum::new(&[1.0, 1.0, -1.0]),
        SpectrumMut::new(&mut gains),
    );
    assert_eq!(negative, Err(MaskError::NotAMagnitude { frame: 0, bin: 2 }));
    assert_eq!(gains, [7.0; 3]);
}

/// The factor is at least 1, the floor is a share, and neither clamps.
#[test]
fn the_factor_and_the_floor_refuse_what_they_cannot_hold() {
    check_range_contract(&RangeContract {
        new: OverSubtraction::new,
        get: OverSubtraction::get,
        valid: &[1.0, 2.5, 20.0],
        invalid: &[0.999, 0.0, 20.001, f64::NAN, f64::INFINITY],
    });
    check_range_contract(&RangeContract {
        new: SpectralFloor::new,
        get: SpectralFloor::get,
        valid: &[0.0, 0.05, 1.0],
        invalid: &[-0.001, 1.001, f64::NAN, f64::NEG_INFINITY],
    });
}

/// The profile is the mean magnitude of each bin: the mean of 1 and 3 is 2, and the magnitude of
/// the bin 3 + 4i is 5.
#[test]
fn the_averager_takes_the_mean_magnitude_of_each_bin() {
    let mut averager = NoiseAverager::<f64>::new(ColumnCount::new(3));
    assert_eq!(averager.frames().get(), 0);
    assert!(averager.profile().as_spectrum().iter().all(|&m| m == 0.0));
    averager.add(Spectrum::new(&[1.0, 0.0, 6.0])).unwrap();
    averager.add(Spectrum::new(&[3.0, 2.0, 0.0])).unwrap();
    assert_eq!(averager.frames().get(), 2);
    assert_eq!(averager.profile().as_spectrum().as_slice(), [2.0, 1.0, 3.0]);
    let mut averager = NoiseAverager::<f32>::new(ColumnCount::new(2));
    averager
        .add_spectrum(Spectrum::new(&[
            Complex::new(3.0, 4.0),
            Complex::new(0.0, -2.0),
        ]))
        .unwrap();
    assert_eq!(averager.profile().as_spectrum().as_slice(), [5.0, 2.0]);
    averager.reset();
    assert_eq!(averager.frames().get(), 0);
}

/// A bad frame is refused whole: the average is what it was.
#[test]
fn the_averager_refuses_a_bad_frame_whole() {
    let mut averager = NoiseAverager::<f64>::new(ColumnCount::new(2));
    averager.add(Spectrum::new(&[2.0, 2.0])).unwrap();
    assert_eq!(
        averager.add(Spectrum::new(&[1.0, f64::NAN])),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 1 })
    );
    assert_eq!(
        averager.add(Spectrum::new(&[-1.0, 1.0])),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 0 })
    );
    assert!(matches!(
        averager.add(Spectrum::new(&[1.0])),
        Err(MaskError::Shape(GridError::Width {
            expected: 2,
            found: 1,
            ..
        }))
    ));
    assert_eq!(
        averager.add_spectrum(Spectrum::new(&[
            Complex::new(1.0, f64::INFINITY),
            Complex::new(0.0, 0.0)
        ])),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 0 })
    );
    assert_eq!(averager.frames().get(), 1);
    assert_eq!(averager.profile().as_spectrum().as_slice(), [2.0, 2.0]);
}

/// A profile is copied over another of the same width only.
#[test]
fn a_profile_is_copied_over_one_of_its_width() {
    let a = NoiseProfile::from_magnitudes(Spectrum::new(&[1.0f64, 2.0])).unwrap();
    let mut b = NoiseProfile::silent(ColumnCount::new(2));
    b.copy_from(&a).unwrap();
    assert_eq!(a, b);
    let mut c = NoiseProfile::<f64>::silent(ColumnCount::new(3));
    assert!(matches!(c.copy_from(&a), Err(MaskError::Shape(_))));
    assert_eq!(c.bins().get(), 3);
    assert_eq!(
        NoiseProfile::from_magnitudes(Spectrum::new(&[1.0f64, -2.0])),
        Err(MaskError::NotAMagnitude { frame: 0, bin: 1 })
    );
    let averager = NoiseAverager::<f64>::new(ColumnCount::new(2));
    assert!(averager.write_profile(&mut c).is_err());
}
