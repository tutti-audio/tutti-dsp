use super::*;
use core::f64::consts::PI;

const RATES: [SampleRate; 6] = [
    SampleRate::HZ_8000,
    SampleRate::HZ_44100,
    SampleRate::HZ_48000,
    SampleRate::HZ_96000,
    SampleRate::HZ_192000,
    SampleRate::HZ_22050,
];

/// The bilinear transform `s = (z - 1) / (z + 1)` takes `z = e^(jw)` to `s = j tan(w / 2)`
/// (after Smith, "Bilinear A/D Transformation"): the frequency a filter whose edge is 1 is scaled by to put
/// its edge on `f` is `tan(w / 2)` with `w = 2 pi f / fs`. The figure is checked against the
/// transform itself, evaluated on the unit circle in complex arithmetic.
#[test]
fn prewarp_is_the_image_of_the_unit_circle_under_the_bilinear_transform() {
    use num_complex::Complex64;
    for rate in RATES {
        for fraction in [1e-6, 1e-3, 0.1, 0.25, 0.5, 0.9, 0.999, 0.999_999] {
            let f = Hz::new(fraction * rate.get() / 2.0);
            let w = 2.0 * PI * f.get() / rate.get();
            let z = Complex64::new(<f64 as Real>::cos(w), <f64 as Real>::sin(w));
            let s = (z - 1.0) / (z + 1.0);
            let g = prewarp(f, rate).unwrap();
            assert!(
                s.re.abs() < 1e-9 * g.max(1.0),
                "{f:?} at {rate:?}: s is imaginary"
            );
            assert!(
                (s.im - g).abs() <= 1e-12 * g,
                "{f:?} at {rate:?}: s = {s}, g = {g}"
            );
        }
    }
}

/// The map inverts exactly: `2 atan(g)` is the digital frequency, so `fs atan(g) / pi` returns the
/// frequency that went in.
#[test]
fn prewarp_inverts_to_the_frequency_it_came_from() {
    for rate in RATES {
        for fraction in [1e-5, 0.01, 0.3, 0.5, 0.75, 0.99, 0.9999] {
            let f = fraction * rate.get() / 2.0;
            let g = prewarp(Hz::new(f), rate).unwrap();
            let back = <f64 as Real>::atan(g) * rate.get() / PI;
            assert!((back - f).abs() <= 1e-10 * f, "{f} at {rate:?}: {back}");
        }
    }
}

/// A quarter of the rate sits at `tan(pi / 4) = 1`, an eighth of it at `tan(pi / 8) = sqrt 2 - 1`,
/// and low frequencies are unwarped: `g` is `pi f / fs` to second order.
#[test]
fn prewarp_has_its_closed_values() {
    let rate = SampleRate::HZ_48000;
    let g = |f: f64| prewarp(Hz::new(f), rate).unwrap();
    assert!((g(12_000.0) - 1.0).abs() < 1e-15);
    assert!((g(6_000.0) - (core::f64::consts::SQRT_2 - 1.0)).abs() < 1e-15);
    // `tan x = x (1 + x^2 / 3 + ..)`: at 1 Hz the warp is a part in 1e9.
    let unwarped = PI / rate.get();
    assert!((g(1.0) - unwarped).abs() < 1e-8 * unwarped);
}

/// A frequency not inside `(0, Nyquist)` has no image, and the error names it and the Nyquist
/// frequency.
#[test]
fn a_frequency_the_rate_cannot_take_is_refused_by_name() {
    let rate = SampleRate::HZ_48000;
    for f in [0.0, -1.0, 24_000.0, 30_000.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            prewarp(Hz::new(f), rate).map_err(|e| matches!(e, DesignError::Cutoff { .. })),
            Err(true),
            "{f}"
        );
    }
    match prewarp(Hz::new(24_000.0), rate) {
        Err(DesignError::Cutoff { cutoff, nyquist }) => {
            assert_eq!((cutoff, nyquist), (Hz::new(24_000.0), Hz::new(24_000.0)));
        }
        other => panic!("{other:?}"),
    }
}

/// The band holds only cutoffs the fallible designs accept, at every rate, and the clamps move a
/// frequency to its nearest edge (a NaN to the lower one).
#[test]
fn a_clamped_cutoff_is_inside_the_band_and_prewarps() {
    for rate in RATES {
        let band = cutoff_range(rate);
        for f in [
            -5.0,
            0.0,
            0.5,
            1.0,
            440.0,
            rate.get() * 0.3,
            rate.get() * 0.499,
            rate.get() * 0.5,
            1e12,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            let clamped = clamp_cutoff(Hz::new(f), rate);
            assert!(band.contains(&clamped), "{f} at {rate:?}");
            assert_eq!(
                prewarp_clamped(Hz::new(f), rate),
                prewarp(clamped, rate).unwrap()
            );
            if band.contains(&Hz::new(f)) {
                assert_eq!(clamped, Hz::new(f));
            }
        }
        assert_eq!(clamp_cutoff(Hz::new(-1.0), rate), *band.start());
        assert_eq!(clamp_cutoff(Hz::new(1e12), rate), *band.end());
        assert_eq!(clamp_cutoff(Hz::new(f64::NAN), rate), *band.start());
    }
}

/// A rate under 2 / 0.499 Hz has no 1 Hz inside Nyquist: the band is the upper edge alone.
#[test]
fn the_band_of_a_tiny_rate_is_its_upper_edge() {
    let rate = SampleRate::new(1.0).unwrap();
    let band = cutoff_range(rate);
    assert_eq!(*band.start(), *band.end());
    assert_eq!(band.end().get(), 0.499);
}

#[test]
fn a_clamped_gain_is_inside_the_range_and_nan_is_zero() {
    assert_eq!(clamp_gain(Db::new(1e9)), MAX_GAIN);
    assert_eq!(clamp_gain(Db::new(f64::INFINITY)), MAX_GAIN);
    assert_eq!(clamp_gain(Db::new(-1e9)), Db::new(-MAX_GAIN.get()));
    assert_eq!(clamp_gain(Db::new(f64::NAN)), Db::new(0.0));
    for g in [-200.0, -6.0, 0.0, 12.5, 200.0] {
        assert_eq!(clamp_gain(Db::new(g)), Db::new(g));
        assert!(half_gain(clamp_gain(Db::new(g))).is_ok());
    }
}
