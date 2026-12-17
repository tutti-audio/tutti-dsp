use super::*;
use crate::testing::ntf_power;
use tutti_units::Hz;

fn rate(hz: f64) -> SampleRate {
    SampleRate::new(hz).unwrap()
}

#[test]
fn taps_must_be_there_and_finite() {
    assert_eq!(NoiseShaping::from_taps(&[]), Err(NoiseShapingError::NoTaps));
    assert_eq!(
        NoiseShaping::from_taps(&[0.5, f64::NAN]),
        Err(NoiseShapingError::NotFinite { index: 1 })
    );
    assert_eq!(
        NoiseShaping::from_taps(&[f64::INFINITY]),
        Err(NoiseShapingError::NotFinite { index: 0 })
    );
    let shaping = NoiseShaping::from_taps(&[-1.0, 0.25]).unwrap();
    assert_eq!((shaping.order(), shaping.taps()), (2, &[-1.0, 0.25][..]));
}

/// `Σ |c_k|` is the feedback gain.
#[test]
fn the_feedback_gain_is_the_sum_of_the_tap_magnitudes() {
    let shaping = NoiseShaping::from_taps(&[-1.0, 0.25, 0.5]).unwrap();
    assert_eq!(shaping.feedback_gain().get(), 1.75);
}

/// 32 taps at 44.1 kHz, and in proportion to the rate: the filter spans the same time at each.
#[test]
fn the_psychoacoustic_filter_spans_the_same_time_at_every_rate() {
    for (hz, order) in [
        (44_100.0, 32),
        (48_000.0, 35),
        (88_200.0, 64),
        (96_000.0, 70),
        (192_000.0, 139),
    ] {
        let shaping = NoiseShaping::psychoacoustic(rate(hz));
        assert_eq!(shaping.order(), order, "{hz} Hz");
    }
}

/// The mean of `ln |NTF|` over `[0, pi]`, by the trapezoid rule on `M` points.
fn mean_ln_ntf(taps: &[f64]) -> f64 {
    const M: usize = 1 << 14;
    let f = |i: usize| 0.5 * f64::ln(ntf_power(taps, i as f64 / M as f64 * 0.5, 1.0));
    let inner: f64 = (1..M).map(f).sum();
    (inner + 0.5 * (f(0) + f(M))) / M as f64
}

/// The filter is monic and minimum phase, so `∫ ln |NTF| dω` over `[0, π]` is zero (Gerzon and
/// Craven 1989): exactly while every zero of the truncated filter stays inside the unit circle,
/// and the trapezoid rule on 2^14 points of the response is exact to well under `1e-9`, so the
/// mean is below `1e-9` at each rate swept. A filter with a zero outside the circle would not
/// pass: `1 + 2 z^-1` has the mean `ln 2`.
#[test]
fn the_psychoacoustic_ntf_log_magnitude_integrates_to_zero() {
    for hz in [
        8_000.0, 11_025.0, 16_000.0, 22_050.0, 32_000.0, 44_100.0, 48_000.0, 88_200.0, 96_000.0,
        176_400.0, 192_000.0,
    ] {
        let mean = mean_ln_ntf(NoiseShaping::psychoacoustic(rate(hz)).taps());
        assert!(mean.abs() < 1e-9, "{hz} Hz: {mean}");
    }
    assert!((mean_ln_ntf(&[2.0]) - core::f64::consts::LN_2).abs() < 1e-9);
}

/// Terhardt's threshold in dB at `hz`, clamped to its 100 Hz and 12 kHz values outside them.
fn terhardt_db(hz: f64) -> f64 {
    let k = hz.clamp(100.0, 12_000.0) / 1000.0;
    3.64 * f64::powf(k, -0.8) - 6.5 * f64::exp(-0.6 * (k - 3.3) * (k - 3.3))
        + 1e-3 * f64::powf(k, 4.0)
}

/// The NTF follows Terhardt's threshold in Hz: its dB response at `f` is the threshold at `f` less
/// the threshold's mean over `[0, rate / 2]` (the monic filter's mean log magnitude is zero), at
/// 32, 44.1, 48, 88.2, 96 and 192 kHz alike, within 2.5 dB from 2 kHz to 16 kHz. The tolerance is measured, not
/// derived: the worst deviation seen at 44.1 and 96 kHz is 2.1 dB, at 2 kHz, the fit of a 32-tap
/// truncation (70 taps at 96 kHz) of the target. Below 2 kHz the weighting's slope is steeper than
/// the taps resolve.
#[test]
fn the_psychoacoustic_ntf_follows_the_threshold_in_hz_at_six_rates() {
    for hz in [32_000.0, 44_100.0, 48_000.0, 88_200.0, 96_000.0, 192_000.0] {
        let shaping = NoiseShaping::psychoacoustic(rate(hz));
        let m = 20_000;
        let mean = (1..m)
            .map(|i| terhardt_db(i as f64 / m as f64 * hz / 2.0))
            .sum::<f64>()
            / m as f64;
        for f in [2000.0, 3300.0, 5000.0, 8000.0, 12_000.0, 16_000.0] {
            let got = 10.0 * f64::log10(ntf_power(shaping.taps(), f, hz));
            let want = terhardt_db(f) - mean;
            assert!(
                (got - want).abs() < 2.5,
                "{hz} Hz at {f} Hz: {got} dB vs {want} dB"
            );
        }
    }
}

/// `TryFrom<&[f64]>` is `from_taps`: the same filter, the same refusals.
#[test]
fn a_slice_converts_like_from_taps() {
    let taps: &[f64] = &[-1.0, 0.25];
    assert_eq!(NoiseShaping::try_from(taps), NoiseShaping::from_taps(taps));
    assert_eq!(
        NoiseShaping::try_from(&[][..]),
        Err(NoiseShapingError::NoTaps)
    );
    assert_eq!(
        NoiseShaping::try_from(&[0.5, f64::INFINITY][..]),
        Err(NoiseShapingError::NotFinite { index: 1 })
    );
}

fn hz(v: f64) -> Hz {
    Hz::new(v)
}

/// The tap is `-e^(-2π corner / rate)`, the matched-z image of the analog zero at `s = -2π corner`
/// (Smith, *Physical Audio Signal Processing*, "Matched Z Transformation": `s + a` becomes
/// `1 - e^(-a T) z^-1`), so the zero of `1 + c_1 z^-1` is at `z = e^(-2π corner / rate)`.
#[test]
fn the_highpass_zero_is_the_matched_z_image_of_the_analog_zero() {
    for (corner, sample_rate) in [
        (1000.0, 48_000.0),
        (1000.0, 96_000.0),
        (50.0, 44_100.0),
        (10_000.0, 44_100.0),
    ] {
        let shaping = NoiseShaping::highpass(hz(corner), rate(sample_rate)).unwrap();
        assert_eq!(shaping.order(), 1);
        let zero = -shaping.taps()[0];
        let want = f64::exp(-core::f64::consts::TAU * corner / sample_rate);
        assert!((zero - want).abs() < 1e-15, "{corner} Hz at {sample_rate}");
        // The root of `1 + c_1 z^-1` at `z = zero` gives no output.
        assert!((1.0 + shaping.taps()[0] / zero).abs() < 1e-15);
    }
}

/// At `corner` the power is twice the DC power, as the analog `(s + ω_c)` has it, at every rate:
/// the corner is in Hz, not in a fraction of the rate. The digital response departs from the analog
/// one by `O(corner / rate)`, so the ratio is within 1 % of 2 for a corner under a hundredth of the
/// rate and the tolerance is measured at 200 Hz.
#[test]
fn the_highpass_power_doubles_at_the_corner_at_every_rate() {
    for sample_rate in [44_100.0, 48_000.0, 96_000.0, 192_000.0] {
        let shaping = NoiseShaping::highpass(hz(200.0), rate(sample_rate)).unwrap();
        let ratio = ntf_power(shaping.taps(), 200.0, sample_rate)
            / ntf_power(shaping.taps(), 0.0, sample_rate);
        assert!((ratio - 2.0).abs() < 0.02, "{sample_rate} Hz: {ratio}");
    }
}

/// The filter is a first-order monic one with its zero inside the unit circle, so `∫ ln |NTF| dω`
/// is zero (Gerzon and Craven 1989).
#[test]
fn the_highpass_ntf_log_magnitude_integrates_to_zero() {
    for corner in [20.0, 1000.0, 10_000.0, 22_000.0] {
        let shaping = NoiseShaping::highpass(hz(corner), rate(48_000.0)).unwrap();
        assert!(mean_ln_ntf(shaping.taps()).abs() < 1e-9, "{corner} Hz");
    }
}

/// A corner at or below 0, at or above Nyquist, or NaN is refused by name.
#[test]
fn the_highpass_corner_is_in_zero_to_nyquist() {
    let r = rate(48_000.0);
    for corner in [0.0, -1.0, 24_000.0, 30_000.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            NoiseShaping::highpass(hz(corner), r),
            Err(NoiseShapingError::Corner),
            "{corner}"
        );
    }
    assert!(NoiseShaping::highpass(hz(23_999.0), r).is_ok());
}
