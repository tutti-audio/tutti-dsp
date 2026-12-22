use super::*;
use crate::testing::{direct_response, response};
use crate::{Butterworth, FilterType, Order};
use tutti_dsp_lti::Lti;

const RATE: SampleRate = SampleRate::HZ_48000;

fn complex(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn analog(poles: &[Complex64], zeros: &[Complex64], gain: f64) -> AnalogFilter {
    AnalogFilter::new(poles, zeros, gain).unwrap()
}

/// The z-plane poles of the sections: the roots of each `1 + a1 z^-1 + a2 z^-2`.
fn digital_poles(sos: &Sos) -> Vec<Complex64> {
    let mut out = Vec::new();
    for s in sos.sections() {
        let disc = complex(s.a1 * s.a1 - 4.0 * s.a2, 0.0).sqrt();
        out.push((complex(-s.a1, 0.0) + disc) / 2.0);
        if s.a2 != 0.0 {
            out.push((complex(-s.a1, 0.0) - disc) / 2.0);
        }
    }
    out
}

/// Each digital pole is `e^{sT}` of an analog pole, exactly (to rounding), every analog pole used
/// once: a mix of real poles and pairs, odd and even counts.
#[test]
fn every_analog_pole_maps_to_its_exponential() {
    let sets: [&[Complex64]; 4] = [
        &[complex(-3_000.0, 0.0)],
        &[complex(-2_000.0, 9_000.0), complex(-2_000.0, -9_000.0)],
        &[
            complex(-500.0, 0.0),
            complex(-1_200.0, 4_000.0),
            complex(-1_200.0, -4_000.0),
            complex(-9_000.0, 0.0),
        ],
        &[
            complex(-700.0, 20_000.0),
            complex(-700.0, -20_000.0),
            complex(-2_500.0, 3_000.0),
            complex(-2_500.0, -3_000.0),
            complex(-100.0, 0.0),
        ],
    ];
    for poles in sets {
        let filter = analog(poles, &[], 1.0e3);
        let sos = filter
            .matched_z(RATE, InfiniteZeros::Nyquist, MatchAt::Dc)
            .unwrap();
        let mut expected: Vec<Complex64> = poles
            .iter()
            .map(|p| {
                let r = (p.re / RATE.get()).exp();
                complex(r * (p.im / RATE.get()).cos(), r * (p.im / RATE.get()).sin())
            })
            .collect();
        for z in digital_poles(&sos) {
            let at = expected
                .iter()
                .position(|e| (e - z).norm_sqr() < 1e-24)
                .unwrap_or_else(|| panic!("{z} is no exponential of {poles:?}"));
            expected.remove(at);
        }
        assert!(expected.is_empty(), "{poles:?}: unused {expected:?}");
        assert!(sos.spectral_radius().unwrap() < 1.0);
    }
}

/// `1 / (s + a)` with the missing zero at the origin is `b0 / (1 - e^{-aT} z^-1)`: the impulse
/// response is `b0 e^{-aTn}`, and the DC match sets `b0 = (1 - e^{-aT}) / a` (the analog DC gain
/// is `1 / a`).
#[test]
fn one_pole_is_an_exponential_impulse_response() {
    for a in [200.0, 3_000.0, 20_000.0] {
        let sos = analog(&[complex(-a, 0.0)], &[], 1.0)
            .matched_z(RATE, InfiniteZeros::Origin, MatchAt::Dc)
            .unwrap();
        let section = sos.sections().next().unwrap();
        let pole = (-a / RATE.get()).exp();
        assert_eq!(sos.len(), 1);
        assert!((section.a1 + pole).abs() < 1e-15);
        assert_eq!((section.b1, section.b2, section.a2), (0.0, 0.0, 0.0));
        assert!((section.b0 - (1.0 - pole) / a).abs() < 1e-15 * (1.0 / a));
    }
}

/// The digital magnitude equals the analog one at the matching frequency, DC or another, for
/// every choice of the infinite zeros, and the sign of the analog gain is kept.
#[test]
fn the_gain_is_matched_at_the_chosen_frequency() {
    let poles = [
        complex(-1_500.0, 12_000.0),
        complex(-1_500.0, -12_000.0),
        complex(-4_000.0, 0.0),
    ];
    let zeros = [complex(-8_000.0, 0.0)];
    for gain in [3.0e6, -3.0e6] {
        let filter = analog(&poles, &zeros, gain);
        for infinite in [InfiniteZeros::Nyquist, InfiniteZeros::Origin] {
            for at in [
                MatchAt::Dc,
                MatchAt::Frequency(Hz::new(1_000.0)),
                MatchAt::Frequency(Hz::new(9_000.0)),
            ] {
                let sos = filter.matched_z(RATE, infinite, at).unwrap();
                let f = match at {
                    MatchAt::Frequency(f) => f.get(),
                    _ => 0.0,
                };
                let want = filter.response(2.0 * std::f64::consts::PI * f);
                let got = direct_response(&sos, f);
                assert!(
                    (got.norm_sqr().sqrt() - want.norm_sqr().sqrt()).abs()
                        < 1e-9 * want.norm_sqr().sqrt(),
                    "{infinite:?} {at:?}"
                );
                // The sign of a real response at DC is the sign of the gain.
                if f == 0.0 {
                    assert_eq!(got.re.signum(), gain.signum());
                }
            }
        }
    }
}

/// A finite zero maps to `e^{sT}` too: a zero at `-z0` puts the digital zero at `e^{-z0 T}`, and
/// the response is zero there.
#[test]
fn a_finite_zero_maps_to_its_exponential() {
    let sos = analog(
        &[complex(-5_000.0, 0.0), complex(-9_000.0, 0.0)],
        &[complex(-2_000.0, 0.0)],
        1.0,
    )
    .matched_z(RATE, InfiniteZeros::Origin, MatchAt::Dc)
    .unwrap();
    let zero = (-2_000.0 / RATE.get()).exp();
    // `H(z)` vanishes at `z = zero`: the numerator `1 - zero z^-1` of one section.
    let numerators: Vec<_> = sos.sections().map(|s| (s.b0, s.b1, s.b2)).collect();
    let at_zero = |(b0, b1, b2): (f64, f64, f64)| b0 + b1 / zero + b2 / (zero * zero);
    assert!(
        numerators.iter().any(|&b| at_zero(b).abs() < 1e-12),
        "{numerators:?}"
    );
}

/// The infinite zeros: at `z = -1` the response is zero at Nyquist; at the origin it is not, and
/// the filter delays by the missing zeros.
#[test]
fn the_infinite_zeros_go_where_they_are_told() {
    let poles = [complex(-6_000.0, 15_000.0), complex(-6_000.0, -15_000.0)];
    let filter = analog(&poles, &[], 1.0e8);
    let nyquist = RATE.get() / 2.0;
    let at_nyquist = filter
        .matched_z(RATE, InfiniteZeros::Nyquist, MatchAt::Dc)
        .unwrap();
    let at_origin = filter
        .matched_z(RATE, InfiniteZeros::Origin, MatchAt::Dc)
        .unwrap();
    assert!(response(&at_nyquist, nyquist).norm_sqr() < 1e-24);
    assert!(response(&at_origin, nyquist).norm_sqr() > 1e-6);
    // Two zeros at `z = 0` are no numerator terms beyond `b0`.
    let s = at_origin.sections().next().unwrap();
    assert_eq!((s.b1, s.b2), (0.0, 0.0));
    let s = at_nyquist.sections().next().unwrap();
    assert!((s.b1 / s.b0 - 2.0).abs() < 1e-12 && (s.b2 / s.b0 - 1.0).abs() < 1e-12);
}

/// Stable in, stable out: any left-half-plane pole gives a digital one inside the circle, even
/// poles far above the rate (`|e^{sT}| < 1`).
#[test]
fn a_stable_analog_filter_gives_a_stable_digital_one() {
    for re in [-1.0, -300.0, -50_000.0, -1.0e6] {
        for im in [0.0, 500.0, 70_000.0, 400_000.0] {
            let poles: Vec<_> = if im == 0.0 {
                vec![complex(re, 0.0)]
            } else {
                vec![complex(re, im), complex(re, -im)]
            };
            let sos = analog(&poles, &[], 1.0).matched_z(
                RATE,
                InfiniteZeros::Origin,
                MatchAt::Frequency(Hz::new(100.0)),
            );
            if let Ok(sos) = sos {
                assert!(sos.spectral_radius().unwrap() < 1.0, "{re} {im}");
            }
        }
    }
}

/// A Butterworth prototype matched-Z agrees with the bilinear design near DC and differs near
/// Nyquist, where the analog tail aliases: under 0.01 dB below a twentieth of the rate, and
/// over 1 dB apart at 20 kHz (with the zeros at the origin).
#[test]
fn matched_z_agrees_with_the_bilinear_design_near_dc_and_differs_near_nyquist() {
    let fc = 2_000.0;
    let n = 4;
    let wc = 2.0 * std::f64::consts::PI * fc;
    let poles: Vec<_> = (0..n)
        .map(|m| {
            let angle = std::f64::consts::PI * (2 * m + n + 1) as f64 / (2 * n) as f64;
            complex(wc * angle.cos(), wc * angle.sin())
        })
        .collect();
    let filter = analog(&poles, &[], wc.powi(n));
    let matched = filter
        .matched_z(RATE, InfiniteZeros::Origin, MatchAt::Dc)
        .unwrap();
    let bilinear = Butterworth::new(FilterType::LowPass, Order::new(n as u8).unwrap())
        .design(Hz::new(fc), RATE)
        .unwrap();
    let gain_db = |sos: &Sos, f: f64| 20.0 * response(sos, f).norm_sqr().sqrt().log10();
    for f in [50.0, 200.0, 400.0] {
        assert!(
            (gain_db(&matched, f) - gain_db(&bilinear, f)).abs() < 0.01,
            "{f}"
        );
    }
    assert!((gain_db(&matched, 20_000.0) - gain_db(&bilinear, 20_000.0)).abs() > 1.0);
}

/// What cannot be matched is refused by name.
#[test]
fn what_cannot_be_matched_is_refused() {
    let filter = analog(&[complex(-1_000.0, 0.0)], &[], 1.0);
    for f in [0.0, 24_000.0, 30_000.0, f64::NAN] {
        assert!(matches!(
            filter.matched_z(RATE, InfiniteZeros::Origin, MatchAt::Frequency(Hz::new(f))),
            Err(MatchedZError::Frequency(DesignError::Cutoff { .. }))
        ));
    }
    // A zero at DC has no DC gain to match.
    let high = analog(&[complex(-1_000.0, 0.0)], &[complex(0.0, 0.0)], 1.0);
    assert_eq!(
        high.matched_z(RATE, InfiniteZeros::Origin, MatchAt::Dc)
            .unwrap_err(),
        MatchedZError::NoGain(Hz::new(0.0))
    );
    assert!(
        high.matched_z(
            RATE,
            InfiniteZeros::Origin,
            MatchAt::Frequency(Hz::new(5_000.0))
        )
        .is_ok()
    );
}

/// The two forms of the response agree.
#[test]
fn the_two_section_forms_agree() {
    let poles = [
        complex(-1_500.0, 12_000.0),
        complex(-1_500.0, -12_000.0),
        complex(-4_000.0, 0.0),
    ];
    let sos = analog(&poles, &[], 1.0e9)
        .matched_z(RATE, InfiniteZeros::Nyquist, MatchAt::Dc)
        .unwrap();
    for f in [100.0, 3_000.0, 12_000.0] {
        assert!((response(&sos, f) - direct_response(&sos, f)).norm_sqr() < 1e-16);
    }
}
