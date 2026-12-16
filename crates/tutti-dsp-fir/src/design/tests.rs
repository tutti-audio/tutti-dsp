use core::f64::consts::PI;

use tutti_dsp_fixtures::{dtft, dtft_magnitude};
use tutti_units::Samples;

use super::*;

const RATE: f64 = 48_000.0;

fn rate() -> SampleRate {
    SampleRate::HZ_48000
}

fn hz(v: f64) -> Hz {
    Hz::new(v)
}

/// The ideal gain at `f` of a response: 1 in a passband, 0 in a stopband, `None` in a transition
/// band.
fn ideal(response: FirResponse, transition: f64, f: f64) -> Option<f64> {
    let half = transition / 2.0;
    let side = |edge: f64, pass_below: bool| -> Option<f64> {
        if (f - edge).abs() < half {
            None
        } else {
            Some(if (f < edge) == pass_below { 1.0 } else { 0.0 })
        }
    };
    match response {
        FirResponse::LowPass { cutoff } => side(cutoff.get(), true),
        FirResponse::HighPass { cutoff } => side(cutoff.get(), false),
        FirResponse::HalfBand => side(RATE / 4.0, true),
        FirResponse::BandPass { low, high } => {
            Some(side(low.get(), false)? * side(high.get(), true)?)
        }
        FirResponse::BandStop { low, high } => {
            Some(1.0 - side(low.get(), false)? * side(high.get(), true)?)
        }
    }
}

fn responses() -> [FirResponse; 5] {
    [
        FirResponse::LowPass {
            cutoff: hz(6_000.0),
        },
        FirResponse::HighPass {
            cutoff: hz(6_000.0),
        },
        FirResponse::BandPass {
            low: hz(5_000.0),
            high: hz(11_000.0),
        },
        FirResponse::BandStop {
            low: hz(5_000.0),
            high: hz(11_000.0),
        },
        FirResponse::HalfBand,
    ]
}

/// Kaiser's published length and shape formulas, written out from the text (Kaiser 1974;
/// Oppenheim and Schafer eq. 7.62), so the expected figures do not pass through the
/// implementation.
fn published_order(a: f64, delta_omega: f64) -> usize {
    ((a - 7.95) / (2.285 * delta_omega) + 1.0).ceil() as usize
}

/// scipy's documented example `kaiserord(65, 24/500)`: a width of 24/500 of Nyquist is 0.048 pi
/// rad/frame, and the answer is 167 taps with beta 6.20426.
#[test]
fn the_order_and_beta_reproduce_the_scipy_example() {
    assert_eq!(kaiser_order(65.0, 0.048 * PI), 167);
    assert!((kaiser_beta(Db::new(65.0)).get() - 6.20426).abs() < 1e-5);
}

#[test]
fn the_length_is_odd_and_follows_the_estimate() {
    let fir = FirDesign::new(
        FirResponse::LowPass {
            cutoff: hz(6_000.0),
        },
        hz(1_000.0),
    )
    .attenuation(Db::new(65.0))
    .design(rate())
    .unwrap();
    let want = published_order(65.0, 2.0 * PI * 1_000.0 / RATE) | 1;
    assert_eq!(fir.len(), Samples::new(want));
    assert_eq!(fir.len().get() % 2, 1);
    assert_eq!(fir.delay(), Samples::new((want - 1) / 2));
}

/// The passband stays within the Kaiser ripple `delta = 10^(-A/20)` and the stopband at or below
/// `-A` dB, each with a stated margin, outside the transition bands, on a dense grid. Kaiser's
/// estimate is approximate: the margin is 1.5 times the ripple and 3 dB.
#[test]
fn every_response_meets_its_ripple_and_attenuation() {
    for a in [40.0f64, 60.0, 80.0] {
        let delta = 10f64.powf(-a / 20.0);
        for response in responses() {
            let transition = 1_000.0f64;
            let fir = FirDesign::new(response, hz(transition))
                .attenuation(Db::new(a))
                .design(rate())
                .unwrap();
            let grid = 4_096;
            for i in 0..=grid {
                let omega = PI * f64::from(i) / f64::from(grid);
                let f = omega * RATE / (2.0 * PI);
                let Some(want) = ideal(response, transition, f) else {
                    continue;
                };
                let got = dtft_magnitude(fir.taps(), omega);
                if want == 1.0 {
                    assert!(
                        (got - 1.0).abs() <= 1.5 * delta,
                        "{response:?} A={a} f={f}: {got}"
                    );
                } else {
                    let limit = 10f64.powf((-a + 3.0) / 20.0);
                    assert!(got <= limit, "{response:?} A={a} f={f}: {got} > {limit}");
                }
            }
        }
    }
}

/// The cutoff is the midpoint of its transition band, where a windowed sinc has half its
/// passband gain: the window's spectrum is symmetric, so the ideal step is averaged to 1/2.
#[test]
fn the_gain_at_a_cutoff_is_one_half() {
    let delta = 10f64.powf(-60.0 / 20.0);
    for response in responses() {
        let edges: &[f64] = match response {
            FirResponse::LowPass { cutoff } | FirResponse::HighPass { cutoff } => &[cutoff.get()],
            FirResponse::BandPass { low, high } | FirResponse::BandStop { low, high } => {
                &[low.get(), high.get()]
            }
            FirResponse::HalfBand => &[RATE / 4.0],
        };
        let fir = FirDesign::new(response, hz(1_000.0))
            .design(rate())
            .unwrap();
        for &f in edges {
            let got = dtft_magnitude(fir.taps(), 2.0 * PI * f / RATE);
            assert!(
                (got - 0.5).abs() < 2.0 * delta,
                "{response:?} at {f}: {got}"
            );
        }
    }
}

#[test]
fn the_taps_are_symmetric_bit_for_bit() {
    for response in responses() {
        let fir = FirDesign::new(response, hz(800.0)).design(rate()).unwrap();
        let h = fir.taps();
        for n in 0..h.len() {
            assert_eq!(
                h[n].to_bits(),
                h[h.len() - 1 - n].to_bits(),
                "{response:?} tap {n}"
            );
        }
    }
}

/// A symmetric odd-length filter is `e^(-jwD) A(w)` with `A` real and `D = (N - 1) / 2`: rotating
/// the response by `e^(jwD)` leaves no imaginary part, at every frequency, and the group delay is
/// `D` (Smith, *Introduction to Digital Filters*, "Linear Phase Filters").
#[test]
fn the_phase_is_linear_with_a_delay_of_half_the_length() {
    for response in responses() {
        let fir = FirDesign::new(response, hz(800.0)).design(rate()).unwrap();
        let d = fir.delay().get() as f64;
        assert_eq!(d, (fir.len().get() as f64 - 1.0) / 2.0);
        for i in 0..=512 {
            let w = PI * f64::from(i) / 512.0;
            let (re, im) = dtft(fir.taps(), w);
            let (cos, sin) = (libm::cos(w * d), libm::sin(w * d));
            let rotated_im = re * sin + im * cos;
            assert!(rotated_im.abs() < 1e-12, "{response:?} w={w}: {rotated_im}");
        }
    }
}

#[test]
fn the_dc_nyquist_and_centre_gains_are_one() {
    let n = |fir: &Fir| fir.len().get() as f64;
    let low = FirDesign::new(
        FirResponse::LowPass {
            cutoff: hz(3_000.0),
        },
        hz(600.0),
    )
    .design(rate())
    .unwrap();
    let dc: f64 = low.taps().iter().sum();
    assert!((dc - 1.0).abs() <= 4.0 * f64::EPSILON * n(&low), "{dc}");

    let high = FirDesign::new(
        FirResponse::HighPass {
            cutoff: hz(3_000.0),
        },
        hz(600.0),
    )
    .design(rate())
    .unwrap();
    assert!((dtft_magnitude(high.taps(), PI) - 1.0).abs() <= 4.0 * f64::EPSILON * n(&high));
    // And it rejects DC.
    assert!(high.taps().iter().sum::<f64>().abs() < 1e-3);

    let band = FirDesign::new(
        FirResponse::BandPass {
            low: hz(5_000.0),
            high: hz(11_000.0),
        },
        hz(800.0),
    )
    .design(rate())
    .unwrap();
    let middle = 2.0 * PI * 8_000.0 / RATE;
    assert!((dtft_magnitude(band.taps(), middle) - 1.0).abs() <= 4.0 * f64::EPSILON * n(&band));
}

#[test]
fn the_half_band_has_exact_zeros_and_a_centre_of_one_half() {
    for transition in [500.0f64, 2_000.0, 6_000.0] {
        let fir = FirDesign::new(FirResponse::HalfBand, hz(transition))
            .attenuation(Db::new(70.0))
            .design(rate())
            .unwrap();
        let h = fir.taps();
        let m = fir.delay().get();
        assert_eq!(fir.len().get() % 4, 3);
        assert_eq!(h[m], 0.5);
        for k in (2..=m).step_by(2) {
            assert_eq!(h[m - k], 0.0);
            assert_eq!(h[m + k], 0.0);
        }
        assert!(h[m - 1] != 0.0);
        // The zero-phase amplitude A(w) = Re(H e^(jwD)) of a half-band satisfies
        // A(w) + A(pi - w) = 1: the zeros and the centre of 1/2 leave only the odd taps, whose
        // cosines are odd about pi / 2.
        let d = m as f64;
        let amplitude = |w: f64| {
            let (re, im) = dtft(h, w);
            re * libm::cos(w * d) - im * libm::sin(w * d)
        };
        for i in 0..=64 {
            let w = PI * f64::from(i) / 64.0;
            let sum = amplitude(w) + amplitude(PI - w);
            assert!((sum - 1.0).abs() < 1e-12, "w={w}: {sum}");
        }
    }
}

#[test]
fn a_cutoff_outside_the_open_band_is_refused() {
    let nyquist = hz(RATE / 2.0);
    for cutoff in [0.0, -1.0, RATE / 2.0, RATE, f64::NAN, f64::INFINITY] {
        let got =
            FirDesign::new(FirResponse::LowPass { cutoff: hz(cutoff) }, hz(100.0)).design(rate());
        assert!(
            matches!(got, Err(FirError::CutoffOutOfRange { nyquist: n, .. }) if n == nyquist),
            "{cutoff}: {got:?}"
        );
    }
    let got = FirDesign::new(
        FirResponse::BandPass {
            low: hz(1_000.0),
            high: hz(RATE),
        },
        hz(100.0),
    )
    .design(rate());
    assert!(matches!(got, Err(FirError::CutoffOutOfRange { .. })));
}

#[test]
fn unordered_band_edges_are_refused() {
    for (low, high) in [(5_000.0, 5_000.0), (6_000.0, 5_000.0)] {
        let got = FirDesign::new(
            FirResponse::BandStop {
                low: hz(low),
                high: hz(high),
            },
            hz(100.0),
        )
        .design(rate());
        assert_eq!(
            got.unwrap_err(),
            FirError::CutoffsUnordered {
                low: hz(low),
                high: hz(high)
            }
        );
    }
}

/// A transition fits between its edge and 0, Nyquist and the neighbouring edge: the widest is
/// twice the distance to 0 or Nyquist, or the gap between the edges, and the error names it.
#[test]
fn a_transition_that_does_not_fit_is_refused_with_the_widest_that_does() {
    let design = |response, transition| FirDesign::new(response, hz(transition)).design(rate());
    let low_pass = FirResponse::LowPass {
        cutoff: hz(1_000.0),
    };
    assert_eq!(
        design(low_pass, 2_001.0).unwrap_err(),
        FirError::TransitionTooWide {
            transition: hz(2_001.0),
            widest: hz(2_000.0)
        }
    );
    assert!(design(low_pass, 2_000.0).is_ok());
    let high_pass = FirResponse::HighPass {
        cutoff: hz(RATE / 2.0 - 500.0),
    };
    assert!(matches!(
        design(high_pass, 1_001.0),
        Err(FirError::TransitionTooWide { widest, .. }) if widest == hz(1_000.0)
    ));
    let band = FirResponse::BandPass {
        low: hz(8_000.0),
        high: hz(8_500.0),
    };
    assert!(matches!(
        design(band, 600.0),
        Err(FirError::TransitionTooWide { widest, .. }) if widest == hz(500.0)
    ));
}

#[test]
fn a_non_positive_transition_or_attenuation_is_refused() {
    let response = FirResponse::LowPass {
        cutoff: hz(3_000.0),
    };
    for t in [0.0, -5.0, f64::NAN, f64::INFINITY] {
        let got = FirDesign::new(response, hz(t)).design(rate());
        assert!(
            matches!(got, Err(FirError::NonPositiveTransition(_))),
            "{t}"
        );
    }
    for a in [0.0, -60.0, f64::NAN, f64::INFINITY] {
        let got = FirDesign::new(response, hz(500.0))
            .attenuation(Db::new(a))
            .design(rate());
        assert!(
            matches!(got, Err(FirError::NonPositiveAttenuation(_))),
            "{a}"
        );
    }
}

/// An attenuation past what `f64` taps resolve (300 dB) is refused by name; 300 dB itself designs.
#[test]
fn an_attenuation_past_the_maximum_is_refused() {
    let response = FirResponse::LowPass {
        cutoff: hz(6_000.0),
    };
    assert!(
        FirDesign::new(response, hz(2_000.0))
            .attenuation(MAX_ATTENUATION)
            .design(rate())
            .is_ok()
    );
    assert!(matches!(
        FirDesign::new(response, hz(2_000.0))
            .attenuation(Db::new(300.1))
            .design(rate()),
        Err(FirError::AttenuationTooHigh { .. })
    ));
}

#[test]
fn a_filter_beyond_the_maximum_length_is_refused() {
    // 1 mHz of transition at 100 dB is millions of taps.
    let got = FirDesign::new(
        FirResponse::LowPass {
            cutoff: hz(6_000.0),
        },
        hz(0.001),
    )
    .attenuation(Db::new(100.0))
    .design(rate());
    assert!(matches!(got, Err(FirError::TooLong { max, .. }) if max == MAX_LEN));
}
