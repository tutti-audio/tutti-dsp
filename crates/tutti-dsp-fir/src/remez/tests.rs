use core::f64::consts::PI;
use core::num::NonZeroUsize;

use tutti_dsp_fixtures::dtft_magnitude;
use tutti_test_support::range_contract::{RangeContract, check_range_contract};

use super::*;
use crate::FirDesign;
use crate::testing::stopband;

fn rate() -> SampleRate {
    SampleRate::HZ_48000
}

fn hertz(v: f64) -> Hz {
    Hz::new(v)
}

fn len(n: usize) -> RemezLength {
    RemezLength::new(n).unwrap()
}

/// The amplitude response `A(w)` of symmetric odd-length taps: the DTFT magnitude's signed form,
/// `sum h[k] e^(-jw(k - L))`, which is real.
fn amplitude(taps: &[f64], w: f64) -> f64 {
    let centre = (taps.len() - 1) / 2;
    taps.iter()
        .enumerate()
        .map(|(k, h)| h * (w * (k as f64 - centre as f64)).cos())
        .sum()
}

/// The unweighted deviation `A - D` and the weighted error at `n` points of `[low, high]` Hz.
fn errors(taps: &[f64], band: &RemezBand, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let f = band.low.get() + (band.high.get() - band.low.get()) * i as f64 / (n - 1) as f64;
            let w = 2.0 * PI * f / rate().get();
            band.weight().get() * (amplitude(taps, w) - band.gain.get())
        })
        .collect()
}

/// The Chebyshev polynomial `T_n(u) = cosh(n acosh u)` for `u >= 1`.
fn chebyshev(n: usize, u: f64) -> f64 {
    (n as f64 * u.acosh()).cosh()
}

/// A single passband frequency at DC and a stopband from `ws` to Nyquist is the Dolph-Chebyshev
/// problem. Its minimax polynomial in `x = cos w` of degree `L` is `T_L(u(x)) / T_L(u(1))` with
/// `u` mapping the stopband `[-1, cos ws]` onto `[-1, 1]`, so `u(1) = (3 - c) / (1 + c)`, scaled so
/// that `A(0) = 1 / (1 + d)` and the stopband ripple equals the DC error: with `d = 1 / T_L(u(1))`
/// the error is `d / (1 + d)`.
#[test]
fn a_single_passband_point_gives_the_dolph_chebyshev_figures() {
    for (taps, stop_hz) in [(21, 9_000.0), (31, 6_000.0), (63, 3_000.0)] {
        let l = (taps - 1) / 2;
        let c = (2.0 * PI * stop_hz / rate().get()).cos();
        let d = 1.0 / chebyshev(l, (3.0 - c) / (1.0 + c));
        let want = d / (1.0 + d);
        let design = RemezDesign::new(
            len(taps),
            [
                RemezBand::new(hertz(0.0), hertz(0.0), Gain::UNITY),
                RemezBand::new(hertz(stop_hz), hertz(24_000.0), Gain::SILENT),
            ],
        );
        let got = design.design(rate()).unwrap();
        // The exchange minimises over the grid, so its error is at most the continuous
        // minimum, and within the grid's resolution of it (the peaks fall between grid points).
        let error = got.weighted_error();
        assert!(error <= want * (1.0 + 1e-9), "{taps}: {error} vs {want}");
        assert!(error >= want * (1.0 - 1e-2), "{taps}: {error} vs {want}");
        let dc: f64 = got.fir().taps().iter().sum();
        assert!((dc - 1.0 / (1.0 + d)).abs() < 1e-6, "{taps}: {dc}");
        // Both bands end with the same error.
        assert!((got.ripple()[0].get() / error - 1.0).abs() < 1e-6);
        assert!((got.ripple()[1].get() / error - 1.0).abs() < 1e-6);
        // The continuous ripple of the taps, found on a fine grid, is the Dolph-Chebyshev one up to
        // the design grid: the first peaks beside the band edge are closer than its points.
        let stop = RemezBand::new(hertz(stop_hz), hertz(24_000.0), Gain::SILENT);
        let worst = errors(got.fir().taps(), &stop, 20_001)
            .iter()
            .fold(0.0f64, |a, e| a.max(e.abs()));
        assert!(
            (worst / want - 1.0).abs() < 5e-2,
            "{taps}: {worst} vs {want}"
        );
    }
}

/// The alternation theorem: the weighted error of the best approximation of degree `L` reaches
/// its largest size with alternating signs at `L + 2` frequencies of the bands.
#[test]
fn the_error_alternates_at_l_plus_two_frequencies() {
    let bands = [
        RemezBand::new(hertz(0.0), hertz(5_000.0), Gain::UNITY)
            .with_weight(RemezWeight::new(1.0).unwrap()),
        RemezBand::new(hertz(8_000.0), hertz(24_000.0), Gain::SILENT)
            .with_weight(RemezWeight::new(4.0).unwrap()),
    ];
    for taps in [21, 31, 41] {
        let l = (taps - 1) / 2;
        let result = RemezDesign::new(len(taps), bands).design(rate()).unwrap();
        let delta = result.weighted_error();
        let mut extrema = Vec::new();
        for band in &bands {
            let e = errors(result.fir().taps(), band, 20_001);
            for i in 0..e.len() {
                let (left, right) = (i.checked_sub(1).map(|j| e[j]), e.get(i + 1).copied());
                let peak = left.is_none_or(|v| e[i].abs() >= v.abs())
                    && right.is_none_or(|v| e[i].abs() >= v.abs());
                if peak && e[i].abs() > delta * (1.0 - 1e-2) {
                    extrema.push(e[i]);
                }
            }
        }
        assert!(extrema.len() >= l + 2, "{taps}: {} extrema", extrema.len());
        // No error exceeds the level, and the extrema alternate in sign.
        assert!(extrema.iter().all(|e| e.abs() < delta * (1.0 + 1e-2)));
        let signs: Vec<bool> = extrema.iter().map(|e| *e > 0.0).collect();
        assert!(signs.windows(2).all(|w| w[0] != w[1]), "{taps}: {signs:?}");
    }
}

/// Equiripple is minimax: with the weights of the window design's spec, the largest error is at
/// most the Kaiser design's of the same length.
#[test]
fn the_ripple_is_no_worse_than_the_kaiser_designs() {
    let kaiser = FirDesign::new(
        FirResponse::LowPass {
            cutoff: hertz(6_000.0),
        },
        hertz(2_000.0),
    )
    .with_attenuation(stopband(50.0))
    .design(rate())
    .unwrap();
    let bands = [
        RemezBand::new(hertz(0.0), hertz(5_000.0), Gain::UNITY),
        RemezBand::new(hertz(7_000.0), hertz(24_000.0), Gain::SILENT),
    ];
    let worst = |taps: &[f64]| {
        bands
            .iter()
            .flat_map(|b| errors(taps, b, 4_001))
            .fold(0.0, |a: f64, e| a.max(e.abs()))
    };
    let remez = RemezDesign::new(RemezLength::new(kaiser.taps().len()).unwrap(), bands)
        .design(rate())
        .unwrap();
    let (a, b) = (worst(remez.fir().taps()), worst(kaiser.taps()));
    assert!(a < b, "{a} vs {b}");
    assert!((a - remez.weighted_error()).abs() < 1e-2 * a);
}

/// A band with ten times the weight ends with a tenth of the ripple.
#[test]
fn the_ripple_is_inversely_proportional_to_the_weight() {
    let result = RemezDesign::new(
        len(31),
        [
            RemezBand::new(hertz(0.0), hertz(4_000.0), Gain::UNITY),
            RemezBand::new(hertz(8_000.0), hertz(24_000.0), Gain::SILENT)
                .with_weight(RemezWeight::new(10.0).unwrap()),
        ],
    )
    .design(rate())
    .unwrap();
    let ratio = result.ripple()[0].get() / result.ripple()[1].get();
    assert!((ratio - 10.0).abs() < 1e-4, "{ratio}");
}

/// Bands symmetric about a quarter of the rate, with equal weights, give a half-band filter: every
/// tap at an even offset from the centre but the centre is zero, and the centre is 1/2.
#[test]
fn a_symmetric_band_pair_gives_a_half_band_filter() {
    let result = RemezDesign::new(
        len(31),
        [
            RemezBand::new(hertz(0.0), hertz(9_000.0), Gain::UNITY),
            RemezBand::new(hertz(15_000.0), hertz(24_000.0), Gain::SILENT),
        ],
    )
    .design(rate())
    .unwrap();
    let taps = result.fir().taps();
    let centre = taps.len() / 2;
    assert!((taps[centre] - 0.5).abs() < 1e-9, "{}", taps[centre]);
    for k in (2..=centre).step_by(2) {
        assert!(taps[centre - k].abs() < 1e-9, "{k}: {}", taps[centre - k]);
    }
    assert!(taps[centre - 1].abs() > 0.1);
}

#[test]
fn the_taps_are_symmetric_bit_for_bit_and_the_filter_linear_phase() {
    let result = RemezDesign::new(
        len(45),
        [
            RemezBand::new(hertz(0.0), hertz(3_000.0), Gain::SILENT),
            RemezBand::new(hertz(5_000.0), hertz(9_000.0), Gain::UNITY),
            RemezBand::new(hertz(11_000.0), hertz(24_000.0), Gain::SILENT),
        ],
    )
    .design(rate())
    .unwrap();
    let fir = result.into_fir();
    assert!(fir.taps().iter().eq(fir.taps().iter().rev()));
    assert_eq!(fir.len().get(), 45);
    // The pass band of the band-pass is where the filter is 1.
    assert!((dtft_magnitude(fir.taps(), 2.0 * PI * 7_000.0 / 48_000.0) - 1.0).abs() < 0.05);
    assert!(dtft_magnitude(fir.taps(), 2.0 * PI * 1_000.0 / 48_000.0) < 0.05);
}

#[test]
fn a_response_gives_the_bands_around_its_cutoff() {
    let from_response = RemezDesign::from_response(
        len(31),
        FirResponse::LowPass {
            cutoff: hertz(6_000.0),
        },
        hertz(2_000.0),
        rate(),
    )
    .unwrap();
    let by_hand = RemezDesign::new(
        len(31),
        [
            RemezBand::new(hertz(0.0), hertz(5_000.0), Gain::UNITY),
            RemezBand::new(hertz(7_000.0), hertz(24_000.0), Gain::SILENT),
        ],
    );
    assert_eq!(from_response, by_hand);
    let bad = RemezDesign::from_response(
        len(31),
        FirResponse::LowPass {
            cutoff: hertz(30_000.0),
        },
        hertz(2_000.0),
        rate(),
    );
    assert!(matches!(bad, Err(FirError::CutoffOutOfRange { .. })));
    let wide = RemezDesign::from_response(
        len(31),
        FirResponse::LowPass {
            cutoff: hertz(6_000.0),
        },
        hertz(20_000.0),
        rate(),
    );
    assert!(matches!(wide, Err(FirError::TransitionTooWide { .. })));
}

#[test]
fn every_response_designs_a_filter_that_passes_and_stops() {
    let magnitude_of = |fir: &Fir, f: f64| dtft_magnitude(fir.taps(), 2.0 * PI * f / 48_000.0);
    let t = hertz(2_000.0);
    let design = |response| {
        RemezDesign::from_response(len(61), response, t, rate())
            .unwrap()
            .design(rate())
            .unwrap()
            .into_fir()
    };
    let low = design(FirResponse::LowPass {
        cutoff: hertz(6_000.0),
    });
    assert!(magnitude_of(&low, 1_000.0) > 0.95 && magnitude_of(&low, 12_000.0) < 0.05);
    let high = design(FirResponse::HighPass {
        cutoff: hertz(6_000.0),
    });
    assert!(magnitude_of(&high, 1_000.0) < 0.05 && magnitude_of(&high, 12_000.0) > 0.95);
    let pass = design(FirResponse::BandPass {
        low: hertz(6_000.0),
        high: hertz(12_000.0),
    });
    assert!(
        magnitude_of(&pass, 1_000.0) < 0.05
            && magnitude_of(&pass, 9_000.0) > 0.95
            && magnitude_of(&pass, 20_000.0) < 0.05
    );
    let stop = design(FirResponse::BandStop {
        low: hertz(6_000.0),
        high: hertz(12_000.0),
    });
    assert!(
        magnitude_of(&stop, 1_000.0) > 0.95
            && magnitude_of(&stop, 9_000.0) < 0.05
            && magnitude_of(&stop, 20_000.0) > 0.95
    );
    let half = design(FirResponse::HalfBand);
    assert!(magnitude_of(&half, 1_000.0) > 0.95 && magnitude_of(&half, 20_000.0) < 0.05);
}

#[test]
fn an_exchange_cut_short_names_the_error_it_reached() {
    let design = RemezDesign::new(
        len(61),
        [
            RemezBand::new(hertz(0.0), hertz(5_000.0), Gain::UNITY),
            RemezBand::new(hertz(7_000.0), hertz(24_000.0), Gain::SILENT),
        ],
    );
    let full = design.design(rate()).unwrap();
    let cut = design
        .clone()
        .with_iterations(NonZeroUsize::new(1).unwrap());
    match cut.design(rate()) {
        Err(FirError::NotConverged { error, iterations }) => {
            assert_eq!(iterations, 1);
            // The reached error is that of a set not yet exchanged: no better than the optimum.
            assert!(error > full.weighted_error());
        }
        other => panic!("{other:?}"),
    }
    assert!(full.iterations() > 1 && full.iterations() <= MAX_ITERATIONS);
}

#[test]
fn bad_bands_are_refused_by_name() {
    let one = |bands: Vec<RemezBand>| RemezDesign::new(len(21), bands).design(rate());
    assert_eq!(one(vec![]), Err(FirError::NoBands));
    let swapped = RemezBand::new(hertz(9_000.0), hertz(1_000.0), Gain::UNITY);
    assert!(matches!(
        one(vec![swapped]),
        Err(FirError::CutoffsUnordered { .. })
    ));
    let a = RemezBand::new(hertz(0.0), hertz(9_000.0), Gain::UNITY);
    let b = RemezBand::new(hertz(8_000.0), hertz(24_000.0), Gain::SILENT);
    assert!(matches!(
        one(vec![a, b]),
        Err(FirError::CutoffsUnordered { .. })
    ));
    let past = RemezBand::new(hertz(0.0), hertz(24_001.0), Gain::UNITY);
    assert!(matches!(
        one(vec![past]),
        Err(FirError::CutoffOutOfRange { .. })
    ));
    let nan = RemezBand::new(hertz(f64::NAN), hertz(9_000.0), Gain::UNITY);
    assert!(matches!(
        one(vec![nan]),
        Err(FirError::CutoffOutOfRange { .. })
    ));
    let infinite = RemezBand::new(hertz(0.0), hertz(9_000.0), Gain::new(f64::INFINITY));
    assert_eq!(one(vec![infinite]), Err(FirError::NonFiniteTarget));
    // Two single frequencies cannot fix a filter of ten free coefficients.
    let points = vec![
        RemezBand::new(hertz(0.0), hertz(0.0), Gain::UNITY),
        RemezBand::new(hertz(9_000.0), hertz(9_000.0), Gain::SILENT),
    ];
    assert_eq!(
        one(points),
        Err(FirError::BandsTooNarrow {
            points: 2,
            needed: 12
        })
    );
}

#[test]
fn a_length_is_odd_from_3_to_8191() {
    check_range_contract(&RangeContract {
        new: RemezLength::new,
        get: RemezLength::get,
        valid: &[3, 5, 31, 8189, 8191],
        invalid: &[0, 1, 2, 4, 30, 8190, 8192, 8193],
    });
}

#[test]
fn a_weight_is_finite_and_above_zero() {
    check_range_contract(&RangeContract {
        new: RemezWeight::new,
        get: RemezWeight::get,
        valid: &[1e-300, 1.0, 10.0, 1e300],
        invalid: &[0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
}
