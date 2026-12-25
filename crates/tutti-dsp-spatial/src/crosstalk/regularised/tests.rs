use tutti_dsp_fixtures::{dtft, noise, render};
use tutti_test_support::range_contract::{RangeContract, check_range_contract};
use tutti_units::{Azimuth, Direction, Elevation};

use super::*;
use tutti_dsp_fir::MatrixConvolver;
use tutti_dsp_fixtures::convolve;

const RATE: SampleRate = SampleRate::HZ_48000;

fn direction(azimuth: f64) -> Direction {
    Direction::new(Azimuth::new(azimuth), Elevation::default())
}

/// The plant of a head's shadow: `plant[i][j]` is the near path (1) when `i == j` and the far path
/// (`g` at `d` frames) otherwise.
fn shadow(d: usize, g: f64, len: usize) -> [[Vec<f64>; 2]; 2] {
    let mut near = vec![0.0; len];
    near[0] = 1.0;
    let mut far = vec![0.0; len];
    far[d] = g;
    [[near.clone(), far.clone()], [far, near]]
}

/// A plant with no symmetry: a different decaying noise response on each path.
fn asymmetric(len: usize) -> [[Vec<f64>; 2]; 2] {
    let seeded_taps = |seed: u64| -> Vec<f64> {
        let n = noise(len, seed);
        (0..len)
            .map(|k| n[k] * 0.5f64.powf(k as f64 / 4.0))
            .collect()
    };
    let mut plant = [
        [seeded_taps(1), seeded_taps(2)],
        [seeded_taps(3), seeded_taps(4)],
    ];
    plant[0][0][0] += 1.0;
    plant[1][1][2] += 1.2;
    plant
}

fn design(plant: &[[Vec<f64>; 2]; 2], design: &CrosstalkDesign) -> CrosstalkFilters {
    let left = HrtfMeasurement {
        direction: direction(30.0),
        left: &plant[0][0][..],
        right: &plant[1][0][..],
    };
    let right = HrtfMeasurement {
        direction: direction(-30.0),
        left: &plant[0][1][..],
        right: &plant[1][1][..],
    };
    CrosstalkFilters::design(&left, &right, RATE, RATE, design).unwrap()
}

type Matrix = [[Complex64; 2]; 2];

fn complex(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn mul(a: &Matrix, b: &Matrix) -> Matrix {
    let mut c = [[complex(0.0, 0.0); 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
        }
    }
    c
}

fn hermitian(a: &Matrix) -> Matrix {
    [
        [a[0][0].conj(), a[1][0].conj()],
        [a[0][1].conj(), a[1][1].conj()],
    ]
}

/// The inverse of a 2 by 2 by Cramer's rule: the adjugate over the determinant.
fn cramer(a: &Matrix) -> Matrix {
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    [
        [a[1][1] / det, -a[0][1] / det],
        [-a[1][0] / det, a[0][0] / det],
    ]
}

fn plus_beta(a: &Matrix, beta: f64) -> Matrix {
    [[a[0][0] + beta, a[0][1]], [a[1][0], a[1][1] + beta]]
}

/// The plant at the angular frequency `w`, by the DTFT of its taps.
fn plant_at(plant: &[[Vec<f64>; 2]; 2], w: f64) -> Matrix {
    let plant_entry = |i: usize, j: usize| {
        let (re, im) = dtft(&plant[i][j], w);
        complex(re, im)
    };
    [
        [plant_entry(0, 0), plant_entry(0, 1)],
        [plant_entry(1, 0), plant_entry(1, 1)],
    ]
}

/// The filters at `w` times `e^{jwm}`, `K[o][i]` from the taps of path `(i, o)`, by the DTFT.
fn filters_at(filters: &CrosstalkFilters, w: f64) -> Matrix {
    let m = filters.delay().get() as f64;
    let filter_entry = |o: usize, i: usize| {
        let (re, im) = dtft(filters.taps(i, o).unwrap(), w);
        complex(re, im) * complex(0.0, w * m).exp()
    };
    [
        [filter_entry(0, 0), filter_entry(0, 1)],
        [filter_entry(1, 0), filter_entry(1, 1)],
    ]
}

/// The transform's bins to check: a spread over the circle, including DC and Nyquist.
fn bins(length: usize) -> Vec<f64> {
    [
        0,
        1,
        7,
        33,
        64,
        length / 8,
        length / 3,
        length / 2 - 1,
        length / 2,
    ]
    .iter()
    .map(|&k| 2.0 * core::f64::consts::PI * k as f64 / length as f64)
    .collect()
}

fn close(a: &Matrix, b: &Matrix, tolerance: f64) {
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (a[i][j] - b[i][j]).norm() < tolerance,
                "[{i}][{j}]: {} vs {}",
                a[i][j],
                b[i][j]
            );
        }
    }
}

/// `K` is `(Cᴴ C + β I)⁻¹ Cᴴ` by the other form of the same solution, `Cᴴ (C Cᴴ + β I)⁻¹` inverted by
/// Cramer's rule: an independent solve at a few bins, for a plant with no symmetry.
#[test]
fn the_filters_are_the_regularised_inverse_at_each_bin() {
    let plant = asymmetric(24);
    for beta in [1e-3, 0.05, 2.0] {
        let d = CrosstalkDesign {
            regularisation: Regularisation::new(beta).unwrap(),
            ..CrosstalkDesign {
                delay: Samples::new(37),
                ..CrosstalkDesign::new(Samples::new(256))
            }
        };
        let filters = design(&plant, &d);
        for w in bins(256) {
            let c = plant_at(&plant, w);
            let want = mul(
                &hermitian(&c),
                &cramer(&plus_beta(&mul(&c, &hermitian(&c)), beta)),
            );
            close(&filters_at(&filters, w), &want, 1e-10);
        }
    }
}

/// The cancellation error at every bin is `C K e^{jwm} = I - β (C Cᴴ + β I)⁻¹`, and its largest
/// singular value is `β / (σ² + β)` for the plant's smallest `σ²`, the eigenvalue of `C Cᴴ`.
#[test]
fn the_error_is_beta_over_the_smallest_singular_value_squared_plus_beta() {
    let plant = asymmetric(24);
    let beta = 0.02;
    let d = CrosstalkDesign {
        regularisation: Regularisation::new(beta).unwrap(),
        ..CrosstalkDesign::new(Samples::new(256))
    };
    let filters = design(&plant, &d);
    for w in bins(256) {
        let c = plant_at(&plant, w);
        let product = mul(&c, &filters_at(&filters, w));
        let g = mul(&c, &hermitian(&c));
        let residual = {
            let inv = cramer(&plus_beta(&g, beta));
            [
                [complex(1.0, 0.0) - inv[0][0] * beta, -inv[0][1] * beta],
                [-inv[1][0] * beta, complex(1.0, 0.0) - inv[1][1] * beta],
            ]
        };
        close(&product, &residual, 1e-10);
        // The error matrix `I - C K` is Hermitian: its largest eigenvalue by the 2 by 2 closed form.
        let error = [
            [complex(1.0, 0.0) - product[0][0], -product[0][1]],
            [-product[1][0], complex(1.0, 0.0) - product[1][1]],
        ];
        let (tr, det) = (
            error[0][0].re + error[1][1].re,
            error[0][0].re * error[1][1].re - error[0][1].norm_sqr(),
        );
        let top = (tr + (tr * tr - 4.0 * det).max(0.0).sqrt()) / 2.0;
        let (gt, gd) = (
            g[0][0].re + g[1][1].re,
            g[0][0].re * g[1][1].re - g[0][1].norm_sqr(),
        );
        let lowest = (gt - (gt * gt - 4.0 * gd).max(0.0).sqrt()) / 2.0;
        assert!(
            (top - beta / (lowest + beta)).abs() < 1e-9,
            "w {w}: {top} vs {}",
            beta / (lowest + beta)
        );
    }
}

/// As `β` falls the product `C K e^{jwm}` approaches the identity, and `K` approaches the exact
/// inverse, by Cramer's rule.
#[test]
fn a_vanishing_regularisation_gives_the_exact_inverse() {
    let plant = shadow(3, 0.7, 8);
    let d = CrosstalkDesign {
        regularisation: Regularisation::new(1e-12).unwrap(),
        ..CrosstalkDesign::new(Samples::new(512))
    };
    let filters = design(&plant, &d);
    for w in bins(512) {
        let c = plant_at(&plant, w);
        close(&filters_at(&filters, w), &cramer(&c), 1e-8);
        close(
            &mul(&c, &filters_at(&filters, w)),
            &[
                [complex(1.0, 0.0), complex(0.0, 0.0)],
                [complex(0.0, 0.0), complex(1.0, 0.0)],
            ],
            1e-8,
        );
    }
}

/// The channel separation `|(C K)₀₁| / |(C K)₀₀|` of a head's shadow with `g = 0.7` and `β = 0.01` is
/// under 0.11 (19 dB) at every bin: the error is at most `β / ((1 - g)² + β)` = 0.091, as the
/// plant's smallest singular value is `1 - g`.
#[test]
fn the_separation_exceeds_19_db_over_the_whole_band() {
    let plant = shadow(3, 0.7, 8);
    let filters = design(&plant, &CrosstalkDesign::new(Samples::new(512)));
    for k in 0..=256 {
        let w = 2.0 * core::f64::consts::PI * k as f64 / 512.0;
        let product = mul(&plant_at(&plant, w), &filters_at(&filters, w));
        let ratio = product[0][1].norm() / product[0][0].norm();
        assert!(ratio < 0.11, "bin {k}: {ratio}");
        assert!(product[1][0].norm() / product[1][1].norm() < 0.11);
    }
}

/// The effort falls as `β` rises: the energy of the filters falls, and at every bin each entry of
/// `K` is at most `1 / (2 √β)`.
#[test]
fn the_effort_falls_as_beta_rises() {
    let plant = asymmetric(24);
    let mut last = f64::INFINITY;
    for beta in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0] {
        let d = CrosstalkDesign {
            regularisation: Regularisation::new(beta).unwrap(),
            ..CrosstalkDesign {
                delay: Samples::new(37),
                ..CrosstalkDesign::new(Samples::new(256))
            }
        };
        let filters = design(&plant, &d);
        let energy: f64 = (0..2)
            .flat_map(|i| (0..2).map(move |o| (i, o)))
            .map(|(i, o)| {
                filters
                    .taps(i, o)
                    .unwrap()
                    .iter()
                    .map(|t| t * t)
                    .sum::<f64>()
            })
            .sum();
        assert!(energy < last, "beta {beta}: {energy} vs {last}");
        last = energy;
        let bound = 1.0 / (2.0 * beta.sqrt());
        for w in bins(256) {
            let k = filters_at(&filters, w);
            assert!(
                k.iter().flatten().all(|e| e.norm() <= bound * (1.0 + 1e-9)),
                "beta {beta}"
            );
        }
    }
}

/// A symmetric plant gives a symmetric inverse.
#[test]
fn a_symmetric_plant_has_a_symmetric_inverse() {
    let filters = design(&shadow(4, 0.6, 8), &CrosstalkDesign::new(Samples::new(256)));
    for (a, b) in [((0, 0), (1, 1)), ((0, 1), (1, 0))] {
        let (x, y) = (
            filters.taps(a.0, a.1).unwrap(),
            filters.taps(b.0, b.1).unwrap(),
        );
        assert!(
            x.iter().zip(y).all(|(x, y)| (x - y).abs() < 1e-12),
            "{a:?} vs {b:?}"
        );
    }
}

/// Through the matrix convolver and then the plant in time, the ears hear the input delayed by the
/// modelling delay, to the regularisation's error.
#[test]
fn the_matrix_followed_by_the_plant_returns_the_delayed_input() {
    let plant = shadow(3, 0.7, 8);
    let d = CrosstalkDesign {
        regularisation: Regularisation::new(1e-6).unwrap(),
        delay: Samples::new(200),
        ..CrosstalkDesign::new(Samples::new(512))
    };
    let filters = design(&plant, &d);
    let frames = 1200;
    let x = noise(2 * frames, 77);
    let response = filters.response::<f64>(Samples::new(64)).unwrap();
    let mut matrix = MatrixConvolver::new(filters.sample_rate(), &response).unwrap();
    let v = render(
        ChannelCount::STEREO,
        ChannelCount::STEREO,
        &x,
        100,
        |_, b| matrix.process(&response, b).unwrap(),
    );
    let m = filters.delay().get();
    for ear in 0..2 {
        let mut heard = vec![0.0; frames];
        for speaker in 0..2 {
            let through = convolve(
                &v[speaker * frames..(speaker + 1) * frames],
                &plant[ear][speaker],
            );
            for (h, t) in heard.iter_mut().zip(through) {
                *h += t;
            }
        }
        for n in m..frames {
            let want = x[ear * frames + n - m];
            assert!(
                (heard[n] - want).abs() < 1e-4,
                "ear {ear} frame {n}: {} vs {want}",
                heard[n]
            );
        }
    }
}

/// A plant measured at another rate is resampled, and the design has the filter length asked for.
#[test]
fn a_plant_at_another_rate_is_brought_to_the_rate() {
    let plant = shadow(3, 0.7, 8);
    let measured = |i: usize, j: usize| &plant[i][j][..];
    let left = HrtfMeasurement {
        direction: direction(30.0),
        left: measured(0, 0),
        right: measured(1, 0),
    };
    let right = HrtfMeasurement {
        direction: direction(-30.0),
        left: measured(0, 1),
        right: measured(1, 1),
    };
    let filters = CrosstalkFilters::design(
        &left,
        &right,
        SampleRate::HZ_44100,
        RATE,
        &CrosstalkDesign::new(Samples::new(256)),
    )
    .unwrap();
    assert_eq!(filters.len(), Samples::new(256));
}

#[test]
fn what_cannot_be_inverted_is_refused_by_name() {
    let plant = shadow(3, 0.7, 8);
    let ok = CrosstalkDesign::new(Samples::new(64));
    let designed_from = |plant: &[[Vec<f64>; 2]; 2], d: &CrosstalkDesign| {
        let measured = |i: usize, j: usize| &plant[i][j][..];
        let left = HrtfMeasurement {
            direction: direction(30.0),
            left: measured(0, 0),
            right: measured(1, 0),
        };
        let right = HrtfMeasurement {
            direction: direction(-30.0),
            left: measured(0, 1),
            right: measured(1, 1),
        };
        CrosstalkFilters::design(&left, &right, RATE, RATE, d).err()
    };
    assert_eq!(
        designed_from(&plant, &CrosstalkDesign::new(Samples::new(4))),
        Some(CrosstalkError::FilterLength {
            length: 4,
            plant: 8,
            max: MAX_LENGTH
        })
    );
    assert_eq!(
        designed_from(
            &plant,
            &CrosstalkDesign {
                delay: Samples::new(64),
                ..ok
            }
        ),
        Some(CrosstalkError::Delay {
            delay: 64,
            length: 64
        })
    );
    let mut bad = plant.clone();
    bad[1][0][2] = f64::NAN;
    assert_eq!(designed_from(&bad, &ok), Some(CrosstalkError::NotFinite));
    let mut short = plant.clone();
    short[0][1].pop();
    assert_eq!(
        designed_from(&short, &ok),
        Some(CrosstalkError::Length {
            expected: 8,
            found: 7
        })
    );
    let empty: [[Vec<f64>; 2]; 2] = Default::default();
    assert_eq!(designed_from(&empty, &ok), Some(CrosstalkError::Empty));
    let filters = design(&plant, &ok);
    assert!(filters.taps(2, 0).is_none() && filters.taps(0, 2).is_none());
    assert!(matches!(
        filters.response::<f64>(Samples::new(0)),
        Err(CrosstalkError::Convolver(_))
    ));
}

#[test]
fn a_regularisation_keeps_the_range_checked_shape() {
    check_range_contract(&RangeContract {
        new: Regularisation::new,
        get: Regularisation::get,
        valid: &[1e-12, 0.01, 1.0, 1e6],
        invalid: &[0.0, -0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
    });
}

/// A singular plant (silent, a null at DC, identical ears) gives finite filters at every
/// regularisation, and one outside `1e-100` to `1e100` designs as the nearer of the two.
#[test]
fn a_singular_plant_has_finite_filters_at_every_regularisation() {
    let silent = [0.0; 8];
    let null = [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let near = [1.0, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0];
    let plants = [
        [[silent, silent], [silent, silent]],
        [[null, silent], [silent, null]],
        // Both ears hear the two loudspeakers as one does.
        [[near, null], [near, null]],
        [[near, near], [near, near]],
    ];
    for plant in plants {
        let plant = plant.map(|row| row.map(|path| path.to_vec()));
        let taps = |regularisation: f64| {
            let mut d = CrosstalkDesign::new(Samples::new(64));
            d.regularisation = Regularisation::new(regularisation).unwrap();
            design(&plant, &d).paths
        };
        for (regularisation, taken) in [
            (5e-324, 1e-100),
            (1e-200, 1e-100),
            (1e-100, 1e-100),
            (1e100, 1e100),
            (1e200, 1e100),
            (f64::MAX, 1e100),
        ] {
            let got = taps(regularisation);
            assert!(
                got.iter().flatten().all(|x| x.is_finite()),
                "{regularisation:e}"
            );
            assert_eq!(got, taps(taken), "{regularisation:e}");
        }
    }
}
