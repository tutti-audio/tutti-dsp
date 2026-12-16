use super::*;
use tutti_dsp_fixtures::noise;

fn inputs(n: usize) -> ColumnCount<Band> {
    ColumnCount::new(n)
}

fn outputs(n: usize) -> ColumnCount<Coefficient> {
    ColumnCount::new(n)
}

fn full(n: usize) -> Dct2 {
    Dct2::new(inputs(n), outputs(n)).unwrap()
}

fn run(d: &Dct2, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; d.outputs().get()];
    d.process(Spectrum::new(x), SpectrumMut::new(&mut out))
        .unwrap();
    out
}

/// The definition: `c_k = s_k sum_n x_n cos(pi k (2n + 1) / 2N)`, with `s_0 = sqrt(1/N)` and
/// `s_k = sqrt(2/N)`, summed in the test.
fn definition(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    (0..n)
        .map(|k| {
            let s = if k == 0 {
                (1.0 / n as f64).sqrt()
            } else {
                (2.0 / n as f64).sqrt()
            };
            s * x
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    v * (core::f64::consts::PI * k as f64 * (2 * i + 1) as f64 / (2 * n) as f64)
                        .cos()
                })
                .sum::<f64>()
        })
        .collect()
}

/// The DCT-III, the transpose of the DCT-II: `x_n = sum_k s_k c_k cos(pi k (2n + 1) / 2N)`.
fn inverse(c: &[f64]) -> Vec<f64> {
    let n = c.len();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|k| {
                    let s = if k == 0 {
                        (1.0 / n as f64).sqrt()
                    } else {
                        (2.0 / n as f64).sqrt()
                    };
                    s * c[k]
                        * (core::f64::consts::PI * k as f64 * (2 * i + 1) as f64 / (2 * n) as f64)
                            .cos()
                })
                .sum()
        })
        .collect()
}

/// The transform of a seeded vector is the sum of the definition, at several sizes.
#[test]
fn the_transform_is_its_definition() {
    for n in [1usize, 2, 3, 8, 26, 40] {
        let x = noise(n, n as u64);
        let got = run(&full(n), &x);
        for (k, (g, w)) in got.iter().zip(definition(&x)).enumerate() {
            assert!((g - w).abs() < 1e-12, "n {n} c_{k}: {g} vs {w}");
        }
    }
}

/// Orthonormal: the definition's inverse (the transpose) returns the vector, and the norm is
/// kept (Parseval).
#[test]
fn the_transform_round_trips_and_keeps_the_norm() {
    for n in [2usize, 7, 20, 40] {
        let x = noise(n, 100 + n as u64);
        let c = run(&full(n), &x);
        for (a, b) in inverse(&c).iter().zip(&x) {
            assert!((a - b).abs() < 1e-12, "n {n}");
        }
        let (ex, ec): (f64, f64) = (x.iter().map(|v| v * v).sum(), c.iter().map(|v| v * v).sum());
        assert!((ex - ec).abs() < 1e-12 * ex.max(1.0), "n {n}: {ex} {ec}");
    }
}

/// `D D^T = I`: the columns are unit and mutually perpendicular.
#[test]
fn the_dct_matrix_is_orthonormal() {
    for n in [1usize, 2, 7, 20] {
        let d = full(n);
        let cols: Vec<Vec<f64>> = (0..n)
            .map(|j| {
                let mut e = vec![0.0; n];
                e[j] = 1.0;
                run(&d, &e)
            })
            .collect();
        for (a, ca) in cols.iter().enumerate() {
            for (b, cb) in cols.iter().enumerate() {
                let dot: f64 = ca.iter().zip(cb).map(|(x, y)| x * y).sum();
                let want = if a == b { 1.0 } else { 0.0 };
                assert!((dot - want).abs() < 1e-12, "n {n} ({a},{b}): {dot}");
            }
        }
    }
}

/// A constant `c` of `N` points is the DC basis scaled: `c_0 = sqrt(N) c`, `c_k = 0` after.
#[test]
fn a_constant_vector_maps_to_its_dc_coefficient_alone() {
    let n = 16;
    let out = run(&full(n), &vec![2.5; n]);
    assert!(
        (out[0] - 2.5 * (n as f64).sqrt()).abs() < 1e-12,
        "{}",
        out[0]
    );
    assert!(out.iter().skip(1).all(|c| c.abs() < 1e-12));
}

/// Keeping `K < N` coefficients keeps the first `K` of the full transform.
#[test]
fn keeping_fewer_outputs_is_a_prefix() {
    let x: Vec<f64> = (0..12).map(|i| ((i * i) % 7) as f64 - 3.0).collect();
    let all = run(&full(12), &x);
    let few = Dct2::new(inputs(12), outputs(5)).unwrap();
    assert_eq!(few.outputs().get(), 5);
    assert_eq!(run(&few, &x), all[..5]);
}

/// More coefficients than points cannot be kept.
#[test]
fn more_outputs_than_inputs_is_refused() {
    assert_eq!(
        Dct2::new(inputs(12), outputs(40)),
        Err(Dct2Error::TooManyOutputs {
            outputs: outputs(40),
            inputs: inputs(12)
        })
    );
    assert!(Dct2::new(inputs(12), outputs(12)).is_ok());
}

/// A transform of no points, or one that keeps none, is refused by name.
#[test]
fn a_count_of_zero_is_refused() {
    assert_eq!(Dct2::new(inputs(0), outputs(0)), Err(Dct2Error::NoInputs));
    assert_eq!(Dct2::new(inputs(4), outputs(0)), Err(Dct2Error::NoOutputs));
}

/// An input or an output of another width is a `GridError`.
#[test]
fn a_vector_of_another_width_is_refused() {
    let d = Dct2::new(inputs(8), outputs(4)).unwrap();
    let mut out = [0.0f64; 4];
    assert!(matches!(
        d.process(Spectrum::new(&[0.0; 7]), SpectrumMut::new(&mut out)),
        Err(GridError::Width {
            axis: "band",
            expected: 8,
            found: 7
        })
    ));
    let mut five = [0.0f64; 5];
    assert!(matches!(
        d.process(Spectrum::new(&[0.0; 8]), SpectrumMut::new(&mut five)),
        Err(GridError::Width {
            axis: "coefficient",
            expected: 4,
            found: 5
        })
    ));
}

/// The `f32` transform is the `f64` one narrowed once.
#[test]
fn f32_is_the_f64_sum_narrowed() {
    let x = noise(20, 5);
    let d = full(20);
    let wide = run(&d, &x);
    let narrow: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let mut out = vec![0.0f32; 20];
    d.process(Spectrum::new(&narrow), SpectrumMut::new(&mut out))
        .unwrap();
    for (n, w) in out.iter().zip(&wide) {
        assert!((f64::from(*n) - w).abs() < 1e-5, "{n} {w}");
    }
}
