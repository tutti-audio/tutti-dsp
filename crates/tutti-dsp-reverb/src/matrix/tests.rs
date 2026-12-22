use tutti_dsp_fixtures::{assert_close, dtft, noise};

use super::*;

/// A reflection of `n` lines, its vector noise.
pub(crate) fn reflection(n: usize) -> Reflection {
    Reflection::new(&noise(n, 11)).unwrap()
}

/// The first row of a circulant orthogonal matrix of `n` lines: the inverse DFT of unit-magnitude
/// bins `e^{i t_m}` with `t_0 = 0`, `t_{n - m} = -t_m` (and `t_{n/2} = pi` for an even `n`), which is
/// real.
pub(crate) fn orthogonal_row(n: usize) -> Vec<f64> {
    let phase = noise(n, 5);
    let angle = |m: usize| {
        if m == 0 {
            0.0
        } else if 2 * m == n {
            core::f64::consts::PI
        } else if 2 * m < n {
            core::f64::consts::PI * phase[m]
        } else {
            -core::f64::consts::PI * phase[n - m]
        }
    };
    (0..n)
        .map(|k| {
            (0..n)
                .map(|m| libm::cos(angle(m) + core::f64::consts::TAU * (m * k) as f64 / n as f64))
                .sum::<f64>()
                / n as f64
        })
        .collect()
}

/// A dense orthogonal matrix of `n` lines, row-major: the identity turned by `4 n` Givens rotations of
/// noise angles and planes.
pub(crate) fn rotation(n: usize) -> Vec<f64> {
    let mut a: Vec<f64> = (0..n * n)
        .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
        .collect();
    let draws = noise(12 * n, 7);
    // One line has no plane to turn in.
    for step in 0..if n < 2 { 0 } else { 4 * n } {
        let i = (((draws[3 * step] + 1.0) / 2.0 * n as f64) as usize).min(n - 1);
        let j =
            (i + 1 + (((draws[3 * step + 1] + 1.0) / 2.0 * (n - 1) as f64) as usize).min(n - 2))
                % n;
        let theta = core::f64::consts::PI * draws[3 * step + 2];
        let (s, c) = (libm::sin(theta), libm::cos(theta));
        for col in 0..n {
            let (x, y) = (a[i * n + col], a[j * n + col]);
            a[i * n + col] = c * x - s * y;
            a[j * n + col] = s * x + c * y;
        }
    }
    a
}

/// Column `j` of `A`: `A e_j`.
fn column(matrix: &Matrix, n: usize, j: usize) -> Vec<f64> {
    let mut v = vec![0.0; n];
    v[j] = 1.0;
    matrix.apply(&mut v);
    v
}

/// Every matrix is orthogonal: its columns are orthonormal, so `A^T A = I`, to rounding, for the sizes
/// a network has (a Hadamard matrix only for powers of two).
#[test]
fn every_matrix_is_orthogonal() {
    for (matrix, sizes) in [
        (Matrix::Householder, &[1usize, 2, 3, 8, 12, 16][..]),
        (Matrix::Hadamard, &[1, 2, 4, 8, 16][..]),
        (Matrix::Identity, &[1, 5, 8][..]),
    ] {
        for &n in sizes {
            matrix.validate(n).unwrap();
            let columns: Vec<Vec<f64>> = (0..n).map(|j| column(&matrix, n, j)).collect();
            for (i, a) in columns.iter().enumerate() {
                for (j, b) in columns.iter().enumerate() {
                    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (dot - want).abs() < 1e-14,
                        "{matrix:?} {n}: <{i}, {j}> = {dot}"
                    );
                }
            }
        }
    }
}

/// The entries are the definitions': Householder `I - (2 / N) 1 1^T` has `1 - 2 / N` on the diagonal and
/// `-2 / N` off it, Hadamard has `+-1 / sqrt(N)` with the Sylvester signs `(-1)^popcount(i & j)`, and
/// the diagonal matrix is the identity.
#[test]
fn the_entries_are_the_definitions() {
    let n = 8;
    for j in 0..n {
        let householder = column(&Matrix::Householder, n, j);
        let hadamard = column(&Matrix::Hadamard, n, j);
        let diagonal = column(&Matrix::Identity, n, j);
        for i in 0..n {
            let h = if i == j {
                1.0 - 2.0 / n as f64
            } else {
                -2.0 / n as f64
            };
            assert!((householder[i] - h).abs() < 1e-15);
            let sign = if (i & j).count_ones() % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            assert!((hadamard[i] - sign / (n as f64).sqrt()).abs() < 1e-15);
            assert_eq!(diagonal[i], if i == j { 1.0 } else { 0.0 });
        }
    }
}

/// A symmetric orthogonal matrix is its own inverse: Householder and Hadamard applied twice give the
/// vector back.
#[test]
fn a_reflection_applied_twice_is_the_identity() {
    let x = tutti_dsp_fixtures::noise(16, 3);
    for matrix in [
        Matrix::Householder,
        Matrix::Hadamard,
        Matrix::Reflection(reflection(16)),
    ] {
        let mut v = x.clone();
        matrix.apply(&mut v);
        matrix.apply(&mut v);
        tutti_dsp_fixtures::assert_close(&v, &x, 1e-14);
    }
}

/// The sizes a matrix refuses are named.
#[test]
fn a_size_a_matrix_cannot_mix_is_refused() {
    assert_eq!(Matrix::Householder.validate(0), Err(MatrixError::Empty));
    assert_eq!(
        Matrix::Hadamard.validate(6),
        Err(MatrixError::NotPowerOfTwo(6))
    );
    assert_eq!(Matrix::Householder.validate(6), Ok(()));
    assert_eq!(Matrix::Identity.validate(6), Ok(()));
}

/// `A^T A = I` to `tolerance`, from the columns `A e_j` the matrix applies.
fn assert_orthogonal(matrix: &Matrix, n: usize, tolerance: f64) {
    let columns: Vec<Vec<f64>> = (0..n).map(|j| column(matrix, n, j)).collect();
    for (i, a) in columns.iter().enumerate() {
        for (j, b) in columns.iter().enumerate() {
            let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let want = if i == j { 1.0 } else { 0.0 };
            assert!(
                (dot - want).abs() < tolerance,
                "{matrix:?} {n}: <{i}, {j}> = {dot}"
            );
        }
    }
}

/// The reflection, circulant and dense matrices are orthogonal: `Q^T Q = I` to `1e-12` at the sizes a
/// network has, so a loop through them is lossless.
#[test]
fn the_reflection_circulant_and_dense_matrices_are_orthogonal() {
    for n in [1, 2, 3, 5, 8, 13, 16, 64] {
        let matrices = [
            Matrix::Reflection(reflection(n)),
            Matrix::Circulant(Circulant::new(&orthogonal_row(n)).unwrap()),
            Matrix::Dense(Dense::new(n, &rotation(n)).unwrap()),
        ];
        for matrix in &matrices {
            matrix.validate(n).unwrap();
            assert_orthogonal(matrix, n, 1e-12);
        }
    }
}

/// The reflection is `I - 2 u u^T / |u|^2` entry by entry, and with `u` the all-ones vector of `n` lines it
/// is the Householder matrix `I - 2 u u^T / n`.
#[test]
fn the_reflection_is_the_identity_less_twice_the_projection() {
    let n = 7;
    let u = noise(n, 2);
    let norm: f64 = u.iter().map(|x| x * x).sum();
    let r = Matrix::Reflection(Reflection::new(&u).unwrap());
    let ones = Matrix::Reflection(Reflection::new(&vec![1.0; n]).unwrap());
    for j in 0..n {
        let (general, flat, householder) = (
            column(&r, n, j),
            column(&ones, n, j),
            column(&Matrix::Householder, n, j),
        );
        for i in 0..n {
            let delta = if i == j { 1.0 } else { 0.0 };
            assert!((general[i] - (delta - 2.0 * u[i] * u[j] / norm)).abs() < 1e-14);
            assert!((flat[i] - (delta - 2.0 / n as f64)).abs() < 1e-14);
            assert!((flat[i] - householder[i]).abs() < 1e-14);
        }
    }
}

/// The DFT diagonalises a circulant matrix: `A` takes the Fourier mode of bin `m` to the same mode
/// times the conjugate of the DFT of the first row at `m`, so the DFT of `A x` is that conjugate times
/// the DFT of `x`, and the bins of an orthogonal matrix have magnitude one.
#[test]
fn a_circulant_matrix_is_diagonalised_by_the_dft() {
    for n in [4, 5, 8, 13] {
        let row = orthogonal_row(n);
        let a = Matrix::Circulant(Circulant::new(&row).unwrap());
        let x = noise(n, 9);
        let mut y = x.clone();
        a.apply(&mut y);
        for m in 0..n {
            let w = core::f64::consts::TAU * m as f64 / n as f64;
            let (cr, ci) = dtft(&row, w);
            assert!((cr.hypot(ci) - 1.0).abs() < 1e-12, "n {n}, bin {m}");
            let (xr, xi) = dtft(&x, w);
            let (yr, yi) = dtft(&y, w);
            // conj(c) * x.
            let (wr, wi) = (cr * xr + ci * xi, cr * xi - ci * xr);
            assert!(
                (yr - wr).abs() < 1e-12 && (yi - wi).abs() < 1e-12,
                "n {n}, bin {m}"
            );
        }
    }
}

/// The first row `(1, 1, 1, -1) / 2` is orthogonal: its autocorrelation round the ring is one at lag
/// zero and `(1 + 1 - 1 - 1) / 4 = 0` at the others, and the first column is `c[-i]`.
#[test]
fn a_circulant_matrix_has_the_ring_convolution_of_its_first_row() {
    let a = Matrix::Circulant(Circulant::new(&[0.5, 0.5, 0.5, -0.5]).unwrap());
    assert_eq!(column(&a, 4, 0), [0.5, -0.5, 0.5, 0.5]);
    let shift = Matrix::Circulant(Circulant::new(&[0.0, 1.0, 0.0]).unwrap());
    let mut v = [1.0, 2.0, 3.0];
    shift.apply(&mut v);
    assert_eq!(v, [2.0, 3.0, 1.0]);
}

/// A dense matrix takes the entries it was given: a rotation by `theta` turns `e_0` to `(cos, sin)`, and
/// the Householder matrix written out entry by entry is the Householder matrix.
#[test]
fn a_dense_matrix_applies_its_entries() {
    let theta = 0.3_f64;
    let (s, c) = (libm::sin(theta), libm::cos(theta));
    let turn = Matrix::Dense(Dense::new(2, &[c, -s, s, c]).unwrap());
    assert_close(&column(&turn, 2, 0), &[c, s], 1e-15);
    let n = 6;
    let entries: Vec<f64> = (0..n * n)
        .map(|k| {
            let delta = if k / n == k % n { 1.0 } else { 0.0 };
            delta - 2.0 / n as f64
        })
        .collect();
    let dense = Matrix::Dense(Dense::new(n, &entries).unwrap());
    let x = noise(n, 4);
    let (mut a, mut b) = (x.clone(), x);
    dense.apply(&mut a);
    Matrix::Householder.apply(&mut b);
    assert_close(&a, &b, 1e-14);
}

/// A matrix that is not orthogonal, not finite or of the wrong shape is named at its constructor.
#[test]
fn a_matrix_that_cannot_be_orthogonal_is_refused() {
    // The DFT of (1, 1, 0, 0) is 2 at DC.
    assert_eq!(
        Circulant::new(&[1.0, 1.0, 0.0, 0.0]),
        Err(MatrixError::NotOrthogonal)
    );
    assert_eq!(Circulant::new(&[]), Err(MatrixError::Empty));
    assert_eq!(
        Circulant::new(&[f64::NAN, 1.0]),
        Err(MatrixError::NotFinite)
    );
    assert_eq!(Circulant::new(&[0.0; 65]), Err(MatrixError::TooLarge(65)));
    assert_eq!(
        Dense::new(2, &[2.0, 0.0, 0.0, 2.0]),
        Err(MatrixError::NotOrthogonal)
    );
    assert_eq!(
        Dense::new(2, &[1.0, 0.0, 0.0]),
        Err(MatrixError::NotSquare { order: 2, len: 3 })
    );
    assert_eq!(Dense::new(0, &[]), Err(MatrixError::Empty));
    assert_eq!(
        Dense::new(2, &[1.0, 0.0, 0.0, f64::INFINITY]),
        Err(MatrixError::NotFinite)
    );
    assert_eq!(Reflection::new(&[]), Err(MatrixError::Empty));
    assert_eq!(Reflection::new(&[0.0, 0.0]), Err(MatrixError::ZeroVector));
    assert_eq!(
        Reflection::new(&[1.0, f64::NAN]),
        Err(MatrixError::NotFinite)
    );
    assert_eq!(
        Reflection::new(&[f64::MAX, f64::MAX]),
        Err(MatrixError::NotFinite)
    );
}

/// A matrix that holds its entries mixes the lines it was made for and no others.
#[test]
fn a_matrix_of_another_order_is_refused() {
    let r = Matrix::Reflection(reflection(3));
    assert_eq!(r.validate(3), Ok(()));
    assert_eq!(
        r.validate(4),
        Err(MatrixError::Order { order: 3, lines: 4 })
    );
    let c = Matrix::Circulant(Circulant::new(&orthogonal_row(4)).unwrap());
    assert_eq!(
        c.validate(2),
        Err(MatrixError::Order { order: 4, lines: 2 })
    );
    let d = Matrix::Dense(Dense::new(2, &[0.0, 1.0, 1.0, 0.0]).unwrap());
    assert_eq!(
        d.validate(8),
        Err(MatrixError::Order { order: 2, lines: 8 })
    );
    assert_eq!(d.validate(0), Err(MatrixError::Empty));
    // A vector that is not of the order is left as it is.
    let mut v = [1.0, 2.0, 3.0, 4.0];
    d.apply(&mut v);
    assert_eq!(v, [1.0, 2.0, 3.0, 4.0]);
}

/// `norm` is at least the 2-norm of the matrix: `|A x| <= norm |x|` for vectors of every sign and of
/// the extremes (a unit vector, all ones, alternating signs, the sign of a row), and the matrices that
/// are orthogonal by construction have a norm of exactly 1 and keep every vector's length.
#[test]
fn the_norm_bounds_the_length_a_matrix_gives_a_vector() {
    let n = 8;
    let matrices = [
        Matrix::Identity,
        Matrix::Householder,
        Matrix::Hadamard,
        Matrix::Reflection(reflection(n)),
        Matrix::Circulant(Circulant::new(&orthogonal_row(n)).unwrap()),
        Matrix::Dense(Dense::new(n, &rotation(n)).unwrap()),
    ];
    let mut vectors: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    vectors.push(vec![1.0; n]);
    vectors.push(
        (0..n)
            .map(|j| if j % 2 == 0 { 1.0 } else { -1.0 })
            .collect(),
    );
    vectors.push(tutti_dsp_fixtures::noise(n, 5));
    vectors.push(tutti_dsp_fixtures::noise(n, 6));
    let length = |v: &[f64]| libm::sqrt(v.iter().map(|x| x * x).sum());
    for matrix in matrices {
        let norm = matrix.norm();
        assert!((1.0..1.0 + 1e-6).contains(&norm), "{matrix:?}: {norm}");
        for v in &vectors {
            let mut w = v.clone();
            matrix.apply(&mut w);
            assert!(length(&w) <= norm * length(v) * (1.0 + 1e-12), "{matrix:?}");
        }
    }
    // The checked matrices have the margin of their tolerance, the others none.
    let dense = Matrix::Dense(Dense::new(n, &rotation(n)).unwrap());
    assert!(dense.norm() > 1.0);
    assert_eq!(Matrix::Hadamard.norm().to_bits(), 1.0f64.to_bits());
}
