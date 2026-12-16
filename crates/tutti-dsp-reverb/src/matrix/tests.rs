use super::*;

/// Column `j` of `A`: `A e_j`.
fn column(matrix: Matrix, n: usize, j: usize) -> Vec<f64> {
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
            let columns: Vec<Vec<f64>> = (0..n).map(|j| column(matrix, n, j)).collect();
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
        let householder = column(Matrix::Householder, n, j);
        let hadamard = column(Matrix::Hadamard, n, j);
        let diagonal = column(Matrix::Identity, n, j);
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
    for matrix in [Matrix::Householder, Matrix::Hadamard] {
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
