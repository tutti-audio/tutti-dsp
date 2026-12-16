//! [`Matrix`]: the feedback matrix of a feedback delay network.

use tutti_units::Real;

/// Why a [`Matrix`] cannot mix a given number of lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum MatrixError {
    /// There are no lines.
    #[error("a feedback matrix mixes at least one line")]
    Empty,
    /// A Hadamard matrix has a power of two of lines.
    #[error("a Hadamard matrix mixes a power of two of lines, not {0}")]
    NotPowerOfTwo(usize),
}

/// The feedback matrix `A` of a feedback delay network, `N` by `N` and orthogonal (Julius O. Smith,
/// *Physical Audio Signal Processing*, "Feedback Delay Networks"; Jot and Chaigne 1991): with
/// every line's absorption at gain one, a loop through an orthogonal matrix keeps its energy, and
/// with a gain below one it loses it at the rate the absorption sets, whatever the matrix.
///
/// Each variant is applied in place and without storing a matrix: [`Householder`] and
/// [`Hadamard`] are `O(N)` and `O(N log N)` where a dense product is `O(N^2)`.
///
/// [`Householder`]: Self::Householder
/// [`Hadamard`]: Self::Hadamard
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Matrix {
    /// The Householder reflection `I - (2 / N) 1 1^T` of the all-ones vector: every line feeds
    /// every other, and it is the smooth end of the choice. It works for any `N`.
    #[default]
    Householder,
    /// The Hadamard matrix over `sqrt(N)`, whose entries are `+-1 / sqrt(N)`: every line feeds every
    /// line at one gain. `N` is a power of two.
    Hadamard,
    /// The identity: each line feeds only itself, so the network is `N` parallel combs, the sparse
    /// end of the choice (Freeverb's combs are this).
    Identity,
}

impl Matrix {
    /// Whether the matrix mixes `lines` lines.
    ///
    /// # Errors
    ///
    /// [`MatrixError::Empty`] for no lines, and [`MatrixError::NotPowerOfTwo`] for a Hadamard
    /// matrix of another size.
    pub fn validate(self, lines: usize) -> Result<(), MatrixError> {
        if lines == 0 {
            return Err(MatrixError::Empty);
        }
        if self == Self::Hadamard && !lines.is_power_of_two() {
            return Err(MatrixError::NotPowerOfTwo(lines));
        }
        Ok(())
    }

    /// Replaces `v` with `A v`. `v` is as long as the lines the matrix was
    /// [validated](Self::validate) for. For a length that is not a power of two, a Hadamard matrix
    /// mixes the largest power of two inside it and leaves the trailing elements unchanged.
    #[inline]
    pub fn apply<F: Real>(self, v: &mut [F]) {
        match self {
            Self::Identity => {}
            Self::Householder => {
                let n = v.len();
                let sum = v.iter().fold(F::ZERO, |s, &x| s + x);
                let reflect = sum * F::from_design(2.0 / n.max(1) as f64);
                for x in v {
                    *x -= reflect;
                }
            }
            Self::Hadamard => {
                if v.is_empty() {
                    return;
                }
                let n = if v.len().is_power_of_two() {
                    v.len()
                } else {
                    // The largest power of two inside the length.
                    1 << v.len().checked_ilog2().unwrap_or(0)
                };
                let v = &mut v[..n];
                let mut half = 1;
                while half < n {
                    for block in v.chunks_exact_mut(2 * half) {
                        let (a, b) = block.split_at_mut(half);
                        for (x, y) in a.iter_mut().zip(b) {
                            let (sum, difference) = (*x + *y, *x - *y);
                            *x = sum;
                            *y = difference;
                        }
                    }
                    half *= 2;
                }
                let scale = F::from_design(1.0 / <f64 as Real>::sqrt(n as f64));
                for x in v {
                    *x *= scale;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
