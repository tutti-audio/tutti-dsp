use alloc::boxed::Box;
#[cfg(feature = "serde")]
use alloc::vec::Vec;

use tutti_units::Real;

use crate::MAX_LINES;

/// Why a [`Matrix`] cannot be made, or cannot mix a number of lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum MatrixError {
    /// There are no lines.
    #[error("a feedback matrix mixes at least one line")]
    Empty,
    /// A Hadamard matrix needs a number of lines that is a power of two.
    #[error("a Hadamard matrix mixes a power of two of lines, not {0}")]
    NotPowerOfTwo(usize),
    /// The matrix was made for another number of lines.
    #[error("a matrix of order {order} cannot mix {lines} lines")]
    Order {
        /// The number of lines the matrix was made for.
        order: usize,
        /// The number of lines it was asked to mix.
        lines: usize,
    },
    /// An entry is NaN or infinite.
    #[error("a matrix entry is not finite")]
    NotFinite,
    /// A reflection vector of length zero has no direction.
    #[error("a reflection vector of length zero has no direction")]
    ZeroVector,
    /// A dense matrix needs `order * order` entries.
    #[error("a dense matrix of order {order} has {} entries, not {len}", order * order)]
    NotSquare {
        /// The order given.
        order: usize,
        /// The number of entries given.
        len: usize,
    },
    /// A matrix with stored entries is at most [`MAX_LINES`] lines.
    #[error("a matrix of order {0} is past the {MAX_LINES} lines of a network")]
    TooLarge(usize),
    /// The matrix is not orthogonal, so a loop through it would gain or lose energy.
    #[error("the matrix is not orthogonal: A^T A is not the identity")]
    NotOrthogonal,
}

// The feedback matrix `A` of a feedback delay network, `N` by `N` and orthogonal (Julius O. Smith,
// *Physical Audio Signal Processing*, "Feedback Delay Networks"; Jot and Chaigne 1991): with
// every line's absorption at gain one, a loop through an orthogonal matrix keeps its energy, and
// with a gain below one it loses it at the rate the absorption sets, whatever the matrix.
//
// [`Householder`], [`Hadamard`] and [`Identity`] are applied in place and without storing a matrix, in
// `O(N)`, `O(N log N)` and `O(N)` where a dense product is `O(N^2)`. [`Reflection`](Self::Reflection)
// is `O(N)`; [`Circulant`](Self::Circulant) and [`Dense`](Self::Dense) hold their entries, are made
// by a constructor that refuses a matrix that is not orthogonal, and cost `O(N^2)` a frame.
/// How the delay lines of a feedback delay network are mixed into each other.
///
/// Every choice keeps the energy of the signal (it is *orthogonal*), so only the absorption decides
/// how fast a reverb dies. [`Householder`](Self::Householder) is a good default.
///
/// # Examples
///
/// A Householder matrix spreads one line into every line, keeping the energy:
///
/// ```
/// use tutti_dsp_reverb::Matrix;
///
/// let mut lines = [1.0f64, 0.0, 0.0, 0.0];
/// Matrix::Householder.apply(&mut lines);
/// assert_eq!(lines, [0.5, -0.5, -0.5, -0.5]);
/// assert_eq!(lines.iter().map(|x| x * x).sum::<f64>(), 1.0);
/// ```
///
/// # Cost
///
/// [`Householder`](Self::Householder), [`Hadamard`](Self::Hadamard) and
/// [`Identity`](Self::Identity) store no matrix and take `O(N)`, `O(N log N)` and `O(N)` for `N`
/// lines. [`Reflection`](Self::Reflection) takes `O(N)`. [`Circulant`](Self::Circulant) and
/// [`Dense`](Self::Dense) take `O(N^2)` a frame, and their constructors refuse a matrix that is not
/// orthogonal.
///
/// # Background
///
/// Julius O. Smith, *Physical Audio Signal Processing*, "Feedback Delay Networks"; Jot and Chaigne
/// 1991.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Matrix {
    /// Every line feeds every other: the smooth choice, for any number of lines.
    ///
    /// It is the reflection `I - (2 / N) 1 1^T` of the all-ones vector.
    #[default]
    Householder,
    /// Every line feeds every line at the same level, `+-1 / sqrt(N)`.
    ///
    /// The number of lines must be a power of two.
    Hadamard,
    /// Each line feeds only itself: separate echoes, as in Freeverb's combs.
    Identity,
    /// A mirror in any direction, between no mixing and the Householder's full mixing.
    Reflection(Reflection),
    /// Lines feed each other by their distance round a ring.
    Circulant(Circulant),
    /// Any orthogonal matrix, from its entries, for mixing you design yourself.
    Dense(Dense),
}

impl Matrix {
    /// How far `A^T A` may be from the identity and still count as orthogonal: `1e-9`.
    ///
    /// A matrix written in `f64` that is orthogonal is within `1e-15`.
    pub const ORTHOGONAL_TOLERANCE: f64 = 1e-9;

    /// Checks that the matrix can mix `lines` lines.
    ///
    /// # Errors
    ///
    /// - [`MatrixError::Empty`] for no lines.
    /// - [`MatrixError::NotPowerOfTwo`] for a Hadamard matrix of another size.
    /// - [`MatrixError::Order`] for a matrix made for another number of lines.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_reverb::{Matrix, MatrixError};
    ///
    /// assert_eq!(Matrix::Hadamard.validate(8), Ok(()));
    /// assert_eq!(Matrix::Hadamard.validate(6), Err(MatrixError::NotPowerOfTwo(6)));
    /// ```
    pub fn validate(&self, lines: usize) -> Result<(), MatrixError> {
        if lines == 0 {
            return Err(MatrixError::Empty);
        }
        let order = match self {
            Self::Hadamard if !lines.is_power_of_two() => {
                return Err(MatrixError::NotPowerOfTwo(lines));
            }
            Self::Reflection(r) => r.order(),
            Self::Circulant(c) => c.order(),
            Self::Dense(d) => d.order(),
            _ => lines,
        };
        if order == lines {
            Ok(())
        } else {
            Err(MatrixError::Order { order, lines })
        }
    }

    /// The most the matrix scales a vector's length: its 2-norm, as far as it is known. 1 for the
    /// matrices that are orthogonal by construction, and for a [`Circulant`] or a [`Dense`] one
    /// that was checked to [`ORTHOGONAL_TOLERANCE`](Self::ORTHOGONAL_TOLERANCE), `sqrt(1 + n e)`
    /// for `e` the tolerance (`|A^T A - I|` has an entry under `e` and so a 2-norm under `n e`).
    pub(crate) fn norm(&self) -> f64 {
        match self {
            Self::Circulant(c) => {
                <f64 as Real>::sqrt(1.0 + c.order() as f64 * Self::ORTHOGONAL_TOLERANCE)
            }
            Self::Dense(d) => {
                <f64 as Real>::sqrt(1.0 + d.order() as f64 * Self::ORTHOGONAL_TOLERANCE)
            }
            _ => 1.0,
        }
    }

    /// Replaces `v` with the matrix times `v`, without allocating.
    ///
    /// `v` should be as long as the lines the matrix was [validated](Self::validate) for. Otherwise
    /// a Hadamard matrix mixes the largest power of two inside it and leaves the rest, and a
    /// reflection, circulant or dense matrix leaves `v` unchanged.
    ///
    /// # Examples
    ///
    /// The identity changes nothing; a Hadamard matrix of two lines gives their sum and difference
    /// over `sqrt(2)`:
    ///
    /// ```
    /// use tutti_dsp_reverb::Matrix;
    ///
    /// let mut v = [1.0f64, 1.0];
    /// Matrix::Identity.apply(&mut v);
    /// assert_eq!(v, [1.0, 1.0]);
    /// Matrix::Hadamard.apply(&mut v);
    /// assert!((v[0] - 2.0f64.sqrt()).abs() < 1e-12 && v[1] == 0.0);
    /// ```
    #[inline]
    pub fn apply<F: Real>(&self, v: &mut [F]) {
        match self {
            Self::Identity => {}
            Self::Reflection(r) => r.apply(v),
            Self::Circulant(c) => c.apply(v),
            Self::Dense(d) => d.apply(v),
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

/// `max |A^T A - I|` of the `n` by `n` matrix `entry(row, column)`: zero for an orthogonal matrix.
fn orthogonality_error(n: usize, entry: impl Fn(usize, usize) -> f64) -> f64 {
    let mut worst = 0.0f64;
    for a in 0..n {
        for b in a..n {
            let dot: f64 = (0..n).map(|i| entry(i, a) * entry(i, b)).sum();
            let want = if a == b { 1.0 } else { 0.0 };
            worst = worst.max(<f64 as Real>::abs(dot - want));
        }
    }
    worst
}

/// Whether `entries` are all finite.
fn check_entries(entries: &[f64]) -> Result<(), MatrixError> {
    if entries.iter().any(|x| !x.is_finite()) {
        return Err(MatrixError::NotFinite);
    }
    Ok(())
}

/// Whether the matrix of `entry` is orthogonal to [`Matrix::ORTHOGONAL_TOLERANCE`].
fn check_orthogonal(n: usize, entry: impl Fn(usize, usize) -> f64) -> Result<(), MatrixError> {
    // A NaN fails the comparison, so it is refused as well.
    if orthogonality_error(n, entry) <= Matrix::ORTHOGONAL_TOLERANCE {
        Ok(())
    } else {
        Err(MatrixError::NotOrthogonal)
    }
}

/// A mirror in the direction of a vector `u`, the matrix of [`Matrix::Reflection`].
///
/// It is orthogonal for any `u` that is not zero. With `u` along one line it only flips that line's
/// sign; with `u` all ones it is [`Matrix::Householder`]. It costs `O(N)`.
///
/// # Examples
///
/// A mirror between two lines swaps them:
///
/// ```
/// use tutti_dsp_reverb::{Matrix, Reflection};
///
/// let swap = Matrix::Reflection(Reflection::new(&[1.0, -1.0, 0.0]).unwrap());
/// let mut v = [3.0f64, 5.0, 7.0];
/// swap.apply(&mut v);
/// assert_eq!(v, [5.0, 3.0, 7.0]);
/// ```
///
/// With the `serde` feature it saves as its `vector` and is read back through [`new`](Self::new).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "ReflectionForm", try_from = "ReflectionForm")
)]
pub struct Reflection {
    vector: Box<[f64]>,
    /// `2 / |u|^2`.
    scale: f64,
}

impl Reflection {
    /// Creates the mirror normal to `vector`, one entry for each line. Allocates.
    ///
    /// # Errors
    ///
    /// [`MatrixError::Empty`] for no entries, [`MatrixError::NotFinite`] for a NaN or an infinity
    /// (or a squared length that overflows), and [`MatrixError::ZeroVector`] for a vector of length
    /// zero.
    ///
    /// See [`Reflection`](Self#examples) for an example.
    pub fn new(vector: &[f64]) -> Result<Self, MatrixError> {
        if vector.is_empty() {
            return Err(MatrixError::Empty);
        }
        check_entries(vector)?;
        let norm_squared: f64 = vector.iter().map(|x| x * x).sum();
        if !norm_squared.is_finite() {
            return Err(MatrixError::NotFinite);
        }
        if norm_squared == 0.0 {
            return Err(MatrixError::ZeroVector);
        }
        Ok(Self {
            vector: vector.into(),
            scale: 2.0 / norm_squared,
        })
    }

    /// Returns the number of lines it mixes.
    #[must_use]
    pub fn order(&self) -> usize {
        self.vector.len()
    }

    /// Returns the vector, as given.
    #[must_use]
    pub fn vector(&self) -> &[f64] {
        &self.vector
    }

    fn apply<F: Real>(&self, v: &mut [F]) {
        if v.len() != self.vector.len() {
            return;
        }
        let dot = self
            .vector
            .iter()
            .zip(v.iter())
            .fold(F::ZERO, |s, (&u, &x)| s + F::from_design(u) * x);
        let reflect = dot * F::from_design(self.scale);
        for (x, &u) in v.iter_mut().zip(&self.vector) {
            *x -= reflect * F::from_design(u);
        }
    }
}

/// A circulant matrix from its first row, the matrix of [`Matrix::Circulant`].
///
/// Each row is the one above moved one place to the right. Entry `(i, j)` is `row[(j - i) mod N]`.
///
/// # Examples
///
/// The first row (1, 1, 1, -1) over 2 makes an orthogonal matrix:
///
/// ```
/// use tutti_dsp_reverb::{Circulant, Matrix};
///
/// let a = Matrix::Circulant(Circulant::new(&[0.5, 0.5, 0.5, -0.5]).unwrap());
/// let mut v = [1.0f64, 0.0, 0.0, 0.0];
/// a.apply(&mut v);
/// // The first column: `row[(0 - i) mod 4]`.
/// assert_eq!(v, [0.5, -0.5, 0.5, 0.5]);
/// ```
///
/// # Which rows work
///
/// The matrix is orthogonal exactly when the discrete Fourier transform of the first row has size
/// one at every frequency. It costs `O(N^2)`.
///
/// With the `serde` feature it saves as its first row and is read back through [`new`](Self::new).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "CirculantForm", try_from = "CirculantForm")
)]
pub struct Circulant {
    row: Box<[f64]>,
}

impl Circulant {
    /// Creates the circulant matrix whose first row is `row`. Allocates.
    ///
    /// # Errors
    ///
    /// [`MatrixError::Empty`], [`MatrixError::TooLarge`] for more than [`MAX_LINES`],
    /// [`MatrixError::NotFinite`], or [`MatrixError::NotOrthogonal`].
    ///
    /// See [`Circulant`](Self#examples) for an example.
    pub fn new(row: &[f64]) -> Result<Self, MatrixError> {
        let n = row.len();
        if n == 0 {
            return Err(MatrixError::Empty);
        }
        if n > MAX_LINES {
            return Err(MatrixError::TooLarge(n));
        }
        check_entries(row)?;
        check_orthogonal(n, |i, j| row[(j + n - i) % n])?;
        Ok(Self { row: row.into() })
    }

    /// Returns the number of lines it mixes.
    #[must_use]
    pub fn order(&self) -> usize {
        self.row.len()
    }

    /// Returns the first row, as given.
    #[must_use]
    pub fn first_row(&self) -> &[f64] {
        &self.row
    }

    fn apply<F: Real>(&self, v: &mut [F]) {
        let n = self.row.len();
        if v.len() != n {
            return;
        }
        // `v` twice over, so `v[(i + k) mod n]` for every `i` is one run of it.
        let mut twice = [F::ZERO; 2 * MAX_LINES];
        twice[..n].copy_from_slice(v);
        twice[n..2 * n].copy_from_slice(v);
        // One entry of the row at a time over every output: each output adds its terms in the
        // order of `k`, and none waits on another's sum.
        let mut out = [F::ZERO; MAX_LINES];
        for (k, &c) in self.row.iter().enumerate() {
            let c = F::from_design(c);
            for (y, &x) in out[..n].iter_mut().zip(&twice[k..k + n]) {
                *y += c * x;
            }
        }
        v.copy_from_slice(&out[..n]);
    }
}

/// Any orthogonal matrix from its entries, the matrix of [`Matrix::Dense`].
///
/// # Examples
///
/// A quarter turn of two lines:
///
/// ```
/// use tutti_dsp_reverb::{Dense, Matrix, MatrixError};
///
/// let quarter = Matrix::Dense(Dense::new(2, &[0.0, -1.0, 1.0, 0.0]).unwrap());
/// let mut v = [1.0f64, 0.0];
/// quarter.apply(&mut v);
/// assert_eq!(v, [0.0, 1.0]);
///
/// // A shear does not keep the energy, so it is refused.
/// assert_eq!(Dense::new(2, &[1.0, 1.0, 0.0, 1.0]), Err(MatrixError::NotOrthogonal));
/// ```
///
/// It costs `O(N^2)`. With the `serde` feature it saves as its order and entries and is read back
/// through [`new`](Self::new).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "DenseForm", try_from = "DenseForm")
)]
pub struct Dense {
    order: usize,
    entries: Box<[f64]>,
    /// The entries column by column, for [`apply`](Self::apply).
    columns: Box<[f64]>,
}

impl Dense {
    /// Creates the matrix of `order` rows and columns from `entries`, row by row. Allocates.
    ///
    /// # Errors
    ///
    /// [`MatrixError::Empty`] for order zero, [`MatrixError::TooLarge`] past [`MAX_LINES`],
    /// [`MatrixError::NotSquare`] if `entries` is not `order * order` long,
    /// [`MatrixError::NotFinite`], or [`MatrixError::NotOrthogonal`].
    ///
    /// See [`Dense`](Self#examples) for an example.
    pub fn new(order: usize, entries: &[f64]) -> Result<Self, MatrixError> {
        if order == 0 {
            return Err(MatrixError::Empty);
        }
        if order > MAX_LINES {
            return Err(MatrixError::TooLarge(order));
        }
        if entries.len() != order * order {
            return Err(MatrixError::NotSquare {
                order,
                len: entries.len(),
            });
        }
        check_entries(entries)?;
        check_orthogonal(order, |i, j| entries[i * order + j])?;
        Ok(Self {
            order,
            entries: entries.into(),
            columns: (0..order * order)
                .map(|i| entries[i % order * order + i / order])
                .collect(),
        })
    }

    /// Returns the number of lines it mixes.
    #[must_use]
    pub fn order(&self) -> usize {
        self.order
    }

    /// Returns the entries, row by row, as given.
    #[must_use]
    pub fn entries(&self) -> &[f64] {
        &self.entries
    }

    fn apply<F: Real>(&self, v: &mut [F]) {
        let n = self.order;
        if v.len() != n {
            return;
        }
        let mut out = [F::ZERO; MAX_LINES];
        // One input at a time over every output, down a column of the matrix: each output adds
        // its terms in the order of the inputs, and none waits on another's sum.
        for (&x, column) in v.iter().zip(self.columns.chunks_exact(n)) {
            for (y, &a) in out[..n].iter_mut().zip(column) {
                *y += F::from_design(a) * x;
            }
        }
        v.copy_from_slice(&out[..n]);
    }
}

/// The saved form of [`Reflection`]: the argument of [`Reflection::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "Reflection")]
struct ReflectionForm {
    vector: Vec<f64>,
}

#[cfg(feature = "serde")]
impl From<Reflection> for ReflectionForm {
    fn from(reflection: Reflection) -> Self {
        Self {
            vector: reflection.vector.into_vec(),
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<ReflectionForm> for Reflection {
    type Error = MatrixError;

    fn try_from(form: ReflectionForm) -> Result<Self, MatrixError> {
        Self::new(&form.vector)
    }
}

/// The saved form of [`Circulant`]: the argument of [`Circulant::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "Circulant")]
struct CirculantForm {
    row: Vec<f64>,
}

#[cfg(feature = "serde")]
impl From<Circulant> for CirculantForm {
    fn from(circulant: Circulant) -> Self {
        Self {
            row: circulant.row.into_vec(),
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<CirculantForm> for Circulant {
    type Error = MatrixError;

    fn try_from(form: CirculantForm) -> Result<Self, MatrixError> {
        Self::new(&form.row)
    }
}

/// The saved form of [`Dense`]: the arguments of [`Dense::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "Dense")]
struct DenseForm {
    order: usize,
    entries: Vec<f64>,
}

#[cfg(feature = "serde")]
impl From<Dense> for DenseForm {
    fn from(dense: Dense) -> Self {
        Self {
            order: dense.order,
            entries: dense.entries.into_vec(),
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<DenseForm> for Dense {
    type Error = MatrixError;

    fn try_from(form: DenseForm) -> Result<Self, MatrixError> {
        Self::new(form.order, &form.entries)
    }
}

#[cfg(test)]
pub(crate) mod tests;
