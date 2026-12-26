use num_complex::Complex64;
use tutti_units::Real;

/// The most poles an [`AnalogFilter`] holds: 16, the largest [`Order`](crate::Order).
pub const MAX_POLES: usize = 16;

/// The relative size under which an imaginary part is taken as zero, and under which two roots
/// are taken as conjugates.
const CONJUGATE_TOLERANCE: f64 = 1e-9;

/// The roots of a real polynomial: the real ones, then one root of each conjugate pair (the one
/// with a positive imaginary part).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Roots {
    real: [f64; MAX_POLES],
    reals: usize,
    pairs: [Complex64; MAX_POLES / 2],
    pair_count: usize,
}

impl Roots {
    pub(crate) const NONE: Self = Self {
        real: [0.0; MAX_POLES],
        reals: 0,
        pairs: [Complex64::new(0.0, 0.0); MAX_POLES / 2],
        pair_count: 0,
    };

    /// The roots as given: `None` for more than [`MAX_POLES`], for one that is not finite, or for
    /// a complex root with no conjugate in the list.
    fn from_slice(roots: &[Complex64]) -> Option<Self> {
        let mut out = Self::NONE;
        let mut used = [false; MAX_POLES];
        if roots.len() > MAX_POLES {
            return None;
        }
        for (i, root) in roots.iter().enumerate() {
            if !root.re.is_finite() || !root.im.is_finite() {
                return None;
            }
            if used[i] {
                continue;
            }
            used[i] = true;
            let size = Real::hypot(root.re, root.im);
            if root.im.abs() <= CONJUGATE_TOLERANCE * size {
                out.real[out.reals] = root.re;
                out.reals += 1;
                continue;
            }
            let partner = roots.iter().enumerate().position(|(j, other)| {
                !used[j]
                    && (other.re - root.re).abs() <= CONJUGATE_TOLERANCE * size
                    && (other.im + root.im).abs() <= CONJUGATE_TOLERANCE * size
            })?;
            used[partner] = true;
            out.pairs[out.pair_count] = Complex64::new(root.re, root.im.abs());
            out.pair_count += 1;
        }
        Some(out)
    }

    /// Roots from the real ones and the pair representatives, each with a positive imaginary
    /// part.
    pub(crate) fn from_parts(real: &[f64], pairs: &[Complex64]) -> Self {
        let mut out = Self::NONE;
        for &r in real.iter().take(MAX_POLES) {
            out.real[out.reals] = r;
            out.reals += 1;
        }
        for &p in pairs.iter().take(MAX_POLES / 2) {
            out.pairs[out.pair_count] = p;
            out.pair_count += 1;
        }
        out
    }

    pub(crate) fn count(&self) -> usize {
        self.reals + 2 * self.pair_count
    }

    pub(crate) fn reals(&self) -> &[f64] {
        &self.real[..self.reals]
    }

    pub(crate) fn pairs(&self) -> &[Complex64] {
        &self.pairs[..self.pair_count]
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = Complex64> + '_ {
        let reals = self.reals().iter().map(|&r| Complex64::new(r, 0.0));
        let upper = self.pairs().iter().copied();
        let lower = self.pairs().iter().map(|p| p.conj());
        reals.chain(upper).chain(lower)
    }
}

/// The error returned by [`AnalogFilter::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum AnalogFilterError {
    /// More than [`MAX_POLES`] poles or zeros, a value that is not finite, or a complex one without
    /// its conjugate (the coefficients would not be real).
    #[error("the poles and zeros are not at most 16, finite and closed under conjugation")]
    Roots,
    /// More zeros than poles, so the gain would grow without limit.
    #[error("{zeros} zeros and {poles} poles: the filter is not proper")]
    Improper {
        /// The zeros given.
        zeros: usize,
        /// The poles given.
        poles: usize,
    },
    /// A pole whose real part is not below 0, so the filter would not be stable.
    #[error("a pole is not in the left half plane")]
    NotStable,
    /// The gain is not finite.
    #[error("the gain is not finite")]
    Gain,
}

/// An analog filter given by its poles, zeros and gain, to be turned into a digital one.
///
/// It is `H(s) = K Π(s − z) / Π(s − p)`, with `s` in radians per second. Pass it to
/// [`matched_z`](Self::matched_z). [`Bessel::analog`](crate::Bessel::analog) returns one.
///
/// Its coefficients are real, so each complex pole or zero comes with its conjugate. All poles are
/// in the left half of the plane, there are no more zeros than poles, and at most 16 poles.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tutti_dsp_recursive_design::AnalogFilter;
///
/// // `1 / (s + 2)`: at 0 Hz the gain is a half.
/// let filter = AnalogFilter::new(&[Complex64::new(-2.0, 0.0)], &[], 1.0).unwrap();
/// assert_eq!(filter.response(0.0), Complex64::new(0.5, 0.0));
/// ```
///
/// # Serde
///
/// With the `serde` feature it saves as its poles and zeros, each a pair `[re, im]`, and its gain.
/// Reading goes through [`new`](Self::new), which refuses what it refuses from code.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "AnalogFilterForm", try_from = "AnalogFilterForm")
)]
pub struct AnalogFilter {
    poles: Roots,
    zeros: Roots,
    gain: f64,
}

impl AnalogFilter {
    /// Creates the filter with `poles`, `zeros` and gain `K`.
    ///
    /// A root whose imaginary part is under a billionth of its size counts as real. The imaginary
    /// parts of a conjugate pair are made exactly opposite.
    ///
    /// # Errors
    ///
    /// Returns [`AnalogFilterError`] if a list is too long, not finite or missing a conjugate, if
    /// there are more zeros than poles, if a pole is on or right of the imaginary axis, or if the
    /// gain is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tutti_dsp_recursive_design::{AnalogFilter, AnalogFilterError};
    ///
    /// let unstable = AnalogFilter::new(&[Complex64::new(1.0, 0.0)], &[], 1.0);
    /// assert_eq!(unstable, Err(AnalogFilterError::NotStable));
    /// ```
    pub fn new(
        poles: &[Complex64],
        zeros: &[Complex64],
        gain: f64,
    ) -> Result<Self, AnalogFilterError> {
        let p = Roots::from_slice(poles).ok_or(AnalogFilterError::Roots)?;
        let z = Roots::from_slice(zeros).ok_or(AnalogFilterError::Roots)?;
        Self::from_roots(p, z, gain)
    }

    pub(crate) fn from_roots(
        poles: Roots,
        zeros: Roots,
        gain: f64,
    ) -> Result<Self, AnalogFilterError> {
        if zeros.count() > poles.count() {
            return Err(AnalogFilterError::Improper {
                zeros: zeros.count(),
                poles: poles.count(),
            });
        }
        let stable =
            poles.reals().iter().all(|&r| r < 0.0) && poles.pairs().iter().all(|p| p.re < 0.0);
        if !stable {
            return Err(AnalogFilterError::NotStable);
        }
        if !gain.is_finite() {
            return Err(AnalogFilterError::Gain);
        }
        Ok(Self { poles, zeros, gain })
    }

    /// Returns the gain `K`.
    #[must_use]
    pub const fn gain(&self) -> f64 {
        self.gain
    }

    /// Returns the number of poles.
    #[must_use]
    pub fn order(&self) -> usize {
        self.poles.count()
    }

    /// Returns the poles: the real ones, then the upper roots of the conjugate pairs, then the
    /// lower ones.
    pub fn poles(&self) -> impl Iterator<Item = Complex64> + '_ {
        self.poles.iter()
    }

    /// Returns the zeros, in the same order as [`poles`](Self::poles).
    pub fn zeros(&self) -> impl Iterator<Item = Complex64> + '_ {
        self.zeros.iter()
    }

    pub(crate) fn pole_roots(&self) -> &Roots {
        &self.poles
    }

    pub(crate) fn zero_roots(&self) -> &Roots {
        &self.zeros
    }

    /// Returns `H(jω)`, the response at `omega` radians per second.
    ///
    /// See [`AnalogFilter`] for an example.
    #[must_use]
    pub fn response(&self, omega: f64) -> Complex64 {
        let s = Complex64::new(0.0, omega);
        let numerator = self
            .zeros()
            .fold(Complex64::new(self.gain, 0.0), |h, z| h * (s - z));
        self.poles().fold(numerator, |h, p| h / (s - p))
    }
}

/// The saved form of [`AnalogFilter`]: the arguments of [`AnalogFilter::new`], the roots as
/// `[re, im]`.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "AnalogFilter")]
pub(crate) struct AnalogFilterForm {
    pub(crate) poles: alloc::vec::Vec<[f64; 2]>,
    pub(crate) zeros: alloc::vec::Vec<[f64; 2]>,
    pub(crate) gain: f64,
}

#[cfg(feature = "serde")]
impl From<AnalogFilter> for AnalogFilterForm {
    fn from(filter: AnalogFilter) -> Self {
        let pairs = |roots: &Roots| roots.iter().map(|r| [r.re, r.im]).collect();
        Self {
            poles: pairs(&filter.poles),
            zeros: pairs(&filter.zeros),
            gain: filter.gain,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<AnalogFilterForm> for AnalogFilter {
    type Error = AnalogFilterError;

    fn try_from(form: AnalogFilterForm) -> Result<Self, AnalogFilterError> {
        let roots = |pairs: &[[f64; 2]]| -> alloc::vec::Vec<Complex64> {
            pairs
                .iter()
                .map(|&[re, im]| Complex64::new(re, im))
                .collect()
        };
        Self::new(&roots(&form.poles), &roots(&form.zeros), form.gain)
    }
}

#[cfg(test)]
mod tests;
