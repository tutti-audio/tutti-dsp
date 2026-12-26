use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use tutti_units::{Real, Unit};

/// How wide a band of frequencies the Slepian tapers gather: finite and above 0.
///
/// It is written `NW`, the *time-half-bandwidth product*. The band reaches `NW` points of the
/// spectrum to each side of a frequency. About `2NW` tapers fit it well; 4 is a common choice.
///
/// [`Dpss::new`] also refuses an `NW` of half the taper length or more.
///
/// # Examples
///
/// ```
/// use tutti_dsp_window::TimeHalfBandwidth;
///
/// assert_eq!(TimeHalfBandwidth::new(4.0).unwrap().get(), 4.0);
/// assert_eq!(TimeHalfBandwidth::new(0.0), None);
/// assert_eq!(TimeHalfBandwidth::new(f64::NAN), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[cfg_attr(feature = "serde", unit(Serde))]
#[unit(range(
    what = "a finite time-half-bandwidth product above 0",
    valid = |raw| raw.is_finite() && raw > 0.0
))]
pub struct TimeHalfBandwidth(f64);

/// The error returned by [`Dpss::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DpssError {
    /// The length is 0.
    EmptyLength,
    /// The count of tapers is 0.
    NoTapers,
    /// More tapers than samples were asked for.
    TooManyTapers {
        /// The count asked for.
        count: usize,
        /// The length.
        length: usize,
    },
    /// `NW / N` is not below 1/2, so the band would pass half the sample rate (the *Nyquist
    /// frequency*).
    BandwidthTooWide {
        /// The length.
        length: usize,
    },
}

impl fmt::Display for DpssError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyLength => f.write_str("a Slepian taper needs a length of at least 1"),
            Self::NoTapers => f.write_str("a Slepian set needs at least one taper"),
            Self::TooManyTapers { count, length } => {
                write!(
                    f,
                    "{count} tapers asked for, but a length of {length} has {length}"
                )
            }
            Self::BandwidthTooWide { length } => write!(
                f,
                "the half bandwidth NW / {length} is not below 1/2, the Nyquist frequency"
            ),
        }
    }
}

impl core::error::Error for DpssError {}

/// A set of Slepian tapers: several windows for one block, each giving a separate view of it.
///
/// A spectrum measured from one window is noisy. Measuring it once with each taper and averaging
/// gives a steadier one (the *multitaper* estimate). The tapers are orthogonal, so the views are
/// independent.
///
/// A taper is a table of samples, not a curve, so `Dpss` is not a [`Window`](crate::Window).
///
/// # Examples
///
/// Seven tapers for blocks of 64 samples. The first gathers almost all of its energy inside the
/// band:
///
/// ```
/// use tutti_dsp_window::{Dpss, TimeHalfBandwidth};
///
/// let dpss = Dpss::new(64, TimeHalfBandwidth::new(4.0).unwrap(), 7).unwrap();
/// assert_eq!(dpss.count(), 7);
/// assert_eq!(dpss.taper(0).unwrap().len(), 64);
/// assert!(dpss.concentration(0).unwrap() > 0.999_999);
/// ```
///
/// # Properties
///
/// Each taper has unit energy, and any two are orthogonal. Taper `k` changes sign `k` times. It is
/// symmetric for even `k` and antisymmetric for odd `k`.
///
/// The sign is fixed: an even taper has a positive sum, an odd one a positive moment about the
/// middle.
///
/// # Concentration
///
/// The *concentration* `λₖ` is the share of a taper's energy inside the band `|f| < NW / N` (in
/// cycles per sample). Taper `k` has the largest one among those orthogonal to the tapers before
/// it.
///
/// So `1 > λ₀ > λ₁ > … > 0`. About `2NW` are close to 1 and the rest fall toward 0.
///
/// Under about `1e-12` a concentration is lost in rounding: read it as near 0, and do not rely on
/// the order of such values.
///
/// # Algorithm
///
/// The tapers are the eigenvectors of the `N × N` kernel `A[m, n] = sin(2πW(m − n)) / (π(m − n))`,
/// with `A[n, n] = 2W` and `W = NW / N`. The concentrations are its eigenvalues (Slepian 1978, eq.
/// 3, as restated by Hristopulos, "Discrete Prolate Spheroidal Sequence", *Encyclopedia of
/// Mathematical Geosciences*, 2021).
///
/// They are computed from a tridiagonal matrix with the same eigenvectors, the method of Percival
/// and Walden, *Spectral Analysis for Physical Applications*, 1993, chapter 8.
///
/// # Real-time use
///
/// [`new`](Self::new) allocates, and its work grows as `N × count`. The accessors allocate nothing.
#[derive(Clone, Debug, PartialEq)]
pub struct Dpss {
    length: usize,
    bandwidth: TimeHalfBandwidth,
    /// `count` tapers of `length` samples, one after the other.
    tapers: Vec<f64>,
    concentrations: Vec<f64>,
}

/// The most steps the bisection of an eigenvalue takes: it halves an interval of finite doubles,
/// which reaches the precision of the type in under 1100.
const BISECTION_STEPS: usize = 1100;
/// The steps of inverse iteration: the start vector is within a few percent of the eigenvector
/// after one, because the eigenvalue is exact to rounding.
const INVERSE_ITERATIONS: usize = 4;

impl Dpss {
    /// Creates the first `count` tapers of `length` samples.
    ///
    /// # Errors
    ///
    /// Returns [`DpssError`] if `length` or `count` is 0, `count` exceeds `length`, or
    /// `bandwidth / length` is not below 1/2.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_window::{Dpss, DpssError, TimeHalfBandwidth};
    ///
    /// let bandwidth = TimeHalfBandwidth::new(4.0).unwrap();
    /// assert!(Dpss::new(64, bandwidth, 7).is_ok());
    /// // NW = 4 on a block of 8 samples reaches the Nyquist frequency.
    /// assert_eq!(Dpss::new(8, bandwidth, 1), Err(DpssError::BandwidthTooWide { length: 8 }));
    /// ```
    pub fn new(
        length: usize,
        bandwidth: TimeHalfBandwidth,
        count: usize,
    ) -> Result<Self, DpssError> {
        if length == 0 {
            return Err(DpssError::EmptyLength);
        }
        if count == 0 {
            return Err(DpssError::NoTapers);
        }
        if count > length {
            return Err(DpssError::TooManyTapers { count, length });
        }
        let w = bandwidth.get() / length as f64;
        if w >= 0.5 {
            return Err(DpssError::BandwidthTooWide { length });
        }

        let (diagonal, off) = prolate_tridiagonal(length, w);
        let kernel = kernel_row(length, w);
        let mut tapers: Vec<f64> = Vec::with_capacity(length * count);
        let mut concentrations = Vec::with_capacity(count);
        let mut work = Solver::new(length);
        for k in 0..count {
            let theta = nth_largest_eigenvalue(&diagonal, &off, k);
            let mut v = work.eigenvector(&diagonal, &off, theta);
            orient(&mut v, k);
            concentrations.push(concentration(&kernel, &v));
            tapers.extend_from_slice(&v);
        }
        Ok(Self {
            length,
            bandwidth,
            tapers,
            concentrations,
        })
    }

    /// Returns the number of samples in each taper.
    #[must_use]
    pub const fn length(&self) -> usize {
        self.length
    }

    /// Returns the number of tapers.
    #[must_use]
    pub fn count(&self) -> usize {
        self.concentrations.len()
    }

    /// Returns the `NW` the set was built with.
    #[must_use]
    pub const fn bandwidth(&self) -> TimeHalfBandwidth {
        self.bandwidth
    }

    /// Returns taper `k`, or `None` if `k` is not below [`count`](Self::count).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_window::{Dpss, TimeHalfBandwidth};
    ///
    /// let dpss = Dpss::new(64, TimeHalfBandwidth::new(4.0).unwrap(), 2).unwrap();
    /// let energy: f64 = dpss.taper(1).unwrap().iter().map(|x| x * x).sum();
    /// assert!((energy - 1.0).abs() < 1e-12);
    /// assert!(dpss.taper(2).is_none());
    /// ```
    #[must_use]
    pub fn taper(&self, k: usize) -> Option<&[f64]> {
        (k < self.count()).then(|| &self.tapers[k * self.length..(k + 1) * self.length])
    }

    /// Returns the concentration of taper `k`, or `None` if `k` is not below
    /// [`count`](Self::count).
    ///
    /// It is the share of the taper's energy inside the band.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_window::{Dpss, TimeHalfBandwidth};
    ///
    /// let dpss = Dpss::new(64, TimeHalfBandwidth::new(4.0).unwrap(), 2).unwrap();
    /// // The first taper keeps more of its energy in the band than the second.
    /// assert!(dpss.concentration(0).unwrap() > dpss.concentration(1).unwrap());
    /// assert_eq!(dpss.concentration(2), None);
    /// ```
    #[must_use]
    pub fn concentration(&self, k: usize) -> Option<f64> {
        self.concentrations.get(k).copied()
    }

    /// Returns the concentrations of all the tapers, in order.
    #[must_use]
    pub fn concentrations(&self) -> &[f64] {
        &self.concentrations
    }
}

/// The diagonal and the off-diagonal of the tridiagonal matrix that commutes with the sinc kernel
/// of half bandwidth `w`. `off[i]` joins samples `i` and `i + 1`.
fn prolate_tridiagonal(n: usize, w: f64) -> (Vec<f64>, Vec<f64>) {
    let c = <f64 as Real>::cos(2.0 * core::f64::consts::PI * w);
    let nf = n as f64;
    let diagonal = (0..n)
        .map(|i| {
            let half = (nf - 1.0 - 2.0 * i as f64) / 2.0;
            half * half * c
        })
        .collect();
    let off = (1..n).map(|t| t as f64 * (nf - t as f64) / 2.0).collect();
    (diagonal, off)
}

/// The first row of the sinc kernel: `a[d] = sin(2πWd) / (πd)` and `a[0] = 2W`.
fn kernel_row(n: usize, w: f64) -> Vec<f64> {
    let pi = core::f64::consts::PI;
    (0..n)
        .map(|d| {
            if d == 0 {
                2.0 * w
            } else {
                <f64 as Real>::sin(2.0 * pi * w * d as f64) / (pi * d as f64)
            }
        })
        .collect()
}

/// The number of eigenvalues of the tridiagonal matrix below `x`, by the sign changes of the Sturm
/// sequence of the leading minors.
fn eigenvalues_below(diagonal: &[f64], off: &[f64], x: f64) -> usize {
    let tiny = f64::EPSILON * f64::EPSILON;
    let mut q = diagonal[0] - x;
    let mut count = usize::from(q < 0.0);
    for i in 1..diagonal.len() {
        if q == 0.0 {
            q = tiny;
        }
        q = diagonal[i] - x - off[i - 1] * off[i - 1] / q;
        count += usize::from(q < 0.0);
    }
    count
}

/// The `k`-th largest eigenvalue (`k = 0` the largest), by bisection inside Gershgorin's bounds.
fn nth_largest_eigenvalue(diagonal: &[f64], off: &[f64], k: usize) -> f64 {
    let n = diagonal.len();
    let radius = |i: usize| {
        let below = if i > 0 { off[i - 1] } else { 0.0 };
        let above = if i + 1 < n { off[i] } else { 0.0 };
        below + above
    };
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (i, d) in diagonal.iter().enumerate() {
        lo = lo.min(d - radius(i));
        hi = hi.max(d + radius(i));
    }
    // The ascending index of the eigenvalue sought: `index` eigenvalues lie below it.
    let index = n - 1 - k;
    for _ in 0..BISECTION_STEPS {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if eigenvalues_below(diagonal, off, mid) > index {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The workspace of the pivoted tridiagonal solve of inverse iteration.
struct Solver {
    lower: Vec<f64>,
    main: Vec<f64>,
    upper: Vec<f64>,
    upper2: Vec<f64>,
}

impl Solver {
    fn new(n: usize) -> Self {
        Self {
            lower: vec![0.0; n],
            main: vec![0.0; n],
            upper: vec![0.0; n],
            upper2: vec![0.0; n],
        }
    }

    /// The unit eigenvector of eigenvalue `theta`.
    fn eigenvector(&mut self, diagonal: &[f64], off: &[f64], theta: f64) -> Vec<f64> {
        let n = diagonal.len();
        // A start vector with weight on every symmetry: a constant would be orthogonal to an
        // odd taper.
        let mut v: Vec<f64> = (0..n)
            .map(|i| 1.0 + 0.5 * <f64 as Real>::sin(1.0 + i as f64 * 1.7))
            .collect();
        normalise(&mut v);
        for _ in 0..INVERSE_ITERATIONS {
            self.solve_shifted(diagonal, off, theta, &mut v);
            normalise(&mut v);
        }
        v
    }

    /// Replaces `b` by the solution `x` of `(T - theta I) x = b`, by elimination with row
    /// exchanges. A zero pivot, which is the case at an eigenvalue, becomes a tiny one.
    fn solve_shifted(&mut self, diagonal: &[f64], off: &[f64], theta: f64, b: &mut [f64]) {
        let n = diagonal.len();
        let tiny = f64::EPSILON * diagonal.iter().chain(off).fold(1.0, |m, x| m.max(x.abs()));
        for i in 0..n {
            self.main[i] = diagonal[i] - theta;
            self.lower[i] = if i + 1 < n { off[i] } else { 0.0 };
            self.upper[i] = self.lower[i];
            self.upper2[i] = 0.0;
        }
        for i in 0..n.saturating_sub(1) {
            if self.main[i].abs() >= self.lower[i].abs() {
                if self.main[i] == 0.0 {
                    self.main[i] = tiny;
                }
                let fact = self.lower[i] / self.main[i];
                self.main[i + 1] -= fact * self.upper[i];
                b[i + 1] -= fact * b[i];
            } else {
                let fact = self.main[i] / self.lower[i];
                self.main[i] = self.lower[i];
                let moved = self.main[i + 1];
                self.main[i + 1] = self.upper[i] - fact * moved;
                if i + 2 < n {
                    self.upper2[i] = self.upper[i + 1];
                    self.upper[i + 1] = -fact * self.upper2[i];
                }
                self.upper[i] = moved;
                b.swap(i, i + 1);
                b[i + 1] -= fact * b[i];
            }
        }
        if self.main[n - 1] == 0.0 {
            self.main[n - 1] = tiny;
        }
        b[n - 1] /= self.main[n - 1];
        if n > 1 {
            b[n - 2] = (b[n - 2] - self.upper[n - 2] * b[n - 1]) / self.main[n - 2];
        }
        for i in (0..n.saturating_sub(2)).rev() {
            b[i] = (b[i] - self.upper[i] * b[i + 1] - self.upper2[i] * b[i + 2]) / self.main[i];
        }
    }
}

/// Scales `v` to unit energy. The largest magnitude goes first to 1 so the energy cannot overflow.
fn normalise(v: &mut [f64]) {
    let peak = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if peak > 0.0 {
        v.iter_mut().for_each(|x| *x /= peak);
    }
    let norm = <f64 as Real>::sqrt(v.iter().map(|x| x * x).sum());
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
}

/// Fixes the sign of taper `k`: an even taper has a positive sum, an odd one a positive moment
/// about the middle.
fn orient(v: &mut [f64], k: usize) {
    let middle = (v.len() as f64 - 1.0) / 2.0;
    let sign: f64 = if k.is_multiple_of(2) {
        v.iter().sum()
    } else {
        v.iter()
            .enumerate()
            .map(|(i, x)| (i as f64 - middle) * x)
            .sum()
    };
    if sign < 0.0 {
        v.iter_mut().for_each(|x| *x = -*x);
    }
}

/// `λ` of the unit eigenvector `v` of the kernel with first row `kernel`: `(A v)[n] / v[n]` at the
/// sample of largest magnitude, clamped into `[0, 1]`.
fn concentration(kernel: &[f64], v: &[f64]) -> f64 {
    let at = (0..v.len()).fold(
        0,
        |best, i| if v[i].abs() > v[best].abs() { i } else { best },
    );
    let applied: f64 = v
        .iter()
        .enumerate()
        .map(|(j, x)| kernel[at.abs_diff(j)] * x)
        .sum();
    (applied / v[at]).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests;
