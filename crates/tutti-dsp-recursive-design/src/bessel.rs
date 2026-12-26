use num_complex::Complex64;
use tutti_dsp_section::DesignError;
use tutti_units::{Hz, Real, SampleRate};

use crate::analog::{Edge, Poles, Prototype, Prototypes, design, or_empty};
use crate::analog_filter::{AnalogFilter, MAX_POLES, Roots};
use tutti_units::Unit;

use crate::{FilterType, Order, Sos};

/// The iterations the root finder runs at most; the Aberth iteration converges in a few dozen for
/// the orders here.
const ROOT_ITERATIONS: usize = 500;

/// The order of a [`Bessel`] filter, from 1 to 12.
///
/// It stops at 12 because the poles of higher orders lose too much precision in `f64`. At 12 they
/// give back the polynomial's coefficients to about `3e-11`, and each two orders lose another
/// digit.
///
/// # Examples
///
/// [`new`](Self::new) refuses what is not an order, and never clamps:
///
/// ```
/// use tutti_dsp_recursive_design::{BesselOrder, Order};
///
/// assert_eq!(BesselOrder::new(4).map(BesselOrder::order), Order::new(4));
/// assert_eq!(BesselOrder::new(12).map(BesselOrder::get), Some(12));
/// assert_eq!(BesselOrder::new(0), None);
/// assert_eq!(BesselOrder::new(13), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 12))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct BesselOrder(u8);

impl BesselOrder {
    /// Returns the same number as an [`Order`].
    ///
    /// See [`BesselOrder`] for an example.
    #[must_use]
    pub fn order(self) -> Order {
        // 1 to 12 is within the `Order` range of 1 to 16.
        Order::new(self.0).unwrap_or(Order::MAX)
    }
}

/// What the cutoff of a [`Bessel`] filter means.
///
/// A Bessel filter delays all frequencies nearly alike. So its cutoff can name either that delay or
/// the usual 3 dB point.
///
/// The two differ by a factor, 1.756 at order 3 and more at higher orders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum NormalizedBy {
    /// The delay at 0 Hz is `1 / cutoff` (in radians per second).
    ///
    /// The level at the cutoff is -3.01 dB at order 1 and higher than -3 dB from order 2 on.
    Delay,
    /// The level at the cutoff is -3.01 dB.
    Magnitude3Db,
}

/// The filter that keeps the shape of a transient best.
///
/// It delays frequencies alike, so a sharp attack stays sharp. In exchange it cuts less steeply
/// than a [`Butterworth`](crate::Butterworth) filter of the same order.
///
/// The delay is only flat well below the cutoff, and below about a tenth of the sample rate. So
/// this is Bessel-like, not exact.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::{Bessel, BesselOrder, FilterType, NormalizedBy};
/// use tutti_units::{Hz, SampleRate};
///
/// let filter = Bessel::new(FilterType::LowPass, BesselOrder::new(3).unwrap(), NormalizedBy::Delay);
/// assert_eq!(filter.design(Hz::new(1_000.0), SampleRate::HZ_48000).unwrap().len(), 2);
/// // The analog poles of order 3: -2.3222 and -1.8389 ± 1.7544j.
/// let poles: Vec<_> = filter.analog().poles().collect();
/// assert!((poles[0].re + 2.3222).abs() < 1e-4);
/// ```
///
/// # High-pass
///
/// The high-pass is the low-pass with `s` replaced by `1 / s`. Its level at the cutoff is the
/// low-pass's, and its delay is not flat.
///
/// # Algorithm
///
/// The analog filter is `H(s) = θₙ(0) / θₙ(s)` with `θₙ` the reverse Bessel polynomial. It has the
/// flattest delay at 0 Hz of any all-pole filter of its order: the first `2n − 1` derivatives of
/// its group delay vanish there.
///
/// The polynomials follow `θ₀ = 1`, `θ₁ = s + 1`, `θₙ = (2n − 1) θₙ₋₁ + s² θₙ₋₂`, and the poles are
/// found by the Aberth iteration. They go through the bilinear transform, prewarped at the cutoff.
/// See Wikipedia, "Bessel polynomials" and "Bessel filter".
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Bessel {
    filter_type: FilterType,
    order: BesselOrder,
    normalized_by: NormalizedBy,
}

impl Bessel {
    /// Creates a Bessel filter of `order` whose cutoff means `normalized_by`.
    ///
    /// See [`Bessel`] for an example.
    #[must_use]
    pub const fn new(
        filter_type: FilterType,
        order: BesselOrder,
        normalized_by: NormalizedBy,
    ) -> Self {
        Self {
            filter_type,
            order,
            normalized_by,
        }
    }

    /// Returns whether it is a low-pass or a high-pass.
    #[must_use]
    pub const fn filter_type(&self) -> FilterType {
        self.filter_type
    }

    /// Returns the order.
    #[must_use]
    pub const fn order(&self) -> BesselOrder {
        self.order
    }

    /// Returns what the cutoff means.
    #[must_use]
    pub const fn normalized_by(&self) -> NormalizedBy {
        self.normalized_by
    }

    /// Returns the analog low-pass the design starts from, with its edge at 1 radian per second.
    ///
    /// Its gain at 0 Hz is 1. [`AnalogFilter::matched_z`] turns it into a digital filter another
    /// way. See [`Bessel`] for an example.
    #[must_use]
    pub fn analog(&self) -> AnalogFilter {
        let roots = poles(self.order.order(), self.normalized_by);
        let gain = product_modulus(&roots);
        // The roots are closed under conjugation and in the left half plane by construction.
        AnalogFilter::from_roots(roots, Roots::NONE, gain).unwrap_or_else(|_| {
            unreachable!("the roots of a reverse Bessel polynomial are stable and conjugate")
        })
    }

    /// Designs the filter with its cutoff at `cutoff`, for signals at `rate`.
    ///
    /// The result has `ceil(order / 2)` sections, a first-order one first for an odd order and the
    /// sharpest (highest `Q`) last.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] if `cutoff` is not above 0 and below the Nyquist frequency.
    ///
    /// See [`Bessel`] for an example.
    pub fn design(&self, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        self.design_at(Edge::Checked, cutoff, rate)
    }

    /// Designs the filter, moving a `cutoff` out of range to the nearest usable one.
    ///
    /// A NaN gives the lower end of [`cutoff_range`](tutti_dsp_section::cutoff_range). Inside the
    /// range the result is bit for bit that of [`design`](Self::design).
    ///
    /// See [`Butterworth::design_clamped`](crate::Butterworth::design_clamped) for an example.
    #[must_use]
    pub fn design_clamped(&self, cutoff: Hz, rate: SampleRate) -> Sos {
        or_empty(self.design_at(Edge::Clamped, cutoff, rate), rate)
    }

    /// The cascade at the cutoff `edge` takes.
    fn design_at(&self, edge: Edge, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        let roots = poles(self.order.order(), self.normalized_by);
        let pairs = roots.pairs();
        let real = roots.reals().first().copied().unwrap_or(-1.0);
        design(
            self.filter_type,
            edge,
            cutoff,
            rate,
            Prototypes {
                order: self.order.order(),
                repeats: 1,
                real,
            },
            // The pairs are ordered by `Q` falling, and a design asks for the pair `k`, `n / 2`
            // first: lowest `Q` first, as the Butterworth design orders its sections.
            |k| Prototype {
                poles: Poles::Pair(pairs[k - 1]),
                zero: None,
                dc: 1.0,
            },
        )
    }
}

/// `prod |p|` over the poles: the gain `K` of `K / prod (s - p)` that is 1 at DC.
fn product_modulus(roots: &Roots) -> f64 {
    roots.iter().fold(1.0, |g, p| g * Real::hypot(p.re, p.im))
}

/// `theta_n(s)` and its derivative by the recurrence, which needs no coefficient.
fn theta(n: usize, s: Complex64) -> (Complex64, Complex64) {
    let one = Complex64::new(1.0, 0.0);
    let zero = Complex64::new(0.0, 0.0);
    let (mut previous, mut previous_slope) = (one, zero);
    let (mut current, mut slope) = (s + one, one);
    if n == 0 {
        return (one, zero);
    }
    let s2 = s * s;
    for k in 2..=n {
        let c = (2 * k - 1) as f64;
        let next = current * c + previous * s2;
        let next_slope = slope * c + previous * (s * 2.0) + previous_slope * s2;
        previous = current;
        previous_slope = slope;
        current = next;
        slope = next_slope;
    }
    (current, slope)
}

/// The roots of `theta_n`, delay-normalised, with the real one first for an odd order.
fn delay_roots(n: usize) -> [Complex64; MAX_POLES] {
    let mut z = [Complex64::new(0.0, 0.0); MAX_POLES];
    // Starting points on a circle in the left half plane, off the real axis so that the iteration
    // is not confined to it.
    let radius = n as f64;
    for (k, root) in z.iter_mut().take(n).enumerate() {
        let angle =
            core::f64::consts::FRAC_PI_2 + core::f64::consts::PI * (k as f64 + 0.37) / n as f64;
        *root = Complex64::new(radius * Real::cos(angle), radius * Real::sin(angle));
    }
    for _ in 0..ROOT_ITERATIONS {
        let mut largest = 0.0_f64;
        for i in 0..n {
            let (value, slope) = theta(n, z[i]);
            let ratio = value / slope;
            let mut repulsion = Complex64::new(0.0, 0.0);
            for j in (0..n).filter(|&j| j != i) {
                repulsion += (z[i] - z[j]).inv();
            }
            let step = ratio / (Complex64::new(1.0, 0.0) - ratio * repulsion);
            z[i] -= step;
            largest = largest.max(Real::hypot(step.re, step.im) / Real::hypot(z[i].re, z[i].im));
        }
        if largest < 1e-15 {
            break;
        }
    }
    z
}

/// `|theta_n(j w)|^2 / theta_n(0)^2`: the inverse of the delay-normalised power gain.
fn power_ratio(n: usize, w: f64) -> f64 {
    let (value, _) = theta(n, Complex64::new(0.0, w));
    let (dc, _) = theta(n, Complex64::new(0.0, 0.0));
    value.norm_sqr() / dc.norm_sqr()
}

/// The frequency at which the delay-normalised filter's power gain is 1/2; the power ratio rises
/// with the frequency, so the bisection brackets it.
fn half_power_frequency(n: usize) -> f64 {
    let (mut low, mut high) = (0.0, 1.0);
    while power_ratio(n, high) < 2.0 {
        low = high;
        high *= 2.0;
    }
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if power_ratio(n, middle) < 2.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

/// The poles of the order-`n` filter scaled for `normalized_by`, the pairs by `Q` falling.
fn poles(order: Order, normalized_by: NormalizedBy) -> Roots {
    let n = usize::from(order.get());
    let mut z = delay_roots(n);
    // Roots by imaginary part, the upper half first: for an odd order the one real root is the
    // middle one.
    z[..n].sort_unstable_by(|a, b| b.im.total_cmp(&a.im));
    let scale = match normalized_by {
        NormalizedBy::Delay => 1.0,
        NormalizedBy::Magnitude3Db => half_power_frequency(n).recip(),
    };
    let mut pairs = [Complex64::new(0.0, 0.0); MAX_POLES / 2];
    let count = n / 2;
    for (pair, root) in pairs.iter_mut().zip(&z[..count]) {
        *pair = Complex64::new(root.re * scale, root.im.abs() * scale);
    }
    // `Q^2 = |p|^2 / (4 Re(p)^2)`, largest first.
    pairs[..count].sort_unstable_by(|a, b| {
        let q = |p: &Complex64| p.norm_sqr() / (p.re * p.re);
        q(b).total_cmp(&q(a))
    });
    let real = [z[count].re * scale];
    Roots::from_parts(if n % 2 == 1 { &real } else { &[] }, &pairs[..count])
}

#[cfg(test)]
mod tests;
