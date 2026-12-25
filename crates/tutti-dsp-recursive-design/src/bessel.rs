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

/// The order of a [`Bessel`] filter: the number of its poles, `1..=12`. The roots of the reverse
/// Bessel polynomial are ill-conditioned in `f64`: the poles of order 12 reproduce the polynomial's
/// coefficients to about `3e-11` and each two orders more lose another digit, so the filter stops
/// where the design is still exact to `1e-10`. [`new`](Self::new) refuses what is not an order
/// and never clamps.
///
/// ```
/// use tutti_dsp_recursive_design::BesselOrder;
///
/// assert_eq!(BesselOrder::new(12).map(BesselOrder::get), Some(12));
/// assert_eq!(BesselOrder::new(0), None);
/// assert_eq!(BesselOrder::new(13), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 12))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct BesselOrder(u8);

impl BesselOrder {
    /// The same order as an [`Order`].
    #[must_use]
    pub fn order(self) -> Order {
        // 1 to 12 is within the `Order` range of 1 to 16.
        Order::new(self.0).unwrap_or(Order::MAX)
    }
}

/// The frequency a [`Bessel`] filter's cutoff of `1` rad/s is placed at.
///
/// The analog prototype is `H(s) = theta_n(0) / theta_n(s)` with `theta_n` the reverse Bessel
/// polynomial, scaled in frequency: `Delay` leaves it as it is, so the group delay at DC is
/// exactly 1 and the cutoff is the frequency `1 / delay`; `Magnitude3Db` scales it so that
/// `|H(j)|^2 = 1/2`, the cutoff is the -3 dB point. The two differ by the factor of the -3 dB
/// frequency of the delay-normalised filter (1.756 for order 3, growing with the order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum NormalizedBy {
    /// The group delay at DC is `1 / cutoff`; the gain at the cutoff is `|theta_n(0) /
    /// theta_n(j)|`: exactly -3.0103 dB at order 1 (`1 / (1 + s)` at `s = j` has `|H|^2 = 1/2`)
    /// and above -3 dB from order 2.
    Delay,
    /// The gain at the cutoff is -3.0103 dB.
    Magnitude3Db,
}

/// A Bessel (Thomson) filter, described without a sample rate: the analog low-pass prototype
/// with the flattest group delay at DC of any all-pole filter of its order, `H(s) = theta_n(0) /
/// theta_n(s)` with `theta_n` the reverse Bessel polynomial (Wikipedia, "Bessel polynomials" and
/// "Bessel filter"). The first `2n - 1` derivatives of its group delay vanish at DC.
///
/// The polynomials follow `theta_0 = 1`, `theta_1 = s + 1`, `theta_n = (2n - 1) theta_{n-1} + s^2
/// theta_{n-2}`; the coefficient of `s^k` in `theta_n` is `(2n - k)! / (2^(n - k) k! (n - k)!)`.
/// The poles are the roots of `theta_n`, found at design time by the Aberth iteration over the
/// recurrence, and paired into sections with the lowest `Q` first.
///
/// [`design`](Self::design) takes the poles through the bilinear transform with prewarping at the
/// cutoff, like the [`Butterworth`](crate::Butterworth) design. The bilinear map does not keep the
/// flat delay: the analog group delay is flat, the digital one is flat only well below the cutoff
/// and below about a tenth of the sampling rate, so the digital filter is Bessel-like. The gain at
/// the cutoff is exact: the prewarp puts the prototype's cutoff on the cutoff. A highpass is the
/// prototype under `s -> 1 / s`, so its gain at the cutoff is the lowpass's at the cutoff, and its
/// group delay is not flat.
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::{Bessel, BesselOrder, FilterType, NormalizedBy};
/// use tutti_units::{Hz, SampleRate};
///
/// let filter = Bessel::new(FilterType::LowPass, BesselOrder::new(3).unwrap(), NormalizedBy::Delay);
/// // The third-order delay-normalised poles: -2.3222 and -1.8389 +/- 1.7544 j.
/// let poles: Vec<_> = filter.analog().poles().collect();
/// assert!((poles[0].re + 2.3222).abs() < 1e-4);
/// assert_eq!(filter.design(Hz::new(1_000.0), SampleRate::HZ_48000).unwrap().len(), 2);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Bessel {
    filter_type: FilterType,
    order: BesselOrder,
    normalized_by: NormalizedBy,
}

impl Bessel {
    /// A Bessel filter of `order` with its edge at `normalized_by`.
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

    /// Whether the filter is a low-pass or a high-pass.
    #[must_use]
    pub const fn filter_type(&self) -> FilterType {
        self.filter_type
    }

    /// The order.
    #[must_use]
    pub const fn order(&self) -> BesselOrder {
        self.order
    }

    /// The frequency the cutoff is.
    #[must_use]
    pub const fn normalized_by(&self) -> NormalizedBy {
        self.normalized_by
    }

    /// The analog low-pass prototype with its edge at 1 rad/s, as a zero-pole-gain filter: the
    /// poles are the roots of the reverse Bessel polynomial, scaled by [`NormalizedBy`], and the
    /// gain makes the DC gain 1. The other filters this crate designs from poles take their roots
    /// from here, and [`AnalogFilter::matched_z`] maps it to a digital one.
    #[must_use]
    pub fn analog(&self) -> AnalogFilter {
        let roots = poles(self.order.order(), self.normalized_by);
        let gain = product_modulus(&roots);
        // The roots are closed under conjugation and in the left half plane by construction.
        AnalogFilter::from_roots(roots, Roots::NONE, gain).unwrap_or_else(|_| {
            unreachable!("the roots of a reverse Bessel polynomial are stable and conjugate")
        })
    }

    /// Designs the filter at `cutoff` and `rate`: `ceil(order / 2)` sections, a first-order one
    /// first for an odd order, the sections of higher `Q` last.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff outside `(0, Nyquist)`.
    pub fn design(&self, cutoff: Hz, rate: SampleRate) -> Result<Sos, DesignError> {
        self.design_at(Edge::Checked, cutoff, rate)
    }

    /// As [`design`](Self::design) with `cutoff` moved into [`cutoff_range`](tutti_dsp_section::cutoff_range)
    /// (a NaN gives the lower edge), so no cutoff is refused. Inside the range it is the cascade
    /// `design` returns, bit for bit.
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
