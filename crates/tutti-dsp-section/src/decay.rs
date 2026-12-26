use num_complex::Complex64;
use tutti_units::{Db, Real, Samples, Tail};

/// The terms of a form are summed; a form has at most this many.
const TERMS: usize = 4;
/// The frames before a form's geometric part that are bounded one by one.
const HEAD: usize = 2;
/// The most poles a [`Decay::rational`] holds, and one more numerator coefficient than that.
const POLES: usize = 4;
/// A figure within this fraction of a frame is rounded up past, for the float rounding of the
/// search.
const SLACK: f64 = 1e-9;
/// The refinements of the fixed point that solves one term; each divides the distance to its
/// root by the term's own contraction, about `1 / (time constants to the floor)`.
const REFINE: usize = 8;
/// The circles `|z| = 1 / s` the weighted bound is tried on: `1 - radius s = 2^-j (1 - radius)` for
/// `j` in `1..=CIRCLES`, and the half steps beside the best.
const CIRCLES: i32 = 40;

// What a section's bound rests on:
//
// A second-order section is `H(w) = b0 + (beta1 w + beta2 w^2) / ((1 - p1 w)(1 - p2 w))` with
// `w = z^-1`; its response is `h[0] = b0` and, for `n >= 1`, `g[n] = (f(p1) - f(p2)) / (p1 - p2)`
// with `f(p) = p^(n-1) (beta1 p + beta2)`. Two bounds follow, and the shorter of the two figures
// is the answer:
//
// - **Residues.** `g[n] = r1 p1^n + r2 p2^n` with `r_k = (beta1 p_k + beta2) / (p_k (p_k - p_j))`,
//   so `sum_{n > N} |g| <= sum_k |r_k| |p_k|^(N+1) / (1 - |p_k|)`. It is within a few percent of
//   the true figure for a complex pair or two poles that are apart, and it grows without limit
//   as the poles meet.
// - **The secant.** `f` is a polynomial in `p`, so `|f(p1) - f(p2)| <= |p1 - p2| sup |f'|` over the
//   segment between the poles, where `|p| <= rho = max |p_k|` and `|beta1 p + beta2|` is at most
//   its larger end `M` (a convex function peaks at an end). With `f'(p) = p^(n-2) (n (beta1 p +
//   beta2) - beta2)` this gives `|g[n]| <= rho^(n-2) (n M + |beta2|)` for `n >= 2`: the form
//   `n rho^n` of repeated poles (a Q of 0.5, a Butterworth pair), with no division by `p1 - p2`.
//
// A first-order section is the single residue `(b1 + b0 p) p^(n-1)`.
//
// A cascade has no such sum of its own poles in closed form that holds when poles repeat, so it is
// bounded by a weight (Chernoff's bound): for every `s >= 1`, `sum_{n > N} |h[n]| <= s^-(N+1) sum_n
// |h[n]| s^n`, the weight `W(s) = sum |h[n]| s^n` is finite while `s` times the largest pole modulus
// is under 1, and `W` of a cascade is at most the product of the sections' weights and `W` of a
// parallel is the sum of them (`|h1 * h2|` is under `|h1| * |h2|`, a convolution of
// non-negative sequences, and the weight is the sum of a convolution's factors' terms times `s^n`).
// `weight` is a section's `W`, and `cascade_tail` searches the circle for the
// `s` whose figure is shortest.

/// A bound on how a filter's response to a click dies away, used to work out tails.
///
/// You need this only to work out the tail of a filter of your own, or to combine filters. For the
/// filters here, call [`Section::tail`](crate::Section::tail).
///
/// It bounds `|h|`, the response to a single click, from the poles (the feedback factors) and the
/// numerator of the filter. The *tail* to a floor is the number of samples after which what is left
/// of `sum |h|` is under it. Then no input of peak 1 can leave more than the floor behind. Every
/// bound is closed form.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::Decay;
/// use tutti_units::{Db, Samples, Tail};
///
/// // `1 / (1 - 0.5 w)`: the response is `0.5^n`, whose sum past `N` is `0.5^N`: under 1e-3 of the
/// // peak from `N = 10`.
/// let decay = Decay::first_order(1.0, 0.0, -0.5);
/// assert_eq!(decay.tail(Db::new(-60.0)), Tail::Finite(Samples::new(10)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decay {
    /// The largest pole modulus, which every form's decay is at most.
    radius: f64,
    forms: [Form; 3],
}

/// One bound on the response; a [`Decay`] takes the best of its forms.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Form {
    Absent,
    Terms(Terms),
    Rational(Rational),
    /// The `n`-fold cascade of one section times a gain: its weight is the gain times the section's
    /// to the `n`th.
    Power(Base, u32, f64),
}

/// The section a [`Form::Power`] repeats.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Base {
    Terms(Terms),
    Rational(Rational),
}

impl Base {
    fn weight(&self, s: f64) -> f64 {
        match self {
            Self::Terms(t) => t.weight(s),
            Self::Rational(r) => r.weight(s),
        }
    }
}

/// `|h[n]| <= head[n]` for `n < start` and, for `n >= start`, `|h[n]| <= sum_t (c + d m) rho^m`
/// with `m = n - start`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Terms {
    head: [f64; HEAD],
    start: usize,
    terms: [Term; TERMS],
    count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Term {
    c: f64,
    d: f64,
    rho: f64,
}

/// `H(w) = (sum c_m w^m) / prod (1 - p_i w)`, kept as the moduli: `|h|` is under the response of
/// `sum |c_m| w^m / prod (1 - |p_i| w)`, whose weight is
/// `W(s) = sum |c_m| s^m / prod (1 - |p_i| s)`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rational {
    numerator: [f64; POLES + 1],
    poles: [f64; POLES],
}

fn modulus(z: Complex64) -> f64 {
    <f64 as Real>::sqrt(z.re * z.re + z.im * z.im)
}

/// The two roots of `z^2 + a1 z + a2`, the poles of `1 / (1 + a1 w + a2 w^2)`.
pub(crate) fn quadratic_poles(a1: f64, a2: f64) -> [Complex64; 2] {
    let disc = a1 * a1 - 4.0 * a2;
    if disc < 0.0 {
        let im = <f64 as Real>::sqrt(-disc) / 2.0;
        [
            Complex64::new(-a1 / 2.0, im),
            Complex64::new(-a1 / 2.0, -im),
        ]
    } else {
        // The root of larger modulus first, found without the cancellation of `-a1 +- sqrt`.
        let root = <f64 as Real>::sqrt(disc);
        let signed = if a1 >= 0.0 { root } else { -root };
        let big = -(a1 + signed) / 2.0;
        let small = if big == 0.0 { 0.0 } else { a2 / big };
        [Complex64::new(big, 0.0), Complex64::new(small, 0.0)]
    }
}

impl Decay {
    /// A response that is silent from the first sample: no tail.
    pub const NONE: Self = Self {
        radius: 0.0,
        forms: [Form::Absent; 3],
    };

    /// Returns the bound for `(b0 + b1 w) / (1 + a1 w)`, where `w` is a delay of one sample.
    ///
    /// A pole (`-a1`) of magnitude 1 or more, or a NaN, makes every result [`Tail::Unbounded`].
    ///
    /// See [`Decay`] for an example.
    #[must_use]
    pub fn first_order(b0: f64, b1: f64, a1: f64) -> Self {
        let pole = -a1;
        let beta = (b1 + b0 * pole).abs();
        // A numerator that cancels the pole leaves the gain `b0`, whatever the pole.
        let rho = if beta == 0.0 { 0.0 } else { pole.abs() };
        Self {
            radius: rho,
            forms: [
                Form::Terms(Terms {
                    head: [b0.abs(), 0.0],
                    start: 1,
                    terms: [
                        Term {
                            c: beta,
                            d: 0.0,
                            rho,
                        },
                        Term::ZERO,
                        Term::ZERO,
                        Term::ZERO,
                    ],
                    count: 1,
                }),
                Form::Absent,
                Form::Absent,
            ],
        }
    }

    /// Returns the bound for `(b0 + b1 w + b2 w^2) / (1 + a1 w + a2 w^2)`, a biquad.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::Decay;
    /// use tutti_units::{Db, Samples, Tail};
    ///
    /// // A quarter of the level, every second sample.
    /// let decay = Decay::second_order(1.0, 0.0, 0.0, 0.0, -0.25);
    /// assert!(matches!(decay.tail(Db::new(-60.0)), Tail::Finite(n) if n >= Samples::new(10)));
    /// ```
    #[must_use]
    pub fn second_order(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        let poles = quadratic_poles(a1, a2);
        Self::biquad(b0, [b1 - b0 * a1, b2 - b0 * a2], poles)
    }

    /// Returns the bound for a section given by its direct term, its two poles and the rest.
    ///
    /// The response is `direct + (beta[0] w + beta[1] w^2) / ((1 - p1 w)(1 - p2 w))`. The bound
    /// also holds for poles that are neither conjugates nor both real.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tutti_dsp_section::Decay;
    /// use tutti_units::{Db, Tail};
    ///
    /// // No feedback part: only the first sample.
    /// let poles = [Complex64::new(0.5, 0.0); 2];
    /// assert_eq!(Decay::biquad(1.0, [0.0, 0.0], poles).tail(Db::new(-60.0)), Tail::None);
    /// ```
    #[must_use]
    pub fn biquad(direct: f64, beta: [f64; 2], poles: [Complex64; 2]) -> Self {
        let [beta1, beta2] = beta;
        // A numerator of 0 leaves the gain `direct`, whatever the poles.
        let [p1, p2] = if beta1 == 0.0 && beta2 == 0.0 {
            [Complex64::new(0.0, 0.0); 2]
        } else {
            poles
        };
        let (rho1, rho2) = (modulus(p1), modulus(p2));
        let rho = <f64 as Real>::max(rho1, rho2);
        // A NaN anywhere makes the radius NaN, which no figure covers.
        let rho = if rho1.is_nan() || rho2.is_nan() {
            f64::NAN
        } else {
            rho
        };
        let numerator = |p: Complex64| modulus(Complex64::new(beta1, 0.0) * p + beta2);
        let m = <f64 as Real>::max(numerator(p1), numerator(p2));
        let secant = Form::Terms(Terms {
            head: [direct.abs(), beta1.abs()],
            start: 2,
            terms: [
                Term {
                    c: beta2.abs() + 2.0 * m,
                    d: m,
                    rho,
                },
                Term::ZERO,
                Term::ZERO,
                Term::ZERO,
            ],
            count: 1,
        });
        // The residues divide by `p1 - p2`: used where the poles are apart, and not when they meet.
        let gap = modulus(p1 - p2);
        let residues = if gap > 1e-6 * rho {
            let c1 = numerator(p1) / gap;
            let c2 = numerator(p2) / gap;
            let [t1, t2] = [
                Term {
                    c: c1,
                    d: 0.0,
                    rho: rho1,
                },
                Term {
                    c: c2,
                    d: 0.0,
                    rho: rho2,
                },
            ];
            // Conjugates have one modulus and one residue size: one term.
            let (terms, count) = if rho1 == rho2 {
                (
                    [
                        Term { c: c1 + c2, ..t1 },
                        Term::ZERO,
                        Term::ZERO,
                        Term::ZERO,
                    ],
                    1,
                )
            } else {
                ([t1, t2, Term::ZERO, Term::ZERO], 2)
            };
            Form::Terms(Terms {
                head: [direct.abs(), 0.0],
                start: 1,
                terms,
                count,
            })
        } else {
            Form::Absent
        };
        Self {
            radius: rho,
            forms: [secant, residues, Form::Absent],
        }
    }

    /// Returns the bound of [`biquad`](Self::biquad) from the polynomials a design makes.
    ///
    /// The response is `(n0 + n1 w + n2 w^2) / (d0 + d1 w + d2 w^2)`, with `d0` not 0, and `poles`
    /// those of the denominator.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tutti_dsp_section::Decay;
    /// use tutti_units::{Db, Tail};
    ///
    /// let zero = Complex64::new(0.0, 0.0);
    /// let gain = Decay::from_polynomials([2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [zero; 2]);
    /// assert_eq!(gain.tail(Db::new(-60.0)), Tail::None);
    /// ```
    #[must_use]
    pub fn from_polynomials(
        numerator: [f64; 3],
        denominator: [f64; 3],
        poles: [Complex64; 2],
    ) -> Self {
        let [n0, n1, n2] = numerator;
        let [d0, d1, d2] = denominator;
        Self::biquad(
            n0 / d0,
            [
                (n1 * d0 - n0 * d1) / (d0 * d0),
                (n2 * d0 - n0 * d2) / (d0 * d0),
            ],
            poles,
        )
    }

    /// Returns the bound for a filter of up to four poles and a numerator of up to degree four.
    ///
    /// `numerator[0]` is the first sample of the response. Poles past the fourth and coefficients
    /// past the fifth are not read.
    ///
    /// The result is longer than the true ring-out. Where the poles are nonzero and apart, a
    /// second, often shorter, bound is used as well.
    ///
    /// # Algorithm
    ///
    /// The weight is `sum |c_m| s^m / prod (1 - |p_i| s)` (Chernoff's bound). The second form sums
    /// the residues `R_k = N(1 / p_k) / prod_{j != k} (1 - p_j / p_k)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tutti_dsp_section::Decay;
    ///
    /// // `1 / (1 - 0.5 w)`: the response sums to 2.
    /// let decay = Decay::rational(&[1.0], &[Complex64::new(0.5, 0.0)]);
    /// assert!((decay.weight(1.0) - 2.0).abs() < 1e-9);
    /// ```
    #[must_use]
    pub fn rational(numerator: &[f64], poles: &[Complex64]) -> Self {
        let mut c = [0.0; POLES + 1];
        for (slot, v) in c.iter_mut().zip(numerator) {
            *slot = *v;
        }
        let count = poles.len().min(POLES);
        let mut moduli = [0.0; POLES];
        for (slot, z) in moduli.iter_mut().zip(poles) {
            *slot = modulus(*z);
        }
        let radius = if moduli.iter().any(|r| r.is_nan()) {
            f64::NAN
        } else {
            moduli.iter().copied().fold(0.0, <f64 as Real>::max)
        };
        let weighted = Form::Rational(Rational {
            numerator: c.map(f64::abs),
            poles: moduli,
        });
        Self {
            radius,
            forms: [weighted, modal(&c, &poles[..count], radius), Form::Absent],
        }
    }

    /// Returns the bound of what a filter still gives with no input, from its next samples.
    ///
    /// Pass its poles and as many samples `y` as it has poles. Up to four are read, and a missing
    /// sample counts as 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tutti_dsp_section::Decay;
    /// use tutti_units::{Samples, Tail};
    ///
    /// // 1, 0.5, 0.25, ...: under 0.1 from sample 4 on.
    /// let decay = Decay::zero_input(&[Complex64::new(0.5, 0.0)], &[1.0]);
    /// assert_eq!(decay.peak_tail(0.1), Tail::Finite(Samples::new(4)));
    /// ```
    #[must_use]
    pub fn zero_input(poles: &[Complex64], y: &[f64]) -> Self {
        let order = poles.len().min(POLES);
        let mut x = [0.0; POLES];
        for (slot, v) in x.iter_mut().zip(y) {
            *slot = *v;
        }
        // The coefficients of `prod (1 - p w)`.
        let mut a = [Complex64::new(0.0, 0.0); POLES + 1];
        a[0] = Complex64::new(1.0, 0.0);
        for (i, &p) in poles.iter().take(order).enumerate() {
            for k in (1..=i + 1).rev() {
                let lower = a[k - 1];
                a[k] -= p * lower;
            }
        }
        match order {
            0 => Self::NONE,
            1 => Self::first_order(x[0], 0.0, -poles[0].re),
            2 => Self::biquad(x[0], [x[1], -x[0] * a[2].re], [poles[0], poles[1]]),
            _ => {
                let mut numerator = [0.0; POLES];
                for (k, n) in numerator.iter_mut().enumerate().take(order) {
                    *n = (0..=k).map(|i| a[i].re * x[k - i]).sum();
                }
                Self::rational(&numerator[..order], &poles[..order])
            }
        }
    }

    /// Returns the number of samples after which every sample is at most `level`.
    ///
    /// Use it for a response already under way. [`tail`](Self::tail) counts what an input can pile
    /// up.
    ///
    /// It is [`Tail::Unbounded`] as for [`tail`](Self::tail), with `level` as the floor.
    ///
    /// See [`zero_input`](Self::zero_input) for an example.
    #[must_use]
    pub fn peak_tail(&self, level: f64) -> Tail {
        if level.is_nan() || level <= 0.0 || self.radius.is_nan() || self.radius >= 1.0 {
            return Tail::Unbounded;
        }
        let mut best: Option<f64> = None;
        for form in &self.forms {
            // A sum past `N` under the level puts every sample past `N` under it.
            let frames = match form {
                Form::Absent => continue,
                Form::Terms(t) => t.peak_frames(level),
                Form::Rational(r) => chernoff(self.radius, level, |s| r.weight(s)) + 1.0,
                Form::Power(t, n, gain) => {
                    chernoff(self.radius, level, |s| gain * power_weight(t, *n, s)) + 1.0
                }
            };
            best = Some(best.map_or(frames, |b| <f64 as Real>::min(b, frames)));
        }
        frames_to_tail(best.unwrap_or(0.0))
    }

    /// Returns the bound for `n` copies of this filter in a row. A power of 0 is a gain of 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::Decay;
    ///
    /// // The weight of two in a row is the square.
    /// let one = Decay::first_order(1.0, 0.0, -0.5);
    /// assert!((one.power(2).weight(1.0) - 4.0).abs() < 1e-9);
    /// ```
    #[must_use]
    pub fn power(self, n: u32) -> Self {
        if n == 0 {
            return Self::first_order(1.0, 0.0, 0.0);
        }
        let mut forms = [Form::Absent; 3];
        let mut count = 0;
        for form in self.forms {
            let base = match form {
                Form::Terms(t) => Base::Terms(t),
                Form::Rational(r) => Base::Rational(r),
                Form::Absent | Form::Power(..) => continue,
            };
            forms[count] = Form::Power(base, n, 1.0);
            count += 1;
        }
        Self {
            radius: self.radius,
            forms,
        }
    }

    /// Returns the bound for this filter followed by a `gain`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_section::Decay;
    ///
    /// let one = Decay::first_order(1.0, 0.0, -0.5);
    /// assert!((one.scaled(-3.0).weight(1.0) - 6.0).abs() < 1e-9);
    /// ```
    #[must_use]
    pub fn scaled(mut self, gain: f64) -> Self {
        let gain = gain.abs();
        for form in &mut self.forms {
            match form {
                Form::Absent => {}
                Form::Terms(t) => t.scale(gain),
                Form::Rational(r) => r.numerator = r.numerator.map(|c| c * gain),
                Form::Power(_, _, g) => *g *= gain,
            }
        }
        self
    }

    /// Returns the largest pole magnitude. At 1 or more, or NaN, there is no finite tail.
    #[must_use]
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Returns `|h[0]|`, the size of the first sample.
    #[must_use]
    pub fn head(&self) -> f64 {
        let mut least: Option<f64> = None;
        for form in &self.forms {
            let head = match form {
                Form::Absent => continue,
                Form::Terms(t) => t.head[0],
                Form::Rational(r) => r.numerator[0],
                Form::Power(base, n, gain) => {
                    let one = match base {
                        Base::Terms(t) => t.head[0],
                        Base::Rational(r) => r.numerator[0],
                    };
                    let mut product = *gain;
                    for _ in 0..*n {
                        product *= one;
                    }
                    product
                }
            };
            least = Some(least.map_or(head, |b| <f64 as Real>::min(b, head)));
        }
        least.unwrap_or(0.0)
    }

    /// Returns a bound on `sum |h[n]| s^n`, for `s` of 1 or more.
    ///
    /// It is infinite unless `s` times [`radius`](Self::radius) is under 1.
    ///
    /// See [`rational`](Self::rational) for an example.
    #[must_use]
    pub fn weight(&self, s: f64) -> f64 {
        let reach = self.radius * s;
        if reach.is_nan() || reach >= 1.0 {
            return f64::INFINITY;
        }
        let mut best: Option<f64> = None;
        for form in &self.forms {
            let w = match form {
                Form::Absent => continue,
                Form::Terms(t) => t.weight(s),
                Form::Rational(r) => r.weight(s),
                Form::Power(t, n, gain) => gain * power_weight(t, *n, s),
            };
            best = Some(best.map_or(w, |b| <f64 as Real>::min(b, w)));
        }
        best.unwrap_or(0.0)
    }

    // Cost: about 90 ns for a first-order section and 260 ns for a second-order one in release.
    /// Returns the number of samples after which what is left of `sum |h|` is at most `floor`.
    ///
    /// It is [`Tail::Unbounded`] for a pole of magnitude 1 or more, for a NaN, and for a floor that
    /// is NaN or `-inf` dB. It is [`Tail::None`] when everything after the first sample is already
    /// under the floor.
    ///
    /// It does not loop over samples.
    ///
    /// See [`Decay`] for an example.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let amplitude = floor.to_amplitude().get();
        if amplitude.is_nan() || amplitude <= 0.0 || self.radius.is_nan() || self.radius >= 1.0 {
            return Tail::Unbounded;
        }
        let mut best: Option<f64> = None;
        for form in &self.forms {
            let frames = match form {
                Form::Absent => continue,
                Form::Terms(t) => t.frames(amplitude),
                Form::Rational(r) => chernoff(self.radius, amplitude, |s| r.weight(s)),
                Form::Power(t, n, gain) => {
                    chernoff(self.radius, amplitude, |s| gain * power_weight(t, *n, s))
                }
            };
            best = Some(best.map_or(frames, |b| <f64 as Real>::min(b, frames)));
        }
        frames_to_tail(best.unwrap_or(0.0))
    }
}

/// The tail of `frames`, a count that is rounded up and may be too long to count.
pub(crate) fn frames_to_tail(frames: f64) -> Tail {
    if frames.is_nan() || frames >= usize::MAX as f64 {
        return Tail::Unbounded;
    }
    // `as` saturates, and the count is not negative.
    let frames = <f64 as Real>::ceil(Real::max(frames, 0.0)) as usize;
    if frames == 0 {
        Tail::None
    } else {
        Tail::Finite(Samples::new(frames))
    }
}

/// Returns a tail from a bound on the weight of an output, for your own combinations of filters.
///
/// `weight(s)` must bound `sum |y[n]| s^n` for every `s` from 1 up to `1 / radius`, where `radius`
/// is the largest pole magnitude. The result is the number of samples after which each sample is at
/// most `level`.
///
/// It is [`Tail::Unbounded`] for a `radius` of 1 or more or a `level` of 0 or less. It is
/// [`Tail::None`] where the whole sum is under `level`, and [`Tail::Unknown`] where `weight`
/// returns NaN.
///
/// # Combining filters
///
/// A filter states its weight by [`Section::weight`](crate::Section::weight) and
/// [`Section::state_weight`](crate::Section::state_weight). After a section `S` in series, a bound
/// `w` becomes `w * S.weight(s) + S.state_weight(state, s)`. Branches that are summed add their
/// bounds.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::bound_tail;
/// use tutti_units::Tail;
///
/// // `0.5^n`: the sum of `|y[n]| s^n` is `1 / (1 - 0.5 s)`.
/// let tail = bound_tail(0.5, 1e-3, |s| 1.0 / (1.0 - 0.5 * s));
/// assert!(tail.samples().is_some_and(|n| n.get() >= 10));
/// assert_eq!(bound_tail(0.5, 4.0, |_| 3.0), Tail::None);
/// // No bound is known.
/// assert_eq!(bound_tail(0.5, 1e-3, |_| f64::NAN), Tail::Unknown);
/// ```
pub fn bound_tail(radius: f64, level: f64, weight: impl Fn(f64) -> f64) -> Tail {
    if level.is_nan() || level <= 0.0 || radius.is_nan() || radius >= 1.0 {
        return Tail::Unbounded;
    }
    let whole = weight(1.0);
    if whole.is_nan() {
        return Tail::Unknown;
    }
    if whole <= level {
        return Tail::None;
    }
    frames_to_tail(chernoff(radius, level, weight) + 1.0)
}

/// The figure for a bound `W(s) s^-(N+1)` of the weight `weight` over the circles of `s` below
/// `1 / radius`: the least of the circles tried, `N + 1 = ln(W(s) / floor) / ln s`, as a count of
/// frames (rounded up).
pub(crate) fn chernoff(radius: f64, floor: f64, weight: impl Fn(f64) -> f64) -> f64 {
    // A radius of 0 has every pole at the origin and no circle to stop at; a small one stands for it.
    let radius = <f64 as Real>::max(radius, 1e-6);
    let gap = 1.0 - radius;
    let ln_floor = <f64 as Real>::ln(floor);
    let bound_at = |j: f64| {
        let s = (1.0 - gap * <f64 as Real>::powf(2.0, -j)) / radius;
        let w = weight(s);
        (<f64 as Real>::ln(w) - ln_floor) / <f64 as Real>::ln(s)
    };
    let mut best = (f64::INFINITY, 1.0);
    for j in 1..=CIRCLES {
        let figure = bound_at(f64::from(j));
        if figure < best.0 {
            best = (figure, f64::from(j));
        }
    }
    for half in [-0.5, 0.5] {
        let figure = bound_at(best.1 + half);
        if figure < best.0 {
            best.0 = figure;
        }
    }
    // The sum past `N` is under the bound when `N + 1` is at least the figure.
    <f64 as Real>::ceil(best.0 * (1.0 + SLACK)) - 1.0
}

/// The residues of `N(w) / prod (1 - p w)` over the poles `poles` when they are nonzero, apart and
/// at least as many as the degree of `N`: the form `h[0] = c_0`,
/// `|h[n]| <= sum_k |R_k p_k| |p_k|^(n-1)` for `n >= 1`. Absent when they are not.
fn modal(numerator: &[f64; POLES + 1], poles: &[Complex64], radius: f64) -> Form {
    if poles.is_empty()
        || poles.len() > TERMS
        || numerator[poles.len() + 1..].iter().any(|c| *c != 0.0)
    {
        return Form::Absent;
    }
    let mut terms = [Term::ZERO; TERMS];
    for (k, &p) in poles.iter().enumerate() {
        if modulus(p) <= 1e-9 * radius {
            return Form::Absent;
        }
        let u = Complex64::new(1.0, 0.0) / p;
        let mut value = Complex64::new(0.0, 0.0);
        for &c in numerator.iter().rev() {
            value = value * u + c;
        }
        let mut denominator = Complex64::new(1.0, 0.0);
        for (j, &q) in poles.iter().enumerate() {
            if j != k {
                let gap = modulus(p - q);
                if gap <= 1e-6 * radius {
                    return Form::Absent;
                }
                denominator *= Complex64::new(1.0, 0.0) - q * u;
            }
        }
        terms[k] = Term {
            c: modulus(value / denominator) * modulus(p),
            d: 0.0,
            rho: modulus(p),
        };
    }
    // Terms of one modulus (a conjugate pair) are one term.
    let mut count = 0;
    let mut merged = [Term::ZERO; TERMS];
    for term in &terms[..poles.len()] {
        match merged[..count].iter_mut().find(|m| m.rho == term.rho) {
            Some(m) => m.c += term.c,
            None => {
                merged[count] = *term;
                count += 1;
            }
        }
    }
    Form::Terms(Terms {
        head: [numerator[0].abs(), 0.0],
        start: 1,
        terms: merged,
        count,
    })
}

/// `weight^n` of a section's terms.
fn power_weight(base: &Base, n: u32, s: f64) -> f64 {
    let w = base.weight(s);
    (0..n).fold(1.0, |product, _| product * w)
}

impl Term {
    const ZERO: Self = Self {
        c: 0.0,
        d: 0.0,
        rho: 0.0,
    };
}

impl Terms {
    fn scale(&mut self, gain: f64) {
        self.head = self.head.map(|h| h * gain);
        for term in &mut self.terms {
            term.c *= gain;
            term.d *= gain;
        }
    }

    /// `sum_n bound[n] s^n`, for `s * rho < 1`.
    fn weight(&self, s: f64) -> f64 {
        let mut w = 0.0;
        let mut power = 1.0;
        for &h in self.head.iter().take(self.start) {
            w += h * power;
            power *= s;
        }
        for t in &self.terms[..self.count] {
            let q = t.rho * s;
            let one_minus = 1.0 - q;
            w += power * (t.c / one_minus + t.d * q / (one_minus * one_minus));
        }
        w
    }

    /// The frames `N` from which `sum_{n > N} bound[n]` is under `floor`.
    fn frames(&self, floor: f64) -> f64 {
        let share = floor / self.count.max(1) as f64;
        let mut longest = 0.0f64;
        for t in &self.terms[..self.count] {
            longest = <f64 as Real>::max(longest, t.steps(share));
        }
        let steps = longest;
        // The sum from step `m` on starts at frame `start + m`, so it is the sum past `N` for
        // `N = start - 1 + m`. Where the whole geometric part is under the floor from its first
        // step, the one frame before it that the head bounds can be in the sum too.
        if steps == 0.0 && self.start == HEAD {
            let geometric: f64 = self.terms[..self.count].iter().map(Term::sum).sum();
            if self.head[HEAD - 1] + geometric <= floor {
                return 0.0;
            }
        }
        steps + (self.start as f64 - 1.0)
    }
}

impl Terms {
    /// The frames from which every bound of a sample is at most `level`.
    fn peak_frames(&self, level: f64) -> f64 {
        let share = level / self.count.max(1) as f64;
        let mut steps = 0.0f64;
        for t in &self.terms[..self.count] {
            // `(c + d m) rho^m` is at most `1 - rho` times the sum from step `m` on.
            steps = <f64 as Real>::max(steps, t.steps(share / (1.0 - t.rho)));
        }
        if steps > 0.0 {
            return self.start as f64 + steps;
        }
        // The geometric part is under the level from its first step: the head decides.
        let head = self.head.iter().take(self.start);
        let mut last = head
            .enumerate()
            .filter(|(_, h)| **h > level)
            .map(|(i, _)| i);
        last.next_back().map_or(0.0, |i| i as f64 + 1.0)
    }
}

impl Term {
    /// `sum_{k >= 0} (c + d k) rho^k`, the bound of the whole geometric part.
    fn sum(&self) -> f64 {
        let one_minus = 1.0 - self.rho;
        self.c / one_minus + self.d * self.rho / (one_minus * one_minus)
    }

    /// The steps `m` from which `sum_{k >= m} (c + d k) rho^k` is at most `share`, rounded up (and
    /// by a part in a billion more, for the rounding of the search): the right-most root of
    /// `psi(x) = x ln rho + ln(A + B x) - ln share`, with `A = c / (1 - rho) + d rho / (1 - rho)^2`
    /// and `B = d / (1 - rho)`.
    ///
    /// `psi` is concave, and the fixed point `x = g(x) = (ln(A + B x) - ln share) / -ln rho` is
    /// increasing and concave with `psi(x) = -ln rho (g(x) - x)`. Started above the root (the
    /// tangent of `ln` at one time constant gives a point where `psi` is at most 0), each step
    /// stays above the root and lowers the figure.
    fn steps(&self, share: f64) -> f64 {
        let Self { c, d, rho } = *self;
        if share.is_nan() || share <= 0.0 {
            return f64::INFINITY;
        }
        if c <= 0.0 && d <= 0.0 {
            return 0.0;
        }
        if rho <= 0.0 {
            // Only step 0 is nonzero.
            return if c <= share { 0.0 } else { 1.0 };
        }
        let one_minus = 1.0 - rho;
        let a = self.sum();
        let b = d / one_minus;
        if a <= share {
            return 0.0;
        }
        let gamma = -<f64 as Real>::ln(rho);
        let ln_share = <f64 as Real>::ln(share);
        // The tangent of `ln (A + B x)` at one time constant lies above it, and its slope is
        // under `gamma`: the line it leaves is 0 at `start`.
        let tangent = 1.0 / gamma;
        let level = a + b * tangent;
        let slope = b / level;
        let mut x = (<f64 as Real>::ln(level) - slope * tangent - ln_share) / (gamma - slope);
        for _ in 0..REFINE {
            let next = (<f64 as Real>::ln(a + b * x) - ln_share) / gamma;
            if next >= x {
                break;
            }
            x = next;
        }
        <f64 as Real>::ceil(<f64 as Real>::max(x, 0.0) * (1.0 + SLACK))
    }
}

impl Rational {
    fn weight(&self, s: f64) -> f64 {
        let mut numerator = 0.0;
        let mut power = 1.0;
        for c in self.numerator {
            numerator += c * power;
            power *= s;
        }
        let mut w = numerator;
        for rho in self.poles {
            w /= 1.0 - rho * s;
        }
        w
    }
}

#[cfg(test)]
mod tests;
