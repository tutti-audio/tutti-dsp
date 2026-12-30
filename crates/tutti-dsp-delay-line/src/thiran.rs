use core::cell::Cell;

use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{Db, Latency, Real, SampleSpan, Samples, Tail, Unit};

/// The longest order, as a count of coefficients: the arrays of a [`ThiranAllPass`] hold this many.
const MAX_ORDER: usize = 16;

/// The least product of `1 - k_i^2` over the reflection coefficients of an accepted design, in
/// epsilons of its float.
const STABILITY_EPSILONS: f64 = 64.0;

/// The order of a [`ThiranAllPass`], from 1 to 16.
///
/// The order is the number of the filter's poles, and the delay is chosen near it. A higher order
/// is accurate over more frequencies, needs a longer delay and costs more.
///
/// It is also more sensitive to rounding, so use `f64` above about order 4.
/// [`new`](Self::new) returns `None` outside `1..=16` and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_delay_line::ThiranOrder;
///
/// assert_eq!(ThiranOrder::new(3).map(ThiranOrder::get), Some(3));
/// assert_eq!(ThiranOrder::new(0), None);
/// assert_eq!(ThiranOrder::new(17), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 16))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct ThiranOrder(u8);

/// The error returned when a [`ThiranAllPass`] cannot be built for a delay.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ThiranError {
    /// The delay is not more than `order - 1` frames. The filter would be unstable.
    #[error("a Thiran all-pass of order {order} needs a delay above {} frames: got {delay}", .order - 1)]
    TooShort {
        /// The order asked for.
        order: u8,
        /// The delay asked for, in frames.
        delay: f64,
    },
    /// The filter's coefficients, once rounded to `f32` or `f64`, are too close to unstable to be
    /// used.
    #[error("a Thiran all-pass of order {order} at {delay} frames is not stable in its float")]
    Unstable {
        /// The order asked for.
        order: u8,
        /// The delay asked for, in frames.
        delay: f64,
    },
}

/// A delay of a fraction of a sample that does not dull the sound.
///
/// Reading between two samples with a [`DelayLine`](crate::DelayLine) loses some treble. This
/// filter keeps every frequency's level, and its delay is accurate at low frequencies.
///
/// Use it for a delay that stays put, such as the fine tuning of a simulated string. For a swept
/// delay use a line: this filter remembers its past output, so each change causes a *transient* (a
/// click or wobble).
///
/// # Examples
///
/// A first-order filter tuned to half a frame:
///
/// ```
/// use tutti_dsp_delay_line::{ThiranAllPass, ThiranOrder};
/// use tutti_units::SampleSpan;
///
/// let order = ThiranOrder::new(1).unwrap();
/// let mut ap = ThiranAllPass::<f64>::new(order, SampleSpan::new(0.5).unwrap()).unwrap();
/// assert!((ap.coefficients()[0] - 1.0 / 3.0).abs() < 1e-15);
/// // One click comes out as a = 1/3, then 1 - a^2, then (1 - a^2)(-a).
/// let mut y = [1.0, 0.0, 0.0];
/// ap.process(&mut y);
/// assert!((y[0] - 1.0 / 3.0).abs() < 1e-15);
/// assert!((y[1] - 8.0 / 9.0).abs() < 1e-15);
/// assert!((y[2] + 8.0 / 27.0).abs() < 1e-15);
/// ```
///
/// To tune a feedback loop to a fraction of a frame, put this filter in series with a whole delay.
/// A one-frame [lattice](crate::AllPassForm::Lattice) does the same job at order 1.
///
/// # Which delays are accepted
///
/// The delay `D` must be more than `order - 1` frames. Choose it near the order: every delay within
/// half a frame of the order is accepted.
///
/// Far above the order the filter is too sensitive to rounding and is refused as
/// [`ThiranError::Unstable`]. In `f32` that is past a few hundred frames at order 2, and past a few
/// tens from order 4.
///
/// # Bad input
///
/// A NaN or an infinity stays in the filter's memory. [`process`](Self::process) resets after a
/// block that left one there. After [`tick`](Self::tick), check [`is_finite`](Self::is_finite).
///
/// # Tiny numbers
///
/// A fading filter runs into very small numbers, which are slow on many processors. Turn on
/// *flush-to-zero*, which makes them 0, as `flush_denormals::with_no_denormals` does. The delay
/// lines of this crate cut them off by themselves.
///
/// # Memory
///
/// Nothing allocates. The coefficients and state are fixed arrays, and the work per frame grows
/// with the order.
///
/// # Background
///
/// This is the design of J.-P. Thiran, "Recursive digital filters with maximally flat group delay"
/// (1971), as in Julius O. Smith, *Physical Audio Signal Processing*, "Thiran Allpass
/// Interpolators".
///
/// *Group delay* is how late each frequency comes out. Here it equals `D` at 0 Hz, and agrees with
/// `D` up to the `2N`th power of the frequency, `N` being the order.
///
/// The transfer function is `H(z) = z^-N A(1/z) / A(z)`, with
/// `A(z) = 1 + a_1 z^-1 + ... + a_N z^-N` and, for `k = 0..=N` (`a_0 = 1`):
///
/// ```text
/// a_k = (-1)^k C(N, k) prod_{n=0}^{N} (D - N + n) / (D - N + k + n)
/// ```
///
/// At order 1 this is `H(z) = (a + z^-1) / (1 + a z^-1)` with `a = (1 - D) / (1 + D)`, the
/// one-frame lattice with `g = -a`. String tuning usually fits `g` at the string's fundamental;
/// this design fits it at 0 Hz.
///
/// A design is refused as unstable when the product of `1 - k_i^2` over its reflection
/// coefficients `k_i`, after rounding, is under 64 machine epsilons of `F`.
#[derive(Clone, Debug)]
pub struct ThiranAllPass<F> {
    order: ThiranOrder,
    delay: SampleSpan,
    /// `a_1 ..= a_N`; the rest is 0.
    a: [F; MAX_ORDER],
    /// The transposed direct form II state.
    s: [F; MAX_ORDER],
    since_empty: DelayRange,
    /// The last answer of [`tail`](Self::tail) and its floor, since the delay changed or the
    /// memory was emptied. A skipper asks at every silent block, and the answer costs a search.
    tail: Cell<Option<(Db, Tail)>>,
}

/// The least and the most of the delays that have been in force since the memory was last empty,
/// the one in force now included.
#[derive(Clone, Copy, Debug)]
struct DelayRange {
    least: f64,
    most: f64,
}

impl DelayRange {
    fn only(delay: f64) -> Self {
        Self {
            least: delay,
            most: delay,
        }
    }
}

/// What [`ThiranAllPass::tail`] counts with, of one set of coefficients.
#[derive(Clone, Copy, Debug)]
struct PoleBound {
    /// Every pole is within this radius. 1 if no smaller one was found.
    radius: f64,
    /// The sum of the absolute values of the numerator, 1 included.
    weight: f64,
}

impl PoleBound {
    /// Of the coefficients `a`, which are of a stable filter, with a radius of at least `within`.
    /// It searches for the radius, at many times the cost of a design, so nothing on the path of
    /// the sound calls it.
    fn new(a: &[f64], within: f64) -> Self {
        let inside = |radius: f64| {
            let mut scaled = [0.0; MAX_ORDER];
            let mut power = 1.0;
            for (s, &a) in scaled.iter_mut().zip(a) {
                power *= radius;
                *s = a / power;
            }
            reflection_margin(&scaled[..a.len()]) > 0.0
        };
        let (mut low, mut high) = (within, 1.0);
        if within > 0.0 && inside(within) {
            high = within;
        }
        // Until the radius is found to a thousandth of its distance from the circle, from above.
        for _ in 0..30 {
            if high - low <= 1e-3 * (1.0 - high) {
                break;
            }
            let middle = 0.5 * (low + high);
            if inside(middle) {
                high = middle;
            } else {
                low = middle;
            }
        }
        Self {
            radius: high,
            weight: 1.0 + a.iter().map(|&a| <f64 as Real>::abs(a)).sum::<f64>(),
        }
    }

    /// What the coefficients may have left in the memory, as a natural logarithm: the sum of the
    /// whole response is at most `weight / (1 - radius)^order`.
    fn log_memory(self, order: usize) -> f64 {
        <f64 as Real>::ln(self.weight)
            - order as f64 * <f64 as Real>::ln(f64::max(1.0 - self.radius, 1e-9))
    }

    /// The count of frames of silence after which the output is below `floor` of the peak of the
    /// input, or `None` if the poles give no count. `left` is what a change of coefficients may
    /// have added to the memory, as a natural logarithm.
    ///
    /// The `order` poles are within `r`, so the response of the feedback after `n` frames is at
    /// most `C(n + order - 1, order - 1) r^n`, and the numerator adds `order` frames and its
    /// weight.
    fn frames(&self, order: usize, floor: Db, left: f64) -> Option<usize> {
        if self.radius >= 1.0 {
            return None;
        }
        let log = |x: f64| <f64 as Real>::ln(x);
        // A pure delay has its poles at 0, which the logarithm has no figure for.
        let radius = f64::max(self.radius, 1e-9);
        let room = log(floor.to_amplitude().get()) - log(self.weight) - left;
        let is_below = |n: usize| {
            let ratio = radius * (n + order) as f64 / (n + 1) as f64;
            let term: f64 = (1..order)
                .map(|i| log((n + i) as f64 / i as f64))
                .sum::<f64>()
                + n as f64 * log(radius);
            ratio < 1.0 && term - log(1.0 - ratio) <= room
        };
        let mut high = 1;
        while !is_below(high) {
            high *= 2;
            if high > 1 << 30 {
                return None;
            }
        }
        let mut low = 0;
        while high - low > 1 {
            let middle = low + (high - low) / 2;
            if is_below(middle) {
                high = middle;
            } else {
                low = middle;
            }
        }
        Some(high + order)
    }
}

/// The coefficients `a_1 ..= a_N` of the order `n` design for the delay `d`, in `f64`; the rest of
/// the array is 0. The product has no zero denominator for `d > n - 1`: every term of `a_k`,
/// `k >= 1`, divides by `d - n + k + j >= d - n + 1`, above 0.
fn design(n: usize, d: f64) -> [f64; MAX_ORDER] {
    let mut a = [0.0; MAX_ORDER];
    let mut binomial = 1.0f64;
    for k in 1..=n {
        // C(N, k) from C(N, k - 1).
        binomial *= (n - k + 1) as f64 / k as f64;
        let mut product = 1.0f64;
        for j in 0..=n {
            product *= (d - n as f64 + j as f64) / (d - n as f64 + (k + j) as f64);
        }
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        a[k - 1] = sign * binomial * product;
    }
    a
}

/// The coefficients of [`design`] rounded to `F`, which are the ones a filter runs with.
fn design_in<F: Real>(n: usize, d: f64) -> [F; MAX_ORDER] {
    design(n, d).map(F::from_design)
}

/// The product of `1 - k_i^2` over the reflection coefficients `k_i` of `A(z) = 1 + a_1 z^-1 +
/// ... + a_N z^-N`, taken by the step-down recursion (Schur-Cohn): 0 unless every `|k_i| < 1`,
/// which is when every pole is inside the unit circle. It is the recursion's margin: it falls
/// towards 0 as poles near the circle and each other, where rounding in the state is amplified
/// most.
fn reflection_margin(a: &[f64]) -> f64 {
    let mut poly = [0.0; MAX_ORDER];
    poly[..a.len()].copy_from_slice(a);
    let mut margin = 1.0;
    for n in (1..=a.len()).rev() {
        let k = poly[n - 1];
        if !matches!(k.abs().partial_cmp(&1.0), Some(core::cmp::Ordering::Less)) {
            return 0.0;
        }
        let rest = (1.0 - k) * (1.0 + k);
        margin *= rest;
        let above = poly;
        for i in 0..n - 1 {
            poly[i] = (above[i] - k * above[n - 2 - i]) / rest;
        }
    }
    margin
}

impl<F: Real> ThiranAllPass<F> {
    /// Creates a silent filter of `order` that delays by `delay` frames at low frequencies.
    ///
    /// # Errors
    ///
    /// - Returns [`ThiranError::TooShort`] unless `delay > order - 1`.
    /// - Returns [`ThiranError::Unstable`] if the design for `delay` is not stable in `F`.
    ///
    /// See [`ThiranAllPass`](Self#examples) for an example.
    pub fn new(order: ThiranOrder, delay: SampleSpan) -> Result<Self, ThiranError> {
        let mut filter = Self {
            order,
            delay,
            a: [F::ZERO; MAX_ORDER],
            s: [F::ZERO; MAX_ORDER],
            // `retarget` sets it, and finds the memory empty.
            since_empty: DelayRange::only(delay.get()),
            tail: Cell::new(None),
        };
        filter.retarget(delay)?;
        Ok(filter)
    }

    /// Returns the order.
    #[must_use]
    pub fn order(&self) -> ThiranOrder {
        self.order
    }

    /// Returns the delay in frames that the filter was designed for.
    #[must_use]
    pub fn delay(&self) -> SampleSpan {
        self.delay
    }

    /// Returns the denominator coefficients `a_1 ..= a_N`: `order` of them.
    #[must_use]
    pub fn coefficients(&self) -> &[F] {
        &self.a[..usize::from(self.order.get())]
    }

    /// Changes the delay, keeping the filter's memory. The change causes a brief transient.
    ///
    /// Swinging between delays far apart every few frames can make the memory grow without end at
    /// an order of 4 or more. Move in small steps.
    ///
    /// # Errors
    ///
    /// - Returns [`ThiranError::TooShort`] unless `delay > order - 1`.
    /// - Returns [`ThiranError::Unstable`] if the design for `delay` is not stable in `F`.
    ///
    /// The old delay stays in effect after an error.
    ///
    /// # Examples
    ///
    /// At order 1, a delay of exactly one frame is a plain one-frame delay:
    ///
    /// ```
    /// use tutti_dsp_delay_line::{ThiranAllPass, ThiranOrder};
    /// use tutti_units::SampleSpan;
    ///
    /// let order = ThiranOrder::new(1).unwrap();
    /// let mut ap = ThiranAllPass::<f64>::new(order, SampleSpan::new(0.5).unwrap()).unwrap();
    /// ap.retarget(SampleSpan::new(1.0).unwrap()).unwrap();
    /// assert_eq!([ap.tick(1.0), ap.tick(0.0), ap.tick(0.0)], [0.0, 1.0, 0.0]);
    /// assert!(ap.retarget(SampleSpan::new(0.0).unwrap()).is_err());
    /// assert_eq!(ap.delay(), SampleSpan::new(1.0).unwrap());
    /// ```
    pub fn retarget(&mut self, delay: SampleSpan) -> Result<(), ThiranError> {
        let order = self.order.get();
        let n = usize::from(order);
        let d = delay.get();
        if d <= f64::from(order) - 1.0 {
            return Err(ThiranError::TooShort { order, delay: d });
        }
        let rounded = design_in::<F>(n, d);
        let epsilon: f64 = F::EPSILON.into();
        let margin = reflection_margin(&rounded.map(Into::into)[..n]);
        if margin < STABILITY_EPSILONS * epsilon {
            return Err(ThiranError::Unstable { order, delay: d });
        }
        self.since_empty = if self.is_at_rest() {
            DelayRange::only(d)
        } else {
            DelayRange {
                least: f64::min(self.since_empty.least, d),
                most: f64::max(self.since_empty.most, d),
            }
        };
        self.a = rounded;
        self.delay = delay;
        self.tail.set(None);
        Ok(())
    }

    /// Silences the filter. The delay is kept.
    pub fn reset(&mut self) {
        self.s = [F::ZERO; MAX_ORDER];
        self.since_empty = DelayRange::only(self.delay.get());
        self.tail.set(None);
    }

    /// Returns how long the all-pass keeps sounding after its input stops: its *tail*.
    ///
    /// `floor` is the level it must fall to, in decibels below the input's peak. The figure is from
    /// a bound on the poles, so it is longer than the real tail, by many times at a high order, and
    /// never shorter. A delay changed while something was still in the filter counts for longer
    /// until [`reset`](Self::reset); the figure does not cover a memory that
    /// [swinging the delay](Self::retarget) has made grow. It returns [`Tail::Unknown`] if the
    /// poles give no figure.
    ///
    /// The bound on the poles is worked out in this call, not in [`retarget`](Self::retarget): at
    /// order 16 it takes some microseconds. The answer is kept, and given again for the same floor
    /// until the delay changes or the memory is emptied.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_delay_line::{ThiranAllPass, ThiranOrder};
    /// use tutti_units::{Db, SampleSpan, Tail};
    ///
    /// let order = ThiranOrder::new(1).unwrap();
    /// let delay = SampleSpan::new(1.0).unwrap();
    /// // A delay of one frame and nothing else: it holds one frame.
    /// let filter = ThiranAllPass::<f64>::new(order, delay)?;
    /// assert!(matches!(filter.tail(Db::new(-60.0)), Tail::Finite(t) if t.get() <= 4));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if let Some((asked, tail)) = self.tail.get()
            && asked == floor
        {
            return tail;
        }
        let tail = self.tail_from_poles(floor);
        self.tail.set(Some((floor, tail)));
        tail
    }

    /// The answer of [`tail`](Self::tail), worked out from the poles of the delays in force since
    /// the memory was empty.
    fn tail_from_poles(&self, floor: Db) -> Tail {
        let n = usize::from(self.order.get());
        let bound =
            |delay, within| PoleBound::new(&design_in::<F>(n, delay).map(Into::into)[..n], within);
        let DelayRange { least, most } = self.since_empty;
        // The radius and the weight do not fall as a delay moves away from the order, to either
        // side, so the two ends bound every delay between them.
        let (worst, left) = if least < most {
            let one = bound(least, 0.0);
            // Searched from the first one's radius, which mostly settles it in one step.
            let other = bound(most, one.radius);
            let worst = PoleBound {
                radius: other.radius,
                weight: f64::max(one.weight, other.weight),
            };
            (worst, worst.log_memory(n))
        } else {
            (bound(least, 0.0), 0.0)
        };
        worst
            .frames(n, floor, left)
            .map_or(Tail::Unknown, |frames| Tail::Finite(Samples::new(frames)))
    }

    /// Returns `true` if the filter's memory is exactly 0, so that silent input gives silent
    /// output.
    ///
    /// A low-order filter gets there with [flush-to-zero](Self#tiny-numbers) on. The rounding of a
    /// high-order one can keep a memory near 1e-17 going for ever.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.s[..usize::from(self.order.get())]
            .iter()
            .all(|s| *s == F::ZERO)
    }

    /// Returns `false` if the filter's memory holds a NaN or an infinity.
    ///
    /// Check it at the end of a block, and [`reset`](Self::reset) if it is `false`.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.s[..usize::from(self.order.get())]
            .iter()
            .all(|s| s.is_finite())
    }

    /// Processes one frame and returns the output.
    ///
    /// # Examples
    ///
    /// A first-order filter keeps a constant signal at its level:
    ///
    /// ```
    /// use tutti_dsp_delay_line::{ThiranAllPass, ThiranOrder};
    /// use tutti_units::SampleSpan;
    ///
    /// let order = ThiranOrder::new(1).unwrap();
    /// let mut ap = ThiranAllPass::<f64>::new(order, SampleSpan::new(0.5).unwrap()).unwrap();
    /// let last = (0..100).fold(0.0, |_, _| ap.tick(1.0));
    /// assert!((last - 1.0).abs() < 1e-12);
    /// ```
    #[inline]
    pub fn tick(&mut self, x: F) -> F {
        let n = usize::from(self.order.get());
        // The numerator is the denominator reversed: `b_k = a_(N-k)`, `b_0 = a_N`, `b_N = 1`.
        let y = self.a[n - 1] * x + self.s[0];
        for i in 0..n - 1 {
            let b = self.a[n - 2 - i];
            self.s[i] = self.s[i + 1] + b * x - self.a[i] * y;
        }
        self.s[n - 1] = x - self.a[n - 1] * y;
        y
    }

    /// Processes a block in place.
    ///
    /// If a NaN or an infinity got into the filter's memory, it is reset afterwards. This block is
    /// passed on as it came out, and the next starts from silence.
    ///
    /// See the [type's example](ThiranAllPass#examples).
    pub fn process(&mut self, block: &mut [F]) {
        for x in &mut *block {
            *x = self.tick(*x);
        }
        if !self.is_finite() {
            self.reset();
        }
    }
}

impl<F: Real> StatefulProcessor for ThiranAllPass<F> {
    fn latency(&self) -> Latency {
        Latency::ZERO
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        false
    }

    fn jump_to_target(&mut self) {}

    fn is_at_rest(&self) -> bool {
        Self::is_at_rest(self)
    }

    fn advance(&mut self, frames: Samples) {
        // The memory is under the floor by now, and silence may leave it short of 0 for ever.
        if frames != Samples::ZERO {
            self.reset();
        }
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
