use tutti_units::{Real, SampleSpan, Unit};

/// The longest order, as a count of coefficients: the arrays of a [`ThiranAllPass`] hold this many.
const MAX_ORDER: usize = 16;

/// The least product of `1 - k_i^2` over the reflection coefficients of an accepted design, in
/// epsilons of its float.
const STABILITY_EPSILONS: f64 = 64.0;

/// The order of a [`ThiranAllPass`], `1..=16`: the number of its poles, and the number of frames
/// of delay it adds to the fractional part it tunes.
///
/// A higher order is flat over more of the band and needs a longer delay (`D > order - 1`), and its
/// coefficients are more sensitive to rounding: run an order above 4 or so in `f64`.
/// [`new`](Self::new) refuses anything else and never clamps.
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

/// Why a [`ThiranAllPass`] refused a delay.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ThiranError {
    /// The delay is not above `order - 1` frames, where the design has a pole on or outside the unit
    /// circle.
    #[error("a Thiran all-pass of order {order} needs a delay above {} frames: got {delay}", .order - 1)]
    TooShort {
        /// The order asked for.
        order: u8,
        /// The delay asked for, in frames.
        delay: f64,
    },
    /// The coefficients, rounded to the filter's float, have a pole on, outside or too near the
    /// unit circle for the direct-form recursion to stay bounded.
    #[error("a Thiran all-pass of order {order} at {delay} frames is not stable in its float")]
    Unstable {
        /// The order asked for.
        order: u8,
        /// The delay asked for, in frames.
        delay: f64,
    },
}

/// A fractional delay as an all-pass filter of order `N`, whose group delay is flat at DC and equal
/// to `D` frames (J.-P. Thiran, "Recursive digital filters with maximally flat group delay", 1971;
/// Julius O. Smith, *Physical Audio Signal Processing*, "Thiran Allpass Interpolators").
///
/// The transfer function is `H(z) = z^-N A(1/z) / A(z)` with `A(z) = 1 + a_1 z^-1 + ... + a_N z^-N`
/// and, for `k = 0..=N` (`a_0 = 1`),
///
/// ```text
/// a_k = (-1)^k C(N, k) prod_{n=0}^{N} (D - N + n) / (D - N + k + n)
/// ```
///
/// Its magnitude is 1 at every frequency, and the group delay agrees with `D` at DC up to the
/// `2N`th power of the frequency. The order 1 filter is `H(z) = (a + z^-1) / (1 + a z^-1)` with
/// `a = (1 - D) / (1 + D)`: the same filter as the [lattice](crate::AllPassForm::Lattice) of one
/// frame with `g = -a`. A waveguide's string tuning fits that `g` to the phase delay at the
/// fundamental, where this design fits it at DC.
///
/// # Range of the delay
///
/// The design is stable exactly when `D > N - 1`; [`new`](Self::new) and
/// [`retarget`](Self::retarget) refuse a delay at or under that with [`ThiranError::TooShort`].
/// PASP's rule of thumb is to take `D` near the order, and every `D` within half a frame of `N`
/// is accepted. Far above it the poles crowd towards `z = 1`, where the rounding of the
/// coefficients and of the state can put the filter's output past all bounds: a design whose
/// rounded coefficients have `prod (1 - k_i^2)` under `64` epsilons of `F`, `k_i` its reflection
/// coefficients, is refused with [`ThiranError::Unstable`]. In `f32` that is past a few hundred
/// frames at order 2 and a few tens from order 4. A filter whose delay is swept is not the
/// interpolation to use: the recursive state keeps the response of the delay it had, so a change
/// of delay makes a transient that a [`DelayLine`](crate::DelayLine) read does not. Use the
/// all-pass for a delay that stays put (the tuning of a loop), and a line read for a swept one.
///
/// A NaN or an infinity in the input reaches the recursive state and stays there:
/// [`process`](Self::process) resets after a block that left one, and a caller of
/// [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block.
///
/// Nothing allocates: the coefficients and the state are arrays of the longest order, and the
/// loops are bounded by the order.
///
/// # Examples
///
/// A first-order all-pass tuned to 0.5 frames has `a = 1/3`, and passes a unit impulse as `a`
/// followed by `1 - a^2` and the geometric tail `(1 - a^2)(-a)^k`:
///
/// ```
/// use tutti_dsp_delay_line::{ThiranAllPass, ThiranOrder};
/// use tutti_units::SampleSpan;
///
/// let mut ap = ThiranAllPass::<f64>::new(ThiranOrder::new(1).unwrap(), SampleSpan::new(0.5).unwrap()).unwrap();
/// assert!((ap.coefficients()[0] - 1.0 / 3.0).abs() < 1e-15);
/// let mut y = [1.0, 0.0, 0.0];
/// ap.process(&mut y);
/// assert!((y[0] - 1.0 / 3.0).abs() < 1e-15);
/// assert!((y[1] - 8.0 / 9.0).abs() < 1e-15);
/// assert!((y[2] + 8.0 / 27.0).abs() < 1e-15);
/// ```
#[derive(Clone, Debug)]
pub struct ThiranAllPass<F> {
    order: ThiranOrder,
    delay: SampleSpan,
    /// `a_1 ..= a_N`; the rest is 0.
    a: [F; MAX_ORDER],
    /// The transposed direct form II state.
    s: [F; MAX_ORDER],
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
    /// Creates a silent all-pass of `order` whose group delay at DC is `delay` frames.
    ///
    /// # Errors
    ///
    /// [`ThiranError::TooShort`] unless `delay > order - 1`, and [`ThiranError::Unstable`] for a
    /// delay whose design is not stable in `F` (see [`ThiranAllPass`]).
    pub fn new(order: ThiranOrder, delay: SampleSpan) -> Result<Self, ThiranError> {
        let mut filter = Self {
            order,
            delay,
            a: [F::ZERO; MAX_ORDER],
            s: [F::ZERO; MAX_ORDER],
        };
        filter.retarget(delay)?;
        Ok(filter)
    }

    /// Returns the order.
    #[must_use]
    pub fn order(&self) -> ThiranOrder {
        self.order
    }

    /// Returns the group delay at DC the coefficients are designed for, in frames.
    #[must_use]
    pub fn delay(&self) -> SampleSpan {
        self.delay
    }

    /// Returns the denominator coefficients `a_1 ..= a_N`, so `order` of them.
    #[must_use]
    pub fn coefficients(&self) -> &[F] {
        &self.a[..usize::from(self.order.get())]
    }

    /// Designs the coefficients for `delay` frames and keeps the state, so the filter goes on from
    /// what it has seen: a change of delay makes a transient.
    ///
    /// # Errors
    ///
    /// [`ThiranError::TooShort`] unless `delay > order - 1`; the filter keeps its delay.
    pub fn retarget(&mut self, delay: SampleSpan) -> Result<(), ThiranError> {
        let order = self.order.get();
        let n = usize::from(order);
        let d = delay.get();
        if d <= f64::from(order) - 1.0 {
            return Err(ThiranError::TooShort { order, delay: d });
        }
        let rounded = design(n, d).map(F::from_design);
        let epsilon: f64 = F::EPSILON.into();
        let margin = reflection_margin(&rounded.map(Into::into)[..n]);
        if margin < STABILITY_EPSILONS * epsilon {
            return Err(ThiranError::Unstable { order, delay: d });
        }
        self.a = rounded;
        self.delay = delay;
        Ok(())
    }

    /// Silences the filter. The coefficients are kept.
    pub fn reset(&mut self) {
        self.s = [F::ZERO; MAX_ORDER];
    }

    /// Whether the state is exactly 0, so that silent input gives exactly 0 out for ever. A filter of
    /// a low order reaches it under flush-to-zero: its poles are well inside the circle. A high order's
    /// rounding can sustain a state near 1e-17 for good, which never comes to rest.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.s[..usize::from(self.order.get())]
            .iter()
            .all(|s| *s == F::ZERO)
    }

    /// Whether the state holds only finite values. Asked at the end of a block, a `false` is
    /// answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.s[..usize::from(self.order.get())]
            .iter()
            .all(|s| s.is_finite())
    }

    /// One frame in, one out.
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

    /// Runs `block` through the filter in place, and resets it if a NaN or an infinity reached its
    /// state: the block that wrote it is passed on, and the next one starts from silence.
    pub fn process(&mut self, block: &mut [F]) {
        for x in &mut *block {
            *x = self.tick(*x);
        }
        if !self.is_finite() {
            self.reset();
        }
    }
}

#[cfg(test)]
mod tests;
