use crate::range::clamp_drive;
use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_dsp_section::{Decay, DesignError, Section, prewarp, prewarp_clamped};
use tutti_units::{Db, Drive, Hz, Real, Resonance, SampleRate, Tail};

/// The loop gain of the diode ladder at a resonance of one: the analog filter oscillates by itself
/// from `k = 17` (Zavalishin, section 5.10, "Resonance": at `w = 1 / sqrt(2)` the phase of the
/// ladder is 180 degrees and its gain `1 / 17`).
const SELF_OSCILLATION: f64 = 17.0;

/// The Newton steps of the saturated model: four, from the closed-form solution of the linear loop.
const NEWTON_STEPS: usize = 4;

/// The most any of the four equations of the saturated loop may miss by after the Newton steps
/// before the frame is solved again by [`bracketed`].
const RESIDUAL_LIMIT: f64 = 1e-3;

/// The largest integrator gain the saturated model runs: just over that of the top of
/// [`cutoff_range`](tutti_dsp_section::cutoff_range), `tan(0.499 pi) = 318.3`.
const MAX_SATURATED_GAIN: f64 = 319.0;

/// The most steps of each loop of the solve that takes over from Newton's: the bracket around the
/// loop value, the Newton steps of the chain under one value, and the search along one step.
const LOOP_STEPS: usize = 100;
const CHAIN_STEPS: usize = 100;
const SEARCH_STEPS: usize = 40;

/// Where the diode ladder saturates: the two models of its zero-delay loop.
///
/// Both close the loop within the frame and have the same response for a signal small against the
/// saturators' knee, `1 / (8 (1 + s)^4 - 8 (1 + s)^2 + 1 + k)` under the bilinear transform
/// prewarped at the cutoff; they differ for a loud signal and in what a frame costs. There is no default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DiodeSaturation {
    /// No saturator: the nested zero-delay equations of section 5.10 are solved in closed form. At a
    /// resonance of 1 the poles are on the unit circle.
    Linear,
    /// A `tanh` in each of the four one-pole elements and in the loop (Zavalishin, section 6.9): `y1' = w (tanh(x - k y4) - tanh(y1 - y2))`, `y2' = w/2 (tanh(y1 - y2) - tanh(y2 - y3))`,
    /// `y3' = w/2 (tanh(y2 - y3) - tanh(y3 - y4))`, `y4' = w/2 (tanh(y3 - y4) - tanh y4)`, discretized
    /// by the trapezoidal rule. The four-dimensional implicit equation of section 6.10 is solved by
    /// four Newton steps on the four stage outputs from the linear model's solution. About
    /// ten times the cost of [`Linear`](Self::Linear) a frame.
    ///
    /// Each frame's equations are solved to within `1e-3` each, to the rounding of the float, at a
    /// cutoff inside [`cutoff_range`](tutti_dsp_section::cutoff_range). Four Newton steps do not reach that at
    /// every cutoff, drive and state: from a quarter of the rate upward with a drive over unity
    /// they can leave a point far from the solution. Such a frame is solved again by a search that
    /// cannot diverge, in `f64`: regula falsi (the Illinois rule) on the loop's value inside a
    /// bracket, around a damped Newton solve of
    /// the four elements under it. It costs several times a Newton frame and runs on as many as
    /// three frames in five of a loud input at the top of the range. A cutoff above the top of
    /// that range, up to the Nyquist frequency, runs as the top. The dearest corner measured, the
    /// top of the range with a loud input and a drive of 10 or more, is about 1 ms for 512 mono
    /// frames of `f32` at 48 kHz (10.7 ms of audio), against under 0.2 ms where Newton's steps
    /// suffice.
    Tanh,
}

/// What a diode ladder is asked to be: its cutoff, resonance, drive and saturation.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analog_filter::{DiodeLadderControls, DiodeSaturation};
/// use tutti_units::{Drive, Hz, Resonance};
///
/// let controls = DiodeLadderControls {
///     cutoff: Hz::new(800.0),
///     resonance: Resonance::new(0.5).unwrap(),
///     drive: Drive::UNITY,
///     saturation: DiodeSaturation::Tanh,
/// };
/// assert_eq!(controls.saturation, DiodeSaturation::Tanh);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiodeLadderControls {
    /// The cutoff of the four one-pole elements. It must be above 0 Hz and below the Nyquist
    /// frequency.
    pub cutoff: Hz,
    /// The loop gain as a fraction of `17`: `k = 17 resonance`. At 1 the analog diode ladder oscillates
    /// by itself, at `1 / sqrt(2)` of the cutoff. This is not a [`Q`](tutti_units::Q).
    pub resonance: Resonance,
    /// The gain into the loop, a multiplier of the input.
    pub drive: Drive,
    /// Where the filter saturates.
    pub saturation: DiodeSaturation,
}

/// The four integrator states of a diode ladder for one channel. `Default` is the zero state.
///
/// Value `n` is the stored value `s` of the trapezoidal integrator of element `n + 1`: the element's
/// output is `y = s + g f` for its instantaneous rate `f`, and the value moves to `2 y - s`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiodeLadderState<F>([F; 4]);

impl<F: Real> Default for DiodeLadderState<F> {
    fn default() -> Self {
        Self([F::ZERO; 4])
    }
}

impl<F: Real> DiodeLadderState<F> {
    /// Returns the four stored values, first element first.
    #[must_use]
    pub fn get(&self) -> [F; 4] {
        self.0
    }
}

/// The coefficients a diode ladder runs on, for one design: the diode ladder of Zavalishin's section 5.10 as a
/// [`Section`], so a [`Filter`](tutti_dsp_section::Filter) runs it over a block with a ramp to the next
/// design, resets a channel a NaN reached and reports its tail.
///
/// The filter is the diode ladder filter, after Zavalishin, *The Art of VA Filter Design*, section
/// 5.10 ("Diode ladder") with the nonlinear model of sections 6.9 and 6.10. The ladder is four
/// trapezoidal one-pole low-passes with the interleaved feedforward and feedback connections of the
/// diode ladder, `y1' = w (x + y2) - w y1`, `y2' = w/2 (y1 + y3) - w y2`,
/// `y3' = w/2 (y2 + y4) - w y3`, `y4' = w/2 y3 - w y4` (equation 5.18), closed in a loop of
/// negative feedback `x - k y4` with no unit delay. Its transfer function is `T4(1 + s)^-1` with
/// the Chebyshev polynomial `T4(x) = 8 x^4 - 8 x^2 + 1`; the filter's is
/// `1 / (8 (1 + s)^4 - 8 (1 + s)^2 + 1 + k)` (equation 5.29), a low-pass of 24 dB an octave whose
/// poles have a negative real part up to `k = 17` (self-oscillation, at `1 / sqrt(2)` of the
/// cutoff). The discrete filter is the bilinear image of that, the cutoff prewarped (section 3.8).
/// The linear model solves the nested zero-delay equations of the section in closed form; the other
/// model is [`DiodeSaturation::Tanh`].
///
/// The fields are public: a set with no relation between them still runs. A blend of two sets
/// ([`Lerp`]) blends the three numbers linearly and takes the saturation of the target.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analog_filter::{DiodeLadderControls, DiodeLadderCoefficients, DiodeLadderState, DiodeSaturation};
/// use tutti_units::{Drive, Hz, Resonance, SampleRate};
///
/// let controls = DiodeLadderControls {
///     cutoff: Hz::new(1_000.0),
///     resonance: Resonance::MIN,
///     drive: Drive::UNITY,
///     saturation: DiodeSaturation::Linear,
/// };
/// let ladder = DiodeLadderCoefficients::<f64>::new(&controls, SampleRate::HZ_48000).unwrap();
/// let mut state = DiodeLadderState::default();
/// // A constant input converges to the DC gain, 1 (equation 5.27 at s = 0).
/// let last = (0..4_000).map(|_| ladder.tick(&mut state, 1.0)).last().unwrap();
/// assert!((last - 1.0).abs() < 1e-9);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiodeLadderCoefficients<F> {
    /// The prewarped integrator gain `g = tan(pi fc / fs)`.
    pub g: F,
    /// The loop gain `k = 17 resonance`.
    pub k: F,
    /// The gain into the loop.
    pub drive: F,
    /// Where the filter saturates.
    pub saturation: DiodeSaturation,
}

/// `1 - tanh^2`, the slope of the saturator at a point whose `tanh` is `t`.
#[inline(always)]
fn slope<F: Real>(t: F) -> F {
    F::ONE - t * t
}

/// Solves the four equations `a y = b` by Gaussian elimination with partial pivoting.
#[inline(always)]
fn solve<F: Real>(mut a: [[F; 4]; 4], mut b: [F; 4]) -> [F; 4] {
    for col in 0..4 {
        let mut pivot = col;
        for row in col + 1..4 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..4 {
            let f = a[row][col] / a[col][col];
            for k in col..4 {
                let v = a[col][k];
                a[row][k] -= f * v;
            }
            let v = b[col];
            b[row] -= f * v;
        }
    }
    let mut y = [F::ZERO; 4];
    for row in (0..4).rev() {
        let mut sum = b[row];
        for k in row + 1..4 {
            sum -= a[row][k] * y[k];
        }
        y[row] = sum / a[row][row];
    }
    y
}

/// The four outputs of the saturated loop, by a search that cannot diverge.
///
/// Under a fixed value `w` of the loop's saturator the four equations are those of the minimum of a
/// strictly convex function, `sum W (y - s)^2 / (2 g) + ln cosh(y1 - y2) + ln cosh(y2 - y3) +
/// ln cosh(y3 - y4) + ln cosh(y4) - w y1` with `W = (1, 2, 2, 2)`, and `y4` rises with `w`. So
/// `w - tanh(x - k y4(w))` rises with `w` and is negative at -1 and positive at 1: it has one root,
/// found by regula falsi (the Illinois variant) inside a bracket that only shrinks.
#[cold]
#[inline(never)]
fn bracketed(g: f64, k: f64, s: &[f64; 4], x: f64) -> [f64; 4] {
    let mut y = *s;
    let (mut low, mut high, mut at_low, mut at_high) = (-1.0f64, 1.0f64, -2.0f64, 2.0f64);
    let mut w = <f64 as Real>::tanh(x - k * y[3]);
    // The end of the bracket the last value moved.
    let mut moved_low = None;
    for _ in 0..LOOP_STEPS {
        chain(g, s, w, &mut y);
        let miss = w - <f64 as Real>::tanh(x - k * y[3]);
        // `g miss` is what the first equation misses by.
        if (g * miss).abs() <= 0.5 * RESIDUAL_LIMIT {
            break;
        }
        if miss < 0.0 {
            (low, at_low) = (w, miss);
            if moved_low == Some(true) {
                at_high *= 0.5;
            }
            moved_low = Some(true);
        } else {
            (high, at_high) = (w, miss);
            if moved_low == Some(false) {
                at_low *= 0.5;
            }
            moved_low = Some(false);
        }
        w = low - at_low * (high - low) / (at_high - at_low);
        if !(w > low && w < high) {
            w = 0.5 * (low + high);
        }
    }
    y
}

/// Moves `y` to the solution of the four elements' equations under the loop value `w`, by Newton
/// steps with a search along each for a point where the convex function they minimize still falls,
/// or has only just turned.
fn chain(g: f64, s: &[f64; 4], w: f64, y: &mut [f64; 4]) {
    let h = 0.5 * g;
    let miss = |y: &[f64; 4]| {
        let t = [y[0] - y[1], y[1] - y[2], y[2] - y[3], y[3]].map(<f64 as Real>::tanh);
        let r = [
            y[0] - s[0] - g * (w - t[0]),
            y[1] - s[1] - h * (t[0] - t[1]),
            y[2] - s[2] - h * (t[1] - t[2]),
            y[3] - s[3] - h * (t[2] - t[3]),
        ];
        (r, t)
    };
    let (mut r, mut t) = miss(y);
    for _ in 0..CHAIN_STEPS {
        if r.iter().all(|v| v.abs() <= 1e-9) {
            return;
        }
        let b = t.map(slope);
        // The Jacobian is tridiagonal and diagonally dominant: eliminate and substitute.
        let mut diagonal = [
            1.0 + g * b[0],
            1.0 + h * (b[0] + b[1]),
            1.0 + h * (b[1] + b[2]),
            1.0 + h * (b[2] + b[3]),
        ];
        let above = [-g * b[0], -h * b[1], -h * b[2]];
        let below = [-h * b[0], -h * b[1], -h * b[2]];
        let mut right = r;
        for i in 1..4 {
            let m = below[i - 1] / diagonal[i - 1];
            diagonal[i] -= m * above[i - 1];
            right[i] -= m * right[i - 1];
        }
        let mut d = [0.0; 4];
        d[3] = right[3] / diagonal[3];
        for i in (0..3).rev() {
            d[i] = (right[i] - above[i] * d[i + 1]) / diagonal[i];
        }
        // Minus `g` times the function's slope along `-d`: positive while it falls.
        let falls = |r: &[f64; 4]| r[0] * d[0] + 2.0 * (r[1] * d[1] + r[2] * d[2] + r[3] * d[3]);
        let at_start = falls(&r);
        let at = |part: f64| {
            let trial = [0, 1, 2, 3].map(|i| y[i] - part * d[i]);
            let (r, t) = miss(&trial);
            (trial, r, t)
        };
        let (mut low, mut high, mut at_low, mut at_high) = (0.0, 1.0, at_start, 0.0);
        let mut part = 1.0;
        let mut next = None;
        for step in 0..SEARCH_STEPS {
            let (trial, tr, tt) = at(part);
            let v = falls(&tr);
            if v >= 0.0 && (step == 0 || v <= 0.5 * at_start) {
                next = Some((trial, tr, tt));
                break;
            }
            if v < 0.0 {
                (high, at_high) = (part, v);
            } else {
                (low, at_low) = (part, v);
            }
            part = low + (high - low) * (at_low / (at_low - at_high)).clamp(0.1, 0.9);
        }
        (*y, r, t) = next.unwrap_or_else(|| at(low));
    }
}

impl<F: Real> DiodeLadderCoefficients<F> {
    /// The set that passes its input unchanged: an integrator gain of zero, which no design makes (a
    /// cutoff of 0 Hz is refused), read by [`tick`](Self::tick) as a wire. It fills the unused places of a
    /// [`Series`](tutti_dsp_section::Series).
    pub const IDENTITY: Self = Self {
        g: F::ZERO,
        k: F::ZERO,
        drive: F::ONE,
        saturation: DiodeSaturation::Linear,
    };

    /// The set of `controls` at `rate`, solved in `f64` and narrowed to `F` once. The drive is
    /// moved into [`MIN_DRIVE`](crate::MIN_DRIVE) up to [`MAX_DRIVE`](crate::MAX_DRIVE) (a NaN
    /// is unity), as [`clamp_drive`] does.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a cutoff that is not above 0 Hz and below the Nyquist
    /// frequency, where `tan(pi fc / fs)` of the prewarping is zero or diverges.
    pub fn new(controls: &DiodeLadderControls, rate: SampleRate) -> Result<Self, DesignError> {
        Ok(Self::from_prewarped(
            prewarp(controls.cutoff, rate)?,
            controls,
        ))
    }

    /// As [`new`](Self::new) with the cutoff moved into
    /// [`cutoff_range`](tutti_dsp_section::cutoff_range) (a NaN gives the lower edge), so no
    /// controls are refused. Inside the range it is the set `new` designs, bit for bit.
    #[must_use]
    pub fn new_clamped(controls: &DiodeLadderControls, rate: SampleRate) -> Self {
        Self::from_prewarped(prewarp_clamped(controls.cutoff, rate), controls)
    }

    /// The set of `controls` at the prewarped gain `g`.
    fn from_prewarped(g: f64, controls: &DiodeLadderControls) -> Self {
        Self {
            g: F::from_design(g),
            k: F::from_design(SELF_OSCILLATION * controls.resonance.get()),
            drive: F::from_unit(clamp_drive(controls.drive)),
            saturation: controls.saturation,
        }
    }

    /// The four outputs of the linear loop for the input `x` (already driven), by the nested zero-delay
    /// equations of section 5.10: each element is `y = g_n a + S_n` for its input `a`, the loop is
    /// solved from the innermost pair out (`g23`, `g12`, `g01`) and closed by `u = (x - k s04) / (1 + k
    /// g04)`. Every gain is below one half, so no division is by zero for `k >= 0`.
    #[inline(always)]
    fn linear(&self, s: &[F; 4], x: F) -> [F; 4] {
        let one = F::ONE;
        let big = self.g / (one + self.g);
        let half = big * F::lit(0.5);
        let inv = one / (one + self.g);
        let scaled_state = [s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv];
        let (g34, s34) = (half, scaled_state[3]);
        let d = one - half * g34;
        let (g23, s23) = (half / d, (half * s34 + scaled_state[2]) / d);
        let d = one - half * g23;
        let (g12, s12) = (half / d, (half * s23 + scaled_state[1]) / d);
        let d = one - big * g12;
        let (g01, s01) = (big / d, (big * s12 + scaled_state[0]) / d);
        let g24 = g34 * g23;
        let s24 = g34 * s23 + s34;
        let g14 = g24 * g12;
        let s14 = g24 * s12 + s24;
        let g04 = g14 * g01;
        let s04 = g14 * s01 + s14;
        let u = (x - self.k * s04) / (one + self.k * g04);
        let y1 = g01 * u + s01;
        let y2 = g12 * y1 + s12;
        let y3 = g23 * y2 + s23;
        let y4 = g34 * y3 + s34;
        [y1, y2, y3, y4]
    }

    /// The four outputs of the saturated loop for the input `x` at the integrator gain `g`, and the
    /// last step taken: `STEPS` Newton steps on `R(y) = y - s - g
    /// F(y)` from `start`, `F` the four rates of [`DiodeSaturation::Tanh`]. The Jacobian `I - g dF/dy`
    /// has a row sum of one in each of the first three rows plus the loop term of the first, so it is
    /// not singular for `k >= 0` away from the saturators' flat parts, which only raise its diagonal.
    #[inline(always)]
    fn saturated<const STEPS: usize>(
        &self,
        g: F,
        s: &[F; 4],
        x: F,
        start: [F; 4],
    ) -> ([F; 4], [F; 4]) {
        let (k, half) = (self.k, F::lit(0.5));
        let mut y = start;
        let mut last = [F::ZERO; 4];
        for _ in 0..STEPS {
            let tu = (x - k * y[3]).tanh();
            let t12 = (y[0] - y[1]).tanh();
            let t23 = (y[1] - y[2]).tanh();
            let t34 = (y[2] - y[3]).tanh();
            let t4 = y[3].tanh();
            let rate = [
                tu - t12,
                (t12 - t23) * half,
                (t23 - t34) * half,
                (t34 - t4) * half,
            ];
            let r = [
                y[0] - s[0] - g * rate[0],
                y[1] - s[1] - g * rate[1],
                y[2] - s[2] - g * rate[2],
                y[3] - s[3] - g * rate[3],
            ];
            let (a, b12, b23, b34, b4) = (slope(tu), slope(t12), slope(t23), slope(t34), slope(t4));
            let z = F::ZERO;
            let gh = g * half;
            let jac = [
                [F::ONE + g * b12, -g * b12, z, g * k * a],
                [-gh * b12, F::ONE + gh * (b12 + b23), -gh * b23, z],
                [z, -gh * b23, F::ONE + gh * (b23 + b34), -gh * b34],
                [z, z, -gh * b34, F::ONE + gh * (b34 + b4)],
            ];
            let step = solve(jac, r);
            for (v, d) in y.iter_mut().zip(step) {
                *v -= d;
            }
            last = step;
        }
        (y, last)
    }

    /// What each of the four equations of the saturated loop misses by at `y`, at most.
    fn residual(&self, g: F, s: &[F; 4], x: F, y: &[F; 4]) -> F {
        let half = F::lit(0.5);
        let tu = (x - self.k * y[3]).tanh();
        let t12 = (y[0] - y[1]).tanh();
        let t23 = (y[1] - y[2]).tanh();
        let t34 = (y[2] - y[3]).tanh();
        let rate = [
            tu - t12,
            (t12 - t23) * half,
            (t23 - t34) * half,
            (t34 - y[3].tanh()) * half,
        ];
        let mut worst = F::ZERO;
        for ((y, s), f) in y.iter().zip(s).zip(rate) {
            let miss = (*y - *s - g * f).abs();
            // A NaN is kept.
            if miss > worst || miss.is_nan() {
                worst = miss;
            }
        }
        worst
    }

    /// Runs one frame in the saturation the set names. The input is multiplied by the drive first. The
    /// set of [`IDENTITY`](Self::IDENTITY) returns the input.
    #[inline]
    pub fn tick(&self, state: &mut DiodeLadderState<F>, x: F) -> F {
        if self.g == F::ZERO {
            return x;
        }
        match self.saturation {
            DiodeSaturation::Linear => self.tick_linear(state, x),
            DiodeSaturation::Tanh => self.tick_tanh(state, x),
        }
    }

    /// Moves the stored values to `2 y - s` and returns the last output.
    #[inline(always)]
    fn finish(state: &mut DiodeLadderState<F>, y: [F; 4]) -> F {
        for (s, y) in state.0.iter_mut().zip(y) {
            *s = y + y - *s;
        }
        crate::rest::snap(&mut state.0);
        y[3]
    }

    /// Filters one sample as [`DiodeSaturation::Linear`] would, ignoring this set's own `saturation`.
    #[inline]
    pub fn tick_linear(&self, state: &mut DiodeLadderState<F>, x: F) -> F {
        let y = self.linear(&state.0, x * self.drive);
        Self::finish(state, y)
    }

    /// Filters one sample as [`DiodeSaturation::Tanh`] would, ignoring this set's own `saturation`.
    #[inline]
    pub fn tick_tanh(&self, state: &mut DiodeLadderState<F>, x: F) -> F {
        let x = x * self.drive;
        let top = F::from_design(MAX_SATURATED_GAIN);
        let g = if self.g > top { top } else { self.g };
        let start = Self { g, ..*self }.linear(&state.0, x);
        let (mut y, last) = self.saturated::<NEWTON_STEPS>(g, &state.0, x, start);
        // The equations hold exactly for the step's own linear model, so what they miss by after
        // it is the second-order remainder of each `tanh`, at most `0.385 g ((k d4)^2 + 2 |d|^2)`:
        // under the limit there is no need to evaluate them.
        let loop_step = self.k * last[3];
        let square = last.iter().fold(F::ZERO, |sum, &d| sum + d * d);
        let bound = F::lit(0.385) * g * (loop_step * loop_step + square + square);
        let limit = F::from_design(RESIDUAL_LIMIT);
        let near = bound <= limit || self.residual(g, &state.0, x, &y) <= limit;
        if !near && x.is_finite() && state.0.iter().all(|s| s.is_finite()) {
            let s = state.0.map(Into::into);
            y = bracketed(g.into(), self.k.into(), &s, x.into()).map(F::from_design);
        }
        Self::finish(state, y)
    }

    /// The four poles of the linearised loop, the roots of `8 (1 + s)^4 - 8 (1 + s)^2 + 1 + k` (equation
    /// 5.29) mapped by the bilinear transform `z = (1 + g s) / (1 - g s)`: `(1 + s)^2` is `1/2 +- 1/2
    /// sqrt(1 - (1 + k) / 2)`, and `s = -1 +- sqrt` of that. They are on the unit circle exactly at `k = 17`.
    #[must_use]
    pub fn poles(&self) -> [Complex64; 4] {
        let g: f64 = self.g.into();
        let k: f64 = self.k.into();
        let root = |z: Complex64| -> Complex64 {
            let r = <f64 as Real>::sqrt(<f64 as Real>::sqrt(z.re * z.re + z.im * z.im));
            let angle = 0.5 * <f64 as Real>::atan2(z.im, z.re);
            Complex64::new(r * <f64 as Real>::cos(angle), r * <f64 as Real>::sin(angle))
        };
        let disc = 1.0 - (1.0 + k) / 2.0;
        let zs = if disc >= 0.0 {
            let d = <f64 as Real>::sqrt(disc);
            [
                Complex64::new(0.5 + 0.5 * d, 0.0),
                Complex64::new(0.5 - 0.5 * d, 0.0),
            ]
        } else {
            let d = <f64 as Real>::sqrt(-disc);
            [Complex64::new(0.5, 0.5 * d), Complex64::new(0.5, -0.5 * d)]
        };
        let map =
            |s: Complex64| (Complex64::new(1.0, 0.0) + g * s) / (Complex64::new(1.0, 0.0) - g * s);
        let mut out = [Complex64::new(0.0, 0.0); 4];
        for (i, z) in zs.into_iter().enumerate() {
            let r = root(z);
            out[2 * i] = map(Complex64::new(-1.0, 0.0) + r);
            out[2 * i + 1] = map(Complex64::new(-1.0, 0.0) - r);
        }
        out
    }

    /// The bound of the linearised loop's impulse response, `drive / (8 (1 + s)^4 - 8 (1 + s)^2 + 1 + k)`
    /// under the bilinear transform `s = (1 - w) / (g (1 + w))` (see [`Decay`]): the response for a
    /// signal small against the saturators' knees. With `A = (1 + g) + (g - 1) w` the numerator is `g^4 (1 +
    /// w)^4` and the denominator `8 A^4 - 8 g^2 (1 + w)^2 A^2 + (1 + k) g^4 (1 + w)^4`, whose value at `w = 0`
    /// normalizes it.
    #[must_use]
    pub fn decay(&self) -> Decay {
        use crate::decay::{add, multiply, power, scale};
        let (g, k, drive): (f64, f64, f64) = (self.g.into(), self.k.into(), self.drive.into());
        if g == 0.0 {
            // The wire of `IDENTITY`.
            return Decay::first_order(1.0, 0.0, 0.0);
        }
        let a = [1.0 + g, g - 1.0];
        let one_plus = [1.0, 1.0];
        let a2 = power(&a, 2);
        let a4 = power(&a, 4);
        let p2 = power(&one_plus, 2);
        let p4 = power(&one_plus, 4);
        let cross = multiply(&p2[..3], &a2[..3]);
        let denominator = add(
            &add(&scale(&a4, 8.0), &scale(&cross, -8.0 * g * g)),
            &scale(&p4, (1.0 + k) * g * g * g * g),
        );
        let top = scale(&p4, g * g * g * g * drive / denominator[0]);
        Decay::rational(&top, &self.poles())
    }

    /// The largest pole modulus of the linearised loop.
    #[must_use]
    pub fn spectral_radius(&self) -> f64 {
        self.poles()
            .iter()
            .map(|p| <f64 as Real>::sqrt(p.re * p.re + p.im * p.im))
            .fold(0.0, <f64 as Real>::max)
    }
}

impl<F: Real> Lerp for DiodeLadderCoefficients<F> {
    /// The integrator gain, the loop gain and the drive blended linearly; the saturation is the
    /// target's.
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            g: lerp_step(self.g, to.g, k, n),
            k: lerp_step(self.k, to.k, k, n),
            drive: lerp_step(self.drive, to.drive, k, n),
            saturation: to.saturation,
        }
    }

    /// The sum of the changes of the integrator gain, the loop gain and the drive.
    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.g, to.g)
            + step_distance(self.k, to.k)
            + step_distance(self.drive, to.drive)
    }
}

impl<F: Real> DiodeLadderCoefficients<F> {
    /// Whether the filter saturates, so that no ring-out of it is bounded here. The wire of
    /// [`IDENTITY`](Self::IDENTITY) does not.
    fn has_no_bound(&self) -> bool {
        self.saturation == DiodeSaturation::Tanh && self.g != F::ZERO
    }

    /// The bound of what the filter's linear regime gives from `state` with no input.
    fn zero_input(&self, state: &DiodeLadderState<F>) -> Decay {
        if self.radius() == 0.0 {
            return Decay::NONE;
        }
        let linear = Self {
            saturation: DiodeSaturation::Linear,
            ..*self
        };
        let mut state = *state;
        let y = [(); 4].map(|()| linear.tick(&mut state, F::ZERO).into());
        Decay::zero_input(&self.poles(), &y)
    }
}

impl<F: Real> Section for DiodeLadderCoefficients<F> {
    type Sample = F;
    type State = DiodeLadderState<F>;
    const IDENTITY: Self = Self::IDENTITY;

    #[inline]
    fn tick(&self, state: &mut Self::State, x: F) -> F {
        DiodeLadderCoefficients::tick(self, state, x)
    }

    fn is_finite(state: &Self::State) -> bool {
        state.0.iter().all(|w| w.is_finite())
    }

    /// [`Tail::Unbounded`] from a resonance of 1. Below it, with the saturators
    /// ([`DiodeSaturation::Tanh`]) [`Tail::Unknown`]: after a loud burst the `tanh` of each element
    /// slows the ring past the linear figure (by up to 18 % between 5 and 20 kHz at 48 kHz, and many
    /// times over at 23 kHz), and no range of cutoffs is proven free of it. A runner
    /// asks [`Filter::is_at_rest`](tutti_dsp_section::Filter::is_at_rest) in its place, which a
    /// ring reaches once the state is under [`negligible()`](tutti_dsp_section::negligible).
    ///
    /// Without them, how long the loop rings, to `floor` of the input's peak, summed over its whole
    /// response (see [`Decay`]).
    fn tail(&self, floor: Db) -> Tail {
        if self.k >= F::lit(SELF_OSCILLATION) {
            return Tail::Unbounded;
        }
        if self.has_no_bound() {
            return Tail::Unknown;
        }
        self.decay().tail(floor)
    }

    fn radius(&self) -> f64 {
        self.spectral_radius()
    }

    fn weight(&self, s: f64) -> f64 {
        if self.has_no_bound() {
            return f64::NAN;
        }
        self.decay().weight(s)
    }

    fn head(&self) -> f64 {
        if self.has_no_bound() {
            return 0.0;
        }
        self.decay().head()
    }

    fn state_weight(&self, state: &Self::State, s: f64) -> f64 {
        if self.has_no_bound() {
            return f64::NAN;
        }
        self.zero_input(state).weight(s)
    }

    fn state_tail(&self, state: &Self::State, level: f64) -> Tail {
        if self.has_no_bound() {
            return if self.radius() >= 1.0 {
                Tail::Unbounded
            } else {
                Tail::Unknown
            };
        }
        self.zero_input(state).peak_tail(level)
    }
}

#[cfg(test)]
mod tests;
