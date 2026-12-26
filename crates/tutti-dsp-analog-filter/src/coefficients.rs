use crate::range::clamp_drive;
use num_complex::Complex64;
use tutti_dsp_interpolation::{Lerp, lerp_step, step_distance};
use tutti_dsp_nonlinear::{NEWTON_CAP, newton};
use tutti_dsp_section::{Decay, DesignError, Section, prewarp, prewarp_clamped};
use tutti_units::{Db, Hz, Real, SampleRate, Tail};

use crate::{LadderControls, LadderSaturation, LadderType};

/// What a ladder remembers for one channel. The default is silence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LadderState<F>([F; 4]);

impl<F: Real> Default for LadderState<F> {
    fn default() -> Self {
        Self([F::ZERO; 4])
    }
}

impl<F: Real> LadderState<F> {
    /// Returns the four stored values, first stage first.
    #[must_use]
    pub fn get(&self) -> [F; 4] {
        self.0
    }
}

// The stage keeps the integrator pair and is not a transposed-form `FirstOrder`: the increment
// `G (a - s)` is exact for a small `G`, where the direct form rounds its pole `1 - 2 G` to the
// float's last place. An `f32` ladder at 5 Hz and 192 kHz at resonance 0 reads -1/4 at its cutoff to
// 2.5e-10 of a sine of 1e-3; four `FirstOrder` low-passes in `f32` read it to 1.3e-8.
// The loop: each stage is affine in its input, so `y4 = G^4 u + S` with
// `S = (1 - G) (G^3 s1 + G^2 s2 + G s3 + s4)`, and `u = x - k y4` solves to `(x - k S) / (1 + k G^4)`.
/// The numbers a Moog ladder runs on. Use it to run one ladder per voice.
///
/// Make it from [`LadderControls`] with [`new`](Self::new), keep a [`LadderState`] per voice and
/// call [`tick`](Self::tick). It is small and `Copy`.
///
/// A NaN or an infinity in the input stays in the state. Check [`Section::is_finite`] and start
/// that voice from a default state.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analog_filter::{LadderCoefficients, LadderControls, LadderSaturation};
/// use tutti_dsp_analog_filter::{LadderState, LadderType};
/// use tutti_units::{Drive, Hz, Resonance, SampleRate};
///
/// let controls = LadderControls {
///     ladder_type: LadderType::LP24,
///     cutoff: Hz::new(1_000.0),
///     resonance: Resonance::MIN,
///     drive: Drive::UNITY,
///     saturation: LadderSaturation::Linear,
/// };
/// let ladder = LadderCoefficients::<f64>::new(&controls, SampleRate::HZ_48000)?;
/// let mut voices = [LadderState::default(); 8];
/// let last = (0..2_000).map(|_| ladder.tick(&mut voices[0], 1.0)).last().unwrap();
/// // A constant passes a low-pass with no resonance.
/// assert!((last - 1.0).abs() < 1e-12);
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
///
/// # Blending
///
/// The fields are public, and a set built by hand still runs. A blend of two sets ([`Lerp`]) moves
/// `g1`, `k` and `drive` in a straight line. The tap and the saturation are those of the target, so
/// they change at once.
///
/// # Tail with saturation
///
/// The tail of [`Section::tail`] is proven for a quiet signal. For a loud one through a saturating
/// model it is **measured**: after loud bursts no output rang past it on the settings tried.
///
/// # Algorithm
///
/// Four trapezoidal one-pole stages (Zavalishin, section 3.6), each `y = s + G (a - s)`,
/// `s' = y + G (a - s)` with `G = g / (1 + g)` and `g = tan(pi fc / fs)`. The loop is closed with
/// no delay of a sample (section 3.9).
///
/// A quiet signal sees the analog ladder `1 / ((1 + s)^4 + k)`, so its poles reach the unit circle
/// exactly at `k = 4`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LadderCoefficients<F> {
    /// The stage gain `G = g / (1 + g)`, with `g = tan(pi * cutoff / rate)`.
    pub g1: F,
    /// The loop gain, `4 * resonance`.
    pub k: F,
    /// The multiplier of the input.
    pub drive: F,
    /// Which output is taken.
    pub ladder_type: LadderType,
    /// Where the filter saturates.
    pub saturation: LadderSaturation,
}

/// The stages from the first stage's input `a0` (before any saturator): the saturated stage inputs
/// `a`, the stage outputs `y` and the increments `v` (`y = s + v`, the stored value moving by `v`
/// more).
struct Chain<F> {
    a: [F; 4],
    y: [F; 4],
    v: [F; 4],
}

impl<F: Real> Chain<F> {
    /// The stages in the increment form `v = G (a - s)`, which keeps a small `G` exact where `G a +
    /// (1 - G) s` would round `1 - G`. `saturate` acts on each stage input.
    #[inline(always)]
    fn new(g1: F, s: &[F; 4], u: F, saturate: impl Fn(F) -> F) -> Self {
        let mut a = [saturate(u); 4];
        let mut y = [F::ZERO; 4];
        let mut v = [F::ZERO; 4];
        for n in 0..4 {
            v[n] = g1 * (a[n] - s[n]);
            y[n] = s[n] + v[n];
            if n < 3 {
                a[n + 1] = saturate(y[n]);
            }
        }
        Self { a, y, v }
    }

    /// Moves the stored values on and returns the tap `ladder_type`.
    #[inline(always)]
    fn finish(self, s: &mut [F; 4], ladder_type: LadderType) -> F {
        for ((s, y), v) in s.iter_mut().zip(self.y).zip(self.v) {
            *s = y + v;
        }
        crate::rest::snap(s);
        let [a0, ..] = self.a;
        let [y1, y2, y3, y4] = self.y;
        match ladder_type {
            LadderType::LP12 => y2,
            LadderType::LP24 => y4,
            LadderType::HP12 => a0 - y1 - y1 + y2,
            LadderType::HP24 => a0 - y1 * F::lit(4.0) + y2 * F::lit(6.0) - y3 * F::lit(4.0) + y4,
        }
    }
}

impl<F: Real> LadderCoefficients<F> {
    /// The set that passes its input unchanged.
    pub const IDENTITY: Self = Self {
        g1: F::ZERO,
        k: F::ZERO,
        drive: F::ONE,
        ladder_type: LadderType::HP24,
        saturation: LadderSaturation::Linear,
    };

    /// Designs the ladder of `controls` at `rate`.
    ///
    /// The drive is moved into range, as by [`clamp_drive`].
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Cutoff`] unless the cutoff is above 0 Hz and below half the sample
    /// rate.
    ///
    /// See [`LadderCoefficients`] for an example.
    pub fn new(controls: &LadderControls, rate: SampleRate) -> Result<Self, DesignError> {
        Ok(Self::from_prewarped(
            prewarp(controls.cutoff, rate)?,
            controls,
        ))
    }

    /// As [`new`](Self::new), but never fails: the cutoff is moved into
    /// [`cutoff_range`](tutti_dsp_section::cutoff_range).
    ///
    /// A NaN cutoff gives the lower end.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_analog_filter::{LadderCoefficients, LadderControls, LadderSaturation, LadderType};
    /// use tutti_units::{Drive, Hz, Resonance, SampleRate};
    ///
    /// let controls = LadderControls {
    ///     ladder_type: LadderType::LP24,
    ///     cutoff: Hz::new(1e9),
    ///     resonance: Resonance::MIN,
    ///     drive: Drive::UNITY,
    ///     saturation: LadderSaturation::Linear,
    /// };
    /// let rate = SampleRate::HZ_48000;
    /// assert!(LadderCoefficients::<f64>::new(&controls, rate).is_err());
    /// let top = LadderCoefficients::<f64>::new_clamped(&controls, rate);
    /// assert!(top.g1 > 0.99);
    /// ```
    #[must_use]
    pub fn new_clamped(controls: &LadderControls, rate: SampleRate) -> Self {
        Self::from_prewarped(prewarp_clamped(controls.cutoff, rate), controls)
    }

    /// The set of `controls` at the prewarped gain `g`.
    fn from_prewarped(g: f64, controls: &LadderControls) -> Self {
        Self {
            g1: F::from_design(g / (1.0 + g)),
            k: F::from_design(4.0 * controls.resonance.get()),
            drive: F::from_unit(clamp_drive(controls.drive)),
            ladder_type: controls.ladder_type,
            saturation: controls.saturation,
        }
    }

    /// Filters one sample with the saturation this set names. The drive is applied first.
    ///
    /// See [`LadderCoefficients`] for an example.
    #[inline]
    pub fn tick(&self, state: &mut LadderState<F>, x: F) -> F {
        match self.saturation {
            LadderSaturation::Linear => self.tick_linear(state, x),
            LadderSaturation::Input => self.tick_input(state, x),
            LadderSaturation::PerStage => self.tick_per_stage(state, x),
        }
    }

    /// The loop solved with no saturator, in closed form: `u = (x - k S) / (1 + k G^4)`.
    #[inline(always)]
    fn linear_loop(&self, s: &[F; 4], x: F) -> F {
        let g1 = self.g1;
        let g2 = g1 * g1;
        let one = F::ONE;
        let tail = (one - g1) * (g1 * (g1 * (g1 * s[0] + s[1]) + s[2]) + s[3]);
        (x - self.k * tail) / (one + self.k * g2 * g2)
    }

    /// As [`tick`](Self::tick) with [`LadderSaturation::Linear`], whatever the set says.
    ///
    /// # Examples
    ///
    /// Choosing the model at the call:
    ///
    /// ```
    /// use tutti_dsp_analog_filter::{LadderCoefficients, LadderState};
    ///
    /// let wire = LadderCoefficients::<f64>::IDENTITY;
    /// let mut state = LadderState::default();
    /// assert_eq!(wire.tick_linear(&mut state, 0.5), 0.5);
    /// assert_eq!(wire.tick_input(&mut state, 8.0), 8.0f64.tanh());
    /// assert!(wire.tick_per_stage(&mut state, 8.0) < 1.0);
    /// ```
    #[inline]
    pub fn tick_linear(&self, state: &mut LadderState<F>, x: F) -> F {
        let u = self.linear_loop(&state.0, x * self.drive);
        Chain::new(self.g1, &state.0, u, |a| a).finish(&mut state.0, self.ladder_type)
    }

    /// As [`tick`](Self::tick) with [`LadderSaturation::Input`], whatever the set says.
    ///
    /// See [`tick_linear`](Self::tick_linear) for an example.
    #[inline]
    pub fn tick_input(&self, state: &mut LadderState<F>, x: F) -> F {
        let u = self.linear_loop(&state.0, x * self.drive).tanh();
        Chain::new(self.g1, &state.0, u, |a| a).finish(&mut state.0, self.ladder_type)
    }

    // The stage outputs are explicit in the loop variable `u`, and the loop closes on
    // `F(u) = u - x + k y4(u) = 0` with `F'(u) = 1 + k G^4 prod (1 - a_i^2) >= 1` (Zavalishin, section
    // 6.4), so `F` has one root. No tolerance test: the cost per frame is fixed.
    /// As [`tick`](Self::tick) with [`LadderSaturation::PerStage`], whatever the set says.
    ///
    /// The cost per sample is fixed, and the output depends only on the inputs.
    ///
    /// See [`tick_linear`](Self::tick_linear) for an example.
    #[inline]
    pub fn tick_per_stage(&self, state: &mut LadderState<F>, x: F) -> F {
        let x = x * self.drive;
        let u = self.per_stage_loop(&state.0, x);
        Chain::new(self.g1, &state.0, u, F::tanh).finish(&mut state.0, self.ladder_type)
    }

    /// The loop variable of a [`PerStage`](LadderSaturation::PerStage) frame: [`NEWTON_CAP`] Newton
    /// steps on `F(u)` from the closed-form solution of the linear loop.
    #[inline(always)]
    fn per_stage_loop(&self, s: &[F; 4], x: F) -> F {
        let (g1, k) = (self.g1, self.k);
        let g2 = g1 * g1;
        let g4 = g2 * g2;
        let residual = |u: F| {
            let chain = Chain::new(g1, s, u, F::tanh);
            let mut gain = g4;
            for a in chain.a {
                gain *= F::ONE - a * a;
            }
            (u - x + k * chain.y[3], F::ONE + k * gain)
        };
        newton::<F, NEWTON_CAP>(residual, self.linear_loop(s, x))
    }

    /// The stage `L` at `z^-1 = zi`: the trapezoidal stage `G (1 + z^-1) / (1 - (1 - 2
    /// G) z^-1)`.
    fn stage(&self, zi: Complex64) -> Complex64 {
        let g1: f64 = self.g1.into();
        g1 * (1.0 + zi) / (1.0 - (1.0 - 2.0 * g1) * zi)
    }

    /// Returns the gain and phase at `frequency`, as a complex number.
    ///
    /// It is exact for [`LadderSaturation::Linear`], and holds for quiet signals in the other
    /// models.
    ///
    /// # Examples
    ///
    /// The 24 dB low-pass is a quarter of the level (12 dB down) at its cutoff:
    ///
    /// ```
    /// use tutti_dsp_analog_filter::{LadderCoefficients, LadderControls, LadderSaturation, LadderType};
    /// use tutti_units::{Drive, Hz, Resonance, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// let controls = LadderControls {
    ///     ladder_type: LadderType::LP24,
    ///     cutoff: Hz::new(1_000.0),
    ///     resonance: Resonance::MIN,
    ///     drive: Drive::UNITY,
    ///     saturation: LadderSaturation::Linear,
    /// };
    /// let ladder = LadderCoefficients::<f64>::new(&controls, rate)?;
    /// let h = ladder.response(Hz::new(1_000.0), rate);
    /// assert!((h.re + 0.25).abs() < 1e-12 && h.im.abs() < 1e-12);
    /// # Ok::<(), tutti_dsp_section::DesignError>(())
    /// ```
    #[must_use]
    pub fn response(&self, frequency: Hz, rate: SampleRate) -> Complex64 {
        let w = frequency.to_radians_per_frame(rate).get();
        let l = self.stage(Complex64::new(
            <f64 as Real>::cos(w),
            -<f64 as Real>::sin(w),
        ));
        let l2 = l * l;
        let k: f64 = self.k.into();
        let u = Complex64::from(self.drive.into()) / (1.0 + k * l2 * l2);
        let h = 1.0 - l;
        u * match self.ladder_type {
            LadderType::LP12 => l2,
            LadderType::LP24 => l2 * l2,
            LadderType::HP12 => h * h,
            LadderType::HP24 => (h * h) * (h * h),
        }
    }

    /// Returns the four poles of the quiet-signal filter. They reach the unit circle at `k = 4`.
    #[must_use]
    pub fn poles(&self) -> [Complex64; 4] {
        let g1: f64 = self.g1.into();
        let k: f64 = self.k.into();
        let m = <f64 as Real>::sqrt(<f64 as Real>::sqrt(k.max(0.0)));
        let c = m * core::f64::consts::FRAC_1_SQRT_2;
        let map = |re: f64, im: f64| {
            let s = Complex64::new(-1.0 + re, im);
            (1.0 - g1 + g1 * s) / (1.0 - g1 - g1 * s)
        };
        [map(c, c), map(-c, c), map(-c, -c), map(c, -c)]
    }

    /// Returns a bound on how the response to a click dies away, for a quiet signal: see [`Decay`].
    #[must_use]
    pub fn decay(&self) -> Decay {
        use crate::decay::{multiply, power, scale};
        let (g, k, drive): (f64, f64, f64) = (self.g1.into(), self.k.into(), self.drive.into());
        if g == 0.0 {
            // The wire of `IDENTITY`.
            return Decay::first_order(1.0, 0.0, 0.0);
        }
        let stage = [1.0, -(1.0 - 2.0 * g)];
        let rise = [1.0, 1.0];
        let fall = [1.0, -1.0];
        let p2 = power(&stage, 2);
        let numerator = match self.ladder_type {
            LadderType::LP24 => scale(&power(&rise, 4), g * g * g * g),
            LadderType::LP12 => scale(&multiply(&power(&rise, 2), &p2[..3]), g * g),
            LadderType::HP12 => scale(&multiply(&power(&fall, 2), &p2[..3]), (1.0 - g) * (1.0 - g)),
            LadderType::HP24 => scale(&power(&fall, 4), {
                let h = (1.0 - g) * (1.0 - g);
                h * h
            }),
        };
        let top = scale(&numerator, drive / (1.0 + k * g * g * g * g));
        // With no feedback the loop is open: the response is the tap of the stage `L` to a power, and the
        // stage is one first-order section (`1 - L` is its high-pass), whose cancellations a sum over
        // the four equal poles would lose.
        if k == 0.0 {
            let pole = 1.0 - 2.0 * g;
            let (stage, count) = match self.ladder_type {
                LadderType::LP12 => (Decay::first_order(g, g, -pole), 2),
                LadderType::LP24 => (Decay::first_order(g, g, -pole), 4),
                LadderType::HP12 => (Decay::first_order(1.0 - g, -(1.0 - g), -pole), 2),
                LadderType::HP24 => (Decay::first_order(1.0 - g, -(1.0 - g), -pole), 4),
            };
            return stage.power(count).scaled(drive);
        }
        Decay::rational(&top, &self.poles())
    }

    /// Returns the largest pole magnitude. The filter is stable below 1.
    #[must_use]
    pub fn spectral_radius(&self) -> f64 {
        self.poles()
            .iter()
            .map(|p| <f64 as Real>::sqrt(p.re * p.re + p.im * p.im))
            .fold(0.0, <f64 as Real>::max)
    }
}

/// Blends the three numbers; the tap and saturation are the target's.
impl<F: Real> Lerp for LadderCoefficients<F> {
    /// Blends the three numbers; the tap and saturation are the target's.
    #[inline]
    fn lerp(&self, to: &Self, k: u32, n: u32) -> Self {
        Self {
            g1: lerp_step(self.g1, to.g1, k, n),
            k: lerp_step(self.k, to.k, k, n),
            drive: lerp_step(self.drive, to.drive, k, n),
            ladder_type: to.ladder_type,
            saturation: to.saturation,
        }
    }

    /// The sum of the changes of the three numbers.
    #[inline]
    fn distance(&self, to: &Self) -> f64 {
        step_distance(self.g1, to.g1)
            + step_distance(self.k, to.k)
            + step_distance(self.drive, to.drive)
    }
}

impl<F: Real> LadderCoefficients<F> {
    /// The bound of what the filter's linear regime gives from `state` with no input.
    fn zero_input(&self, state: &LadderState<F>) -> Decay {
        if self.radius() == 0.0 {
            return Decay::NONE;
        }
        let linear = Self {
            saturation: LadderSaturation::Linear,
            ..*self
        };
        let mut state = *state;
        let y = [(); 4].map(|()| linear.tick(&mut state, F::ZERO).into());
        Decay::zero_input(&self.poles(), &y)
    }
}

impl<F: Real> Section for LadderCoefficients<F> {
    type Sample = F;
    type State = LadderState<F>;
    const IDENTITY: Self = Self::IDENTITY;

    #[inline]
    fn tick(&self, state: &mut Self::State, x: F) -> F {
        LadderCoefficients::tick(self, state, x)
    }

    fn is_finite(state: &Self::State) -> bool {
        state.0.iter().all(|w| w.is_finite())
    }

    // The four taps of both models. The measurement behind the saturating figure, in `f64` at 48 kHz: square waves at the cutoff and
    // an eighth of it, noise and a step, each 40 periods of the cutoff (2 000 to 100 000 frames). At 50,
    // 100, 500, 1 000, 5 000, 10 000, 15 000, 20 000 and 23 000 Hz: resonances 0, 0.25, 0.5, 0.75, 0.9
    // and 0.99, drives 1, 4, 10 and 1000, peaks 0.1, 0.5, 1, 1.5, 2, 3, 5, 10, 100 and 1000, floors -40,
    // -60 and -120 dB. At 20 and 30 Hz: resonances 0, 0.25 and 0.99, drives 1, 4 and 1000, peaks 0.1, 1,
    // 5 and 1000, floors -40 and -120 dB.
    /// How long the ladder rings for a quiet signal; see
    /// [tail with saturation](LadderCoefficients#tail-with-saturation).
    ///
    /// [`Tail::Unbounded`] from a resonance of 1.
    fn tail(&self, floor: Db) -> Tail {
        // The poles are on the unit circle exactly at `k = 4`; their computed modulus is one ulp
        // either side of 1 there.
        if self.k >= F::lit(4.0) {
            return Tail::Unbounded;
        }
        self.decay().tail(floor)
    }

    fn radius(&self) -> f64 {
        self.spectral_radius()
    }

    fn weight(&self, s: f64) -> f64 {
        self.decay().weight(s)
    }

    fn head(&self) -> f64 {
        self.decay().head()
    }

    fn state_weight(&self, state: &Self::State, s: f64) -> f64 {
        self.zero_input(state).weight(s)
    }

    fn state_tail(&self, state: &Self::State, level: f64) -> Tail {
        self.zero_input(state).peak_tail(level)
    }
}

#[cfg(test)]
mod tests;
