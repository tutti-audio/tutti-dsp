use alloc::boxed::Box;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Ramp, Steps};
use tutti_units::{Db, Latency, Normalized, Real, Samples, Tail, Unit};

use crate::newton_warm;

/// The saturation magnetization `M_s` of the set, amperes per metre.
const SATURATION_MAGNETIZATION: f64 = 1.6e6;
/// The field scale `a` of the set, amperes per metre: a sample of 1 at 0 dB is this field.
const FIELD_SCALE: f64 = 1_100.0;
/// The pinning `k` of the set, amperes per metre.
const PINNING: f64 = 400.0;
/// The mean-field coupling `alpha` of the set.
const COUPLING: f64 = 1.6e-3;
/// `alpha' = alpha M_s / a`.
const ALPHA: f64 = COUPLING * SATURATION_MAGNETIZATION / FIELD_SCALE;
/// `kappa = k / a` of the set: the coercivity position 0.5.
const KAPPA_REF: f64 = PINNING / FIELD_SCALE;
/// The factor `kappa` moves over each half of the coercivity scale.
const KAPPA_SPAN: f64 = 16.0;

/// The Newton steps of every substep. The seed is the Euler predictor, within 0.09 of the root
/// at a `STEP` of 0.25 (the largest measured over the range of the controls); a step takes
/// the error `e` to about `(K / 2) e^2`, and four steps from there leave a residual of `4e-12`
/// at the worst corner (the default material), under the test's `1e-10`. Three leave `2e-6`.
pub(crate) const HYSTERESIS_CAP: usize = 4;

/// The widest move of `h` one Newton solve covers.
pub(crate) const STEP: f64 = 0.25;
/// The most substeps a sample takes: the move of an input of magnitude 2 at the highest
/// drive (`+18 dB`, `h` of 7.9) is 31.6, and 128 of `STEP` cover 32. A larger move takes 128
/// wider substeps.
pub(crate) const MAX_SUBSTEPS: usize = 128;

/// Below this `|x|` the Langevin function and its derivatives come from their series.
pub(crate) const SERIES_BELOW: f64 = 0.25;

/// The series coefficients `c_n` of `L(x) = sum c_n x^(2n - 1)`: `2^(2n) B_(2n) / (2n)!`.
const LANGEVIN_SERIES: [f64; 8] = [
    1.0 / 3.0,
    -1.0 / 45.0,
    2.0 / 945.0,
    -1.0 / 4725.0,
    2.0 / 93_555.0,
    -1_382.0 / 638_512_875.0,
    4.0 / 18_243_225.0,
    -3_617.0 / 162_820_783_125.0,
];

/// The field into a [`Hysteresis`] in decibels over one `a` (the model's field scale) per
/// unit of signal: from [`MIN`](Self::MIN) (-24 dB) to [`MAX`](Self::MAX) (+18 dB), the
/// range the solver's residual is stated over.
///
/// [`new`](Self::new) refuses a value outside it, and NaN, and never clamps.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "a drive from -24 dB to +18 dB",
    valid = |raw| raw.get() >= -24.0 && raw.get() <= 18.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct HysteresisDrive(Db);

impl HysteresisDrive {
    /// The lowest drive: -24 dB, a field of 0.063 `a` at full scale, where the loop is thin.
    pub const MIN: Self = Self(Db::new(-24.0));
    /// The highest drive: +18 dB, a field of 7.9 `a` at full scale, deep in saturation.
    pub const MAX: Self = Self(Db::new(18.0));
    /// +12 dB, a field of 4 `a`: the [`HysteresisControls::DEFAULT`] drive.
    pub const DEFAULT: Self = Self(Db::new(12.0));

    /// `raw` limited to `MIN..=MAX`, and [`DEFAULT`](Self::DEFAULT) for a NaN. Use it for a control
    /// that changes every frame, where there is nobody to return an error to; use
    /// [`new`](Self::new) to validate a setting, which returns `None` instead of changing the value.
    #[must_use]
    pub fn clamped(raw: Db) -> Self {
        let db = raw.get();
        if db.is_nan() {
            return Self::DEFAULT;
        }
        Self(Db::new(db.clamp(Self::MIN.0.get(), Self::MAX.0.get())))
    }
}

/// The material of a [`Hysteresis`]: the two numbers that set its loop, fixed when it is built.
///
/// [`Default`] is the steel of the [`Hysteresis`] figures: a saturation of 0.2 and a coercivity of
/// 0.5.
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::HysteresisMaterial;
/// use tutti_units::Normalized;
///
/// // A wider loop than the default steel: a quarter of the way up the coercivity scale.
/// let hard = HysteresisMaterial { coercivity: Normalized::new(0.75).unwrap(), ..Default::default() };
/// assert_ne!(hard, HysteresisMaterial::default());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HysteresisMaterial {
    /// The share of the magnetization that is reversible, from 0 (the widest loop the pinning
    /// allows) to 1 (no loop: a memoryless saturating curve).
    pub saturation: Normalized,
    /// The loop's width: 0.5 is the default steel (pinning `k` of 400 A/m), and each half of the
    /// scale changes the pinning by a factor of 16 (0 is 16 times softer, 1 is 16 times harder).
    pub coercivity: Normalized,
}

impl Default for HysteresisMaterial {
    fn default() -> Self {
        Self {
            saturation: Normalized::new(0.2).expect("0.2 is in 0 to 1"),
            coercivity: Normalized::new(0.5).expect("0.5 is in 0 to 1"),
        }
    }
}

/// The live controls of a [`Hysteresis`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HysteresisControls {
    /// The field into the material; in range by its type.
    pub drive: HysteresisDrive,
}

impl HysteresisControls {
    /// +12 dB.
    pub const DEFAULT: Self = Self {
        drive: HysteresisDrive::DEFAULT,
    };
}

impl Default for HysteresisControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The Langevin function `L(x) = coth x - 1 / x` with its first and second derivatives, from
/// the series below `SERIES_BELOW` and from the closed forms above.
#[inline]
#[must_use]
pub(crate) fn langevin<F: Real>(x: F) -> (F, F, F) {
    if x.abs() < F::from_design(SERIES_BELOW) {
        langevin_series(x)
    } else {
        langevin_closed(x)
    }
}

/// `L`, `L'` and `L''` from the series `sum c_n x^(2n - 1)`, by Horner's rule in `x^2`.
#[inline]
#[must_use]
pub(crate) fn langevin_series<F: Real>(x: F) -> (F, F, F) {
    let t = x * x;
    let (mut l, mut l1, mut l2) = (F::ZERO, F::ZERO, F::ZERO);
    for j in (0..LANGEVIN_SERIES.len()).rev() {
        let c = F::from_design(LANGEVIN_SERIES[j]);
        let odd = F::from_design((2 * j + 1) as f64);
        l = l * t + c;
        l1 = l1 * t + c * odd;
        if j >= 1 {
            l2 = l2 * t + c * odd * F::from_design((2 * j) as f64);
        }
    }
    (x * l, l1, x * l2)
}

/// `L`, `L'` and `L''` from the closed forms, with `e = exp(-2 |x|)` so nothing overflows:
/// `coth = (1 + e) / (1 - e)`, `1 / sinh^2 = 4 e / (1 - e)^2` and
/// `L'' = 2 (coth / sinh^2 - 1 / x^3)`.
#[inline]
#[must_use]
pub(crate) fn langevin_closed<F: Real>(x: F) -> (F, F, F) {
    let a = x.abs();
    let e = (F::lit(-2.0) * a).exp();
    let inv = F::ONE / (F::ONE - e);
    let coth = (F::ONE + e) * inv;
    let csch2 = F::lit(4.0) * e * inv * inv;
    let inv_a = F::ONE / a;
    let l = coth - inv_a;
    let l1 = inv_a * inv_a - csch2;
    let l2 = F::lit(2.0) * (coth * csch2 - inv_a * inv_a * inv_a);
    (x.signum() * l, l1, x.signum() * l2)
}

/// The model's three numbers in the float `F`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Model<F: Real> {
    alpha: F,
    inv_kappa: F,
    c: F,
    one_minus_c: F,
}

impl<F: Real> Model<F> {
    /// The model at saturation `c` and coercivity position `w` (see [`Hysteresis`]).
    pub(crate) fn new(saturation: Normalized, coercivity: Normalized) -> Self {
        let c = saturation.get();
        let kappa = KAPPA_REF * <f64 as Real>::powf(KAPPA_SPAN, 2.0 * coercivity.get() - 1.0);
        Self::from_parts(ALPHA, kappa, c)
    }

    pub(crate) fn from_parts(alpha: f64, kappa: f64, c: f64) -> Self {
        Self {
            alpha: F::from_design(alpha),
            inv_kappa: F::from_design(1.0 / kappa),
            c: F::from_design(c),
            one_minus_c: F::from_design(1.0 - c),
        }
    }

    /// `dm/dh` and `d(dm/dh)/dm` at the field `h`, magnetization `m` and direction `delta`
    /// (`+-1`).
    #[inline]
    pub(crate) fn slope(&self, h: F, m: F, delta: F) -> (F, F) {
        let (l, l1, l2) = langevin(h + self.alpha * m);
        let pull = delta * (l - m);
        let active = pull > F::ZERO;
        let irreversible = if active {
            pull * self.inv_kappa
        } else {
            F::ZERO
        };
        let chi = self.one_minus_c * irreversible + self.c * l1;
        let den = F::ONE - self.alpha * chi;
        let dpull = if active {
            self.one_minus_c * delta * (self.alpha * l1 - F::ONE) * self.inv_kappa
        } else {
            F::ZERO
        };
        let dchi = dpull + self.c * self.alpha * l2;
        (chi / den, dchi / (den * den))
    }

    /// The trapezoidal step of `m` from `(h_p, m_p)` to the field `h`, the root of the
    /// `f` of [`Hysteresis`] after `HYSTERESIS_CAP` Newton steps.
    #[inline]
    pub(crate) fn step(&self, h_p: F, m_p: F, h: F) -> F {
        self.step_capped::<HYSTERESIS_CAP>(h_p, m_p, h)
    }

    #[inline]
    pub(crate) fn step_capped<const CAP: usize>(&self, h_p: F, m_p: F, h: F) -> F {
        let dh = h - h_p;
        let delta = dh.signum();
        let (s_p, _) = self.slope(h_p, m_p, delta);
        let half = F::lit(0.5) * dh;
        newton_warm::<F, CAP>(
            |m| {
                let (s, ds) = self.slope(h, m, delta);
                (m - m_p - half * (s_p + s), F::ONE - half * ds)
            },
            m_p + dh * s_p,
            m_p,
        )
    }

    /// The magnetization after the move from `(h_p, m_p)` to `h`, in at most
    /// `MAX_SUBSTEPS` substeps of at most `STEP`.
    #[inline]
    fn advance(&self, h_p: F, m_p: F, h: F) -> F {
        let dh = h - h_p;
        let wanted = <f64 as Real>::ceil(Into::<f64>::into(dh.abs()) / STEP) as usize;
        let n = wanted.clamp(1, MAX_SUBSTEPS);
        let (mut at, mut m) = (h_p, m_p);
        for k in 1..=n {
            let next = if k == n {
                h
            } else {
                h_p + dh * F::from_design(k as f64 / n as f64)
            };
            // `|m| < 1` on every solution of the model. A root outside it comes from a slope past
            // its pole (see the type's documentation); the limit keeps it at the saturation.
            m = self.step(at, m, next).clamp(-F::ONE, F::ONE);
            at = next;
        }
        m
    }
}

/// The frames a gain holds for: a control grid counted from `new` over the frames processed and
/// advanced, so the render does not depend on where blocks fall.
const CHUNK: usize = 16;

/// A model of magnetic hysteresis (the Jiles-Atherton model) of any width in the float `F`: the
/// output depends on the path the input has taken, not on its present value alone.
///
/// Every channel is a piece of magnetic material driven by the signal as its field, the output its
/// magnetization in units of the saturation (`-1..1`). The figures of the material are typical of
/// the Jiles-Atherton literature for a steel, not the 1986 paper's table, so do not expect its
/// published loops. A [`HysteresisMaterial`] sets the loop's shape and the saturation share:
/// `saturation` is the share of the magnetization that is reversible, from 0 (the widest loop the
/// pinning allows) to 1 (no loop), and `coercivity` is the loop's width, 0.5 being the default steel.
///
/// **The soft materials are not solved right.** The slope the model integrates has a pole (see
/// "The dimensionless form"), and a step that crosses it moves the magnetization against the
/// field. This was measured with a coercivity under the default 0.5 (unless nearly all of the
/// magnetization is reversible) and with a saturation of 0 at the default coercivity, on ordinary
/// signals. The magnetization is limited to `-1..=1` after every solve, so the output stays at most
/// at the saturation there, but it does not follow the material's loop.
///
/// The material keeps its remanence: when the input stops at 0 the output holds the
/// magnetization it was left at, a constant that never decays, so the tail is unbounded (a graph
/// blocks it with a DC blocker where it is unwanted). The nonlinearity creates harmonics that an
/// oversampled stage ([`Oversampler`](tutti_dsp_fir::Oversampler)) filters out. The drive is a
/// [`Ramp`] the stage owns: [`retarget`](Self::retarget) aims it at a new value, which it reaches
/// in the `steps` the stage was built with, in a line that does not depend on how the stream is
/// cut into blocks.
///
/// A channel whose state holds a NaN or an infinity after a block is reset after that block (the
/// material demagnetized): the block that wrote it is passed on and the next one starts from rest.
///
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process) allocates nothing.
///
/// **Cost.** The work of a sample depends on the input: a move of the field up to 0.25 `a` is one
/// solve of five slope evaluations (an Euler predictor and four Newton steps), and a larger move is
/// split into equal substeps, at most 128, so a sample costs at most 128 of those solves, 640 slope
/// evaluations. A sine that moves the field 0.1 `a` a sample takes one solve; uniform noise at the
/// default drive takes a few (about 6 times a sine's time, measured); and a signal that jumps full
/// scale back and forth at the highest drive takes the whole 128 (about 70 times a sine's). Budget
/// the real-time cost for the worst case, not for a sine.
///
/// # The model
///
/// A ferromagnet's magnetization `M` follows the applied field `H` along a loop that depends
/// on where it has been (Jiles and Atherton 1986, "Theory of ferromagnetic hysteresis"). The
/// effective field is `H_e = H + alpha M`, the field without loss is Langevin's
/// `M_an = M_s L(H_e / a)` with `L(x) = coth x - 1 / x`, and `M` is pulled toward `M_an` by
/// pinning of strength `k`, `c` of the pull being reversible. The slope integrated here is the
/// effective-field form with the total magnetization in the irreversible term (in place of
/// the irreversible part alone), which keeps the denominator away from the pole of the
/// textbook irreversible slope; the trapezoidal discretization follows Holters and Zoelzer
/// (2016, "Circuit simulation with inductors and transformers based on the Jiles-Atherton
/// model of magnetization"), not their exact slope:
///
/// ```text
/// dM/dH_e = (1 - c) max(0, delta (M_an - M)) / k + c dM_an/dH_e,    dM/dH = (dM/dH_e) / (1 - alpha dM/dH_e)
/// ```
///
/// with `delta = sign(dH)`. The `max(0, ..)` is the model's `delta_M`: magnetization never
/// moves away from the curve it is pulled toward.
///
/// # The dimensionless form
///
/// With `h = H / a`, `m = M / M_s`, `kappa = k / a` and `alpha' = alpha M_s / a` the model is
/// `x_e = h + alpha' m`, `m_an = L(x_e)`,
///
/// ```text
/// chi = (1 - c) max(0, delta (L(x_e) - m)) / kappa + c L'(x_e),     dm/dh = chi / (1 - alpha' chi)
/// ```
///
/// so the model is three numbers, `alpha'`, `kappa` and `c`; `M_s` is the unit of the output
/// (`m` reaches 1 at saturation) and `a` the unit of the input. The physical set is the one
/// of the Jiles-Atherton literature for a steel (`M_s` 1.6e6 A/m, `a` 1100 A/m, `k` 400 A/m,
/// `alpha` 1.6e-3, `c` 0.2); the figures are constants of the implementation. The set is not
/// checked against the 1986 paper's tables: tests compare the discretization with this
/// equation, not the set's published loop.
///
/// The user's controls map onto the set as follows. The signal is the field in units of
/// `a`: `h = amplitude(drive) x`, so a sample of 1 at 0 dB drive is `H = a`. Saturation is
/// `c` itself, the share of the magnetization that is reversible: 0 is the widest loop the
/// pinning allows and 1 a memoryless saturating curve. The coercivity position `w` in
/// `0..=1` sets `kappa = kappa_ref 16^(2 w - 1)`: `w = 0.5` is the set's `k = 400 A/m`, and
/// each half of the scale is a factor of 16. `alpha'` stays the set's (2.327): `alpha' / 3 < 1`,
/// so the material has no spontaneous magnetization. The denominator `1 - alpha' chi` of the slope
/// reaches 0 where the pull `delta (L(x_e) - m)` passes `kappa (1 / alpha' - c L'(x_e)) / (1 - c)`,
/// a pole the solve does not treat.
///
/// # The discretization
///
/// The model is rate independent: the loop depends on the path of `h`, not on how fast it is
/// walked. One step takes `h` from `h_p` to `h` and `m` from `m_p` to the root of
///
/// ```text
/// f(m) = m - m_p - (dh / 2) (S(h_p, m_p) + S(h, m)) = 0,        S = dm/dh at delta = sign(dh)
/// ```
///
/// (the trapezoidal rule), solved by `HYSTERESIS_CAP` Newton steps from the better of the
/// explicit Euler step `m_p + dh S(h_p, m_p)` and `m_p`. No closed form exists for the root,
/// so the seed is the predictor, whose distance from the root is `e_0 <= (dh^2 / 2) |m''|`.
/// A step covers at most `STEP` in `h`: a larger move is split into equal substeps (at most
/// `MAX_SUBSTEPS`, the most a sample of magnitude 2 at the highest drive makes), so the
/// Newton recurrence `e' <= (K / 2) e^2`, `K = sup|f''| / inf|f'|`, starts from a seed within
/// `STEP^2 / 2 * |m''|` for every input in range. `f' = 1 - (dh / 2) S_m >= 1` where the pull
/// is active, and `S_m` is small where it is not. `f''` is not bounded in closed form to a
/// useful figure (the slope's denominator and the pull's corner both enter it), so the cap is
/// the measured one: see `HYSTERESIS_CAP`.
///
/// The Langevin function and its derivatives below `SERIES_BELOW` are evaluated from the
/// series `x / 3 - x^3 / 45 + 2 x^5 / 945 - ..` (eight terms, truncation under `1e-19` at the
/// threshold): the closed forms lose `eps / x`, `eps / x^2` and `eps / x^3` there to
/// cancellation between terms of size `1 / x^n`.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_nonlinear::{Hysteresis, HysteresisMaterial};
/// use tutti_units::Samples;
///
/// let mut material =
///     Hysteresis::<f64>::new(ChannelCount::MONO, HysteresisMaterial::default(), Samples::new(240));
/// // A field that rises from 0 to 1 and falls back to 0, then stays at 0.
/// let input: Vec<f64> = (0..464)
///     .map(|n| match n {
///         0..200 => f64::from(n) / 200.0,
///         200..400 => f64::from(400 - n) / 200.0,
///         _ => 0.0,
///     })
///     .collect();
/// let mut output = vec![0.0f64; input.len()];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// material.process(&mut block).unwrap();
/// // With the field gone the material holds the magnetization it was left at, which is not 0
/// // (the output followed the way up, not the way down), and it does not decay.
/// assert!(output[400] > 0.1);
/// assert_eq!(output[400], output[463]);
/// ```
#[derive(Clone, Debug)]
pub struct Hysteresis<F: Float> {
    model: Model<F>,
    /// The field's gain.
    drive: Ramp<F>,
    steps: Samples,
    /// The gain kept for the frames of the current chunk.
    gain: F,
    /// The frames into the current chunk, `0..CHUNK`.
    into: usize,
    /// Each channel's last field and magnetization.
    state: Box<[(F, F)]>,
}

impl<F: Float> Hysteresis<F> {
    /// A stage of `width` channels of `material`, at [`HysteresisControls::DEFAULT`]. A new drive
    /// reached by [`retarget`](Self::retarget) takes `steps` frames to arrive. Allocates. Do not
    /// call it from the audio thread.
    #[must_use]
    pub fn new(width: ChannelCount, material: HysteresisMaterial, steps: Samples) -> Self {
        let drive = F::from_design(HysteresisControls::DEFAULT.drive.get().to_amplitude().get());
        Self {
            model: Model::new(material.saturation, material.coercivity),
            drive: Ramp::new(drive).with_steps(steps),
            steps,
            gain: drive,
            into: 0,
            state: (0..width.count()).map(|_| (F::ZERO, F::ZERO)).collect(),
        }
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.state.len())
    }

    /// Aims the drive at `controls`: it moves in a line from where it is over the stage's
    /// `steps`. A drive that is already the target leaves the ramp as it is. Allocates nothing.
    pub fn retarget(&mut self, controls: &HysteresisControls) {
        let drive = F::from_design(controls.drive.get().to_amplitude().get());
        self.drive.retarget_by(drive, Steps::Fixed(self.steps));
    }

    /// Sets the drive to its target at once, without ramping.
    pub fn jump_to_target(&mut self) {
        self.drive.jump_to_target();
        self.gain = self.drive.now();
    }

    /// Back to rest: demagnetized. The signal state alone is cleared: the drive keeps its ramp,
    /// and the position in the chunk of 16 frames and the chunk's gain keep their values.
    pub fn reset(&mut self) {
        self.state.fill((F::ZERO, F::ZERO));
    }

    /// Moves the ramp of the drive and the position in the chunk of 16 frames on as `frames` frames of
    /// processing would, in a time that does not depend on `frames`, without touching the material.
    /// Call it for the frames a node skips: [`reset`](Self::reset) and then `advance(n)` leave the
    /// stage as `n` frames of silent input leave one whose the material is at rest.
    pub fn advance(&mut self, frames: Samples) {
        let n = frames.get();
        if n == 0 {
            return;
        }
        let drive = self.drive.block(frames);
        // The first frame of the skip that starts a chunk, and the last one that does.
        let first = (CHUNK - self.into) % CHUNK;
        if first < n {
            let last = first + (n - 1 - first) / CHUNK * CHUNK;
            self.gain = drive.value_at(last);
        }
        self.into = (self.into + n % CHUNK) % CHUNK;
    }

    /// The processing latency: none, the material answers from its first frame.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the stage sounds after its input stops, until its output has fallen `floor` below
    /// the level it had: without end at every `floor`. With the input at 0 the field does not
    /// move, so the step that follows leaves the magnetization exactly where it was: the memory is
    /// a constant that nothing in the model decays, and `floor` does not bound it.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        Tail::Unbounded
    }

    /// Runs channel `c` of the block's input through the material into channel `c` of its output.
    /// Allocates nothing, and takes at most 128 solves a sample (see the type's cost note).
    ///
    /// The gain is recomputed every 16 frames, counted from [`new`](Self::new) over everything
    /// processed and [`advance`](Self::advance)d, so the output is the same however the signal is
    /// split into blocks. An input past magnitude 2 at the
    /// highest drive moves the field more than 128 narrow substeps cover, so its substeps are wider
    /// and the solve less accurate there.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the stage's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        let drive = self.drive.block(frames);
        let (input, mut output) = block.split();
        let frames = frames.get();
        let mut start = 0;
        while start < frames {
            if self.into == 0 {
                self.gain = drive.value_at(start);
            }
            let end = (start + CHUNK - self.into).min(frames);
            let gain = self.gain;
            let model = self.model;
            for (c, state) in self.state.iter_mut().enumerate() {
                let x = &input.plane(c)[start..end];
                let y = &mut output.plane_mut(c)[start..end];
                for (y, &x) in y.iter_mut().zip(x) {
                    let (h_p, m_p) = *state;
                    let h = gain * x;
                    let m = model.advance(h_p, m_p, h);
                    *state = (h, m);
                    *y = m;
                }
            }
            self.into = (self.into + end - start) % CHUNK;
            start = end;
        }
        for state in &mut self.state {
            if !(state.0.is_finite() && state.1.is_finite()) {
                *state = (F::ZERO, F::ZERO);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
