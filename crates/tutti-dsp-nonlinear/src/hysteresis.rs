use alloc::boxed::Box;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Ramp, Steps};
use tutti_units::{Db, Latency, Normalized, Real, Samples, Tail, Unit};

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

/// The shortest step of the effective field, taken where the Langevin function curves.
pub(crate) const BASE_STEP: f64 = 0.125;
/// A step is at least this share of `|x_e|`: it lengthens as the Langevin function flattens.
pub(crate) const STEP_RATIO: f64 = 0.1;
/// Past this `|x_e|` one step covers the rest of the way. Every input of magnitude 2 at the highest
/// drive stays within it: a field of 15.9 and `alpha' |m|` of 2.3.
pub(crate) const REACH: f64 = 20.0;
/// The most steps the march of one sample takes, whatever its input. Within `REACH` the rule of
/// `step_length` takes at most 77 steps from one end to the other, and a sample from past `REACH`
/// takes one more on each side.
pub(crate) const MAX_STEPS: usize = 96;
/// The iterations that place the crossing within the step that passes it.
pub(crate) const CROSSING_ITERATIONS: usize = 4;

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
/// unit of signal: from [`MIN`](Self::MIN) (-24 dB) to [`MAX`](Self::MAX) (+18 dB).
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

/// The Langevin function `L(x) = coth x - 1 / x`, from the series below `SERIES_BELOW` and from
/// the closed form above.
#[inline]
#[must_use]
pub(crate) fn langevin<F: Real>(x: F) -> F {
    if x.abs() < F::from_design(SERIES_BELOW) {
        langevin_series(x)
    } else {
        langevin_closed(x)
    }
}

/// `L` from the series `sum c_n x^(2n - 1)`, by Horner's rule in `x^2`.
#[inline]
#[must_use]
pub(crate) fn langevin_series<F: Real>(x: F) -> F {
    let t = x * x;
    let l = LANGEVIN_SERIES
        .iter()
        .rev()
        .fold(F::ZERO, |l, &c| l * t + F::from_design(c));
    x * l
}

/// `L` from the closed form, with `e = exp(-2 |x|)` so nothing overflows:
/// `coth |x| = (1 + e) / (1 - e)`.
#[inline]
#[must_use]
pub(crate) fn langevin_closed<F: Real>(x: F) -> F {
    let a = x.abs();
    let e = (F::lit(-2.0) * a).exp();
    let l = (F::ONE + e) / (F::ONE - e) - F::ONE / a;
    // `L` is odd.
    if x < F::ZERO { -l } else { l }
}

/// The model's three numbers in the float `F`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Model<F: Real> {
    alpha: F,
    c: F,
    one_minus_c: F,
    /// The rate `(1 - c) / kappa` at which the pull closes, per unit of `x_e`.
    rate: F,
}

/// A point of the path: the effective field, the magnetization and `L` there.
#[derive(Clone, Copy, Debug)]
struct Point<F: Real> {
    x: F,
    m: F,
    l: F,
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
            c: F::from_design(c),
            one_minus_c: F::from_design(1.0 - c),
            rate: F::from_design((1.0 - c) / kappa),
        }
    }

    /// The length of the next step of `x_e` from `x`, going `direction` (`+-1`).
    #[inline]
    pub(crate) fn step_length(x: F, direction: F) -> F {
        let (base, reach) = (F::from_design(BASE_STEP), F::from_design(REACH));
        let size = x.abs();
        let toward_zero = x * direction < F::ZERO;
        if size > reach {
            // From far out: to the edge of the reach, or on to past the target.
            return if toward_zero {
                size - reach + base
            } else {
                F::MAX
            };
        }
        let step = F::from_design(STEP_RATIO) * size;
        let step = if step > base { step } else { base };
        // Toward the knee of `L`, not past it from afar.
        if toward_zero && step > size && size > base {
            size
        } else {
            step
        }
    }

    /// The path from `a` to the effective field `x`, going `direction`, exact for an `L` that is
    /// linear across the step.
    #[inline(always)]
    fn follow(&self, a: Point<F>, x: F, direction: F) -> Point<F> {
        let l = langevin(x);
        let rise = direction * (l - a.l);
        let mut rise = if rise > F::ZERO { rise } else { F::ZERO };
        let mut pull = direction * (a.l - a.m);
        let mut length = direction * (x - a.x);
        if pull < F::ZERO {
            // `m` is ahead of the curve: it moves by the reversible part alone, until the curve
            // catches it.
            let closing = self.one_minus_c * rise;
            if closing <= -pull {
                let m = a.m + direction * self.c * rise;
                return Point { x, m, l };
            }
            let left = F::ONE - -pull / closing;
            (pull, rise, length) = (F::ZERO, left * rise, left * length);
        }
        let z = self.rate * length;
        // `e^-z` and `(1 - e^-z) / z`.
        let less = (-z).exp_m1();
        let mean = if z == F::ZERO { F::ONE } else { -less / z };
        let pull = pull * (F::ONE + less) + self.one_minus_c * rise * mean;
        let m = l - direction * pull;
        // `m` moves with the field or not at all, to the bit.
        // The two values are compared, not their difference: under flush-to-zero a difference
        // below the smallest normal is 0.
        let back = if direction > F::ZERO {
            m < a.m
        } else {
            m > a.m
        };
        let m = if back { a.m } else { m };
        Point { x, m, l }
    }

    /// The magnetization after the move of the field from `h_p`, with `m = m_p`, to `h`: the
    /// first `x_e` past the old one, in the field's direction, with `x_e - alpha' m(x_e) = h`.
    /// A field or a magnetization that is not finite gives NaN.
    #[inline]
    pub(crate) fn advance(&self, h_p: F, m_p: F, h: F) -> F {
        if !(h.is_finite() && h_p.is_finite() && m_p.is_finite()) {
            return F::NAN;
        }
        let direction = if h > h_p { F::ONE } else { -F::ONE };
        // Below 0 by the size of the move. A field that did not move, or moved by less than the
        // format's difference holds (flush-to-zero), leaves the magnetization as it is.
        let mut short = direction * (h_p - h);
        if short >= F::ZERO {
            return m_p;
        }
        // How far `x_e - alpha' m` is from `h` at `p`, below 0 short of it.
        let off = |p: Point<F>| direction * (p.x - self.alpha * p.m - h);
        let x = h_p + self.alpha * m_p;
        let mut a = Point {
            x,
            m: m_p,
            l: langevin(x),
        };
        for _ in 0..MAX_STEPS {
            let step = Self::step_length(a.x, direction);
            // No farther than surely past the target: `|m|` is at most 1.
            let enough = self.alpha + self.alpha - short;
            let step = if step < enough { step } else { enough };
            let b = self.follow(a, a.x + direction * step, direction);
            let over = off(b);
            if over >= F::ZERO {
                return self.crossing(a, short, b, over, direction, off);
            }
            (a, short) = (b, over);
        }
        a.m
    }

    /// The magnetization where `off` is 0 between `a`, where it is `short` (below 0), and `b`,
    /// where it is `over`, by `CROSSING_ITERATIONS` of regula falsi with the Illinois rule.
    #[inline(always)]
    fn crossing(
        &self,
        a: Point<F>,
        mut short: F,
        b: Point<F>,
        mut over: F,
        direction: F,
        off: impl Fn(Point<F>) -> F,
    ) -> F {
        // An end that is on the field is the answer. Past this test one end at least is off it,
        // so the chord's denominator is not 0.
        if over == F::ZERO {
            return b.m;
        }
        let (mut low, mut high, mut at) = (a.x, b.x, b);
        // The end the last iterate replaced: -1 the low one, 1 the high one.
        let mut side = 0i8;
        for _ in 0..CROSSING_ITERATIONS {
            // The secant's zero, taken from the end with the smaller residual, the nearer one:
            // from the far end the step nearly cancels it, and the zero keeps only the far
            // end's rounding. The ratio of the residuals comes first: the product of one with
            // the width can be under the float's range where both are small.
            let x = if over < -short {
                high - over / (over - short) * (high - low)
            } else {
                low - short / (over - short) * (high - low)
            };
            at = self.follow(a, x, direction);
            let value = off(at);
            if value == F::ZERO {
                break;
            }
            if value > F::ZERO {
                (high, over) = (x, value);
                if side == 1 {
                    short *= F::lit(0.5);
                }
                side = 1;
            } else {
                (low, short) = (x, value);
                if side == -1 {
                    over *= F::lit(0.5);
                }
                side = -1;
            }
        }
        at.m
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
/// **Cost.** The work of a sample grows with how far the field moves: the path is marched in
/// steps of the effective field (see "The discretization"), each one evaluation of the Langevin
/// function, and ends with four more to place the field it arrives at. It does not depend on the
/// material. A field that moves a tenth of `a` a sample takes about six evaluations, and the most
/// a sample of an input within magnitude 2 takes is under 90. Measured in `f32` at the default
/// drive against a full-scale 440 Hz sine at 48 kHz: a 7 kHz sine costs 3 times as much, uniform
/// noise 5 times, and a full-scale swing at every sample at the highest drive 13 times. Budget the
/// real-time cost for the last, not for a sine.
///
/// A magnetically soft material (a coercivity near 0) has a thin loop close to the anhysteretic
/// curve `m = L(h + alpha' m)`.
///
/// # The model
///
/// A ferromagnet's magnetization `M` follows the applied field `H` along a loop that depends
/// on where it has been (Jiles and Atherton 1986, "Theory of ferromagnetic hysteresis"). The
/// effective field is `H_e = H + alpha M`, the field without loss is Langevin's
/// `M_an = M_s L(H_e / a)` with `L(x) = coth x - 1 / x`, and `M` is pulled toward `M_an` by
/// pinning of strength `k`, `c` of the pull being reversible. The form solved here has the total
/// magnetization in the irreversible term (in place of the irreversible part alone), and its
/// slope is taken against the effective field:
///
/// ```text
/// dM/dH_e = (1 - c) max(0, delta (M_an - M)) / k + c dM_an/dH_e,    H = H_e - alpha M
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
/// dm/dx_e = chi = (1 - c) max(0, delta (L(x_e) - m)) / kappa + c L'(x_e),     h = x_e - alpha' m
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
/// so the material has no spontaneous magnetization. `|m| <= 1` on every path from rest:
/// `m = c L(x_e) + w`, where `w` only ever moves toward `(1 - c) L(x_e)`.
///
/// Against the field `h` itself the slope is `chi / (1 - alpha' chi)`, which has a pole where
/// `alpha' chi` reaches 1. There `h` turns back as `x_e` goes on, and the material, which cannot
/// follow it backward, jumps at a constant field. `chi` itself has no pole, so the model is solved
/// along `x_e`, and the jump is where it comes out.
///
/// # The discretization
///
/// The model is rate independent: the loop depends on the path of `h`, not on how fast it is
/// walked. A move of the field from `h_p` to `h` takes `x_e` from `h_p + alpha' m_p` the way the
/// field goes, to the first `x_e` with `x_e - alpha' m(x_e) = h`. A field that has not moved
/// leaves `m` as it was.
///
/// Across a step of `x_e` the curve `L` is taken as linear, and the equation is then solved
/// exactly. With `p = delta (L - m)` the pull, `dL` the rise of `L` toward `delta` and
/// `z = (1 - c) |dx_e| / kappa`, a pulled step (`p >= 0`) ends at
///
/// ```text
/// p = p_0 e^-z + (1 - c) dL (1 - e^-z) / z,        m = L - delta p
/// ```
///
/// and where `m` is ahead of the curve it moves by `c dL` until the curve catches it. So at any
/// step length `m` moves the way the field moves or not at all, from short of the anhysteretic
/// root `m* = L(h + alpha' m*)` it does not pass it, and at `c = 1` it is `L(x_e)`.
///
/// A step is `max(BASE_STEP, STEP_RATIO |x_e|)` long: short where `L` curves and longer as it
/// flattens, and it does not pass the knee of `L` from far away. Past `REACH`, which no input
/// within magnitude 2 reaches at any drive, one step covers the rest of the way, so a sample
/// takes at most `MAX_STEPS` steps for a field of any size. The step that passes `h` is cut back
/// to it by `CROSSING_ITERATIONS` of regula falsi with the Illinois rule.
///
/// The error depends on the length of the steps. Against a fine-step reference along `x_e` it was
/// at most `6e-4` of the saturation (-65 dB), measured on 440 Hz and 7 kHz sines at 48 kHz,
/// uniform noise, a square and a swing of 2 at every sample, at +12 and +18 dB, over materials
/// from no reversible part to 0.6 and coercivities from 0 to 1; on the default material's loop
/// of a slow sine it was under `1e-4`.
///
/// The Langevin function below `SERIES_BELOW` is evaluated from the series
/// `x / 3 - x^3 / 45 + 2 x^5 / 945 - ..` (eight terms, truncation under `1e-19` at the
/// threshold): the closed form loses `eps / x` there to cancellation between terms of size
/// `1 / x`.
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
    /// Allocates nothing; the work of a sample is bounded (see the type's cost note).
    ///
    /// The gain is recomputed every 16 frames, counted from [`new`](Self::new) over everything
    /// processed and [`advance`](Self::advance)d, so the output is the same however the signal is
    /// split into blocks.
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
