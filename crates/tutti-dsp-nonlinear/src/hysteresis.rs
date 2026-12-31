use alloc::boxed::Box;
use tutti_dsp_processor::StatefulProcessor;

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

/// How strong a field a signal makes in a [`Hysteresis`], in decibels, from -24 to +18.
///
/// At 0 dB a signal of 1 is one unit of the material's field scale. [`new`](Self::new) refuses a
/// value outside the range, or NaN, and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::HysteresisDrive;
/// use tutti_units::Db;
///
/// assert!(HysteresisDrive::new(Db::new(12.0)).is_some());
/// assert_eq!(HysteresisDrive::new(Db::new(30.0)), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "a drive from -24 dB to +18 dB",
    valid = |raw| raw.get() >= -24.0 && raw.get() <= 18.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct HysteresisDrive(Db);

impl HysteresisDrive {
    /// The lowest drive: -24 dB, where the material barely distorts.
    pub const MIN: Self = Self(Db::new(-24.0));
    /// The highest drive: +18 dB, deep in saturation.
    pub const MAX: Self = Self(Db::new(18.0));
    /// +12 dB, the drive of [`HysteresisControls::DEFAULT`].
    pub const DEFAULT: Self = Self(Db::new(12.0));

    /// Returns `raw` moved into the range, and [`DEFAULT`](Self::DEFAULT) for a NaN.
    ///
    /// Use it for a value that changes every frame, where there is nobody to return an error to.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_nonlinear::HysteresisDrive;
    /// use tutti_units::Db;
    ///
    /// assert_eq!(HysteresisDrive::clamped(Db::new(100.0)), HysteresisDrive::MAX);
    /// assert_eq!(HysteresisDrive::clamped(Db::new(f64::NAN)), HysteresisDrive::DEFAULT);
    /// ```
    #[must_use]
    pub fn clamped(raw: Db) -> Self {
        let db = raw.get();
        if db.is_nan() {
            return Self::DEFAULT;
        }
        Self(Db::new(db.clamp(Self::MIN.0.get(), Self::MAX.0.get())))
    }
}

/// The two numbers that shape a [`Hysteresis`], fixed when it is built.
///
/// The default is a steel with a saturation of 0.2 and a coercivity of 0.5.
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::HysteresisMaterial;
/// use tutti_units::Normalized;
///
/// // A wider loop than the default steel.
/// let hard = HysteresisMaterial { coercivity: Normalized::new(0.75).unwrap(), ..Default::default() };
/// assert_ne!(hard, HysteresisMaterial::default());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HysteresisMaterial {
    /// The share of the magnetization that is reversible, from 0 to 1.
    ///
    /// 0 gives the widest loop, and 1 none at all: a plain saturating curve.
    pub saturation: Normalized,
    /// The width of the loop, 0.5 being the default steel.
    ///
    /// From there, each half of the scale is a factor of 16: 0 is 16 times softer and 1 is 16 times
    /// harder. A value near 0 gives a thin loop.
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

/// The settings of a [`Hysteresis`] that can change while it runs.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HysteresisControls {
    /// How strong a field the signal makes.
    pub drive: HysteresisDrive,
}

impl HysteresisControls {
    /// A drive of +12 dB.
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

/// The saturation of magnetic tape and transformers: the output depends on where the signal has
/// been, not only on where it is.
///
/// A magnet keeps some of its magnetization. So the output takes a different path when the signal
/// rises than when it falls, which gives a soft, warm distortion. Every channel is its own piece of
/// material. The output is its magnetization, from -1 to 1.
///
/// The model is Jiles and Atherton's ("Theory of ferromagnetic hysteresis", 1986). The material is
/// a typical steel, not the paper's own table, so do not expect its published loops.
///
/// # Examples
///
/// A signal goes up to 1 and back to 0, and the output stays where it was left:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_nonlinear::{Hysteresis, HysteresisMaterial};
/// use tutti_units::Samples;
///
/// let mut tape =
///     Hysteresis::<f64>::new(ChannelCount::MONO, HysteresisMaterial::default(), Samples::new(240));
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
/// tape.process(&mut block).unwrap();
/// // The input is back at 0, the output is not, and it does not decay.
/// assert!(output[400] > 0.1);
/// assert_eq!(output[400], output[463]);
/// ```
///
/// The work of a sample does not depend on the material. A field that moves a tenth of `a` a sample
// takes about six evaluations of the Langevin function, and the most a sample of an input within
// magnitude 2 takes is under 90.
//
// # The model
///
/// With `h` the field, `m` the magnetization, `x_e = h + alpha' m` the effective field and
/// `L(x) = coth x - 1 / x`:
///
/// ```text
/// dm/dx_e = (1 - c) max(0, delta (L(x_e) - m)) / kappa + c L'(x_e),   delta = sign(dh)
/// ```
///
/// `c` is the [`saturation`](HysteresisMaterial::saturation) and `kappa` comes from the
/// [`coercivity`](HysteresisMaterial::coercivity).
///
/// # Remanence and aliasing
///
/// Because the material remembers, the [`tail`](Self::tail) is unbounded. A DC blocker after it
/// removes the constant that is left. It makes high harmonics, which an
/// [`Oversampler`](tutti_dsp_fir::Oversampler) around it filters out.
///
/// # Cost
///
/// A sample costs more the farther the field moves. Against a full-scale 440 Hz sine at 48 kHz, in
/// `f32` at the default drive, a 7 kHz sine costs 3 times as much, noise 5 times and a full swing
/// every sample at the highest drive 13 times. Plan your budget for the last.
///
/// # Changes and bad input
///
/// The drive glides to a new value over the `steps` given to [`new`](Self::new). A channel that
/// holds a NaN or an infinity after a block is demagnetized before the next. Only
/// [`new`](Self::new) and cloning allocate.
// # The model
//
// A ferromagnet's magnetization `M` follows the applied field `H` along a loop that depends
// on where it has been (Jiles and Atherton 1986, "Theory of ferromagnetic hysteresis"). The
// effective field is `H_e = H + alpha M`, the field without loss is Langevin's
// `M_an = M_s L(H_e / a)` with `L(x) = coth x - 1 / x`, and `M` is pulled toward `M_an` by
// pinning of strength `k`, `c` of the pull being reversible. The form solved here has the total
// magnetization in the irreversible term (in place of the irreversible part alone), and its
// slope is taken against the effective field:
//
// ```text
// dM/dH_e = (1 - c) max(0, delta (M_an - M)) / k + c dM_an/dH_e,    H = H_e - alpha M
// ```
//
// with `delta = sign(dH)`. The `max(0, ..)` is the model's `delta_M`: magnetization never
// moves away from the curve it is pulled toward.
//
// # The dimensionless form
//
// With `h = H / a`, `m = M / M_s`, `kappa = k / a` and `alpha' = alpha M_s / a` the model is
// `x_e = h + alpha' m`, `m_an = L(x_e)`,
//
// ```text
// dm/dx_e = chi = (1 - c) max(0, delta (L(x_e) - m)) / kappa + c L'(x_e),     h = x_e - alpha' m
// ```
//
// so the model is three numbers, `alpha'`, `kappa` and `c`; `M_s` is the unit of the output
// (`m` reaches 1 at saturation) and `a` the unit of the input. The physical set is the one
// of the Jiles-Atherton literature for a steel (`M_s` 1.6e6 A/m, `a` 1100 A/m, `k` 400 A/m,
// `alpha` 1.6e-3, `c` 0.2); the figures are constants of the implementation. The set is not
// checked against the 1986 paper's tables: tests compare the discretization with this
// equation, not the set's published loop.
//
// The user's controls map onto the set as follows. The signal is the field in units of
// `a`: `h = amplitude(drive) x`, so a sample of 1 at 0 dB drive is `H = a`. Saturation is
// `c` itself, the share of the magnetization that is reversible: 0 is the widest loop the
// pinning allows and 1 a memoryless saturating curve. The coercivity position `w` in
// `0..=1` sets `kappa = kappa_ref 16^(2 w - 1)`: `w = 0.5` is the set's `k = 400 A/m`, and
// each half of the scale is a factor of 16. `alpha'` stays the set's (2.327): `alpha' / 3 < 1`,
// so the material has no spontaneous magnetization. `|m| <= 1` on every path from rest:
// `m = c L(x_e) + w`, where `w` only ever moves toward `(1 - c) L(x_e)`.
//
// Against the field `h` itself the slope is `chi / (1 - alpha' chi)`, which has a pole where
// `alpha' chi` reaches 1. There `h` turns back as `x_e` goes on, and the material, which cannot
// follow it backward, jumps at a constant field. `chi` itself has no pole, so the model is solved
// along `x_e`, and the jump is where it comes out.
//
// # The discretization
//
// The model is rate independent: the loop depends on the path of `h`, not on how fast it is
// walked. A move of the field from `h_p` to `h` takes `x_e` from `h_p + alpha' m_p` the way the
// field goes, to the first `x_e` with `x_e - alpha' m(x_e) = h`. A field that has not moved
// leaves `m` as it was.
//
// Across a step of `x_e` the curve `L` is taken as linear, and the equation is then solved
// exactly. With `p = delta (L - m)` the pull, `dL` the rise of `L` toward `delta` and
// `z = (1 - c) |dx_e| / kappa`, a pulled step (`p >= 0`) ends at
//
// ```text
// p = p_0 e^-z + (1 - c) dL (1 - e^-z) / z,        m = L - delta p
// ```
//
// and where `m` is ahead of the curve it moves by `c dL` until the curve catches it. So at any
// step length `m` moves the way the field moves or not at all, from short of the anhysteretic
// root `m* = L(h + alpha' m*)` it does not pass it, and at `c = 1` it is `L(x_e)`.
//
// A step is `max(BASE_STEP, STEP_RATIO |x_e|)` long: short where `L` curves and longer as it
// flattens, and it does not pass the knee of `L` from far away. Past `REACH`, which no input
// within magnitude 2 reaches at any drive, one step covers the rest of the way, so a sample
// takes at most `MAX_STEPS` steps for a field of any size. The step that passes `h` is cut back
// to it by `CROSSING_ITERATIONS` of regula falsi with the Illinois rule.
//
// The error depends on the length of the steps. Against a fine-step reference along `x_e` it was
// at most `6e-4` of the saturation (-65 dB), measured on 440 Hz and 7 kHz sines at 48 kHz,
// uniform noise, a square and a swing of 2 at every sample, at +12 and +18 dB, over materials
// from no reversible part to 0.6 and coercivities from 0 to 1; on the default material's loop
// of a slow sine it was under `1e-4`.
//
// The Langevin function below `SERIES_BELOW` is evaluated from the series
// `x / 3 - x^3 / 45 + 2 x^5 / 945 - ..` (eight terms, truncation under `1e-19` at the
// threshold): the closed form loses `eps / x` there to cancellation between terms of size
// `1 / x`.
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
    /// Creates a stage of `width` channels of `material`, with the default drive.
    ///
    /// A new drive glides over `steps` frames. It allocates, so do not call it from the audio
    /// thread.
    ///
    /// See [`Hysteresis`] for an example.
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.state.len())
    }

    /// Changes the drive, which glides to its new value. It does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_nonlinear::{Hysteresis, HysteresisControls, HysteresisDrive, HysteresisMaterial};
    /// # use tutti_units::{Db, Samples};
    /// # let mut tape =
    /// #     Hysteresis::<f32>::new(ChannelCount::MONO, HysteresisMaterial::default(), Samples::new(240));
    /// let drive = HysteresisDrive::new(Db::new(6.0)).unwrap();
    /// tape.retarget(&HysteresisControls { drive });
    /// tape.jump_to_target();
    /// ```
    pub fn retarget(&mut self, controls: &HysteresisControls) {
        let drive = F::from_design(controls.drive.get().to_amplitude().get());
        self.drive.retarget_by(drive, Steps::Fixed(self.steps));
    }

    /// Sets the drive to its new value at once, without the glide.
    pub fn jump_to_target(&mut self) {
        self.drive.jump_to_target();
        self.gain = self.drive.now();
    }

    /// Demagnetizes the material. The drive is kept and its glide ends. The position in the
    /// 16-frame step is kept.
    pub fn reset(&mut self) {
        self.state.fill((F::ZERO, F::ZERO));
        self.jump_to_target();
    }

    /// Moves the glide on by `frames` of silence without processing them, in constant time.
    ///
    /// Call it for skipped frames of a stage whose material is at rest: it does not demagnetize
    /// one that is not. [`reset`](Self::reset) and then this leave the stage as that much silent
    /// input leaves one at rest.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_nonlinear::{Hysteresis, HysteresisControls, HysteresisDrive, HysteresisMaterial};
    /// # use tutti_units::{Db, Samples};
    /// # let mut tape =
    /// #     Hysteresis::<f32>::new(ChannelCount::MONO, HysteresisMaterial::default(), Samples::new(240));
    /// tape.reset();
    /// tape.advance(Samples::new(48_000)); // a second of silence, skipped
    /// ```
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

    /// Returns no latency.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns [`Tail::Unbounded`]: the material keeps its magnetization, whatever `floor` is.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_nonlinear::{Hysteresis, HysteresisControls, HysteresisDrive, HysteresisMaterial};
    /// # use tutti_units::{Db, Samples};
    /// # let mut tape =
    /// #     Hysteresis::<f32>::new(ChannelCount::MONO, HysteresisMaterial::default(), Samples::new(240));
    /// use tutti_units::Tail;
    ///
    /// assert_eq!(tape.tail(Db::new(-120.0)), Tail::Unbounded);
    /// ```
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        Tail::Unbounded
    }

    /// Turns the block's input into its output, each channel through its material.
    ///
    /// It does not allocate, and a sample's work has a limit (see [Cost](Hysteresis#cost)). The
    /// result does not depend on how the sound is cut into blocks.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's input or output is not the stage's width. Nothing
    /// is processed then.
    ///
    /// See [`Hysteresis`] for an example.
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

impl<F: Float> StatefulProcessor for Hysteresis<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.drive.is_moving()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        // The output is the magnetization, which silence keeps: only none is silent.
        self.state.iter().all(|&s| s == (F::ZERO, F::ZERO))
    }

    fn advance(&mut self, frames: Samples) {
        Self::advance(self, frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
