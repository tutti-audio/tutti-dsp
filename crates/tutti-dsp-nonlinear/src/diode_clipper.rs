use alloc::boxed::Box;
use core::array::from_fn;
use core::cell::Cell;
use core::ops::Range;
use tutti_dsp_processor::StatefulProcessor;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float, Planes, PlanesMut};
use tutti_dsp_interpolation::{Ramp, Steps};
use tutti_dsp_section::{prewarp, ring};
use tutti_units::{Db, Hz, Latency, Real, SampleRate, Samples, Tail, Unit};

use crate::{NEWTON_CAP, NonFiniteControl, newton_warm, wright_omega};

/// The frames a coefficient set (the prewarped `g` and what follows from it) holds for: a
/// control grid of the stream, counted from `new` over the frames processed and advanced, so the
/// render does not depend on where blocks fall.
const CHUNK: usize = 16;
/// The highest cutoff, as a fraction of Nyquist: 0.8, which keeps the prewarped corner
/// `tan(pi f / fs)` away from its pole at Nyquist.
const CUTOFF_CEILING: f64 = 0.8;

/// Thermal voltage `kT / q` at 300 K, volts.
const THERMAL_VOLTAGE: f64 = 0.025_85;
/// The ideality factor `n` of the 1N4148 fit (Yeh, Abel and Smith 2007).
const IDEALITY: f64 = 1.752;
/// The saturation current `I_s` of the 1N4148 fit, amperes.
const SATURATION_CURRENT: f64 = 2.52e-9;
/// The resistor `R`, ohms.
const RESISTANCE: f64 = 2_200.0;
/// The volts one unit of signal is at 0 dB drive.
const FULL_SCALE: f64 = 1.0;

/// `n V_T`, volts.
const SLOPE_VOLTAGE: f64 = IDEALITY * THERMAL_VOLTAGE;
/// `beta = 2 R I_s / (n V_T)`: the diodes' conductance at 0 V over the resistor's.
const BETA: f64 = 2.0 * RESISTANCE * SATURATION_CURRENT / SLOPE_VOLTAGE;
/// `u` per unit of signal at 0 dB drive: `FULL_SCALE / (n V_T)`.
const SCALE: f64 = FULL_SCALE / SLOPE_VOLTAGE;

/// The largest drive the solve takes, `2^56` in units of the diodes' slope voltage.
const LOUDEST_DRIVEN: f64 = 72_057_594_037_927_936.0;

/// How hard a signal drives a [`DiodeClipper`], in decibels, from -60 to +60.
///
/// At 0 dB, a signal of 1 is 1 V into the circuit. [`new`](Self::new) refuses a value outside the
/// range, or NaN. [`clamped`](Self::clamped) moves a value into it.
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::ClipperDrive;
/// use tutti_units::Db;
///
/// assert_eq!(ClipperDrive::new(Db::new(12.0)), Some(ClipperDrive::DEFAULT));
/// assert_eq!(ClipperDrive::new(Db::new(61.0)), None);
/// assert_eq!(ClipperDrive::clamped(Db::new(100.0)), ClipperDrive::MAX);
/// assert_eq!(ClipperDrive::clamped(Db::new(f64::NAN)), ClipperDrive::DEFAULT);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "a drive from -60 dB to +60 dB",
    valid = |raw| raw.get() >= -60.0 && raw.get() <= 60.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct ClipperDrive(Db);

impl ClipperDrive {
    /// The lowest drive: -60 dB.
    pub const MIN: Self = Self(Db::new(-60.0));
    /// The highest drive: +60 dB.
    pub const MAX: Self = Self(Db::new(60.0));
    /// +12 dB, the drive of [`DiodeClipperControls::DEFAULT`].
    pub const DEFAULT: Self = Self(Db::new(12.0));

    /// Returns `raw` moved into the range, and [`DEFAULT`](Self::DEFAULT) for a NaN.
    ///
    /// Use it for a value that changes every frame, where there is nobody to return an error to.
    ///
    /// See [`ClipperDrive`] for an example.
    #[must_use]
    pub fn clamped(raw: Db) -> Self {
        let db = raw.get();
        if db.is_nan() {
            return Self::DEFAULT;
        }
        Self(Db::new(db.clamp(Self::MIN.0.get(), Self::MAX.0.get())))
    }
}

/// The settings of a [`DiodeClipper`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiodeClipperControls {
    /// The corner frequency of the circuit's low-pass, above which the sound is softened.
    ///
    /// It is limited to [`MIN_CUTOFF`](Self::MIN_CUTOFF) up to
    /// [`MAX_CUTOFF_FRACTION`](Self::MAX_CUTOFF_FRACTION) of the clipper's sample rate, when the
    /// clipper reads it. A value that is not finite is refused by [`DiodeClipper::retarget`].
    pub cutoff: Hz,
    /// How hard the signal drives the diodes.
    pub drive: ClipperDrive,
}

impl DiodeClipperControls {
    /// The lowest cutoff: 20 Hz.
    // A lower corner would ring longer than the tail is meant to cover (about 55 ms to -60 dB at
    // 20 Hz).
    pub const MIN_CUTOFF: Hz = Hz::new(20.0);
    /// The highest cutoff, as a fraction of the sample rate: 0.4.
    pub const MAX_CUTOFF_FRACTION: f64 = CUTOFF_CEILING / 2.0;
    /// A cutoff of 5 kHz and a drive of +12 dB.
    pub const DEFAULT: Self = Self {
        cutoff: Hz::new(5_000.0),
        drive: ClipperDrive::DEFAULT,
    };

    /// The cutoff as a clipper running at `rate` reads it: within [`MIN_CUTOFF`](Self::MIN_CUTOFF)
    /// and [`MAX_CUTOFF_FRACTION`](Self::MAX_CUTOFF_FRACTION) of the rate.
    ///
    /// # Errors
    ///
    /// [`NonFiniteControl`] for a cutoff that is NaN or infinite.
    fn clamped_cutoff(&self, rate: SampleRate) -> Result<Hz, NonFiniteControl> {
        NonFiniteControl::check("cutoff", self.cutoff.get())?;
        Ok(self.limited_cutoff(self.cutoff, rate))
    }

    /// The cutoff as a clipper running at `rate` reads it, where a NaN reads as the default
    /// cutoff and an infinity as the bound on its side.
    fn clamped_cutoff_total(&self, rate: SampleRate) -> Hz {
        let cutoff = if self.cutoff.get().is_nan() {
            Self::DEFAULT.cutoff
        } else {
            self.cutoff
        };
        self.limited_cutoff(cutoff, rate)
    }

    fn limited_cutoff(&self, cutoff: Hz, rate: SampleRate) -> Hz {
        cutoff.clamp(Self::MIN_CUTOFF, Hz::new(rate.get() / 2.0 * CUTOFF_CEILING))
    }
}

impl Default for DiodeClipperControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The coefficients of the step equation `a u + g beta sinh u = q` for one prewarped `g`.
#[derive(Clone, Copy, Debug)]
struct Step<F: Float> {
    g: F,
    a: F,
    inv_a: F,
    /// `g beta`.
    gb: F,
    /// `ln(a / b)`, `b = g beta / 2`.
    ln_ab: F,
    /// `u` per unit of input: the drive's amplitude times `SCALE`.
    gain: F,
}

impl<F: Float> Step<F> {
    fn new(g: F, gain: F) -> Self {
        let a = F::ONE + g;
        let gb = g * F::from_design(BETA);
        Self {
            g,
            a,
            inv_a: F::ONE / a,
            gb,
            ln_ab: (F::lit(2.0) * a / gb).ln(),
            gain,
        }
    }

    /// The closed-form seed for `q`: the `u_seed` of [`DiodeClipper`], odd in `q`.
    #[inline]
    fn seed(&self, q: F) -> F {
        let qa = q.abs() * self.inv_a;
        let z = wright_omega(qa - self.ln_ab);
        let u = if z > F::ONE {
            z.ln() + self.ln_ab
        } else {
            qa - z
        };
        q.signum() * u.max(F::ZERO)
    }

    /// `sinh u` and `cosh u`, from one exponential of `|u|` (at least 1, so its inverse is
    /// safe).
    #[inline]
    fn hyperbolic(u: F) -> (F, F) {
        let e = u.abs().exp();
        let inv = F::ONE / e;
        let half = F::lit(0.5);
        (u.signum() * (e - inv) * half, (e + inv) * half)
    }

    /// `q - a u - g beta sinh u` and its slope at `u`.
    #[inline]
    fn residual(&self, q: F, u: F) -> (F, F) {
        let (sinh, cosh) = Self::hyperbolic(u);
        (q - self.a * u - self.gb * sinh, -(self.a + self.gb * cosh))
    }

    /// The trapezoid's state after the solution `u` for the input `x`: `p = u + g F(u)`.
    #[inline]
    fn state(&self, u: F, x: F) -> F {
        let (sinh, _) = Self::hyperbolic(u);
        (F::ONE - self.g) * u + self.g * x - self.gb * sinh
    }

    /// The frames of `frames` of the `N` channels from `first` on, whose states are `states`: each
    /// frame goes through all of them before the next, so the compiler overlaps their solves.
    #[inline]
    fn side_by_side<const N: usize>(
        &self,
        states: &mut [(F, F); N],
        first: usize,
        input: &Planes<'_, F>,
        output: &mut PlanesMut<'_, F>,
        frames: Range<usize>,
    ) where
        F: Float,
    {
        let volts = F::from_design(1.0 / SCALE);
        // The solve squares what drives it. `2^56` diode units are past `1e13` times full scale at
        // the largest drive, and their square is finite in `f32`.
        let loudest = F::from_design(LOUDEST_DRIVEN);
        let x: [&[F]; N] = from_fn(|l| &input.plane(first + l)[frames.clone()]);
        let mut side = *states;
        for (k, frame) in frames.enumerate() {
            for (c, (x, state)) in x.iter().zip(&mut side).enumerate() {
                let x = x[k];
                let (u, p) = *state;
                // A finite sample is limited, whatever its product with the gain; a NaN or an
                // infinity is passed on.
                let driven = self.gain * x;
                let x = if x.is_finite() {
                    driven.clamp(-loudest, loudest)
                } else {
                    driven
                };
                let q = p + self.g * x;
                let u = newton_warm::<F, NEWTON_CAP>(|u| self.residual(q, u), self.seed(q), u);
                *state = (u, self.state(u, x));
                output.plane_mut(first + c)[frame] = u * volts;
            }
        }
        *states = side;
    }
}

/// The frames [`unwind`] follows the bound on the state one at a time, before it takes it down by
/// halves.
const FOLLOWED: usize = 32;

/// The steady `u` of a constant input `x`, both in units of the diodes' slope voltage: the root of
/// `u + beta sinh u = x`.
fn steady(x: f64) -> f64 {
    let step = Step {
        g: 1.0,
        a: 1.0,
        inv_a: 1.0,
        gb: BETA,
        ln_ab: <f64 as Real>::ln(2.0 / BETA),
        gain: 1.0,
    };
    newton_warm::<f64, NEWTON_CAP>(|u| step.residual(x, u), step.seed(x), step.seed(x))
}

/// The frames of silence after which the output stays at most `level`, from a state `p` within
/// `from`, under prewarps between `low` and `high` that may move from frame to frame.
///
/// A frame of silence takes `p` to `2 h(p) - p`, which over `|p| <= P` is at most the larger of
/// `2 h(P') - P'` at the lowest prewarp, `P'` the lesser of `P` and where that peaks, and
/// `P - 2 h(P)` at the highest. It is also at most `k |p|`, `k` the larger of `1 - 2 h(P) / P` at
/// the highest prewarp and the magnitude of the linear circuit's pole at the lowest.
fn unwind(from: f64, level: f64, [low, high]: [f64; 2]) -> Tail {
    let step = |g: f64| Step::<f64>::new(g, 1.0);
    let (slowest, fastest) = (step(low), step(high));
    let root = |step: &Step<f64>, q: f64| {
        let seed = step.seed(q);
        newton_warm::<f64, NEWTON_CAP>(|u| step.residual(q, u), seed, seed)
    };
    // The output of a state `p` is at most `h(p)` at the lowest prewarp.
    let done = slowest.a * level + slowest.gb * <f64 as Real>::sinh(level);
    if !(from.is_finite() && done > 0.0) {
        return Tail::Unbounded;
    }
    // Where `2 h(q) - q` peaks: where `h` has the slope 1/2.
    let cosh = (1.0 - low) / slowest.gb;
    let peaks_at = if cosh > 1.0 {
        let u = <f64 as Real>::ln(cosh + <f64 as Real>::sqrt(cosh * cosh - 1.0));
        slowest.a * u + slowest.gb * <f64 as Real>::sinh(u)
    } else {
        0.0
    };
    let linear = (1.0 - (1.0 + BETA) * low) / (1.0 + (1.0 + BETA) * low);
    if from <= done {
        return Tail::None;
    }
    let mut p = from;
    let mut frames = 0usize;
    for _ in 0..FOLLOWED {
        if p <= done {
            break;
        }
        let q = p.min(peaks_at);
        let rising = 2.0 * root(&slowest, q) - q;
        p = <f64 as Real>::max(rising, p - 2.0 * root(&fastest, p)).max(0.0);
        frames += 1;
    }
    // Each pass halves `p` or is the last: an `f64` halves no more often than this.
    for _ in 0..2_100 {
        if p <= done {
            break;
        }
        let u = root(&fastest, p);
        let k = <f64 as Real>::max(1.0 - 2.0 * u / p, linear);
        if k.is_nan() || k >= 1.0 {
            return Tail::Unbounded;
        }
        // Where the diodes have let go, `k` is as low as it gets and the rest is one decay.
        let next = if u < LET_GO { done } else { done.max(p / 2.0) };
        if k > 0.0 {
            let steps = <f64 as Real>::ln(p / next) / -<f64 as Real>::ln(k);
            frames = frames.saturating_add(<f64 as Real>::ceil(steps) as usize);
        } else {
            frames = frames.saturating_add(1);
        }
        p = next;
    }
    // One frame more: the output of a frame is read from the state before it.
    Tail::Finite(Samples::new(frames.saturating_add(1)))
}

/// A `u` small enough that `beta sinh u` is `beta u` to a part in 600.
const LET_GO: f64 = 0.1;

/// The state after the last block with sound in it.
#[derive(Clone, Copy, Debug)]
struct LastSound {
    /// The largest state of any channel.
    state: f64,
    /// The lowest and the highest prewarp any step has had from that block on, silent ones
    /// included: a setting that was passed through counts as one in force.
    prewarps: [f64; 2],
    /// The silent frames that block ended with.
    silent_frames: usize,
}

/// The distortion of a guitar pedal: two diodes that squash a signal, after a resistor and a
/// capacitor.
///
/// Quiet signals pass through a gentle low-pass. Loud ones are kept near the diodes' voltage, under
/// 1 V, however hard they drive. This is warmth at low drive and fuzz at high drive.
///
/// The output is in volts: 1 V is a signal of 1 at 0 dB drive. The circuit is a 2.2 kOhm resistor
/// and 1N4148 diodes, after Yeh, Abel and Smith, "Simplified, physically-informed models of
/// distortion and overdrive guitar effects pedals", DAFx 2007.
///
/// # Examples
///
/// A quiet and a loud signal, run at 192 kHz:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_nonlinear::DiodeClipper;
/// use tutti_units::{SampleRate, Samples};
///
/// let rate = SampleRate::new(192_000.0).unwrap();
/// let mut clipper = DiodeClipper::<f64>::new(ChannelCount::MONO, rate, Samples::new(960));
/// let input = [1.0f64; 256]; // about 4 V at the default +12 dB drive
/// let mut output = [0.0f64; 256];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// clipper.process(&mut block).unwrap();
/// // The diodes keep the output under 1 V.
/// assert!(output[255] > 0.4 && output[255] < 1.0, "{}", output[255]);
/// ```
///
/// # The circuit
///
/// The voltage `v` across the capacitor obeys, for an input `v_in`:
///
/// ```text
/// C dv/dt = (v_in - v) / R - 2 I_s sinh(v / (n V_T))
/// ```
///
/// It is solved sample by sample by the trapezoidal rule, with one capped Newton solve.
///
/// # Aliasing
///
/// Diodes make high harmonics that fold back as false tones (*aliasing*). Build the clipper for a
/// higher rate and filter around it with an [`Oversampler`](tutti_dsp_fir::Oversampler).
///
/// # Changing settings
///
/// The cutoff and drive glide to new values over the `steps` given to [`new`](Self::new), however
/// the sound is cut into blocks.
///
/// # Accuracy and bad input
///
/// In `f32` the output is within about `2e-5` of its peak of the `f64` one at ordinary cutoffs, and
/// `3e-4` at the highest cutoff and +40 dB. A channel that holds a NaN or an infinity after a block
/// starts from rest at the next one. Only [`new`](Self::new) and cloning allocate.
// # The circuit
//
// A source `v_in` drives a resistor `R` into a capacitor `C` in parallel with two diodes
// of opposite polarity (Yeh, Abel and Smith 2007, "Simplified, physically-informed models of
// distortion and overdrive guitar effects pedals"). With the Shockley diode current
// `I_s (exp(v / n V_T) - 1)` the pair carries `2 I_s sinh(v / n V_T)`, and the voltage `v`
// across the capacitor obeys
//
// ```text
// C dv/dt = (v_in - v) / R - 2 I_s sinh(v / (n V_T))
// ```
//
// # The dimensionless form
//
// With `u = v / (n V_T)`, `x = v_in / (n V_T)`, `w_c = 1 / (R C)` and
// `beta = 2 R I_s / (n V_T)` the equation is
//
// ```text
// du/dt = w_c (x - u - beta sinh u)
// ```
//
// so the circuit is one dimensionless number, `beta`, and a rate. The parameters are the
// 1N4148 fit of the paper (`I_s` 2.52 nA, `n` 1.752), the thermal voltage at 300 K
// (25.85 mV) and `R` 2.2 kOhm, which give `beta` about `2.4e-4`. The user sets the RC
// corner `f_c = w_c / 2 pi` ([`DiodeClipperControls::cutoff`]) and a drive
// ([`ClipperDrive`]) that scales the signal before the circuit: one unit of
// signal at 0 dB is 1 V, and the output is the capacitor voltage in the same
// unit (volts). No electrical quantity is a unit type here, so these are named constants.
//
// **Small signal.** `sinh u` is `u` for small `u`, so the equation is a one-pole low-pass of
// corner `(1 + beta) f_c`: the diodes add a conductance of `beta` times the resistor's.
//
// **Static limit.** At `w_c` far above the signal `du/dt` is small and `x = u + beta sinh u`.
// With `sinh u ~ e^u / 2` (an error of `beta e^-u / 2` in the equation, at most `beta / 2`
// in `u` for `u >= 0`) the solution is `u = x - omega(x + ln(beta / 2))`, with `omega` the
// Wright omega function (`omega + ln omega = x`). The derivation above is the clipper's own.
//
// # The discretization
//
// The trapezoidal rule with the step prewarped to the corner, `g = tan(pi f_c / f_s)`
// (`f_s` the rate the clipper runs at), so the linear circuit's corner is `f_c` exactly in the
// analog-to-digital map `s = (2 f_s) (z - 1) / (z + 1)`. With `F(u) = x - u - beta sinh u`
//
// ```text
// u[n] = u[n-1] + g (F[n-1] + F[n])        i.e.   a u + g beta sinh u = p + g x[n],
// a = 1 + g,   p = u[n-1] + g F[n-1]
// ```
//
// and the state is `p`, recomputed from each solution as `p = u + g F(u)`, so rounding
// does not accumulate in it. The linear case is the
// one-pole low-pass of `g`, whose gain is `1 / sqrt(1 + (tan(pi f / f_s) / g)^2)` and whose
// impulse response is positive and sums to 1 for `g <= 1`.
//
// # The closed-form seed
//
// The step equation is `a u + g beta sinh u = q` with `q = p + g x`; with `b = g beta / 2` and
// `sinh u ~ e^u / 2` it is `a u + b e^u = q`. Put `z = (b / a) e^u`: then `u = q / a - z` and
// `z e^z = (b / a) e^(q / a)`, so
//
// ```text
// z = omega(q / a + ln(b / a)),     u_seed = q / a - z
// ```
//
// (for `z > 1` the form `u_seed = ln z + ln(a / b)` avoids the cancellation of `q / a - z`).
// The step is odd in `q`, and the seed is taken for `|q|` (where the root is at least 0, so
// a seed below 0 reads 0) with the sign restored. The static
// limit above is the step with `g -> infinity`.
//
// The seed leaves a residual of `b e^-u` (the dropped half of `sinh`), so its error in `u` is
// at most `e_0 = (b / a) e^-u / (1 + (b / a) e^u)`, under `beta / 2` for every `g`. Newton's
// recurrence `e' <= (M / 2m) e^2` has `M / m = (b/a) e^u / (1 + (b/a) e^u) < 1`, so one step
// leaves at most `(b / a)^3 / 2 < 1e-12` (at `u` near 0) and the [`NEWTON_CAP`] of two steps
// leaves under `1e-24`: below the rounding of `f64`. The residual of the discretized equation
// after the cap is that rounding, at every `g` and every drive in
// [`ClipperDrive::MIN`]`..=`[`ClipperDrive::MAX`].
//
// The solver starts from the better of the seed and the previous sample's solution (the one
// with the smaller residual): where the signal is slow the solution it follows is the closer.
//
// [`NEWTON_CAP`]: crate::NEWTON_CAP
#[derive(Clone, Debug)]
pub struct DiodeClipper<F: Float> {
    /// What the last block with any sound in it left, which the tail is counted from.
    last_sound: Option<LastSound>,
    rate: SampleRate,
    /// The cutoff in hertz.
    cutoff: Ramp<F>,
    /// The drive's amplitude.
    drive: Ramp<F>,
    steps: Samples,
    /// The step equation's coefficients, kept for the frames of the current chunk.
    step: Step<F>,
    /// The frames into the current chunk, `0..CHUNK`.
    into: usize,
    /// The part of the last tail that the controls alone decide, and the prewarp, drive and floor
    /// it is of.
    aimed: Cell<Option<([f64; 2], Db, Tail)>>,
    /// The last figure from a state past what the controls wind it to: the bound on the state, the
    /// lowest and highest prewarp and the drive it is of, and its floor.
    left: Cell<Option<([f64; 4], Db, Tail)>>,
    /// Each channel's last solution `u` and the trapezoid's state `p`.
    state: Box<[(F, F)]>,
}

impl<F: Float> DiodeClipper<F> {
    /// Creates a clipper of `width` channels running at `rate`, with the default settings.
    ///
    /// New settings glide over `steps` frames. It allocates, so do not call it from the audio
    /// thread.
    ///
    /// See [`DiodeClipper`] for an example.
    #[must_use]
    pub fn new(width: ChannelCount, rate: SampleRate, steps: Samples) -> Self {
        let controls = DiodeClipperControls::DEFAULT;
        // The default cutoff is finite.
        let cutoff = F::from_unit(controls.cutoff.clamp(
            DiodeClipperControls::MIN_CUTOFF,
            Hz::new(rate.get() / 2.0 * CUTOFF_CEILING),
        ));
        let drive = F::from_design(controls.drive.get().to_amplitude().get());
        let mut clipper = Self {
            rate,
            cutoff: Ramp::new(cutoff).with_steps(steps),
            drive: Ramp::new(drive).with_steps(steps),
            steps,
            step: Step::new(F::ONE, F::ONE),
            into: 0,
            aimed: Cell::new(None),
            left: Cell::new(None),
            state: (0..width.count()).map(|_| (F::ZERO, F::ZERO)).collect(),
            last_sound: None,
        };
        clipper.step = clipper.design(cutoff, drive);
        clipper
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.state.len())
    }

    /// Changes the cutoff and drive, which glide to their new values.
    ///
    /// Sending the same value again does not restart its glide. A cutoff out of range is limited to
    /// it. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`NonFiniteControl`] if the cutoff is NaN or infinite, and nothing changes.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_nonlinear::{DiodeClipper, DiodeClipperControls};
    /// # use tutti_units::{Hz, SampleRate, Samples};
    /// # let rate = SampleRate::new(192_000.0).unwrap();
    /// # let mut clipper = DiodeClipper::<f32>::new(ChannelCount::MONO, rate, Samples::new(960));
    /// let bright = DiodeClipperControls { cutoff: Hz::new(8_000.0), ..DiodeClipperControls::DEFAULT };
    /// assert!(clipper.retarget(&bright).is_ok());
    /// let bad = DiodeClipperControls { cutoff: Hz::new(f64::NAN), ..DiodeClipperControls::DEFAULT };
    /// assert!(clipper.retarget(&bad).is_err());
    /// ```
    pub fn retarget(&mut self, controls: &DiodeClipperControls) -> Result<(), NonFiniteControl> {
        let cutoff = F::from_unit(controls.clamped_cutoff(self.rate)?);
        let drive = F::from_design(controls.drive.get().to_amplitude().get());
        self.cutoff.retarget_by(cutoff, Steps::Fixed(self.steps));
        self.drive.retarget_by(drive, Steps::Fixed(self.steps));
        Ok(())
    }

    /// Changes the settings and refuses nothing.
    ///
    /// An infinite cutoff goes to the end on its side and a NaN to the default. It does not
    /// allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_nonlinear::{DiodeClipper, DiodeClipperControls};
    /// # use tutti_units::{Hz, SampleRate, Samples};
    /// # let rate = SampleRate::new(192_000.0).unwrap();
    /// # let mut clipper = DiodeClipper::<f32>::new(ChannelCount::MONO, rate, Samples::new(960));
    /// let bad = DiodeClipperControls { cutoff: Hz::new(f64::NAN), ..DiodeClipperControls::DEFAULT };
    /// clipper.retarget_clamped(&bad); // the cutoff is 5 kHz
    /// ```
    pub fn retarget_clamped(&mut self, controls: &DiodeClipperControls) {
        let cutoff = F::from_unit(controls.clamped_cutoff_total(self.rate));
        let drive = F::from_design(controls.drive.get().to_amplitude().get());
        self.cutoff.retarget_by(cutoff, Steps::Fixed(self.steps));
        self.drive.retarget_by(drive, Steps::Fixed(self.steps));
    }

    /// Sets the cutoff and drive to their new values at once.
    ///
    /// Call it after the first [`retarget`](Self::retarget), so the first block does not glide from
    /// the default.
    pub fn jump_to_target(&mut self) {
        self.cutoff.jump_to_target();
        self.drive.jump_to_target();
        self.step = self.design(self.cutoff.now(), self.drive.now());
    }

    /// Discharges the capacitor. The settings are kept and their glides end. The position in the
    /// 16-frame step is kept.
    pub fn reset(&mut self) {
        self.state.fill((F::ZERO, F::ZERO));
        self.last_sound = None;
        self.jump_to_target();
    }

    /// Moves the glides on by `frames` of silence without processing them, in constant time.
    ///
    /// Call it for skipped frames: it discharges the capacitor, so that nothing heard before
    /// sounds again. [`reset`](Self::reset) and then this leave the clipper as that much silent
    /// input leaves one whose capacitor is at rest.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_nonlinear::{DiodeClipper, DiodeClipperControls};
    /// # use tutti_units::{Hz, SampleRate, Samples};
    /// # let rate = SampleRate::new(192_000.0).unwrap();
    /// # let mut clipper = DiodeClipper::<f32>::new(ChannelCount::MONO, rate, Samples::new(960));
    /// clipper.reset();
    /// clipper.advance(Samples::new(192_000)); // a second of silence, skipped
    /// ```
    pub fn advance(&mut self, frames: Samples) {
        let n = frames.get();
        if n == 0 {
            return;
        }
        let cutoff = self.cutoff.block(frames);
        let drive = self.drive.block(frames);
        // The first frame of the skip that starts a chunk, and the last one that does.
        let first = (CHUNK - self.into) % CHUNK;
        let before: f64 = self.step.g.into();
        if first < n {
            let last = first + (n - 1 - first) / CHUNK * CHUNK;
            self.step = self.design(cutoff.value_at(last), drive.value_at(last));
        }
        // A glide goes one way, so its ends bound the steps between them.
        self.note_prewarps([before, self.step.g.into()]);
        self.into = (self.into + n % CHUNK) % CHUNK;
        self.state.fill((F::ZERO, F::ZERO));
        self.last_sound = None;
    }

    /// Returns no latency: each output depends on that frame's input.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the circuit rings after a full-scale input stops, to within `floor`.
    ///
    /// It is [`tail_at`](Self::tail_at) of the current settings. `floor` is usually
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR).
    ///
    /// See [`tail_at`](Self::tail_at) for an example.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        self.tail_for(
            Hz::new(self.cutoff.target().into()),
            self.drive.target().into(),
            floor,
        )
    }

    /// Returns what [`tail`](Self::tail) would say with `controls`, without applying them.
    ///
    /// The figure holds for input within full scale (1 V at 0 dB drive), including while settings
    /// glide. It returns [`Tail::Unknown`] for a cutoff that is not finite.
    ///
    /// It does not allocate. A first call for new settings solves the circuit some tens of times
    /// (10 to 15 microseconds in a release build) and keeps the answer, so once per block is fine.
    ///
    /// # Examples
    ///
    /// A lower cutoff rings longer:
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_nonlinear::{DiodeClipper, DiodeClipperControls};
    /// # use tutti_units::{Hz, SampleRate, Samples};
    /// # let rate = SampleRate::new(192_000.0).unwrap();
    /// # let mut clipper = DiodeClipper::<f32>::new(ChannelCount::MONO, rate, Samples::new(960));
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::Tail;
    ///
    /// let dark = DiodeClipperControls { cutoff: Hz::new(100.0), ..DiodeClipperControls::DEFAULT };
    /// let Tail::Finite(long) = clipper.tail_at(&dark, TAIL_FLOOR) else { panic!() };
    /// let Tail::Finite(short) = clipper.tail(TAIL_FLOOR) else { panic!() };
    /// assert!(long.get() > short.get());
    /// ```
    // With no input the trapezoid's state `p` steps `p' = 2 h(p) - p`, `h(q)` the root `u` of
    // `(1 + g) u + g beta sinh u = q` and the output, so `|p|` never grows, whatever the cutoff
    // does from frame to frame. A bound `P` on `|p|` is followed down until `h(P)` is under the
    // floor. While the diodes conduct hard, `h(p)` is small beside `p` and `p` alternates, losing
    // about `2 h(p)` a frame; once they let go it decays by the linear circuit's pole
    // `(1 - g') / (1 + g')`, `g' = (1 + beta) g`.
    //
    // The tail is the longest of:
    //
    // - the linear circuit's decay to the floor at `controls`, for a signal under the diodes'
    //   knee, with one frame for the first frame of the response, which is not on the geometric
    //   decay, and one for the stiff mode of a pair that conducts at all;
    // - the frames from `P = X max(1, g)` at `controls`, `X` the drive's peak in units of `u`,
    //   which no input within full scale takes `|p|` past; with `g` over 1 an input that
    //   alternates each frame winds `p` up to it;
    // - the frames from the state the last sound left, what an earlier drive or cutoff left in it
    //   included, at every cutoff in force since then, the one in force now and that of
    //   `controls`.
    #[must_use]
    pub fn tail_at(&self, controls: &DiodeClipperControls, floor: Db) -> Tail {
        let drive = controls.drive.get().to_amplitude().get();
        controls
            .clamped_cutoff(self.rate)
            .map_or(Tail::Unknown, |cutoff| self.tail_for(cutoff, drive, floor))
    }

    fn tail_for(&self, cutoff: Hz, drive: f64, floor: Db) -> Tail {
        // A cutoff is limited to 0.4 of the rate, under Nyquist, so it has a prewarp.
        let Ok(to) = prewarp(cutoff, self.rate) else {
            return Tail::Unknown;
        };
        let x = drive * SCALE;
        // The floor's level in units of `u`: a solve, so only a figure worked out asks it.
        let level = || floor.to_amplitude().get() * steady(x);
        let aimed = match self.aimed.get() {
            Some((of, at, tail)) if of == [to, x] && at == floor => tail,
            _ => {
                let pole = (1.0 - (1.0 + BETA) * to) / (1.0 + (1.0 + BETA) * to);
                let linear = ring(pole.abs(), floor)
                    .to_samples_ceil()
                    .get()
                    .saturating_add(2);
                let hot = unwind(x * <f64 as Real>::max(to, 1.0), level(), [to, to]);
                let tail = Tail::Finite(Samples::new(linear)).max(hot);
                self.aimed.set(Some(([to, x], floor, tail)));
                tail
            }
        };
        // The prewarps from those of the step in force and of the ramp to the one asked for.
        let ramped = self.design(self.cutoff.now(), self.drive.now());
        let now = [self.step.g.into(), ramped.g.into()];
        // Counted from where the sound stopped, not from the state as it is now: the figure then
        // does not shorten as silence goes by. It is worked out over every prewarp since, those
        // of settings passed through too.
        let (from, then, silent_frames) = self.last_sound.map_or((0.0, [to; 2], 0), |s| {
            (s.state, s.prewarps, s.silent_frames)
        });
        let prewarps = now.into_iter().chain(then);
        let low = prewarps.clone().fold(to, <f64 as Real>::min);
        let high = prewarps.fold(to, <f64 as Real>::max);
        let later = |tail: Tail| match tail {
            Tail::Finite(frames) => Tail::Finite(Samples::new(frames.get() + silent_frames)),
            other => other,
        };
        // With the cutoff at rest, a state within what the controls wind it to is counted by
        // `aimed`: the usual case, which solves nothing.
        if low == to && high == to && from <= x * <f64 as Real>::max(to, 1.0) {
            return later(aimed);
        }
        later(aimed.max(self.left_of(from, [low, high], x, floor, &level)))
    }

    /// The figure from a state within `from` under the prewarps of `range`, or from one up to 4
    /// times it kept from an earlier ask: a longer figure, so still a bound.
    fn left_of(
        &self,
        from: f64,
        [low, high]: [f64; 2],
        x: f64,
        floor: Db,
        level: &dyn Fn() -> f64,
    ) -> Tail {
        if let Some(([p, l, h, of], at, tail)) = self.left.get()
            && (at, of) == (floor, x)
            && (l..=h).contains(&low)
            && (l..=h).contains(&high)
            && from <= p
            && 4.0 * from >= p
        {
            return tail;
        }
        // Outward to a step of a quarter octave of the prewarp and of an octave of the state, so
        // that a ramp and a state that rings down ask again only at each step.
        let quarter = |g: f64, up: fn(f64) -> f64| {
            <f64 as Real>::powf(2.0, up(4.0 * <f64 as Real>::log2(g)) / 4.0)
        };
        let low = quarter(low, <f64 as Real>::floor);
        let high = quarter(high, <f64 as Real>::ceil);
        let p = if from > 0.0 {
            <f64 as Real>::powf(2.0, <f64 as Real>::ceil(<f64 as Real>::log2(from)))
        } else {
            0.0
        };
        let tail = unwind(p, level(), [low, high]);
        self.left.set(Some(([p, low, high, x], floor, tail)));
        tail
    }

    /// Widens the prewarps since the last sound to take in `prewarps`.
    fn note_prewarps(&mut self, prewarps: [f64; 2]) {
        if let Some(last) = &mut self.last_sound {
            let [low, high] = &mut last.prewarps;
            for g in prewarps {
                *low = <f64 as Real>::min(*low, g);
                *high = <f64 as Real>::max(*high, g);
            }
        }
    }

    /// The largest state of any channel.
    fn largest_state(&self) -> f64 {
        self.state.iter().fold(0.0, |p, state| {
            <f64 as Real>::max(p, <F as Into<f64>>::into(state.1).abs())
        })
    }

    /// The coefficients at a cutoff in hertz and a drive amplitude.
    fn design(&self, cutoff: F, drive: F) -> Step<F> {
        let rate = F::from_unit(self.rate);
        let g = (F::PI * cutoff / rate).tan();
        Step::new(g, drive * F::from_design(SCALE))
    }

    /// Turns the block's input into its output, each channel through the circuit.
    ///
    /// The output is the capacitor voltage in volts. It does not allocate. The result does not
    /// depend on how the sound is cut into blocks.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's input or output is not the clipper's width. Nothing
    /// is processed then.
    ///
    /// See [`DiodeClipper`] for an example.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        let cutoff = self.cutoff.block(frames);
        let drive = self.drive.block(frames);
        let (input, mut output) = block.split();
        let frames = frames.get();
        let mut start = 0;
        // The step in force, unless the block starts with a new one.
        let mut used: Option<[f64; 2]> = None;
        while start < frames {
            if self.into == 0 {
                self.step = self.design(cutoff.value_at(start), drive.value_at(start));
            }
            let g: f64 = self.step.g.into();
            used = Some(used.map_or([g, g], |[low, high]| {
                [<f64 as Real>::min(low, g), <f64 as Real>::max(high, g)]
            }));
            let end = (start + CHUNK - self.into).min(frames);
            let step = self.step;
            let (pairs, last) = self.state.as_chunks_mut::<2>();
            for (i, pair) in pairs.iter_mut().enumerate() {
                step.side_by_side(pair, 2 * i, &input, &mut output, start..end);
            }
            if let [state] = last {
                let state = core::array::from_mut(state);
                step.side_by_side(state, width.count() - 1, &input, &mut output, start..end);
            }
            self.into = (self.into + end - start) % CHUNK;
            start = end;
        }
        for state in &mut self.state {
            if !(state.0.is_finite() && state.1.is_finite()) {
                *state = (F::ZERO, F::ZERO);
            }
        }
        let frames_with_sound = input
            .iter()
            .filter_map(|plane| plane.iter().rposition(|&x| x != F::ZERO))
            .max();
        // A block of no frames has used no step.
        if let Some(used) = used {
            if let Some(last) = frames_with_sound {
                self.last_sound = Some(LastSound {
                    state: self.largest_state(),
                    prewarps: used,
                    silent_frames: frames - 1 - last,
                });
            } else {
                self.note_prewarps(used);
            }
        }
        Ok(())
    }
}

impl<F: Float> StatefulProcessor for DiodeClipper<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.cutoff.is_moving() || self.drive.is_moving()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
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
