use alloc::boxed::Box;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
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

/// The gain into a [`DiodeClipper`], in decibels over 1 V per unit of signal: from
/// [`MIN`](Self::MIN) (-60 dB) to [`MAX`](Self::MAX) (+60 dB), the range the Newton solve's residual
/// is stated over.
///
/// [`new`](Self::new) refuses a value outside it, and NaN, and never clamps;
/// [`clamped`](Self::clamped) limits a live value to it.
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
    /// The highest drive: +60 dB, a source of 1000 V into the clipper's volts, where the diode
    /// voltage in units of `n V_T` reaches about 19.
    pub const MAX: Self = Self(Db::new(60.0));
    /// +12 dB, the [`DiodeClipperControls::DEFAULT`] drive.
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

/// The controls of a [`DiodeClipper`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiodeClipperControls {
    /// The corner frequency of the resistor-capacitor low-pass, `1 / (2 pi R C)`: the circuit
    /// behaves as this low-pass for signals too small to switch the diodes on.
    ///
    /// A finite value is limited to [`MIN_CUTOFF`](Self::MIN_CUTOFF) up to
    /// [`MAX_CUTOFF_FRACTION`](Self::MAX_CUTOFF_FRACTION) of the rate the clipper runs at (the
    /// prewarp `tan(pi f_c / f_s)` diverges at the Nyquist frequency); the upper bound depends on
    /// the rate, which is not known where the controls are written, so it is limited when the
    /// clipper reads them. A value that is not finite is refused by [`DiodeClipper::retarget`];
    /// [`DiodeClipper::retarget_clamped`] limits an infinity to the nearest bound and reads a NaN as
    /// the [`DEFAULT`](Self::DEFAULT) cutoff.
    pub cutoff: Hz,
    /// The gain into the circuit; in range by its type.
    pub drive: ClipperDrive,
}

impl DiodeClipperControls {
    /// The lowest cutoff: 20 Hz, the bottom of the audible band. A lower corner makes the circuit
    /// ring longer than the tail it reports is meant to cover (about 55 ms to -60 dB at 20 Hz).
    pub const MIN_CUTOFF: Hz = Hz::new(20.0);
    /// The highest cutoff as a fraction of the rate the clipper runs at: 0.4.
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
}

/// A model of a diode clipper, of any width in the float `F`: every channel a resistor and a
/// capacitor with an antiparallel pair of diodes across the capacitor, after Yeh, Abel and Smith
/// (2007). The resistor is 2.2 kOhm and the diodes are 1N4148 (`I_s` 2.52 nA, `n` 1.752). The
/// cutoff is the corner `1 / (2 pi R C)` of the resistor and the capacitor, which sets `C`.
///
/// The output is the capacitor voltage in volts, 1 V a unit of signal at 0 dB drive.
///
/// A diode creates harmonics that fold at a low rate, so build the clipper for an oversampled rate and
/// filter with an [`Oversampler`](tutti_dsp_fir::Oversampler). The cutoff and the drive are
/// [`Ramp`]s the clipper owns: [`retarget`](Self::retarget) aims them at new values, which they reach
/// in the `steps` the clipper was built with, in a line that does not depend on how the stream is cut
/// into blocks.
///
/// In `f32` the clipper follows the `f64` one to about `2e-5` of the output's peak at ordinary
/// cutoffs and to about `3e-4` at 0.4 of the rate and +40 dB, where the prewarp `tan` near the
/// Nyquist frequency is the least conditioned step.
///
/// A channel whose state holds a NaN or an infinity after a block is reset after that block: the
/// block that wrote it is passed on and the next one starts from the discharged capacitor.
///
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process) allocates nothing.
///
/// # The circuit
///
/// A source `v_in` drives a resistor `R` into a capacitor `C` in parallel with two diodes
/// of opposite polarity (Yeh, Abel and Smith 2007, "Simplified, physically-informed models of
/// distortion and overdrive guitar effects pedals"). With the Shockley diode current
/// `I_s (exp(v / n V_T) - 1)` the pair carries `2 I_s sinh(v / n V_T)`, and the voltage `v`
/// across the capacitor obeys
///
/// ```text
/// C dv/dt = (v_in - v) / R - 2 I_s sinh(v / (n V_T))
/// ```
///
/// # The dimensionless form
///
/// With `u = v / (n V_T)`, `x = v_in / (n V_T)`, `w_c = 1 / (R C)` and
/// `beta = 2 R I_s / (n V_T)` the equation is
///
/// ```text
/// du/dt = w_c (x - u - beta sinh u)
/// ```
///
/// so the circuit is one dimensionless number, `beta`, and a rate. The parameters are the
/// 1N4148 fit of the paper (`I_s` 2.52 nA, `n` 1.752), the thermal voltage at 300 K
/// (25.85 mV) and `R` 2.2 kOhm, which give `beta` about `2.4e-4`. The user sets the RC
/// corner `f_c = w_c / 2 pi` ([`DiodeClipperControls::cutoff`]) and a drive
/// ([`ClipperDrive`]) that scales the signal before the circuit: one unit of
/// signal at 0 dB is 1 V, and the output is the capacitor voltage in the same
/// unit (volts). No electrical quantity is a unit type here, so these are named constants.
///
/// **Small signal.** `sinh u` is `u` for small `u`, so the equation is a one-pole low-pass of
/// corner `(1 + beta) f_c`: the diodes add a conductance of `beta` times the resistor's.
///
/// **Static limit.** At `w_c` far above the signal `du/dt` is small and `x = u + beta sinh u`.
/// With `sinh u ~ e^u / 2` (an error of `beta e^-u / 2` in the equation, at most `beta / 2`
/// in `u` for `u >= 0`) the solution is `u = x - omega(x + ln(beta / 2))`, with `omega` the
/// Wright omega function (`omega + ln omega = x`). The derivation above is the clipper's own.
///
/// # The discretization
///
/// The trapezoidal rule with the step prewarped to the corner, `g = tan(pi f_c / f_s)`
/// (`f_s` the rate the clipper runs at), so the linear circuit's corner is `f_c` exactly in the
/// analog-to-digital map `s = (2 f_s) (z - 1) / (z + 1)`. With `F(u) = x - u - beta sinh u`
///
/// ```text
/// u[n] = u[n-1] + g (F[n-1] + F[n])        i.e.   a u + g beta sinh u = p + g x[n],
/// a = 1 + g,   p = u[n-1] + g F[n-1]
/// ```
///
/// and the state is `p`, recomputed from each solution as `p = u + g F(u)`, so rounding
/// does not accumulate in it. The linear case is the
/// one-pole low-pass of `g`, whose gain is `1 / sqrt(1 + (tan(pi f / f_s) / g)^2)` and whose
/// impulse response is positive and sums to 1 for `g <= 1`.
///
/// # The closed-form seed
///
/// The step equation is `a u + g beta sinh u = q` with `q = p + g x`; with `b = g beta / 2` and
/// `sinh u ~ e^u / 2` it is `a u + b e^u = q`. Put `z = (b / a) e^u`: then `u = q / a - z` and
/// `z e^z = (b / a) e^(q / a)`, so
///
/// ```text
/// z = omega(q / a + ln(b / a)),     u_seed = q / a - z
/// ```
///
/// (for `z > 1` the form `u_seed = ln z + ln(a / b)` avoids the cancellation of `q / a - z`).
/// The step is odd in `q`, and the seed is taken for `|q|` (where the root is at least 0, so
/// a seed below 0 reads 0) with the sign restored. The static
/// limit above is the step with `g -> infinity`.
///
/// The seed leaves a residual of `b e^-u` (the dropped half of `sinh`), so its error in `u` is
/// at most `e_0 = (b / a) e^-u / (1 + (b / a) e^u)`, under `beta / 2` for every `g`. Newton's
/// recurrence `e' <= (M / 2m) e^2` has `M / m = (b/a) e^u / (1 + (b/a) e^u) < 1`, so one step
/// leaves at most `(b / a)^3 / 2 < 1e-12` (at `u` near 0) and the [`NEWTON_CAP`] of two steps
/// leaves under `1e-24`: below the rounding of `f64`. The residual of the discretized equation
/// after the cap is that rounding, at every `g` and every drive in
/// [`ClipperDrive::MIN`]`..=`[`ClipperDrive::MAX`].
///
/// The solver starts from the better of the seed and the previous sample's solution (the one
/// with the smaller residual): where the signal is slow the solution it follows is the closer.
///
/// [`NEWTON_CAP`]: crate::NEWTON_CAP
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_nonlinear::DiodeClipper;
/// use tutti_units::{SampleRate, Samples};
///
/// // At 192 kHz, with a drive ramp of 960 frames (5 ms).
/// let mut clipper = DiodeClipper::<f64>::new(
///     ChannelCount::MONO,
///     SampleRate::new(192_000.0).unwrap(),
///     Samples::new(960),
/// );
/// let input = [1.0f64; 256];
/// let mut output = [0.0f64; 256];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// clipper.process(&mut block).unwrap();
/// // A constant input of 1 at the default +12 dB drive is about 4 V; the diodes hold the output
/// // to under one volt (here between 0.4 and 1 V).
/// assert!(output[255] > 0.4 && output[255] < 1.0, "{}", output[255]);
/// ```
#[derive(Clone, Debug)]
pub struct DiodeClipper<F: Float> {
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
    /// Each channel's last solution `u` and the trapezoid's state `p`.
    state: Box<[(F, F)]>,
}

impl<F: Float> DiodeClipper<F> {
    /// A clipper of `width` channels running at `rate`, at [`DiodeClipperControls::DEFAULT`]. A
    /// new cutoff or drive reached by [`retarget`](Self::retarget) takes `steps` frames to
    /// arrive. Allocates. Do not call it from the audio thread.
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
            state: (0..width.count()).map(|_| (F::ZERO, F::ZERO)).collect(),
        };
        clipper.step = clipper.design(cutoff, drive);
        clipper
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.state.len())
    }

    /// Aims the cutoff and the drive at `controls`: they move in a line from where they are over
    /// the clipper's `steps`. A value that is already the target leaves its ramp as it is. A
    /// cutoff outside [`MIN_CUTOFF`](DiodeClipperControls::MIN_CUTOFF) up to 0.4 of the rate is
    /// limited to it. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`NonFiniteControl`] for a cutoff that is NaN or infinite; nothing changes then.
    pub fn retarget(&mut self, controls: &DiodeClipperControls) -> Result<(), NonFiniteControl> {
        let cutoff = F::from_unit(controls.clamped_cutoff(self.rate)?);
        let drive = F::from_design(controls.drive.get().to_amplitude().get());
        self.cutoff.retarget_by(cutoff, Steps::Fixed(self.steps));
        self.drive.retarget_by(drive, Steps::Fixed(self.steps));
        Ok(())
    }

    /// As [`retarget`](Self::retarget) with the cutoff moved into its range whatever it is: an
    /// infinity reads as the bound on its side and a NaN as the default cutoff
    /// ([`DiodeClipperControls::DEFAULT`]), so no controls are refused. A cutoff that
    /// [`retarget`](Self::retarget) accepts takes effect as it does there. Allocates nothing.
    pub fn retarget_clamped(&mut self, controls: &DiodeClipperControls) {
        let cutoff = F::from_unit(controls.clamped_cutoff_total(self.rate));
        let drive = F::from_design(controls.drive.get().to_amplitude().get());
        self.cutoff.retarget_by(cutoff, Steps::Fixed(self.steps));
        self.drive.retarget_by(drive, Steps::Fixed(self.steps));
    }

    /// Sets the cutoff and the drive to their targets at once, without ramping. Call it after the
    /// first [`retarget`](Self::retarget) so the first block does not start from the default.
    pub fn jump_to_target(&mut self) {
        self.cutoff.jump_to_target();
        self.drive.jump_to_target();
        self.step = self.design(self.cutoff.now(), self.drive.now());
    }

    /// Back to rest: the capacitor is discharged. The signal state alone is cleared: the cutoff and
    /// the drive keep their ramps, and the position in the chunk of 16 frames and the chunk's
    /// coefficients keep their values.
    pub fn reset(&mut self) {
        self.state.fill((F::ZERO, F::ZERO));
    }

    /// Moves the ramps of the cutoff and the drive and the position in the chunk of 16 frames on as `frames` frames of
    /// processing would, in a time that does not depend on `frames`, without touching the capacitor.
    /// Call it for the frames a node skips: [`reset`](Self::reset) and then `advance(n)` leave the
    /// stage as `n` frames of silent input leave one whose the capacitor is at rest.
    pub fn advance(&mut self, frames: Samples) {
        let n = frames.get();
        if n == 0 {
            return;
        }
        let cutoff = self.cutoff.block(frames);
        let drive = self.drive.block(frames);
        // The first frame of the skip that starts a chunk, and the last one that does.
        let first = (CHUNK - self.into) % CHUNK;
        if first < n {
            let last = first + (n - 1 - first) / CHUNK * CHUNK;
            self.step = self.design(cutoff.value_at(last), drive.value_at(last));
        }
        self.into = (self.into + n % CHUNK) % CHUNK;
    }

    /// The processing latency: none. The output at a frame depends on that frame's input.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the circuit rings after a full-scale input stops, until it is `floor` down from
    /// its peak, for the controls it is aimed at: [`tail_at`](Self::tail_at) of the targets.
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) is the usual `floor`.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        self.tail_for(
            Hz::new(self.cutoff.target().into()),
            self.drive.target().into(),
            floor,
        )
    }

    /// The tail the clipper would report if `controls` were taken, without changing it.
    /// [`Tail::Unknown`] for a cutoff that is not finite, which [`retarget`](Self::retarget)
    /// refuses.
    ///
    /// With the prewarp `g = tan(pi f_c / f_s)` the tail is the sum of:
    ///
    /// - the linear circuit's decay to the floor: the pole `(1 - g') / (1 + g')`, `g' = (1 + beta)
    ///   g`, which is all a signal under the diodes' knee rings;
    /// - the stiff mode of a conducting pair: with the diodes on, the trapezoid's pole at the
    ///   operating point `g (1 + beta cosh u)` is near `-1`, and `u` leaves its peak `u_p` (the
    ///   root of `u + beta sinh u = x` for the input `x` at full scale, which is `x - omega(x +
    ///   ln(beta / 2))` by [`wright_omega()`]) by that alternating mode for `6 u_p g / (1 + g)`
    ///   frames more, measured at most 0.7 of that over cutoffs from 20 Hz to 0.4 of the rate and
    ///   drives from -40 dB to +60 dB.
    ///
    /// The decay is counted one frame past the geometric decay (the first frame of the response is not
    /// on it), and the stiff mode's frames are rounded up, so at least one while the diodes conduct at
    /// all. The figure is for an input of at most full scale (1 V at 0 dB drive).
    #[must_use]
    pub fn tail_at(&self, controls: &DiodeClipperControls, floor: Db) -> Tail {
        let drive = controls.drive.get().to_amplitude().get();
        controls
            .clamped_cutoff(self.rate)
            .map_or(Tail::Unknown, |cutoff| self.tail_for(cutoff, drive, floor))
    }

    fn tail_for(&self, cutoff: Hz, drive: f64, floor: Db) -> Tail {
        // A cutoff is limited to 0.4 of the rate, under Nyquist, so it has a prewarp.
        let Ok(g) = prewarp(cutoff, self.rate) else {
            return Tail::Unknown;
        };
        let linear = (1.0 + BETA) * g;
        let pole = ((1.0 - linear) / (1.0 + linear)).abs();
        let x = drive * SCALE;
        let peak = x - wright_omega(x + <f64 as Real>::ln(BETA / 2.0));
        let stiff = 6.0 * peak.max(0.0) * g / (1.0 + g);
        let frames = ring(pole, floor).to_samples_ceil().get();
        // `as` saturates, and a figure that is not a number is no frames.
        Tail::Finite(Samples::new(
            frames
                .saturating_add(1)
                .saturating_add(<f64 as Real>::ceil(stiff) as usize),
        ))
    }

    /// The coefficients at a cutoff in hertz and a drive amplitude.
    fn design(&self, cutoff: F, drive: F) -> Step<F> {
        let rate = F::from_unit(self.rate);
        let g = (F::PI * cutoff / rate).tan();
        Step::new(g, drive * F::from_design(SCALE))
    }

    /// Runs channel `c` of the block's input through the circuit into channel `c` of its output;
    /// the output is the capacitor voltage in volts, 1 V a unit of signal. Allocates nothing.
    ///
    /// The coefficients are recomputed every 16 frames, counted from [`new`](Self::new) over
    /// everything processed and [`advance`](Self::advance)d, so the output is the same however the
    /// signal is split into blocks.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the clipper's width. Nothing is
    /// processed then.
    pub fn process(&mut self, block: &mut Block<'_, F>) -> Result<(), BlockMismatch> {
        let width = self.width();
        block.check_channels(width, width)?;
        let frames = block.frames();
        let cutoff = self.cutoff.block(frames);
        let drive = self.drive.block(frames);
        let (input, mut output) = block.split();
        let frames = frames.get();
        let volts = F::from_design(1.0 / SCALE);
        let mut start = 0;
        while start < frames {
            if self.into == 0 {
                self.step = self.design(cutoff.value_at(start), drive.value_at(start));
            }
            let end = (start + CHUNK - self.into).min(frames);
            let step = self.step;
            for (c, state) in self.state.iter_mut().enumerate() {
                let x = &input.plane(c)[start..end];
                let y = &mut output.plane_mut(c)[start..end];
                for (y, &x) in y.iter_mut().zip(x) {
                    let (u, p) = *state;
                    let x = step.gain * x;
                    let q = p + step.g * x;
                    let u = newton_warm::<F, NEWTON_CAP>(|u| step.residual(q, u), step.seed(q), u);
                    *state = (u, step.state(u, x));
                    *y = u * volts;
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
