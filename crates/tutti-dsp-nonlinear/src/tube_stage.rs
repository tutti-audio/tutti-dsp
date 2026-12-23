use alloc::boxed::Box;

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::{Ramp, Steps};
use tutti_dsp_section::{FirstOrder, FirstOrderState, Section};
use tutti_units::{Db, Hz, Latency, Real, SampleRate, Samples, Tail, Unit};

use crate::newton;

/// The frames a coefficient set (the drive's gain) holds for: a control grid of the
/// oversampled stream, counted from `new` over the frames processed and advanced, so the render
/// does not depend on where blocks fall.
const CHUNK: usize = 16;
/// The highest coupling corner, as a fraction of Nyquist: 0.5, which keeps the blocker's prewarped
/// corner away from its pole at Nyquist.
const CORNER_CEILING: f64 = 0.5;

/// Koren's amplification factor `mu` of the 12AX7.
const MU: f64 = 100.0;
/// Koren's exponent `Ex`.
const EX: f64 = 1.4;
/// Koren's current coefficient `KG1`.
const KG1: f64 = 1060.0;
/// Koren's knee `Kp`.
const KP: f64 = 600.0;
/// Koren's `KVB`, the plate voltage's contribution to the knee, volts squared.
const KVB: f64 = 300.0;
/// The supply `B+`, volts.
const SUPPLY: f64 = 250.0;
/// The plate load `R_p`, ohms.
const PLATE_LOAD: f64 = 100_000.0;
/// The cathode resistor `R_k`, ohms.
const CATHODE_RESISTOR: f64 = 1_500.0;
/// The volts one unit of signal is at 0 dB drive.
const FULL_SCALE: f64 = 1.0;

/// The Newton steps of every solve, 4: the iteration from the seed leaves `2.8e-10` V at this
/// cap, against `4e-4` V at three (the measured sweep of the tests).
pub(crate) const TUBE_NEWTON_CAP: usize = 4;

/// The corner of the output coupling capacitor, 10 Hz: below the audible range, with a time constant
/// of about 16 ms (`1 / (2 pi 10 Hz)`). At a sample rate under 40 Hz it is limited to a quarter of
/// the rate.
pub const COUPLING_CORNER: Hz = Hz::new(10.0);

/// The gain into a [`TubeStage`], in decibels over 1 V per unit of signal: from
/// [`MIN`](Self::MIN) (-60 dB) to [`MAX`](Self::MAX) (+30 dB, a grid swing of 31.6 V), the range
/// the Newton solve was measured over.
///
/// [`new`](Self::new) refuses a value outside it, and NaN, and never clamps.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(
    what = "a drive from -60 dB to +30 dB",
    valid = |raw| raw.get() >= -60.0 && raw.get() <= 30.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct TubeDrive(Db);

impl TubeDrive {
    /// The lowest drive: -60 dB.
    pub const MIN: Self = Self(Db::new(-60.0));
    /// The highest drive: +30 dB, a grid swing of 31.6 V.
    pub const MAX: Self = Self(Db::new(30.0));
    /// +6 dB, the [`TubeStageControls::DEFAULT`] drive: a 2 V grid swing against the rest
    /// bias of about -1.2 V.
    pub const DEFAULT: Self = Self(Db::new(6.0));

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

/// The controls of a [`TubeStage`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TubeStageControls {
    /// The gain into the tube; in range by its type.
    pub drive: TubeDrive,
}

impl TubeStageControls {
    /// The drive [`TubeDrive::DEFAULT`].
    pub const DEFAULT: Self = Self {
        drive: TubeDrive::DEFAULT,
    };
}

impl Default for TubeStageControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// 0 for a finite `x` and NaN for a NaN or an infinity, which the solve alone would read as a
/// cut-off tube or saturate: added to the plate's output, it passes a non-finite input on.
#[inline(always)]
#[expect(
    clippy::eq_op,
    reason = "`x - x` is 0 for a finite `x` and NaN for a NaN or an infinity, the one test of is_finite"
)]
fn non_finite<F: Float>(x: F) -> F {
    x - x
}

/// The 12AX7 stage's constants in the float `F`: the plate current of Koren's model and the
/// load line it sits on.
#[derive(Clone, Copy, Debug)]
struct Triode<F: Float> {
    inv_mu: F,
    ex: F,
    inv_ex: F,
    /// `2 / KG1`: the current scale with the `1 + sgn` factor of a conducting tube.
    scale: F,
    kp: F,
    inv_kp: F,
    kvb: F,
    sqrt_kvb: F,
    supply: F,
    load: F,
    /// `B+^(1 / Ex)`.
    supply_root: F,
    /// `kappa = (R_p 2 / KG1)^(-1 / Ex)`.
    kappa: F,
}

impl<F: Float> Triode<F> {
    fn new() -> Self {
        Self {
            inv_mu: F::from_design(1.0 / MU),
            ex: F::from_design(EX),
            inv_ex: F::from_design(1.0 / EX),
            scale: F::from_design(2.0 / KG1),
            kp: F::from_design(KP),
            inv_kp: F::from_design(1.0 / KP),
            kvb: F::from_design(KVB),
            sqrt_kvb: F::from_design(<f64 as Real>::sqrt(KVB)),
            supply: F::from_design(SUPPLY),
            load: F::from_design(PLATE_LOAD),
            supply_root: F::from_design(<f64 as Real>::powf(SUPPLY, 1.0 / EX)),
            kappa: F::from_design(<f64 as Real>::powf(PLATE_LOAD * 2.0 / KG1, -1.0 / EX)),
        }
    }

    /// `softplus(z) = ln(1 + e^z)` and its slope, the logistic function, from one `exp(-|z|)`
    /// (at most 1, so neither form overflows).
    #[inline]
    fn softplus(z: F) -> (F, F) {
        let e = (-z.abs()).exp();
        let up = z >= F::ZERO;
        let sp = (if up { z } else { F::ZERO }) + e.ln_1p();
        let logistic = (if up { F::ONE } else { e }) / (F::ONE + e);
        (sp, logistic)
    }

    /// The plate current `I_p` in amperes and `dI_p / dV_pk`, at plate voltage `v` and grid
    /// voltage `vg`. `E1 > 0` exactly when `v > 0` (the logarithm is positive), and the
    /// `1 + sgn E1` factor is 2 there and 0 for `v <= 0`.
    #[inline]
    fn current(&self, v: F, vg: F) -> (F, F) {
        let s2 = self.kvb + v * v;
        let s = s2.sqrt();
        let (sp, logistic) = Self::softplus(self.kp * (self.inv_mu + vg / s));
        let e1 = v * self.inv_kp * sp;
        if e1 > F::ZERO {
            let de1 = sp * self.inv_kp - logistic * vg * v * v / (s2 * s);
            let root = e1.powf(self.ex - F::ONE);
            (self.scale * root * e1, self.scale * self.ex * root * de1)
        } else {
            (F::ZERO, F::ZERO)
        }
    }

    /// The load line `f(v) = v - B+ + R_p I_p` and its slope, at grid voltage `vg`.
    #[inline]
    fn residual(&self, vg: F, v: F) -> (F, F) {
        let (i, di) = self.current(v, vg);
        (v - self.supply + self.load * i, F::ONE + self.load * di)
    }

    /// `dI_p / dV_gk` at `(v, vg)` (`v > 0`).
    fn transconductance(&self, v: F, vg: F) -> F {
        let s = (self.kvb + v * v).sqrt();
        let (sp, logistic) = Self::softplus(self.kp * (self.inv_mu + vg / s));
        let e1 = v * self.inv_kp * sp;
        self.scale * self.ex * e1.powf(self.ex - F::ONE) * v * logistic / s
    }

    /// The saturated-tube seed for the grid voltage `vg`: see [`TubeStage`], "The solve". At most
    /// `B+`.
    #[inline]
    fn seed(&self, vg: F) -> F {
        let (sp, _) = Self::softplus(self.kp * (self.inv_mu + vg / self.sqrt_kvb));
        let scale = self.kappa / (sp * self.inv_kp);
        let first = self.supply_root * scale;
        if first >= self.supply || first.is_nan() {
            self.supply
        } else {
            let mut v = first;
            for _ in 0..2 {
                v = (self.supply - v).powf(self.inv_ex) * scale;
            }
            v.min(self.supply)
        }
    }

    /// The plate voltage at grid voltage `vg`: `TUBE_NEWTON_CAP` Newton steps from the seed.
    #[inline]
    fn solve(&self, vg: F) -> F {
        newton::<F, TUBE_NEWTON_CAP>(|v| self.residual(vg, v), self.seed(vg))
    }
}

/// The rest point and the gain normalization of the stage, solved in `f64` when it is built.
#[derive(Clone, Copy, Debug)]
struct Operating {
    /// `V_gk` at rest, volts: `-I_p0 R_k`.
    grid: f64,
    /// `1 / (|A| FULL_SCALE)`: the output per plate volt.
    per_volt: f64,
}

impl Operating {
    /// The plate voltage at grid voltage `vg` by bisection of the load line over `0..=B+`, to
    /// the width of `f64`.
    fn load_line(triode: &Triode<f64>, vg: f64) -> f64 {
        let (mut lo, mut hi) = (0.0, SUPPLY);
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if triode.residual(vg, mid).0 > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    }

    fn solve() -> Self {
        let triode = Triode::<f64>::new();
        // `I_p R_k - V_k` falls as the bias `V_k` rises: bisect its zero over 0..=5 V.
        let (mut lo, mut hi) = (0.0, 5.0);
        for _ in 0..64 {
            let vk = 0.5 * (lo + hi);
            let plate = Self::load_line(&triode, -vk);
            if triode.current(plate, -vk).0 * CATHODE_RESISTOR > vk {
                lo = vk;
            } else {
                hi = vk;
            }
        }
        let grid = -0.5 * (lo + hi);
        let plate = Self::load_line(&triode, grid);
        let (_, di) = triode.current(plate, grid);
        let gain = triode.load * triode.transconductance(plate, grid) / (1.0 + triode.load * di);
        Self {
            grid,
            per_volt: 1.0 / (gain * FULL_SCALE),
        }
    }
}

/// A model of a 12AX7 triode gain stage, of any width in the float `F`: a common-cathode stage with a
/// bypassed cathode resistor, a plate load and a coupling capacitor at the output, after Koren (1996).
/// The supply is 250 V, the plate load 100 kOhm and the cathode resistor 1.5 kOhm.
///
/// The output is the plate voltage's change from its rest value, scaled so that a small signal at 0
/// dB drive passes with gain 1: the tube's inversion is undone, and silence gives 0. The drive
/// ([`TubeDrive`]) is decibels over 1 V of grid voltage per unit of signal.
///
/// A tube creates harmonics that fold at a low rate, so build the stage for an oversampled rate and
/// filter with an [`Oversampler`](tutti_dsp_fir::Oversampler). The drive is a [`Ramp`] the stage
/// owns: [`retarget`](Self::retarget) aims it at a new value, which it reaches in the `steps` the
/// stage was built with, in a line that does not depend on how the stream is cut into blocks.
///
/// The plate is asymmetric: a sine at the grid gains even harmonics as well as odd ones, which the
/// odd waveshaping [`Curve`](crate::Curve)s do not.
///
/// A NaN or an infinity in the input is passed on as a NaN, and a channel whose coupling capacitor
/// holds it after a block is reset after that block: the next one starts from the discharged
/// capacitor.
///
/// Everything is allocated in [`new`](Self::new); [`process`](Self::process) allocates nothing.
///
/// # The circuit
///
/// A triode with its grid driven, a plate load `R_p` to a supply `B+`, and a coupling
/// capacitor at the output. The plate current follows Koren's model (Koren 1996, "Improved
/// vacuum tube models for SPICE simulations"), with `V_gk` the grid-to-cathode and `V_pk` the
/// plate-to-cathode voltage:
///
/// ```text
/// E1 = (V_pk / Kp) ln(1 + exp(Kp (1 / mu + V_gk / sqrt(KVB + V_pk^2))))
/// I_p = (E1^Ex / KG1) (1 + sgn E1)
/// ```
///
/// The parameters are the 12AX7 set of Koren's paper (`mu` 100, `Ex` 1.4, `KG1` 1060, `Kp` 600,
/// `KVB` 300); the supply 250 V, the plate load 100 kOhm and the cathode resistor 1.5 kOhm are the
/// usual values of a 12AX7 gain stage and named constants of the implementation (`tutti_units` has
/// no volt or ohm unit, and the user sets a drive in decibels, not a circuit). The plate voltage is
/// the root of the load line
///
/// ```text
/// f(V_pk) = V_pk - B+ + R_p I_p(V_pk, V_gk) = 0
/// ```
///
/// # The stage
///
/// The cathode resistor is bypassed by a capacitor large enough that it carries the DC current
/// alone: the cathode sits at the rest voltage `V_k = I_p0 R_k` and the grid sees
/// `V_gk = -V_k + g x`, with `x` the input and `g` the drive's gain in volts per unit of
/// signal. The plate is memoryless in `V_gk` (the tube's capacitances are far above the audio
/// band), and a coupling capacitor of corner [`COUPLING_CORNER`] takes it to the output: the
/// first-order high-pass of [`FirstOrder::dc_blocker`]. The rest point `(V_gk, V_pk)` is
/// solved when the stage is built, by bisection on the self-bias condition `I_p R_k = -V_gk`
/// and on the load line.
///
/// **Normalization.** The output is `(V_p0 - V_pk) / (|A| 1 V)`, with `A = -g_m (r_p || R_p)`
/// the small-signal gain at the rest point: a small signal at drive 0 dB has gain 1 (the
/// stage's inversion is undone), `A = -R_p I_g / (1 + R_p I_v)` for `I_g = dI_p / dV_gk` and
/// `I_v = dI_p / dV_pk`.
///
/// # The solve
///
/// `I_p` rises with `V_pk` (`dI_p / dV_pk >= 0`; the tests sweep it), so `f` is
/// increasing with slope `f' = 1 + R_p I_v >= 1` and has one root, in `0 < V_pk <= B+`, and a
/// Newton iterate's distance from it is at most `|f|`. Newton from `V_pk = 0` or below, where the
/// tube is cut off and `f' = 1`, overshoots to `B+` and oscillates, so the start is the
/// closed-form **seed** of the saturated tube: positive where the tube conducts, and `B+` where it
/// does not.
///
/// With `z0 = Kp (1 / mu + V_gk / sqrt KVB)` (the exponent at `V_pk` small against `sqrt KVB`),
/// `a = softplus(z0) / Kp` and `c = R_p (2 / KG1) a^Ex`, the load line reads
/// `V + c V^Ex = B+`. With `c^(-1 / Ex) = kappa / a`, `kappa = (R_p 2 / KG1)^(-1 / Ex)` a
/// constant, its first approximation is `V = (B+ / c)^(1 / Ex) = B+^(1 / Ex) kappa / a` (the term
/// `c V^Ex` carries the load), refined by two steps of
/// `V <- ((B+ - V) / c)^(1 / Ex) = (B+ - V)^(1 / Ex) kappa / a`, a contraction of ratio
/// `V / (Ex (B+ - V))`. A seed past `B+` (the tube cut off) is `B+`.
///
/// The solver takes `TUBE_NEWTON_CAP` steps from the seed alone: the grid voltage fixes the
/// plate voltage, and a warm start from the previous sample is no better (the step from the
/// seed is the same whatever the signal did before, so the render is a function of each
/// sample alone). The cap is 4. The error is measured by the tests, sweeping `V_gk`
/// from -35 V to +35 V in 0.05 V steps: at worst `0.5` V after two steps, `4e-4` V after three
/// and `2.8e-10` V after four. The error in the solution bounds the residual `f` by `f'` times
/// it, and `f' >= 1` bounds the error by the residual.
///
/// The grid voltage is not bounded by a grid current (the tube's grid diode is not
/// modelled): a drive's peak reaches `V_gk` of `+/- 32` V, over which the Koren expression
/// stays smooth, and the plate current at the saturated seed's `V_pk` is the model's.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_nonlinear::{TubeDrive, TubeStage, TubeStageControls};
/// use tutti_units::{Db, SampleRate, Samples};
///
/// let mut stage = TubeStage::<f32>::new(
///     ChannelCount::MONO,
///     SampleRate::new(192_000.0).unwrap(),
///     Samples::new(960),
/// );
/// stage
///     .retarget(&TubeStageControls { drive: TubeDrive::new(Db::new(0.0)).unwrap() });
/// stage.jump_to_target();
///
/// // Ten periods of a 1 kHz sine of 1 mV: a small signal at 0 dB drive has gain 1.
/// let input: Vec<f32> = (0..1_920)
///     .map(|n| 0.001 * (core::f64::consts::TAU * f64::from(n) / 192.0).sin() as f32)
///     .collect();
/// let mut output = vec![0.0f32; input.len()];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// stage.process(&mut block).unwrap();
/// let peak = output[1_728..].iter().fold(0.0f32, |p, &y| p.max(y.abs()));
/// assert!((peak - 0.001).abs() < 2e-5, "{peak}");
/// ```
#[derive(Clone, Debug)]
pub struct TubeStage<F: Float> {
    triode: Triode<F>,
    /// The rest grid voltage and the plate voltage the solve gives at it, in `F`: the solve's own
    /// residual is in the rest, so silence gives exactly 0.
    rest: (F, F),
    /// The output per plate volt.
    per_volt: F,
    /// The coupling capacitor's first-order high-pass.
    coupling: FirstOrder<F>,
    /// The drive's amplitude.
    drive: Ramp<F>,
    steps: Samples,
    /// The grid volts per unit of signal, kept for the frames of the current chunk.
    gain: F,
    /// The frames into the current chunk, `0..CHUNK`.
    into: usize,
    /// Each channel's coupling high-pass.
    state: Box<[FirstOrderState<F>]>,
}

impl<F: Float> TubeStage<F> {
    /// A stage of `width` channels running at `rate`, at [`TubeStageControls::DEFAULT`]. A new
    /// drive reached by [`retarget`](Self::retarget) takes `steps` frames to arrive. Allocates. Do
    /// not call it from the audio thread.
    #[must_use]
    pub fn new(width: ChannelCount, rate: SampleRate, steps: Samples) -> Self {
        let operating = Operating::solve();
        let triode = Triode::<F>::new();
        let grid = F::from_design(operating.grid);
        let rest = (grid, triode.solve(grid));
        let drive = F::from_design(TubeStageControls::DEFAULT.drive.get().to_amplitude().get());
        // The corner is clamped inside `0..` the Nyquist frequency, the domain of the design, so the
        // blocker exists at every rate; the identity stands where it cannot.
        let corner = COUPLING_CORNER.min(Hz::new(rate.get() / 2.0 * CORNER_CEILING));
        let coupling = FirstOrder::dc_blocker(corner, rate).unwrap_or(FirstOrder::IDENTITY);
        let mut stage = Self {
            triode,
            rest,
            per_volt: F::from_design(operating.per_volt),
            coupling,
            drive: Ramp::new(drive).with_steps(steps),
            steps,
            gain: F::ONE,
            into: 0,
            state: (0..width.count())
                .map(|_| FirstOrderState::default())
                .collect(),
        };
        stage.gain = stage.design(drive);
        stage
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.state.len())
    }

    /// Aims the drive at `controls`: it moves in a line from where it is over the stage's
    /// `steps`. A drive that is already the target leaves the ramp as it is. Allocates nothing.
    pub fn retarget(&mut self, controls: &TubeStageControls) {
        let drive = F::from_design(controls.drive.get().to_amplitude().get());
        self.drive.retarget_by(drive, Steps::Fixed(self.steps));
    }

    /// Rests the drive on its target now.
    pub fn jump_to_target(&mut self) {
        self.drive.jump_to_target();
        self.gain = self.design(self.drive.now());
    }

    /// Back to rest: the coupling capacitor is discharged. The signal state alone is cleared: the
    /// drive keeps its ramp, and the position in the chunk of 16 frames and the chunk's gain keep
    /// their values.
    pub fn reset(&mut self) {
        self.state.fill(FirstOrderState::default());
    }

    /// Moves the ramp of the drive and the position in the chunk of 16 frames on as `frames` frames of
    /// processing would, in a time that does not depend on `frames`, without touching the coupling capacitor.
    /// Call it for the frames a node skips: [`reset`](Self::reset) and then `advance(n)` leave the
    /// stage as `n` frames of silent input leave one whose the coupling capacitor is at rest.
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
            self.gain = self.design(drive.value_at(last));
        }
        self.into = (self.into + n % CHUNK) % CHUNK;
    }

    /// The processing latency: none, the plate answers from its first frame.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// How long the stage rings after its input stops: the frame past which the output stays under
    /// `floor` of the input's peak for every input ([`FirstOrder::tail`] of the coupling high-pass,
    /// whose floor is lowered by `input_ratio`). Only that high-pass has memory.
    /// The ratio is taken at the highest drive, so the figure does not depend on the drive.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let ratio: f64 = self.input_ratio();
        let lowered = floor - Db::from_amplitude(tutti_units::Amplitude::clamped(ratio));
        self.coupling.tail(lowered)
    }

    /// A bound of the coupling high-pass's input per unit of the stage's input peak, `|u| <= ratio *
    /// peak`, at the highest drive: `u = (V_p0 - V_p) per_volt + x`.
    ///
    /// *Proof.* The plate voltage `V` at grid voltage `V_g` is the root of `V + R_p I_p(V, V_g) = B+`
    /// in `0 <= V <= B+`, so `R_p I_p <= B+` there: `I_p = 2 E1^Ex / KG1` (zero where `E1 <= 0`) gives
    /// `E1 <= (KG1 B+ / (2 R_p))^(1 / Ex)`. By the implicit function theorem `dV / dV_g = -R_p I_g / (1 + R_p
    /// I_v)` with `I_v = dI_p / dV >= 0`, so `|dV / dV_g| <= R_p I_g`. With `E1 = (V / Kp) ln(1 + e^z)`,
    /// `z = Kp (1 / mu + V_g / sqrt(KVB + V^2))`: `dE1 / dV_g = sigma(z) V / sqrt(KVB + V^2) <= 1`
    /// (`sigma` the logistic function, `V >= 0`), so `I_g = 2 Ex E1^(Ex - 1) (dE1 / dV_g) / KG1 <= 2 Ex
    /// E1max^(Ex - 1) / KG1`. Hence `|dV / dV_g| <= L = R_p 2 Ex E1max^(Ex - 1) / KG1` (about 286) at every
    /// grid voltage, and a grid swing of `drive x` volts moves the plate by at most `L drive |x|`
    /// (the mean value theorem on the segment from the rest grid voltage). The output is `per_volt`
    /// times that plus `x`, so `ratio = 1 + L drive per_volt`.
    fn input_ratio(&self) -> f64 {
        let peak_drive = TubeDrive::MAX.get().to_amplitude().get();
        let e1_max = <f64 as Real>::powf(KG1 * SUPPLY / (2.0 * PLATE_LOAD), 1.0 / EX);
        let slope = PLATE_LOAD * 2.0 * EX * <f64 as Real>::powf(e1_max, EX - 1.0) / KG1;
        let per_volt: f64 = self.per_volt.into();
        1.0 + slope * peak_drive * FULL_SCALE * per_volt
    }

    /// The grid volts per unit of signal at a drive amplitude.
    fn design(&self, drive: F) -> F {
        drive * F::from_design(FULL_SCALE)
    }

    /// Runs channel `c` of the block's input through the stage into channel `c` of its output; at
    /// rest the output is 0 and a small signal at drive 0 dB has gain 1. Allocates nothing.
    ///
    /// The drive's gain is recomputed every 16 frames, counted from [`new`](Self::new) over
    /// everything processed and [`advance`](Self::advance)d, so the output is the same however the
    /// signal is split into blocks.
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
        let (grid, plate) = self.rest;
        let mut start = 0;
        while start < frames {
            if self.into == 0 {
                self.gain = self.design(drive.value_at(start));
            }
            let end = (start + CHUNK - self.into).min(frames);
            let (gain, triode, per_volt, coupling) =
                (self.gain, self.triode, self.per_volt, self.coupling);
            for (c, state) in self.state.iter_mut().enumerate() {
                let x = &input.plane(c)[start..end];
                let y = &mut output.plane_mut(c)[start..end];
                for (y, &x) in y.iter_mut().zip(x) {
                    let v = triode.solve(grid + gain * x);
                    *y = coupling.tick(state, (plate - v) * per_volt + non_finite(x));
                }
            }
            self.into = (self.into + end - start) % CHUNK;
            start = end;
        }
        for state in &mut self.state {
            if !state.get().is_finite() {
                *state = FirstOrderState::default();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
