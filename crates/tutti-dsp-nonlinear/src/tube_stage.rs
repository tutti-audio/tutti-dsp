use alloc::boxed::Box;
use tutti_dsp_processor::StatefulProcessor;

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

/// The corner of a [`TubeStage`]'s output capacitor: 10 Hz, below what is heard.
///
/// It is what removes the DC offset. At a sample rate under 40 Hz it is a quarter of the rate.
pub const COUPLING_CORNER: Hz = Hz::new(10.0);

/// How hard a signal drives a [`TubeStage`], in decibels, from -60 to +30.
///
/// At 0 dB, a signal of 1 is 1 V at the tube's input. [`new`](Self::new) refuses a value outside
/// the range, or NaN, and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::TubeDrive;
/// use tutti_units::Db;
///
/// assert!(TubeDrive::new(Db::new(6.0)).is_some());
/// assert_eq!(TubeDrive::new(Db::new(40.0)), None);
/// ```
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
    /// The highest drive: +30 dB, a swing of 31.6 V.
    pub const MAX: Self = Self(Db::new(30.0));
    /// +6 dB, the drive of [`TubeStageControls::DEFAULT`].
    pub const DEFAULT: Self = Self(Db::new(6.0));

    /// Returns `raw` moved into the range, and [`DEFAULT`](Self::DEFAULT) for a NaN.
    ///
    /// Use it for a value that changes every frame, where there is nobody to return an error to.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_nonlinear::TubeDrive;
    /// use tutti_units::Db;
    ///
    /// assert_eq!(TubeDrive::clamped(Db::new(100.0)), TubeDrive::MAX);
    /// assert_eq!(TubeDrive::clamped(Db::new(f64::NAN)), TubeDrive::DEFAULT);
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

/// The settings of a [`TubeStage`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TubeStageControls {
    /// How hard the signal drives the tube.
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

/// A vacuum tube amplifier stage (a 12AX7 triode), for the warm distortion of tube gear.
///
/// A tube bends the top and bottom of a wave differently, so it adds even harmonics as well as odd
/// ones. A quiet signal at 0 dB drive passes with gain 1, and silence gives 0.
///
/// The model is Koren's, "Improved vacuum tube models for SPICE simulations", 1996, with a 250 V
/// supply, a 100 kOhm plate load and a 1.5 kOhm cathode resistor.
///
/// # Examples
///
/// A 1 mV sine at 0 dB drive comes out at the same size:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_nonlinear::{TubeDrive, TubeStage, TubeStageControls};
/// use tutti_units::{Db, SampleRate, Samples};
///
/// let rate = SampleRate::new(192_000.0).unwrap();
/// let mut stage = TubeStage::<f32>::new(ChannelCount::MONO, rate, Samples::new(960));
/// stage.retarget(&TubeStageControls { drive: TubeDrive::new(Db::new(0.0)).unwrap() });
/// stage.jump_to_target();
///
/// // Ten periods of 1 kHz.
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
///
/// # The tube
///
/// The plate current `I_p` follows Koren's formula, with `V_gk` the grid and `V_pk` the plate
/// voltage:
///
/// ```text
/// E1 = (V_pk / Kp) ln(1 + exp(Kp (1 / mu + V_gk / sqrt(KVB + V_pk^2))))
/// I_p = (E1^Ex / KG1) (1 + sgn E1)
/// ```
///
/// Each sample solves for the plate voltage with a fixed number of Newton steps. A capacitor then
/// removes the DC offset ([`COUPLING_CORNER`]).
///
/// # Aliasing and changes
///
/// A tube makes high harmonics that fold back as false tones (*aliasing*). Build the stage for a
/// higher rate and filter around it with an [`Oversampler`](tutti_dsp_fir::Oversampler). The drive
/// glides to a new value over the `steps` given to [`new`](Self::new).
///
/// A NaN or infinite input comes out as NaN, and the channel starts from rest after that block.
/// Only [`new`](Self::new) and cloning allocate.
// # The circuit
//
// A triode with its grid driven, a plate load `R_p` to a supply `B+`, and a coupling
// capacitor at the output. The plate current follows Koren's model (Koren 1996, "Improved
// vacuum tube models for SPICE simulations"), with `V_gk` the grid-to-cathode and `V_pk` the
// plate-to-cathode voltage:
//
// ```text
// E1 = (V_pk / Kp) ln(1 + exp(Kp (1 / mu + V_gk / sqrt(KVB + V_pk^2))))
// I_p = (E1^Ex / KG1) (1 + sgn E1)
// ```
//
// The parameters are the 12AX7 set of Koren's paper (`mu` 100, `Ex` 1.4, `KG1` 1060, `Kp` 600,
// `KVB` 300); the supply 250 V, the plate load 100 kOhm and the cathode resistor 1.5 kOhm are the
// usual values of a 12AX7 gain stage and named constants of the implementation (`tutti_units` has
// no volt or ohm unit, and the user sets a drive in decibels, not a circuit). The plate voltage is
// the root of the load line
//
// ```text
// f(V_pk) = V_pk - B+ + R_p I_p(V_pk, V_gk) = 0
// ```
//
// # The stage
//
// The cathode resistor is bypassed by a capacitor large enough that it carries the DC current
// alone: the cathode sits at the rest voltage `V_k = I_p0 R_k` and the grid sees
// `V_gk = -V_k + g x`, with `x` the input and `g` the drive's gain in volts per unit of
// signal. The plate is memoryless in `V_gk` (the tube's capacitances are far above the audio
// band), and a coupling capacitor of corner [`COUPLING_CORNER`] takes it to the output: the
// first-order high-pass of [`FirstOrder::dc_blocker`]. The rest point `(V_gk, V_pk)` is
// solved when the stage is built, by bisection on the self-bias condition `I_p R_k = -V_gk`
// and on the load line.
//
// **Normalization.** The output is `(V_p0 - V_pk) / (|A| 1 V)`, with `A = -g_m (r_p || R_p)`
// the small-signal gain at the rest point: a small signal at drive 0 dB has gain 1 (the
// stage's inversion is undone), `A = -R_p I_g / (1 + R_p I_v)` for `I_g = dI_p / dV_gk` and
// `I_v = dI_p / dV_pk`.
//
// # The solve
//
// `I_p` rises with `V_pk` (`dI_p / dV_pk >= 0`; the tests sweep it), so `f` is
// increasing with slope `f' = 1 + R_p I_v >= 1` and has one root, in `0 < V_pk <= B+`, and a
// Newton iterate's distance from it is at most `|f|`. Newton from `V_pk = 0` or below, where the
// tube is cut off and `f' = 1`, overshoots to `B+` and oscillates, so the start is the
// closed-form **seed** of the saturated tube: positive where the tube conducts, and `B+` where it
// does not.
//
// With `z0 = Kp (1 / mu + V_gk / sqrt KVB)` (the exponent at `V_pk` small against `sqrt KVB`),
// `a = softplus(z0) / Kp` and `c = R_p (2 / KG1) a^Ex`, the load line reads
// `V + c V^Ex = B+`. With `c^(-1 / Ex) = kappa / a`, `kappa = (R_p 2 / KG1)^(-1 / Ex)` a
// constant, its first approximation is `V = (B+ / c)^(1 / Ex) = B+^(1 / Ex) kappa / a` (the term
// `c V^Ex` carries the load), refined by two steps of
// `V <- ((B+ - V) / c)^(1 / Ex) = (B+ - V)^(1 / Ex) kappa / a`, a contraction of ratio
// `V / (Ex (B+ - V))`. A seed past `B+` (the tube cut off) is `B+`.
//
// The solver takes `TUBE_NEWTON_CAP` steps from the seed alone: the grid voltage fixes the
// plate voltage, and a warm start from the previous sample is no better (the step from the
// seed is the same whatever the signal did before, so the render is a function of each
// sample alone). The cap is 4. The error is measured by the tests, sweeping `V_gk`
// from -35 V to +35 V in 0.05 V steps: at worst `0.5` V after two steps, `4e-4` V after three
// and `2.8e-10` V after four. The error in the solution bounds the residual `f` by `f'` times
// it, and `f' >= 1` bounds the error by the residual.
//
// The grid voltage is not bounded by a grid current (the tube's grid diode is not
// modelled): a drive's peak reaches `V_gk` of `+/- 32` V, over which the Koren expression
// stays smooth, and the plate current at the saturated seed's `V_pk` is the model's.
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
    /// Creates a stage of `width` channels running at `rate`, with the default drive.
    ///
    /// A new drive glides over `steps` frames. It allocates, so do not call it from the audio
    /// thread.
    ///
    /// See [`TubeStage`] for an example.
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        ChannelCount::clamped(self.state.len())
    }

    /// Changes the drive, which glides to its new value. It does not allocate.
    ///
    /// A drive is in range by its type, so nothing is refused.
    ///
    /// See [`TubeStage`] for an example.
    pub fn retarget(&mut self, controls: &TubeStageControls) {
        let drive = F::from_design(controls.drive.get().to_amplitude().get());
        self.drive.retarget_by(drive, Steps::Fixed(self.steps));
    }

    /// Sets the drive to its new value at once, without the glide.
    pub fn jump_to_target(&mut self) {
        self.drive.jump_to_target();
        self.gain = self.design(self.drive.now());
    }

    /// Discharges the output capacitor. The drive is kept and its glide ends. The position in the
    /// 16-frame step is kept.
    pub fn reset(&mut self) {
        self.state.fill(FirstOrderState::default());
        self.jump_to_target();
    }

    /// Moves the glide on by `frames` of silence without processing them, in constant time.
    ///
    /// Call it for skipped frames: it discharges the capacitor, so that nothing heard before
    /// sounds again. [`reset`](Self::reset) and then this leave the stage as that much silent
    /// input leaves one whose capacitor is at rest.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_nonlinear::{TubeDrive, TubeStage, TubeStageControls};
    /// # use tutti_units::{Db, SampleRate, Samples};
    /// # let rate = SampleRate::new(192_000.0).unwrap();
    /// # let mut stage = TubeStage::<f32>::new(ChannelCount::MONO, rate, Samples::new(960));
    /// stage.reset();
    /// stage.advance(Samples::new(192_000)); // a second of silence, skipped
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
            self.gain = self.design(drive.value_at(last));
        }
        self.into = (self.into + n % CHUNK) % CHUNK;
        self.state.fill(FirstOrderState::default());
    }

    /// Returns no latency.
    #[must_use]
    pub fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// Returns how long the stage rings after its input stops, to within `floor` of the input's
    /// peak.
    ///
    /// Only the output capacitor remembers. The figure is taken at the highest drive, so it does
    /// not depend on the drive.
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_nonlinear::{TubeDrive, TubeStage, TubeStageControls};
    /// # use tutti_units::{Db, SampleRate, Samples};
    /// # let rate = SampleRate::new(192_000.0).unwrap();
    /// # let mut stage = TubeStage::<f32>::new(ChannelCount::MONO, rate, Samples::new(960));
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_units::Tail;
    ///
    /// assert!(matches!(stage.tail(TAIL_FLOOR), Tail::Finite(_)));
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        let ratio: f64 = self.input_ratio();
        let lowered = floor - Db::from_amplitude(tutti_units::Amplitude::clamped(ratio));
        self.coupling.tail(lowered)
    }

    /// A bound of the coupling high-pass's input per unit of the stage's input peak,
    /// `|u| <= ratio * peak`, at the highest drive: `u = (V_p0 - V_p) per_volt + x`.
    ///
    /// *Proof.* The plate voltage `V` at grid voltage `V_g` is the root of
    /// `V + R_p I_p(V, V_g) = B+` in `0 <= V <= B+`, so `R_p I_p <= B+` there:
    /// `I_p = 2 E1^Ex / KG1` (zero where `E1 <= 0`) gives `E1 <= (KG1 B+ / (2 R_p))^(1 / Ex)`. By
    /// the implicit function theorem `dV / dV_g = -R_p I_g / (1 + R_p I_v)` with
    /// `I_v = dI_p / dV >= 0`, so `|dV / dV_g| <= R_p I_g`. With `E1 = (V / Kp) ln(1 + e^z)`,
    /// `z = Kp (1 / mu + V_g / sqrt(KVB + V^2))`: `dE1 / dV_g = sigma(z) V / sqrt(KVB + V^2) <= 1`
    /// (`sigma` the logistic function, `V >= 0`), so
    /// `I_g = 2 Ex E1^(Ex - 1) (dE1 / dV_g) / KG1 <= 2 Ex E1max^(Ex - 1) / KG1`. Hence
    /// `|dV / dV_g| <= L = R_p 2 Ex E1max^(Ex - 1) / KG1` (about 286) at every grid voltage, and a
    /// grid swing of `drive x` volts moves the plate by at most `L drive |x|` (the mean value
    /// theorem on the segment from the rest grid voltage). The output is `per_volt` times that plus
    /// `x`, so `ratio = 1 + L drive per_volt`.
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

    /// Turns the block's input into its output, each channel through the tube.
    ///
    /// It does not allocate. The result does not depend on how the sound is cut into blocks.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's input or output is not the stage's width. Nothing
    /// is processed then.
    ///
    /// See [`TubeStage`] for an example.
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

impl<F: Float> StatefulProcessor for TubeStage<F> {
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
        self.state.iter().all(|&s| s == FirstOrderState::default())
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
