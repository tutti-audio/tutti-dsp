use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_units::{Latency, Real, Samples, Tail, Unit};

use crate::shaped::{Shape, Shaped};
use crate::{Antialiasing, NonFiniteControl, WaveshaperControls, wright_omega};

/// The series resistor `R` of each transistor's emitter, ohms.
const SERIES_RESISTANCE: f64 = 15_000.0;
/// The saturation current `I_s` of the collector junctions, amperes.
const SATURATION_CURRENT: f64 = 1e-17;
/// The ideality factor `eta`.
const IDEALITY: f64 = 1.0;
/// The thermal voltage `V_T`, volts.
const THERMAL_VOLTAGE: f64 = 0.025_864;
/// `eta V_T`, volts.
const SLOPE_VOLTAGE: f64 = IDEALITY * THERMAL_VOLTAGE;

/// The load resistance `R_L` of a [`LockhartFold`], in ohms, from 1 kOhm to 50 kOhm, the range the
/// paper simulates: a larger load makes the fold sharper and the sound brighter.
///
/// [`new`](Self::new) refuses a value outside it and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::FoldLoad;
///
/// assert_eq!(FoldLoad::new(10_000.0).unwrap().get(), 10_000.0);
/// assert_eq!(FoldLoad::new(100.0), None);
/// assert_eq!(FoldLoad::new(f64::NAN), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 1_000.0, max = 50_000.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct FoldLoad(f64);

/// The transfer function of the Lockhart wavefolder at a load: its output in volts for an
/// input in volts, `f(x) = alpha x - sgn(x) eta V_T omega(ln Delta + beta |x|)` (Esqueda, Pöntynen,
/// Parker and Bilbao 2017; the circuit below derives its parts).
///
/// It is odd, passes small signals with the gain `alpha = 2 R_L / R` and folds the signal back from
/// about 0.3 V.
///
/// # The circuit
///
/// F. Esqueda, H. Pöntynen, J. D. Parker and S. Bilbao, "Virtual Analog Models of the Lockhart and
/// Serge Wavefolders", Applied Sciences 7(12), 1328, 2017 (read in full, open access): an NPN and a
/// PNP transistor joined at their bases and collectors, each emitter through a resistor `R` to its
/// supply, the collector node loaded by `R_L`. With the base-emitter drops constant, the collector
/// diodes antiparallel and one conducting at a time, Kirchhoff's laws give (their equation 21) the
/// implicit relation of the input `v_in` and the collector voltage `v`
///
/// ```text
/// v = -(2 R_L / R) v_in + sgn(v_in) R_L I_s exp(sgn(v_in) (v_in - v) / (eta V_T)),
/// ```
///
/// with `I_s` the saturation current, `eta` the ideality factor and `V_T` the thermal voltage. The
/// output is the inverted collector voltage, `-v`, and with the Lambert W function
/// (the principal branch `W`, which `wright_omega` evaluates as `omega(y) = W(e^y)`) it is
/// (their equations 26 and 28)
///
/// ```text
/// f(x) = alpha x - sgn(x) eta V_T W(Delta exp(beta |x|))
///      = alpha x - sgn(x) eta V_T omega(ln Delta + beta |x|),
/// alpha = 2 R_L / R,   beta = (1 + alpha) / (eta V_T),   Delta = R_L I_s / (eta V_T).
/// ```
///
/// Small inputs pass with the gain `alpha` (the exponential is of the order `Delta`, about
/// `1e-11`), until the input is large enough for the diode to conduct, near
/// `|x| = (alpha + ln alpha - ln Delta) / beta` volts, where `f` peaks at `alpha (x - eta V_T)`;
/// past it the slope falls through 0 to the asymptote `-1`: the signal is folded back, the more
/// sharply for a larger `R_L`. The model was checked in the paper against SPICE to within 1 mV.
///
///
/// # Units
///
/// As [`DiodeClipper`](crate::DiodeClipper), no electrical quantity is a unit type: one unit of
/// signal at unity drive is one volt into the circuit, and the output is in volts. The series
/// resistor `R` is 15 kOhm, `I_s` 1e-17 A, `eta` 1 and `V_T` 25.864 mV (the paper's table 2); the
/// load `R_L` is the parameter ([`FoldLoad`]).
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::{FoldLoad, LockhartFold};
///
/// let fold = LockhartFold::new(FoldLoad::new(10_000.0).unwrap());
/// // Under the knee the gain is `2 R_L / R = 4/3`.
/// assert!((fold.apply(0.01f64) - 0.01 * 4.0 / 3.0).abs() < 1e-9);
/// // Past it the signal comes back: 0.31 V peaks, 0.6 V is lower.
/// assert!(fold.apply(0.6f64) < fold.apply(0.31f64));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct LockhartFold {
    load: FoldLoad,
}

impl LockhartFold {
    /// The fold at the load `load`.
    #[must_use]
    pub const fn new(load: FoldLoad) -> Self {
        Self { load }
    }

    /// The load.
    #[must_use]
    pub const fn load(&self) -> FoldLoad {
        self.load
    }

    /// `alpha = 2 R_L / R`: the gain under the knee.
    #[must_use]
    pub fn gain(&self) -> f64 {
        2.0 * self.load.get() / SERIES_RESISTANCE
    }

    /// The output for the input `x` volts, in the float `F`. Finite for a finite `x`.
    #[inline]
    #[must_use]
    pub fn apply<F: Real>(&self, x: F) -> F {
        self.in_float().value(x)
    }

    /// The constants of the fold in `F`, crossed once.
    pub(crate) fn in_float<F: Real>(&self) -> FoldIn<F> {
        let alpha = self.gain();
        let delta = self.load.get() * SATURATION_CURRENT / SLOPE_VOLTAGE;
        FoldIn {
            alpha: F::from_design(alpha),
            beta: F::from_design((1.0 + alpha) / SLOPE_VOLTAGE),
            ln_delta: F::from_design(Real::ln(delta)),
            slope: F::from_design(SLOPE_VOLTAGE),
        }
    }
}

/// A [`LockhartFold`] in `F`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FoldIn<F> {
    alpha: F,
    beta: F,
    ln_delta: F,
    /// `eta V_T`.
    slope: F,
}

impl<F: Real> FoldIn<F> {
    /// `omega(ln Delta + beta |x|)`.
    #[inline(always)]
    fn omega(&self, x: F) -> F {
        wright_omega(self.ln_delta + self.beta * x.abs())
    }

    #[inline(always)]
    fn value(&self, x: F) -> F {
        let fold = self.slope * self.omega(x);
        let signed = if x > F::ZERO {
            fold
        } else if x < F::ZERO {
            -fold
        } else {
            F::ZERO
        };
        self.alpha * x - signed
    }
}

impl<F: Float> Shape<F> for FoldIn<F> {
    fn value(&self, x: F) -> F {
        FoldIn::value(self, x)
    }

    fn integral(&self, x: F) -> F {
        let w = self.omega(x);
        F::lit(0.5) * self.alpha * x * x
            - self.slope * w * (w + F::lit(2.0)) / (F::lit(2.0) * self.beta)
    }
}

/// A wavefolder of any width in the float `F`: the [`LockhartFold`] applied to every channel at a
/// drive it ramps, with the antialiasing it was built with, as a [`Waveshaper`](crate::Waveshaper) is.
///
/// A signal of 1 at unity drive is 1 V into the circuit, so it folds (the fold begins near 0.3 V);
/// a drive below 0.3 passes the signal at the gain of the circuit. Memoryless unless
/// [`with_first_order_antialiasing`](Self::with_first_order_antialiasing) is on, when each channel keeps its last input. A channel
/// whose block that contained a NaN or an infinity has its history cleared after the block; the NaN
/// reaches the output at its own frame and the frame after it reads its segment from 0. Everything
/// is allocated in [`new`](Self::new).
///
/// The circuit is one of volts, made for audio signals at the drives they are played at: in `f32`
/// a drive times a sample past about `1e16` V can overflow the series, and the frame is then NaN.
///
/// # Antialiasing
///
/// The first-order antiderivative of `f` is also closed in `omega` (their equation 46): with
/// `w = omega(ln Delta + beta |x|)`, `F(x) = alpha x^2 / 2 - eta V_T w (w + 2) / (2 beta)`, because
/// `d omega / dx = beta omega / (1 + omega)`. The first order of [`Antialiasing`] replaces `f` at a
/// sample by the mean of `f` between this input and the one before, `(F(x) - F(x')) / (x - x')`,
/// and by `f` at their midpoint where they are closer than the [guard](crate::Waveshaper) (their
/// equation 50). The second order is not offered: the second antiderivative has no form here.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_nonlinear::{FoldLoad, LockhartFold, Wavefolder, WaveshaperControls};
/// use tutti_units::Samples;
///
/// let fold = LockhartFold::new(FoldLoad::new(10_000.0).unwrap());
/// let mut folder = Wavefolder::<f64>::new(ChannelCount::MONO, fold, Samples::new(240));
/// folder.retarget(&WaveshaperControls::default()).unwrap();
/// folder.jump_to_target();
///
/// let input = [0.0, 0.2, 0.4, 0.8];
/// let mut output = [0.0; 4];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// folder.process(None, &mut block).unwrap();
/// // 0.8 V is folded back below 0.4 V's output.
/// assert!(output[3] < output[2]);
/// ```
#[derive(Clone, Debug)]
pub struct Wavefolder<F: Float> {
    fold: LockhartFold,
    core: Shaped<F, FoldIn<F>>,
}

impl<F: Float> Wavefolder<F> {
    /// A wavefolder of `width` channels of `fold`, memoryless, at unity drive. A new drive reached
    /// by [`retarget`](Self::retarget) takes `steps` frames to arrive. Allocates. Do not call it
    /// from the audio thread.
    #[must_use]
    pub fn new(width: ChannelCount, fold: LockhartFold, steps: Samples) -> Self {
        Self {
            fold,
            core: Shaped::new(width, fold.in_float(), Antialiasing::Off, steps),
        }
    }

    /// The wavefolder with first-order antiderivative antialiasing ([`Antialiasing::FirstOrder`]).
    #[must_use]
    pub fn with_first_order_antialiasing(mut self) -> Self {
        self.core = Shaped::new(
            self.core.width(),
            self.fold.in_float(),
            Antialiasing::FirstOrder,
            self.core_steps(),
        );
        self
    }

    fn core_steps(&self) -> Samples {
        self.core.steps()
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.core.width()
    }

    /// The fold the wavefolder applies.
    #[must_use]
    pub fn fold(&self) -> LockhartFold {
        self.fold
    }

    /// The order of antialiasing: [`Off`](Antialiasing::Off) or
    /// [`FirstOrder`](Antialiasing::FirstOrder).
    #[must_use]
    pub fn antialiasing(&self) -> Antialiasing {
        self.core.antialiasing()
    }

    /// Aims the drive at `controls`: it moves in a line over the wavefolder's `steps`. No
    /// allocation.
    ///
    /// # Errors
    ///
    /// [`NonFiniteControl`] for a drive that is NaN or infinite; nothing changes then.
    pub fn retarget(&mut self, controls: &WaveshaperControls) -> Result<(), NonFiniteControl> {
        self.core.retarget(controls)
    }

    /// Sets the drive to its target at once, without ramping.
    pub fn jump_to_target(&mut self) {
        self.core.jump_to_target();
    }

    /// Silences every channel's history. The drive keeps its target.
    pub fn reset(&mut self) {
        self.core.reset();
    }

    /// The processing latency, in frames of the rate it runs at: the antialiasing's.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.core.antialiasing().latency(None)
    }

    /// How long it rings after its input stops: the antialiasing's.
    #[must_use]
    pub fn tail(&self) -> Tail {
        self.core.antialiasing().tail(None)
    }

    /// Runs channel `c` of the block's input through the fold into channel `c` of its output;
    /// `drive` is the drive per frame where a signal drives it, as [`Waveshaper::process`] has it.
    /// Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the wavefolder's width, or when
    /// `drive` is shorter than the block. Nothing is processed then.
    ///
    /// [`Waveshaper::process`]: crate::Waveshaper::process
    pub fn process(
        &mut self,
        drive: Option<&[F]>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        self.core.process(drive, block)
    }
}

#[cfg(test)]
mod tests;
