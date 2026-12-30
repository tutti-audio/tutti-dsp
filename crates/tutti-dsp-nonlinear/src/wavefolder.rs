use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{Db, Latency, Real, Samples, Tail, Unit};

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

/// The load resistance of a [`LockhartFold`], from 1 kOhm to 50 kOhm.
///
/// A larger load folds more sharply and sounds brighter. A value outside the range is refused,
/// never clamped.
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

/// The curve of the Lockhart wavefolder, an analog synthesizer circuit.
///
/// A *wavefolder* does not clip a loud signal: it turns it back, adding many harmonics. This one
/// passes small signals with a fixed gain and starts to fold near 0.3 V. It treats both signs
/// alike.
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::{FoldLoad, LockhartFold};
///
/// let fold = LockhartFold::new(FoldLoad::new(10_000.0).unwrap());
/// // Quiet: the gain is 4/3 (twice the load over the 15 kOhm series resistor).
/// assert!((fold.apply(0.01f64) - 0.01 * 4.0 / 3.0).abs() < 1e-9);
/// // Loud: the signal comes back, so 0.6 V gives less than 0.31 V.
/// assert!(fold.apply(0.6f64) < fold.apply(0.31f64));
/// ```
///
/// # The formula
///
/// With `R` = 15 kOhm, `R_L` the load and `omega` the [`wright_omega`] function:
///
/// ```text
/// f(x) = alpha x - sgn(x) eta V_T omega(ln Delta + beta |x|)
/// alpha = 2 R_L / R,   beta = (1 + alpha) / (eta V_T),   Delta = R_L I_s / (eta V_T)
/// ```
///
/// One unit of signal at unity drive is 1 V, and the output is in volts. The source is F. Esqueda,
/// H. Pöntynen, J. D. Parker and S. Bilbao, "Virtual Analog Models of the Lockhart and Serge
/// Wavefolders", *Applied Sciences* 7(12), 1328, 2017, which checked the model against a circuit
/// simulator to within 1 mV.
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
    /// Creates the fold at `load`.
    ///
    /// See [`LockhartFold`] for an example.
    #[must_use]
    pub const fn new(load: FoldLoad) -> Self {
        Self { load }
    }

    /// Returns the load.
    #[must_use]
    pub const fn load(&self) -> FoldLoad {
        self.load
    }

    /// Returns the gain for quiet signals, `2 R_L / R`.
    #[must_use]
    pub fn gain(&self) -> f64 {
        2.0 * self.load.get() / SERIES_RESISTANCE
    }

    /// Returns the output, in volts, for `x` volts in. It is finite for a finite `x`.
    ///
    /// See [`LockhartFold`] for an example.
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

/// Turns loud signals back on themselves, for the bright, buzzing sound of a wavefolder.
///
/// It puts every channel through a [`LockhartFold`] after a *drive* gain. At unity drive a
/// full-scale signal is 1 V into the circuit, so it folds. Under a drive of 0.3 it does not.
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
/// // 0.8 V is folded back below the output of 0.4 V.
/// assert!(output[3] < output[2]);
/// ```
///
/// # Antialiasing
///
/// Folding makes many high harmonics, which fold back as false tones (*aliasing*). Turn on
/// [`with_first_order_antialiasing`](Self::with_first_order_antialiasing) to reduce it. There is no
/// second order.
///
/// # Bad input
///
/// A NaN reaches the output at its own frame, and after the block the channel starts from rest. In
/// `f32`, a drive times a sample over about `1e16` V can overflow, giving NaN for that frame.
// The first-order antiderivative of `f` is closed in `omega` (Esqueda et al. equation 46): with
// `w = omega(ln Delta + beta |x|)`, `F(x) = alpha x^2 / 2 - eta V_T w (w + 2) / (2 beta)`, because
// `d omega / dx = beta omega / (1 + omega)`. The first order replaces `f` at a sample by the mean of
// `f` between this input and the one before, `(F(x) - F(x')) / (x - x')`, and by `f` at their
// midpoint where they are closer than the guard (their equation 50). The second antiderivative has
// no form here, so there is no second order.
#[derive(Clone, Debug)]
pub struct Wavefolder<F: Float> {
    fold: LockhartFold,
    core: Shaped<F, FoldIn<F>>,
}

impl<F: Float> Wavefolder<F> {
    /// Creates a wavefolder of `width` channels with `fold`, at unity drive and no antialiasing.
    ///
    /// A new drive glides over `steps` frames. It allocates, so do not call it from the audio
    /// thread.
    ///
    /// See [`Wavefolder`] for an example.
    #[must_use]
    pub fn new(width: ChannelCount, fold: LockhartFold, steps: Samples) -> Self {
        Self {
            fold,
            core: Shaped::new(width, fold.in_float(), Antialiasing::Off, steps),
        }
    }

    /// Returns the wavefolder with first-order antialiasing.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_nonlinear::{Antialiasing, FoldLoad, LockhartFold, Wavefolder};
    /// use tutti_units::Samples;
    ///
    /// let fold = LockhartFold::new(FoldLoad::new(10_000.0).unwrap());
    /// let folder = Wavefolder::<f32>::new(ChannelCount::MONO, fold, Samples::new(240))
    ///     .with_first_order_antialiasing();
    /// assert_eq!(folder.antialiasing(), Antialiasing::FirstOrder);
    /// ```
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

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.core.width()
    }

    /// Returns the fold it applies.
    #[must_use]
    pub fn fold(&self) -> LockhartFold {
        self.fold
    }

    /// Returns [`Off`](Antialiasing::Off) or [`FirstOrder`](Antialiasing::FirstOrder).
    #[must_use]
    pub fn antialiasing(&self) -> Antialiasing {
        self.core.antialiasing()
    }

    /// Changes the drive, which glides to its new value. It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`NonFiniteControl`] if the drive is NaN or infinite, and nothing changes.
    ///
    /// A finite drive past [`MAX_DRIVE`](WaveshaperControls::MAX_DRIVE) in size is cut to that,
    /// as is a drive signal in [`process`](Self::process).
    ///
    /// # Examples
    ///
    /// ```
    /// # use tutti_buffers::ChannelCount;
    /// # use tutti_dsp_nonlinear::{FoldLoad, LockhartFold, Wavefolder, WaveshaperControls};
    /// # use tutti_units::{Drive, Samples};
    /// # let fold = LockhartFold::new(FoldLoad::new(10_000.0).unwrap());
    /// # let mut folder = Wavefolder::<f64>::new(ChannelCount::MONO, fold, Samples::new(240));
    /// assert!(folder.retarget(&WaveshaperControls { drive: Drive::new(2.0) }).is_ok());
    /// assert!(folder.retarget(&WaveshaperControls { drive: Drive::new(f64::NAN) }).is_err());
    /// ```
    pub fn retarget(&mut self, controls: &WaveshaperControls) -> Result<(), NonFiniteControl> {
        self.core.retarget(controls)
    }

    /// Sets the drive to its new value at once, without the glide.
    pub fn jump_to_target(&mut self) {
        self.core.jump_to_target();
    }

    /// Forgets the past inputs. The drive keeps its setting, and a glide ends at it.
    pub fn reset(&mut self) {
        self.core.reset();
    }

    /// Returns the delay of the antialiasing, in frames of the rate it runs at.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.core.antialiasing().latency(None)
    }

    /// Returns how long it rings after its input stops, which is the antialiasing's tail.
    ///
    /// The sound ends in exact silence, so `floor` makes no difference.
    #[must_use]
    pub fn tail(&self, _floor: Db) -> Tail {
        self.core.antialiasing().tail(None)
    }

    /// Turns the block's input into its output, each channel through the fold.
    ///
    /// `drive` is `None` or one drive per frame, as for
    /// [`Waveshaper::process`](crate::Waveshaper::process). It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's channels are not the wavefolder's width, or `drive`
    /// is shorter than the block. Nothing is processed then.
    ///
    /// See [`Wavefolder`] for an example.
    pub fn process(
        &mut self,
        drive: Option<&[F]>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        self.core.process(drive, block)
    }
}

impl<F: Float> StatefulProcessor for Wavefolder<F> {
    fn latency(&self) -> Latency {
        Self::latency(self)
    }

    fn tail(&self, floor: Db) -> Tail {
        Self::tail(self, floor)
    }

    fn is_ramping(&self) -> bool {
        self.core.is_ramping()
    }

    fn jump_to_target(&mut self) {
        Self::jump_to_target(self);
    }

    fn is_at_rest(&self) -> bool {
        self.core.is_at_rest()
    }

    fn advance(&mut self, frames: Samples) {
        self.core.advance(frames);
    }

    fn reset(&mut self) {
        Self::reset(self);
    }
}

#[cfg(test)]
mod tests;
