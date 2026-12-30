use tutti_dsp_fir::OversamplingFactor;
use tutti_units::{Latency, Samples, Tail};

use crate::Curve;

/// How a waveshaper fights *aliasing*: not at all, or with a first or second-order method.
///
/// A curve makes harmonics. Those above half the sample rate cannot be stored, and fold back as
/// false, out-of-tune tones: aliasing. The method here is *antiderivative antialiasing* (ADAA). It
/// replaces the curve at a sample with the curve's average over the stretch from the previous
/// input to this one.
///
/// A higher order aliases less, and delays and rings a little more. See Parker, Zavalishin and Le
/// Bivic, "Reducing the aliasing of nonlinear waveshaping using continuous-time convolution", DAFx
/// 2016.
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::Antialiasing;
/// use tutti_units::{Samples, Tail};
///
/// assert_eq!(Antialiasing::default(), Antialiasing::Off);
/// assert_eq!(Antialiasing::SecondOrder.tail(None), Tail::Finite(Samples::new(1)));
/// ```
///
/// Every [`Curve`] has the first order. Only the curves of [`SecondOrderCurve`] have the second.
// With `F1` the antiderivative of the curve `g` and `F2` that of `F1`, **first-order** ADAA
// outputs, from the input `x` and the one before it `x'`, `(F1(x) - F1(x')) / (x - x')`: the mean
// of `g` over the segment between them, and `g(x)` where they are the same.
//
// **Second-order** ADAA, from `x`, `x'` and `x''`, with `D(p, q) = (F2(p) - F2(q)) / (p - q)`,
// outputs `2 (D(x, x') - D(x', x'')) / (x - x'')`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Antialiasing {
    /// The curve at each sample: no delay, no tail and the most aliasing.
    #[default]
    Off,
    /// The average between two inputs: half a frame of delay, and no tail past it.
    FirstOrder,
    /// The method over three inputs: one frame of delay, one of tail and the least aliasing.
    ///
    /// It loses precision in `f32`: up to a drive of 100 the output is within 1e-4 of the `f64`
    /// one.
    SecondOrder,
}

impl Antialiasing {
    /// The frames of input an output reads back: 0, 1 or 2, which is also its delay in half
    /// frames.
    const fn depth(self) -> usize {
        match self {
            Self::Off => 0,
            Self::FirstOrder => 1,
            Self::SecondOrder => 2,
        }
    }

    /// Returns the delay in whole frames of the signal, when running at `factor` times its rate.
    ///
    /// `None` means the signal's own rate. Half a frame rounds up, so first order at the signal's
    /// rate reports one frame. The oversampler's own delay
    /// ([`OversamplingPlan::latency`](tutti_dsp_fir::OversamplingPlan::latency)) is not included.
    ///
    /// # Panics
    ///
    /// Never: the delay is at most one frame.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_fir::OversamplingFactor;
    /// use tutti_dsp_nonlinear::Antialiasing;
    /// use tutti_units::{Latency, Samples};
    ///
    /// assert_eq!(Antialiasing::Off.latency(None), Latency::ZERO);
    /// assert_eq!(Antialiasing::FirstOrder.latency(None), Latency::new(Samples::new(1)).unwrap());
    /// // At 4 times the rate the half frame is an eighth of a frame of the signal: none.
    /// assert_eq!(Antialiasing::FirstOrder.latency(Some(OversamplingFactor::X4)), Latency::ZERO);
    /// ```
    #[must_use]
    pub fn latency(self, factor: Option<OversamplingFactor>) -> Latency {
        let factor = factor.map_or(1, OversamplingFactor::get);
        Latency::new(Samples::new((self.depth() + factor) / (2 * factor)))
            .expect("the depth of an antialiasing filter is at most 2 frames")
    }

    /// Returns how many frames of the signal the output rings after the input stops, past the
    /// delay that [`latency`](Self::latency) counts.
    ///
    /// `factor` is how many times the signal's rate this runs at (`None`: its own), and the result
    /// is rounded up.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_nonlinear::Antialiasing;
    /// use tutti_units::{Samples, Tail};
    ///
    /// assert_eq!(Antialiasing::Off.tail(None), Tail::None);
    /// assert_eq!(Antialiasing::SecondOrder.tail(None), Tail::Finite(Samples::new(1)));
    /// assert_eq!(Antialiasing::FirstOrder.tail(None), Tail::None);
    /// ```
    #[must_use]
    pub fn tail(self, factor: Option<OversamplingFactor>) -> Tail {
        let delay = self.latency(factor).get().get();
        let factor = factor.map_or(1, OversamplingFactor::get);
        match self.depth().div_ceil(factor).saturating_sub(delay) {
            0 => Tail::None,
            frames => Tail::Finite(Samples::new(frames)),
        }
    }
}

/// The curves that have the second order of [`Antialiasing`].
///
/// The second order needs a function these two have in closed form and the others do not. A
/// [`Curve`] converts from one with [`From`], and back with [`TryFrom`], whose error is the curve
/// that has no second order.
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::{Curve, SecondOrderCurve};
///
/// assert_eq!(Curve::from(SecondOrderCurve::HardClip), Curve::HardClip);
/// assert_eq!(SecondOrderCurve::try_from(Curve::Tanh), Err(Curve::Tanh));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SecondOrderCurve {
    /// [`Curve::HardClip`].
    HardClip,
    /// [`Curve::Softsign`].
    Softsign,
}

impl From<SecondOrderCurve> for Curve {
    fn from(curve: SecondOrderCurve) -> Self {
        match curve {
            SecondOrderCurve::HardClip => Curve::HardClip,
            SecondOrderCurve::Softsign => Curve::Softsign,
        }
    }
}

/// The curve that has no second order, returned by [`SecondOrderCurve::try_from`].
impl TryFrom<Curve> for SecondOrderCurve {
    type Error = Curve;

    fn try_from(curve: Curve) -> Result<Self, Curve> {
        match curve {
            Curve::HardClip => Ok(Self::HardClip),
            Curve::Softsign => Ok(Self::Softsign),
            other => Err(other),
        }
    }
}

/// The curve and order of a [`Waveshaper`](crate::Waveshaper): the second order holds only a
/// curve that has it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum Form {
    Memoryless(Curve),
    FirstOrder(Curve),
    SecondOrder(SecondOrderCurve),
}

/// A curve and the order of antialiasing it is used with.
///
/// Every curve has the first order, and only a [`SecondOrderCurve`] has the second, so a pair that
/// does not exist cannot be written:
///
/// ```compile_fail,E0308
/// use tutti_dsp_nonlinear::{Curve, Waveshape};
/// let _ = Waveshape::second_order(Curve::Tanh);
/// ```
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::{Antialiasing, Curve, SecondOrderCurve, Waveshape};
///
/// assert_eq!(Waveshape::new(Curve::Tanh).antialiasing(), Antialiasing::Off);
/// let shape = Waveshape::new(Curve::Tanh).with_first_order_antialiasing();
/// assert_eq!((shape.curve(), shape.antialiasing()), (Curve::Tanh, Antialiasing::FirstOrder));
/// let clip = Waveshape::second_order(SecondOrderCurve::HardClip);
/// assert_eq!((clip.curve(), clip.antialiasing()), (Curve::HardClip, Antialiasing::SecondOrder));
/// ```
///
/// With the `serde` feature a shape saves as `Memoryless`, `FirstOrder` or `SecondOrder` with its
/// curve, and a pair that does not exist is refused when read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct Waveshape {
    form: Form,
}

impl Waveshape {
    /// Creates a shape of `curve` with no antialiasing.
    ///
    /// See [`Waveshape`] for an example.
    #[must_use]
    pub const fn new(curve: Curve) -> Self {
        Self {
            form: Form::Memoryless(curve),
        }
    }

    /// Returns this shape's curve with first-order antialiasing, whatever order it had.
    ///
    /// See [`Waveshape`] for an example.
    #[must_use]
    pub const fn with_first_order_antialiasing(self) -> Self {
        Self {
            form: Form::FirstOrder(self.curve()),
        }
    }

    /// Creates a shape of `curve` with second-order antialiasing.
    ///
    /// See [`Waveshape`] for an example.
    #[must_use]
    pub const fn second_order(curve: SecondOrderCurve) -> Self {
        Self {
            form: Form::SecondOrder(curve),
        }
    }

    /// Returns the curve.
    ///
    /// See [`Waveshape`] for an example.
    #[must_use]
    pub const fn curve(self) -> Curve {
        match self.form {
            Form::Memoryless(curve) | Form::FirstOrder(curve) => curve,
            Form::SecondOrder(SecondOrderCurve::HardClip) => Curve::HardClip,
            Form::SecondOrder(SecondOrderCurve::Softsign) => Curve::Softsign,
        }
    }

    /// Returns the order of antialiasing.
    ///
    /// See [`Waveshape`] for an example.
    #[must_use]
    pub const fn antialiasing(self) -> Antialiasing {
        match self.form {
            Form::Memoryless(_) => Antialiasing::Off,
            Form::FirstOrder(_) => Antialiasing::FirstOrder,
            Form::SecondOrder(_) => Antialiasing::SecondOrder,
        }
    }

    /// The curve and its order together.
    pub(crate) const fn form(self) -> Form {
        self.form
    }
}
