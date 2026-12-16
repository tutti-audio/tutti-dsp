//! [`Waveshape`]: a curve with the order of antiderivative antialiasing it is shaped with, and
//! [`Antialiasing`], the orders.

use tutti_dsp_fir::OversamplingFactor;
use tutti_units::{Latency, Samples, Tail};

use crate::Curve;

/// The order of antiderivative antialiasing (ADAA) a [`Waveshaper`](crate::Waveshaper) shapes
/// with (Parker, Zavalishin and Le Bivic, "Reducing the aliasing of nonlinear waveshaping using
/// continuous-time convolution", DAFx 2016; Zavalishin 6.13 "Antialiasing of waveshaping" is the
/// book's section on the aliasing of a waveshaper).
///
/// With `F1` the antiderivative of the curve `g` and `F2` that of `F1`, **first-order** ADAA
/// outputs, from the input `x` and the one before it `x'`, `(F1(x) - F1(x')) / (x - x')`: the mean
/// of `g` over the segment between them, and `g(x)` where they are the same.
///
/// **Second-order** ADAA, from `x`, `x'` and `x''`, with `D(p, q) = (F2(p) - F2(q)) / (p - q)`,
/// outputs `2 (D(x, x') - D(x', x'')) / (x - x'')`.
///
/// The orders delay the signal: half a frame at first order, a whole frame at second
/// ([`latency`](Self::latency)), and the output reads back as many inputs as the order, so it
/// rings that many frames after the input stops ([`tail`](Self::tail)). Every [`Curve`] has the
/// first order and [`SecondOrderCurve`] the second ([`Waveshape`]); `Off` is the memoryless curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[non_exhaustive]
pub enum Antialiasing {
    /// The curve at each sample.
    #[default]
    Off,
    /// The mean of the curve over the segment between two inputs.
    FirstOrder,
    /// The second-order form over three inputs, of the curves of [`SecondOrderCurve`].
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

    /// The delay, in whole frames of the signal, of a waveshaper running at `factor` times the
    /// signal's rate (`None`: at the signal's own rate), rounded to the nearest frame, a half up:
    /// a first-order waveshaper at the rate itself delays by half a frame, which a whole-frame
    /// latency declares as one.
    ///
    /// The oversampler's own latency is [`OversamplingPlan::latency`], not included.
    ///
    /// [`OversamplingPlan::latency`]: tutti_dsp_fir::OversamplingPlan::latency
    ///
    /// ```
    /// use tutti_dsp_fir::OversamplingFactor;
    /// use tutti_dsp_nonlinear::Antialiasing;
    /// use tutti_units::{Latency, Samples};
    ///
    /// assert_eq!(Antialiasing::Off.latency(None), Latency::ZERO);
    /// assert_eq!(Antialiasing::FirstOrder.latency(None), Latency::new(Samples::new(1)));
    /// // At 4 times the rate the half frame is an eighth of a frame of the signal: none.
    /// assert_eq!(
    ///     Antialiasing::FirstOrder.latency(Some(OversamplingFactor::X4)),
    ///     Latency::ZERO,
    /// );
    /// ```
    #[must_use]
    pub fn latency(self, factor: Option<OversamplingFactor>) -> Latency {
        let factor = factor.map_or(1, OversamplingFactor::get);
        Latency::new(Samples::new((self.depth() + factor) / (2 * factor)))
    }

    /// The frames of the signal the output rings after the input stops, at `factor` times the
    /// signal's rate (`None`: at its own), rounded up: the output reads back as many inputs as the
    /// order.
    ///
    /// ```
    /// use tutti_dsp_nonlinear::Antialiasing;
    /// use tutti_units::{Samples, Tail};
    ///
    /// assert_eq!(Antialiasing::Off.tail(None), Tail::None);
    /// assert_eq!(Antialiasing::SecondOrder.tail(None), Tail::Finite(Samples::new(2)));
    /// ```
    #[must_use]
    pub fn tail(self, factor: Option<OversamplingFactor>) -> Tail {
        let factor = factor.map_or(1, OversamplingFactor::get);
        match self.depth().div_ceil(factor) {
            0 => Tail::None,
            frames => Tail::Finite(Samples::new(frames)),
        }
    }
}

/// The curves whose antiderivative has an elementary second antiderivative: the two a
/// [`Waveshape`] takes at the [second order](Antialiasing::SecondOrder)
/// ([`Waveshape::second_order`]). The others' antiderivatives are elementary to the first order
/// only: `Tanh` (`ln cosh`), `Atan`, `Crush` and `SoftCrush` (a polynomial per step).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SecondOrderCurve {
    /// [`Curve::HardClip`].
    HardClip,
    /// [`Curve::Softsign`].
    Softsign,
}

impl SecondOrderCurve {
    /// The curve.
    #[must_use]
    pub const fn curve(self) -> Curve {
        match self {
            Self::HardClip => Curve::HardClip,
            Self::Softsign => Curve::Softsign,
        }
    }
}

/// The curve and order of a [`Waveshaper`](crate::Waveshaper): the second order holds only a
/// curve that has it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Form {
    Memoryless(Curve),
    FirstOrder(Curve),
    SecondOrder(SecondOrderCurve),
}

/// A waveshaper's curve and the order of antialiasing it is shaped with: every curve has the
/// first order, and [`SecondOrderCurve`] has the second, so a pair that does not exist is not
/// writable.
///
/// A curve without an elementary second antiderivative has no second order:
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
/// let shape = Waveshape::new(Curve::Tanh).first_order();
/// assert_eq!((shape.curve(), shape.antialiasing()), (Curve::Tanh, Antialiasing::FirstOrder));
/// let clip = Waveshape::second_order(SecondOrderCurve::HardClip);
/// assert_eq!((clip.curve(), clip.antialiasing()), (Curve::HardClip, Antialiasing::SecondOrder));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Waveshape {
    form: Form,
}

impl Waveshape {
    /// The curve with no antialiasing ([`Antialiasing::Off`]): the memoryless curve.
    #[must_use]
    pub const fn new(curve: Curve) -> Self {
        Self {
            form: Form::Memoryless(curve),
        }
    }

    /// The curve shaped with [`Antialiasing::FirstOrder`], which every curve has.
    #[must_use]
    pub const fn first_order(self) -> Self {
        Self {
            form: Form::FirstOrder(self.curve()),
        }
    }

    /// The curve `curve` shaped with [`Antialiasing::SecondOrder`].
    #[must_use]
    pub const fn second_order(curve: SecondOrderCurve) -> Self {
        Self {
            form: Form::SecondOrder(curve),
        }
    }

    /// The curve.
    #[must_use]
    pub const fn curve(&self) -> Curve {
        match self.form {
            Form::Memoryless(curve) | Form::FirstOrder(curve) => curve,
            Form::SecondOrder(curve) => curve.curve(),
        }
    }

    /// The order it is shaped with.
    #[must_use]
    pub const fn antialiasing(&self) -> Antialiasing {
        match self.form {
            Form::Memoryless(_) => Antialiasing::Off,
            Form::FirstOrder(_) => Antialiasing::FirstOrder,
            Form::SecondOrder(_) => Antialiasing::SecondOrder,
        }
    }

    /// The second-order curve, when it is shaped with the second order.
    pub(crate) const fn second(&self) -> Option<SecondOrderCurve> {
        match self.form {
            Form::SecondOrder(curve) => Some(curve),
            _ => None,
        }
    }
}
