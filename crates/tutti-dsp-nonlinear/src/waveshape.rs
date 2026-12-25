use tutti_dsp_fir::OversamplingFactor;
use tutti_units::{Latency, Samples, Tail};

use crate::Curve;

/// How a [`Waveshaper`](crate::Waveshaper) reduces aliasing: not at all, or by antiderivative
/// antialiasing (ADAA) of the first or second order.
///
/// A curve that bends a signal makes harmonics above half the sample rate that fold back as
/// aliasing. ADAA replaces the curve at a sample with its average over the stretch between this
/// input and the previous one (first order) or the last two (second order). A higher order aliases
/// less and delays and rings a little more. For related work on the aliasing of waveshaping see
/// Parker, Zavalishin and Le Bivic, "Reducing the aliasing of nonlinear waveshaping using
/// continuous-time convolution", DAFx 2016.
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Antialiasing {
    /// The curve at each sample: no delay, no ring-out, and the most aliasing.
    #[default]
    Off,
    /// The mean of the curve over the segment between two inputs: half a frame of delay and one
    /// frame of ring-out.
    FirstOrder,
    /// The second-order form over three inputs, of the curves of [`SecondOrderCurve`]: a whole
    /// frame of delay and two of ring-out, and the least aliasing. The quotient of differences
    /// loses digits: up to a drive of 100, the `f32` output is within 1e-4 of the `f64` one.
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
    /// signal's rate (`None`: at the signal's own rate), rounded to the nearest frame, a half
    /// rounding up: a first-order waveshaper at the rate itself delays by half a frame, which a
    /// whole-frame latency reports as one.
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
    /// assert_eq!(Antialiasing::FirstOrder.latency(None), Latency::new(Samples::new(1)).unwrap());
    /// // At 4 times the rate the half frame is an eighth of a frame of the signal: none.
    /// assert_eq!(
    ///     Antialiasing::FirstOrder.latency(Some(OversamplingFactor::X4)),
    ///     Latency::ZERO,
    /// );
    /// ```
    ///
    /// # Panics
    ///
    /// Never: the figure is at most one frame.
    #[must_use]
    pub fn latency(self, factor: Option<OversamplingFactor>) -> Latency {
        let factor = factor.map_or(1, OversamplingFactor::get);
        Latency::new(Samples::new((self.depth() + factor) / (2 * factor)))
            .expect("the depth of an antialiasing filter is at most 2 frames")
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
/// only: `Tanh` (`ln cosh`), `Atan`, `TanhClip` (`ln cosh` and a parabola), `Crush` and `SoftCrush` (a polynomial per step). A [`Curve`]
/// converts from one ([`From`]) and back when it has a second order ([`TryFrom`], the error is
/// the curve that has none).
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
/// let shape = Waveshape::new(Curve::Tanh).with_first_order_antialiasing();
/// assert_eq!((shape.curve(), shape.antialiasing()), (Curve::Tanh, Antialiasing::FirstOrder));
/// let clip = Waveshape::second_order(SecondOrderCurve::HardClip);
/// assert_eq!((clip.curve(), clip.antialiasing()), (Curve::HardClip, Antialiasing::SecondOrder));
/// ```
///
/// With the `serde` feature a shape saves as its form: `Memoryless`, `FirstOrder` or `SecondOrder`
/// with the curve. Every pair the form can name exists, so a read cannot make one that does not: a
/// second order of a curve that has none is not a variant of [`SecondOrderCurve`], and the read
/// refuses it.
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
    /// The curve with no antialiasing ([`Antialiasing::Off`]): the memoryless curve.
    #[must_use]
    pub const fn new(curve: Curve) -> Self {
        Self {
            form: Form::Memoryless(curve),
        }
    }

    /// This shape's curve with [`Antialiasing::FirstOrder`], which every curve has, whatever order
    /// it had.
    #[must_use]
    pub const fn with_first_order_antialiasing(self) -> Self {
        Self {
            form: Form::FirstOrder(self.curve()),
        }
    }

    /// A shape of `curve` with [`Antialiasing::SecondOrder`].
    #[must_use]
    pub const fn second_order(curve: SecondOrderCurve) -> Self {
        Self {
            form: Form::SecondOrder(curve),
        }
    }

    /// The curve this shape applies.
    #[must_use]
    pub const fn curve(self) -> Curve {
        match self.form {
            Form::Memoryless(curve) | Form::FirstOrder(curve) => curve,
            Form::SecondOrder(SecondOrderCurve::HardClip) => Curve::HardClip,
            Form::SecondOrder(SecondOrderCurve::Softsign) => Curve::Softsign,
        }
    }

    /// The [`Antialiasing`] order this shape applies.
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
