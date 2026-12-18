//! [`ChebyshevShaper`]: a waveshaper whose curve is a sum of Chebyshev polynomials, one weight
//! for each harmonic.
//!
//! The Chebyshev polynomial of the first kind `T_n` has `T_n(cos t) = cos(n t)`, so a sine of
//! amplitude 1 through `T_n` comes out as the `n`th harmonic alone, and through a weighted sum
//! `sum w_n T_n` as the harmonics with exactly those amplitudes. Waveshaping with these polynomials
//! is a standard synthesis technique (named in DAFX, "Nonlinear Processing", and in Zavalishin, *The
//! Art of VA Filter Design*, 6.1 "Waveshaping"; this crate has not read either for it, and the figure
//! `T_n(cos t) = cos(n t)` is the polynomial's definition). The input is cut to `-1..=1`, where the
//! polynomials are bounded by 1 and the identity holds; a smaller signal gets the harmonics of its
//! own amplitude, which are not the weights.

use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_interpolation::Lerp;
use tutti_units::{Gain, Latency, OutOfRange, Real, Samples, Tail, Unit};

use crate::shaped::{Shape, Shaped};
use crate::{Antialiasing, NonFiniteControl, WaveshaperControls};

/// The most harmonics a curve has.
pub const MAX_HARMONICS: usize = 16;

/// How many harmonics a [`ChebyshevCurve`] has: `1..=16`.
///
/// `new` refuses a count outside the range and never clamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 16))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct HarmonicCount(u8);

/// The curve `y = sum over n of w_n T_n(x)` for `x` in `-1..=1`, from the weights `w_1, w_2, ...` of
/// the harmonics: the first is the fundamental, which `T_1(x) = x` passes, and the others are the
/// polynomials' of that order. There is no `T_0`, so no offset.
///
/// A sine of amplitude 1 through it has the `n`th harmonic at the amplitude `|w_n|` (a negative
/// weight shifts it by half a cycle) and no other line. Built from a slice of [`Gain`]s, between 1
/// and [`MAX_HARMONICS`] of them.
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::ChebyshevCurve;
/// use tutti_units::Gain;
///
/// // The third harmonic alone: `T_3(x) = 4 x^3 - 3 x`.
/// let weights = [Gain::SILENT, Gain::SILENT, Gain::UNITY];
/// let cubic = ChebyshevCurve::try_from(&weights[..]).unwrap();
/// let x = 0.5f64;
/// assert!((cubic.apply(x) - (4.0 * x * x * x - 3.0 * x)).abs() < 1e-15);
/// // The input is cut to -1..=1.
/// assert_eq!(cubic.apply(7.0f64), cubic.apply(1.0));
/// ```
///
/// With the `serde` feature a curve saves as the list of its weights, from the fundamental, and is
/// read back through the [`TryFrom`] above, which refuses an empty list, a list past
/// [`MAX_HARMONICS`] and a weight that is not finite.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "alloc::vec::Vec<Gain>", try_from = "alloc::vec::Vec<Gain>")
)]
pub struct ChebyshevCurve {
    weights: [f64; MAX_HARMONICS],
    count: HarmonicCount,
}

/// The curve of the `weights`, in order from the fundamental.
///
/// # Errors
///
/// When the slice is empty or longer than [`MAX_HARMONICS`], or a weight is not finite; the error
/// carries the count that was refused (saturated at `u8::MAX`).
impl TryFrom<&[Gain]> for ChebyshevCurve {
    type Error = OutOfRange<HarmonicCount>;

    fn try_from(weights: &[Gain]) -> Result<Self, Self::Error> {
        let count = HarmonicCount::try_from(u8::try_from(weights.len()).unwrap_or(u8::MAX))?;
        if weights.iter().any(|w| !w.get().is_finite()) {
            return Err(OutOfRange(count.get()));
        }
        let mut table = [0.0; MAX_HARMONICS];
        for (slot, w) in table.iter_mut().zip(weights) {
            *slot = w.get();
        }
        Ok(Self {
            weights: table,
            count,
        })
    }
}

#[cfg(feature = "serde")]
impl From<ChebyshevCurve> for alloc::vec::Vec<Gain> {
    fn from(curve: ChebyshevCurve) -> Self {
        curve.weights[..usize::from(curve.count.get())]
            .iter()
            .map(|&w| Gain::new(w))
            .collect()
    }
}

#[cfg(feature = "serde")]
impl TryFrom<alloc::vec::Vec<Gain>> for ChebyshevCurve {
    type Error = OutOfRange<HarmonicCount>;

    fn try_from(weights: alloc::vec::Vec<Gain>) -> Result<Self, Self::Error> {
        Self::try_from(weights.as_slice())
    }
}

impl ChebyshevCurve {
    /// How many harmonics the curve has.
    #[must_use]
    pub const fn count(&self) -> HarmonicCount {
        self.count
    }

    /// The weight of harmonic `n` (1 is the fundamental), or `None` past the last.
    #[must_use]
    pub fn weight(&self, n: usize) -> Option<Gain> {
        (1..=usize::from(self.count.get()))
            .contains(&n)
            .then(|| Gain::new(self.weights[n - 1]))
    }

    /// The curve at `x`, in the float `F`: `x` is cut to `-1..=1`. A NaN gives NaN.
    #[inline]
    #[must_use]
    pub fn apply<F: Real>(&self, x: F) -> F {
        self.in_float().value(x)
    }

    /// The weights in `F`, crossed once.
    pub(crate) fn in_float<F: Real>(&self) -> ChebyshevIn<F> {
        ChebyshevIn {
            weights: self.weights.map(F::from_design),
            count: usize::from(self.count.get()),
        }
    }
}

/// A [`ChebyshevCurve`] in `F`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChebyshevIn<F> {
    weights: [F; MAX_HARMONICS],
    count: usize,
}

impl<F: Real> ChebyshevIn<F> {
    /// `T_0(c) ..= T_(count + 1)(c)` by the recurrence `T_(k+1) = 2 c T_k - T_(k-1)`, for `c` in
    /// `-1..=1`: a loop of at most 17 steps.
    #[inline(always)]
    fn polynomials(&self, c: F) -> [F; MAX_HARMONICS + 2] {
        let mut t = [F::ZERO; MAX_HARMONICS + 2];
        t[0] = F::ONE;
        t[1] = c;
        for k in 1..=self.count {
            t[k + 1] = F::lit(2.0) * c * t[k] - t[k - 1];
        }
        t
    }

    /// The input cut to `-1..=1`; NaN stays NaN.
    #[inline(always)]
    fn cut(x: F) -> F {
        x.clamp(-F::ONE, F::ONE)
    }

    #[inline(always)]
    fn value(&self, x: F) -> F {
        let t = self.polynomials(Self::cut(x));
        (1..=self.count).fold(F::ZERO, |sum, n| sum + self.weights[n - 1] * t[n])
    }
}

impl<F: Float> Shape<F> for ChebyshevIn<F> {
    fn value(&self, x: F) -> F {
        ChebyshevIn::value(self, x)
    }

    /// The antiderivative from `integral T_1 = T_2 / 4` and `integral T_n = (T_(n+1) / (n + 1) -
    /// T_(n-1) / (n - 1)) / 2` for `n >= 2`, for the cut input; past the cut the curve is constant
    /// and the antiderivative a line of its value.
    fn integral(&self, x: F) -> F {
        let c = Self::cut(x);
        let t = self.polynomials(c);
        let (half, quarter) = (F::lit(0.5), F::lit(0.25));
        let mut sum = F::ZERO;
        let mut at_cut = F::ZERO;
        for n in 1..=self.count {
            let w = self.weights[n - 1];
            at_cut += w * t[n];
            let antiderivative = if n == 1 {
                quarter * t[2]
            } else {
                let (up, down) = (F::lit((n + 1) as f64), F::lit((n - 1) as f64));
                half * (t[n + 1] / up - t[n - 1] / down)
            };
            sum += w * antiderivative;
        }
        sum + at_cut * (x - c)
    }
}

/// A Chebyshev waveshaper of any width in the float `F`: a [`ChebyshevCurve`] applied to every
/// channel at a drive it ramps, with the antialiasing it was built with, as a
/// [`Waveshaper`](crate::Waveshaper) is.
///
/// A full-scale sine at unity drive comes out as the harmonics of the weights alone, when the
/// shaper is memoryless; first-order antiderivative antialiasing ([`first_order`](Self::first_order))
/// keeps the high harmonics, which a polynomial of high order makes in quantity, from folding back
/// below Nyquist as aliases, at half a frame of delay. A drive over 1 clips the signal at the ends
/// of the curve.
///
/// # Examples
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_nonlinear::{ChebyshevCurve, ChebyshevShaper, WaveshaperControls};
/// use tutti_units::{Gain, Samples};
///
/// let weights = [Gain::SILENT, Gain::UNITY]; // the second harmonic
/// let curve = ChebyshevCurve::try_from(&weights[..]).unwrap();
/// let mut shaper = ChebyshevShaper::<f64>::new(ChannelCount::MONO, curve, Samples::new(240));
/// shaper.retarget(&WaveshaperControls::default()).unwrap();
/// shaper.jump_to_target();
///
/// let input = [0.0, 1.0, 0.0, -1.0]; // a full-scale sine at a quarter of the rate
/// let mut output = [0.0; 4];
/// let mut block = Block::new(
///     Planes::new(&input, ChannelCount::MONO).unwrap(),
///     PlanesMut::new(&mut output, ChannelCount::MONO).unwrap(),
/// )
/// .unwrap();
/// shaper.process(None, &mut block).unwrap();
/// // `T_2(x) = 2 x^2 - 1` doubles the frequency: -1, 1, -1, 1.
/// assert_eq!(output, [-1.0, 1.0, -1.0, 1.0]);
/// ```
#[derive(Clone, Debug)]
pub struct ChebyshevShaper<F: Float> {
    curve: ChebyshevCurve,
    core: Shaped<F, ChebyshevIn<F>>,
}

impl<F: Float + Lerp> ChebyshevShaper<F> {
    /// A shaper of `width` channels of `curve`, memoryless, at unity drive. A new drive reached by
    /// [`retarget`](Self::retarget) takes `steps` frames to arrive. Allocates. Do not call it from
    /// the audio thread.
    #[must_use]
    pub fn new(width: ChannelCount, curve: ChebyshevCurve, steps: Samples) -> Self {
        Self {
            curve,
            core: Shaped::new(width, curve.in_float(), Antialiasing::Off, steps),
        }
    }

    /// The shaper with first-order antiderivative antialiasing ([`Antialiasing::FirstOrder`]).
    #[must_use]
    pub fn first_order(mut self) -> Self {
        self.core = Shaped::new(
            self.core.width(),
            self.curve.in_float(),
            Antialiasing::FirstOrder,
            self.core.steps(),
        );
        self
    }

    /// The number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.core.width()
    }

    /// The curve the shaper applies.
    #[must_use]
    pub fn curve(&self) -> ChebyshevCurve {
        self.curve
    }

    /// The order of antialiasing: [`Off`](Antialiasing::Off) or
    /// [`FirstOrder`](Antialiasing::FirstOrder).
    #[must_use]
    pub fn antialiasing(&self) -> Antialiasing {
        self.core.antialiasing()
    }

    /// Aims the drive at `controls`: it moves in a line over the shaper's `steps`. Allocates nothing.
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

    /// Runs channel `c` of the block's input through the curve into channel `c` of its output;
    /// `drive` is the drive per frame where a signal drives it, as [`Waveshaper::process`] has it.
    /// Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`BlockMismatch`] when the block's input or output is not the shaper's width, or when `drive`
    /// is shorter than the block. Nothing is processed then.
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
