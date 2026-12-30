use tutti_buffers::{Block, BlockMismatch, ChannelCount, Float};
use tutti_dsp_processor::StatefulProcessor;
use tutti_units::{Db, Gain, Latency, OutOfRange, Real, Samples, Tail, Unit};

use crate::shaped::{Shape, Shaped};
use crate::{Antialiasing, NonFiniteControl, WaveshaperControls};

/// The most harmonics a [`ChebyshevCurve`] has.
pub const MAX_HARMONICS: usize = 16;

/// How many harmonics a [`ChebyshevCurve`] has: 1 to 16.
///
/// [`new`](Self::new) refuses a count outside the range and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::HarmonicCount;
///
/// assert_eq!(HarmonicCount::new(3).unwrap().get(), 3);
/// assert_eq!(HarmonicCount::new(0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(min = 1, max = 16))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct HarmonicCount(u8);

/// A curve built from the harmonics you want: give each a level, and a full-scale sine comes out as
/// exactly those.
///
/// A *harmonic* is a tone at a whole multiple of a note's frequency. The first is the note itself,
/// the second an octave up. The weights start at the first harmonic.
///
/// # Examples
///
/// The third harmonic alone, `T_3(x) = 4 x^3 - 3 x`:
///
/// ```
/// use tutti_dsp_nonlinear::ChebyshevCurve;
/// use tutti_units::Gain;
///
/// let weights = [Gain::SILENT, Gain::SILENT, Gain::UNITY];
/// let cubic = ChebyshevCurve::try_from(&weights[..]).unwrap();
/// let x = 0.5f64;
/// assert!((cubic.apply(x) - (4.0 * x * x * x - 3.0 * x)).abs() < 1e-15);
/// // The input is cut to -1..=1.
/// assert_eq!(cubic.apply(7.0f64), cubic.apply(1.0));
/// ```
///
/// # How it works
///
/// The curve is `y = w_1 T_1(x) + w_2 T_2(x) + ...` less the value of that sum at 0, with `T_n`
/// the *Chebyshev polynomial* of the first kind, so silence comes out as silence. Since
/// `T_n(cos t) = cos(n t)`, a sine of amplitude 1 gives the `n`th harmonic at amplitude `|w_n|`,
/// and no other. A negative weight flips it.
///
/// An even `T_n` is not 0 at 0, so what is taken away stays in the output as a DC level while it
/// plays: a full-scale sine through `w_2` alone swings from 0 to `2 w_2`. The level follows the
/// input's and is 0 in silence. Put a DC blocker after it where that matters.
///
/// The input is cut to -1..=1. A quieter signal gets the harmonics of its own level, which are not
/// the weights.
///
/// With the `serde` feature a curve saves as its list of weights, and is checked when read back.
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

/// The curve of the `weights`, from the first harmonic up.
///
/// It fails if the slice is empty or longer than [`MAX_HARMONICS`], or a weight is not finite. The
/// error carries the count that was refused, at most `u8::MAX`.
///
/// ```
/// use tutti_dsp_nonlinear::ChebyshevCurve;
/// use tutti_units::Gain;
///
/// assert!(ChebyshevCurve::try_from(&[][..] as &[Gain]).is_err());
/// assert!(ChebyshevCurve::try_from(&[Gain::UNITY; 17][..]).is_err());
/// ```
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
    /// Returns how many harmonics the curve has.
    #[must_use]
    pub const fn count(&self) -> HarmonicCount {
        self.count
    }

    /// Returns the weight of harmonic `n` (1 is the note itself), or `None` past the last.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_nonlinear::ChebyshevCurve;
    /// use tutti_units::Gain;
    ///
    /// let curve = ChebyshevCurve::try_from(&[Gain::UNITY][..]).unwrap();
    /// assert_eq!(curve.weight(1), Some(Gain::UNITY));
    /// assert_eq!(curve.weight(2), None);
    /// ```
    #[must_use]
    pub fn weight(&self, n: usize) -> Option<Gain> {
        (1..=usize::from(self.count.get()))
            .contains(&n)
            .then(|| Gain::new(self.weights[n - 1]))
    }

    /// Returns the curve at `x`, with `x` cut to -1..=1. A NaN gives NaN.
    ///
    /// See [`ChebyshevCurve`] for an example.
    #[inline]
    #[must_use]
    pub fn apply<F: Real>(&self, x: F) -> F {
        self.in_float().value(x)
    }

    /// The weights in `F`, crossed once.
    pub(crate) fn in_float<F: Real>(&self) -> ChebyshevIn<F> {
        let weights = self.weights.map(F::from_design);
        let count = usize::from(self.count.get());
        // `T_n(0)` is 0 for an odd `n` and -1, 1, -1, ... for the even ones, so this is the sum
        // silence reads, term for term, without the recurrence that would double the cost of
        // `apply`.
        let at_zero = (2..=count).step_by(2).fold(F::ZERO, |sum, n| {
            let weight = weights[n - 1];
            sum + if n % 4 == 0 { weight } else { -weight }
        });
        ChebyshevIn {
            weights,
            count,
            at_zero,
        }
    }
}

/// A [`ChebyshevCurve`] in `F`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChebyshevIn<F> {
    weights: [F; MAX_HARMONICS],
    count: usize,
    /// The weighted sum at 0, which the curve leaves out.
    at_zero: F,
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
        let sum = (1..=self.count).fold(F::ZERO, |sum, n| sum + self.weights[n - 1] * t[n]);
        sum - self.at_zero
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
        sum + at_cut * (x - c) - self.at_zero * x
    }
}

/// Adds chosen harmonics to a sound: a [`ChebyshevCurve`] applied to every channel.
///
/// At unity drive a full-scale sine comes out as the weighted harmonics, moved by the DC level of
/// the even ones (see [`ChebyshevCurve`]). A drive over 1 clips at the ends of the curve.
///
/// # Examples
///
/// The second harmonic doubles the frequency:
///
/// ```
/// use tutti_buffers::{Block, ChannelCount, Planes, PlanesMut};
/// use tutti_dsp_nonlinear::{ChebyshevCurve, ChebyshevShaper, WaveshaperControls};
/// use tutti_units::{Gain, Samples};
///
/// let weights = [Gain::SILENT, Gain::UNITY];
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
/// assert_eq!(output, [0.0, 2.0, 0.0, 2.0]); // twice the frequency, and silent where the input is
/// ```
///
/// Harmonics above half the sample rate fold back as false tones (*aliasing*). Turn on
/// [`with_first_order_antialiasing`](Self::with_first_order_antialiasing) to reduce that, at half a
/// frame of delay.
#[derive(Clone, Debug)]
pub struct ChebyshevShaper<F: Float> {
    curve: ChebyshevCurve,
    core: Shaped<F, ChebyshevIn<F>>,
}

impl<F: Float> ChebyshevShaper<F> {
    /// Creates a shaper of `width` channels with `curve`, at unity drive and no antialiasing.
    ///
    /// A new drive glides over `steps` frames. It allocates, so do not call it from the audio
    /// thread.
    ///
    /// See [`ChebyshevShaper`] for an example.
    #[must_use]
    pub fn new(width: ChannelCount, curve: ChebyshevCurve, steps: Samples) -> Self {
        Self {
            curve,
            core: Shaped::new(width, curve.in_float(), Antialiasing::Off, steps),
        }
    }

    /// Returns the shaper with first-order antialiasing.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_buffers::ChannelCount;
    /// use tutti_dsp_nonlinear::{Antialiasing, ChebyshevCurve, ChebyshevShaper};
    /// use tutti_units::{Gain, Samples};
    ///
    /// let curve = ChebyshevCurve::try_from(&[Gain::UNITY][..]).unwrap();
    /// let shaper = ChebyshevShaper::<f32>::new(ChannelCount::MONO, curve, Samples::new(240))
    ///     .with_first_order_antialiasing();
    /// assert_eq!(shaper.antialiasing(), Antialiasing::FirstOrder);
    /// ```
    #[must_use]
    pub fn with_first_order_antialiasing(mut self) -> Self {
        self.core = Shaped::new(
            self.core.width(),
            self.curve.in_float(),
            Antialiasing::FirstOrder,
            self.core.steps(),
        );
        self
    }

    /// Returns the number of channels.
    #[must_use]
    pub fn width(&self) -> ChannelCount {
        self.core.width()
    }

    /// Returns the curve it applies.
    #[must_use]
    pub fn curve(&self) -> ChebyshevCurve {
        self.curve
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
    /// # use tutti_dsp_nonlinear::{ChebyshevCurve, ChebyshevShaper, WaveshaperControls};
    /// # use tutti_units::{Drive, Gain, Samples};
    /// # let curve = ChebyshevCurve::try_from(&[Gain::UNITY][..]).unwrap();
    /// # let mut shaper = ChebyshevShaper::<f64>::new(ChannelCount::MONO, curve, Samples::new(240));
    /// assert!(shaper.retarget(&WaveshaperControls { drive: Drive::new(0.5) }).is_ok());
    /// assert!(shaper.retarget(&WaveshaperControls { drive: Drive::new(f64::NAN) }).is_err());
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

    /// Turns the block's input into its output, each channel through the curve.
    ///
    /// `drive` is `None` or one drive per frame, as for
    /// [`Waveshaper::process`](crate::Waveshaper::process). It does not allocate.
    ///
    /// # Errors
    ///
    /// Returns [`BlockMismatch`] if the block's channels are not the shaper's width, or `drive` is
    /// shorter than the block. Nothing is processed then.
    ///
    /// See [`ChebyshevShaper`] for an example.
    pub fn process(
        &mut self,
        drive: Option<&[F]>,
        block: &mut Block<'_, F>,
    ) -> Result<(), BlockMismatch> {
        self.core.process(drive, block)
    }
}

impl<F: Float> StatefulProcessor for ChebyshevShaper<F> {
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
