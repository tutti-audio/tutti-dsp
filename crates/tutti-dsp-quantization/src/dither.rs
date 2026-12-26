use tutti_dsp_noise::{Noise, NoiseColour};
use tutti_units::{Amplitude, Real};

/// Which kind of dither: how the random values of the noise are spread.
///
/// [`Triangular`](Self::Triangular) is the usual choice for saving audio: the rounding error then
/// behaves the same whatever the music does. New shapes may be added, so a `match` needs a wildcard
/// arm, and [`peak`](Self::peak) says what a caller needs to know of a shape.
///
/// # Examples
///
/// ```
/// use tutti_dsp_quantization::DitherShape;
///
/// assert_eq!(DitherShape::Rectangular.peak().get(), 0.5);
/// assert_eq!(DitherShape::Triangular.peak().get(), 1.0);
/// ```
///
/// # What each shape does to the error
///
/// With a step of `Δ` and dither `d`, the error `e = Q(x + d) - x` of a value `x` has:
///
/// | dither | mean of `e` | variance (power) of `e` |
/// |---|---|---|
/// | RPDF, evenly spread on `[-Δ/2, Δ/2)` | 0 for every `x` | between 0 and `Δ²/4`, depending on `x` |
/// | TPDF, triangular on `(-Δ, Δ)` | 0 for every `x` | `Δ²/4` for every `x` |
///
/// The TPDF error's variance is the dither's `Δ²/6` plus the rounding's `Δ²/12`. See Lipshitz,
/// Wannamaker and Vanderkooy (1992).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum DitherShape {
    /// Every value within half a step is equally likely (RPDF, a rectangular probability density).
    ///
    /// The error averages zero, but how loud it is depends on the signal. The dither's variance is
    /// `Δ²/12`.
    Rectangular,
    /// Small values are likelier than large ones, up to one step (TPDF, a triangular density).
    ///
    /// It is the sum of two independent rectangular draws. Neither the mean nor the loudness of the
    /// error depends on the signal. The dither's variance is `Δ²/6`.
    Triangular,
    /// Triangular dither with its own noise pushed toward high frequencies.
    ///
    /// It is the difference of two successive rectangular draws, `r[n] - r[n-1]`. Each draw is
    /// triangular, so the error is as well behaved as with [`Triangular`](Self::Triangular), and it
    /// costs one random word a draw instead of two.
    ///
    /// Successive draws are correlated: the dither is white noise through `1 - z^-1`. So its power
    /// spectrum is `4 sin²(ω/2)` times the flat `Δ²/12` of one rectangular draw, and zero at 0 Hz.
    ///
    /// ```
    /// use tutti_dsp_quantization::{DitherNoise, DitherShape};
    ///
    /// let mut dither = DitherNoise::<f64>::new(2);
    /// let sum: f64 = (0..1000).map(|_| dither.tick(DitherShape::HighPassTriangular)).sum();
    /// // The differences cancel in a long sum: what is left is one draw less another.
    /// assert!(sum.abs() <= 1.0);
    /// ```
    HighPassTriangular,
}

impl DitherShape {
    /// Returns the largest size a draw of this shape can have, in steps.
    ///
    /// It is half a step for [`Rectangular`](Self::Rectangular) and one for the triangular shapes.
    /// Use it to leave headroom (room below full scale) for the dither.
    ///
    /// See [`DitherShape`] for an example.
    #[must_use]
    pub fn peak(self) -> Amplitude {
        match self {
            Self::Rectangular => Amplitude::clamped(0.5),
            Self::Triangular | Self::HighPassTriangular => Amplitude::clamped(1.0),
        }
    }
}

/// The random noise of dither, generated from a seed.
///
/// Each value is in steps of the quantizer: multiply by
/// [`quantization_step`](crate::quantization_step) to get an amplitude. The same seed gives the
/// same noise. [`Quantizer`](crate::Quantizer) draws it for you, so use this only to add dither
/// yourself.
///
/// # Examples
///
/// ```
/// use tutti_dsp_quantization::{DitherNoise, DitherShape};
///
/// let mut dither = DitherNoise::<f32>::new(1);
/// let draw = dither.tick(DitherShape::Triangular);
/// assert!(draw.abs() <= 1.0, "in steps");
/// dither.restart();
/// assert_eq!(dither.tick(DitherShape::Triangular), draw, "the same seed, the same noise");
/// ```
///
/// # Details
///
/// The noise is continuous across blocks. A rectangular draw takes one word of the white stream of
/// `tutti_dsp_noise::Noise`, in the order asked, and a triangular one two. A draw is on the float's
/// own grid (`2^-24` for `f32`, `2^-53` for `f64`).
///
/// No method allocates.
#[derive(Clone, Debug)]
pub struct DitherNoise<F: Real> {
    white: Noise<F>,
    /// The last RPDF draw of a [`HighPassTriangular`](DitherShape::HighPassTriangular) tick, in
    /// `[-1/2, 1/2)`: `None` until the first such tick draws it, and after a restart.
    previous: Option<F>,
}

impl<F: Real> DitherNoise<F> {
    /// Creates a source at the start of the noise that `seed` names.
    ///
    /// Give two sources that are later mixed different seeds, so they do not carry the same noise.
    ///
    /// See [`DitherNoise`] for an example.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            white: Noise::new(NoiseColour::White, seed),
            previous: None,
        }
    }

    /// Returns to the start of the noise.
    pub fn restart(&mut self) {
        self.white.restart();
        self.previous = None;
    }

    /// Returns the next dither value of `shape`, in steps.
    ///
    /// It is in `[-1/2, 1/2)` for [`Rectangular`], `[-1, 1)` for [`Triangular`] and `(-1, 1)` for
    /// [`HighPassTriangular`].
    ///
    /// [`Rectangular`]: DitherShape::Rectangular
    /// [`Triangular`]: DitherShape::Triangular
    /// [`HighPassTriangular`]: DitherShape::HighPassTriangular
    ///
    /// See [`DitherNoise`] for an example.
    #[inline]
    pub fn tick(&mut self, shape: DitherShape) -> F {
        let half = F::lit(0.5);
        match shape {
            DitherShape::Rectangular => self.white.tick() * half,
            DitherShape::Triangular => {
                let first = self.white.tick();
                (first + self.white.tick()) * half
            }
            DitherShape::HighPassTriangular => {
                // The first tick takes two words (the draw before it and its own); each next
                // takes one.
                let before = self.previous.unwrap_or_else(|| self.white.tick() * half);
                let draw = self.white.tick() * half;
                self.previous = Some(draw);
                draw - before
            }
        }
    }

    /// Adds dither of `shape`, `step` large, to every sample of `signal`.
    ///
    /// # Examples
    ///
    /// Dithering silence for a 16-bit file, then rounding it:
    ///
    /// ```
    /// use tutti_dsp_quantization::{DitherNoise, DitherShape, quantization_step, quantize};
    /// use tutti_units::BitDepth;
    ///
    /// let bits = BitDepth::new(16.0).unwrap();
    /// let step = quantization_step(bits);
    /// let mut audio = [0.0f64; 32];
    /// DitherNoise::<f64>::new(3).process(DitherShape::Triangular, step, &mut audio);
    /// // The dither is at most one step, so rounding gives -1, 0 or 1 steps.
    /// assert!(audio.iter().all(|&s| quantize(s, bits).abs() <= step.get()));
    /// ```
    pub fn process(&mut self, shape: DitherShape, step: Amplitude, signal: &mut [F]) {
        let step = F::from_unit(step);
        for s in signal {
            *s += self.tick(shape) * step;
        }
    }
}

#[cfg(test)]
mod tests;
