use tutti_dsp_noise::{Noise, NoiseColour};
use tutti_units::{Amplitude, Real};

/// The probability density of the dither noise a [`DitherNoise`] draws.
///
/// Dither decorrelates the quantization error from the signal (after Lipshitz, Wannamaker and
/// Vanderkooy, 1992). With a quantizer of
/// step `Δ` and a dither `d` drawn from a density of width `Δ` (RPDF) or `2Δ` (TPDF), the error
/// `e = Q(x + d) - x` has:
///
/// | dither | mean of `e` | variance of `e` |
/// |---|---|---|
/// | RPDF, uniform on `[-Δ/2, Δ/2)` | 0, for every `x` | between 0 and `Δ²/4`, depending on `x` |
/// | TPDF, triangular on `(-Δ, Δ)` | 0, for every `x` | `Δ²/4`, for every `x` |
///
/// The variance of the TPDF error is the dither's `Δ²/6` plus the rounding's `Δ²/12`.
///
/// New shapes may be added, so match with a wildcard arm; [`peak`](Self::peak) gives what a caller
/// needs of a shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum DitherShape {
    /// Rectangular probability density function (RPDF): every value in `[-1/2, 1/2)` steps is
    /// equally likely, a variance of `Δ²/12` for the dither. The mean of the error is zero, but its
    /// variance depends on the signal.
    Rectangular,
    /// Triangular probability density function (TPDF): the sum of two independent RPDF draws, in
    /// `(-1, 1)` steps, a variance of `Δ²/6` for the dither. The mean and the variance of the
    /// error (`Δ²/4`) do not depend on the signal.
    Triangular,
    /// High-pass triangular: the difference of two successive RPDF draws, `r[n] - r[n-1]`, in
    /// `(-1, 1)` steps. Each draw has the triangular density, so the mean and the variance of the
    /// error (`Δ²/4`) do not depend on the signal, as for [`Triangular`](Self::Triangular), and
    /// it costs one word a draw. Successive draws are correlated: the dither is white noise through
    /// `1 - z^-1`, so its power spectrum is `4 sin²(ω/2)` times the flat `Δ²/12` of one RPDF draw
    /// and is zero at DC.
    HighPassTriangular,
}

impl DitherShape {
    /// Returns the largest magnitude a draw of this shape can have, in steps: half a step for
    /// [`Rectangular`](Self::Rectangular) and one for the two triangular shapes. A caller
    /// sizing headroom for the dither reads it here.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_quantization::DitherShape;
    ///
    /// assert_eq!(DitherShape::Rectangular.peak().get(), 0.5);
    /// assert_eq!(DitherShape::Triangular.peak().get(), 1.0);
    /// ```
    #[must_use]
    pub fn peak(self) -> Amplitude {
        match self {
            Self::Rectangular => Amplitude::clamped(0.5),
            Self::Triangular | Self::HighPassTriangular => Amplitude::clamped(1.0),
        }
    }
}

/// A source of dither noise, generated from a seed: the noise added to a signal before it is
/// quantized, of the density of a [`DitherShape`].
///
/// Each RPDF draw takes one word of the white stream of [`Noise`], in the order the draws are
/// asked for, so the stream is continuous across blocks and the same seed gives the same draws; a
/// TPDF draw takes two words. A draw is on the float's own grid (`2^-24` for `f32`, `2^-53` for
/// `f64`), the finest resolution the float has. `F` is `f32` or `f64`.
///
/// # Examples
///
/// ```
/// use tutti_dsp_quantization::{DitherNoise, DitherShape};
///
/// let mut dither = DitherNoise::<f32>::new(1);
/// let draw = dither.tick(DitherShape::Triangular);
/// assert!(draw.abs() < 1.0, "in steps");
/// dither.restart();
/// assert_eq!(dither.tick(DitherShape::Triangular), draw, "the same seed, the same stream");
/// ```
///
/// # Real-time
///
/// No method allocates; a draw is one or two words of the generator.
#[derive(Clone, Debug)]
pub struct DitherNoise<F: Real> {
    white: Noise<F>,
    /// The last RPDF draw of a [`HighPassTriangular`](DitherShape::HighPassTriangular) tick, in
    /// `[-1/2, 1/2)`: `None` until the first such tick draws it, and after a restart.
    previous: Option<F>,
}

impl<F: Real> DitherNoise<F> {
    /// Creates a source at the start of the stream `seed` names.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            white: Noise::new(NoiseColour::White, seed),
            previous: None,
        }
    }

    /// Returns to the start of the stream.
    pub fn restart(&mut self) {
        self.white.restart();
        self.previous = None;
    }

    /// Returns the next dither value of `shape`, as a fraction of the quantizer's step: in
    /// `[-1/2, 1/2)` for [`Rectangular`] and in `(-1, 1)` for [`Triangular`] and [`HighPassTriangular`]. Multiply it by the
    /// step ([`quantization_step`](crate::quantization_step)) to get an amplitude.
    ///
    /// [`Rectangular`]: DitherShape::Rectangular
    /// [`Triangular`]: DitherShape::Triangular
    /// [`HighPassTriangular`]: DitherShape::HighPassTriangular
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

    /// Adds a draw of `shape` times `step` to every sample of `signal`, in order.
    pub fn process(&mut self, shape: DitherShape, step: Amplitude, signal: &mut [F]) {
        let step = F::from_unit(step);
        for s in signal {
            *s += self.tick(shape) * step;
        }
    }
}

#[cfg(test)]
mod tests;
