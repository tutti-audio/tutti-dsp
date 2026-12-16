//! Dither: the noise added to a signal before it is quantized.
//!
//! Dither decorrelates the quantization error from the signal (Zölzer, *Digital Audio Signal
//! Processing*, "Dither"; Lipshitz, Wannamaker and Vanderkooy, "Quantization and dither: a
//! theoretical survey", JAES 1992). With a quantizer of step `Δ` and a dither `d` drawn from a
//! density of width `Δ` (RPDF) or `2Δ` (TPDF), the error `e = Q(x + d) - x` has:
//!
//! | dither | mean of `e` | variance of `e` |
//! |---|---|---|
//! | RPDF, uniform on `[-Δ/2, Δ/2)` | 0, for every `x` | between 0 and `Δ²/4`, depending on `x` |
//! | TPDF, triangular on `(-Δ, Δ)` | 0, for every `x` | `Δ²/4`, for every `x` |
//!
//! The variance of the TPDF error is the dither's `Δ²/6` and the rounding's `Δ²/12`.

use tutti_buffers::Float;
use tutti_dsp_noise::{Noise, NoiseColour};
use tutti_units::Amplitude;

/// The probability density of the noise a [`DitherNoise`] draws.
///
/// The enum can grow (a Gaussian or a high-pass TPDF are other dithers), so a caller does not match
/// on it: what it needs of a shape is a method ([`peak`](Self::peak)).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DitherShape {
    /// RPDF: one uniform draw in `[-1/2, 1/2)` steps, a variance of `Δ²/12`.
    Rectangular,
    /// TPDF: the sum of two independent RPDF draws, in `(-1, 1)` steps, a variance of `Δ²/6`.
    Triangular,
}

impl DitherShape {
    /// The largest magnitude a draw of this shape can have, in steps: half a step for
    /// [`Rectangular`](Self::Rectangular) and one for [`Triangular`](Self::Triangular). A caller
    /// sizing headroom for the dither reads it here and does not copy the table.
    #[must_use]
    pub fn peak(self) -> Amplitude {
        match self {
            Self::Rectangular => Amplitude::clamped(0.5),
            Self::Triangular => Amplitude::clamped(1.0),
        }
    }
}

/// A seeded source of dither, one generator word for each RPDF draw.
///
/// The words come from the white stream of [`Noise`], in the order the draws are asked for, so the
/// stream is continuous across blocks and the same seed gives the same draws: a TPDF draw takes two
/// words. A draw is on the float's own grid (`2^-24` for `f32`, `2^-53` for `f64`).
#[derive(Clone, Debug)]
pub struct DitherNoise<F: Float> {
    white: Noise<F>,
}

impl<F: Float> DitherNoise<F> {
    /// A source at the start of the stream `seed` names.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            white: Noise::new(NoiseColour::White, seed),
        }
    }

    /// Back to the start of the stream.
    pub fn reset(&mut self) {
        self.white.reset();
    }

    /// The next draw of `shape`, in steps: in `[-1/2, 1/2)` for [`Rectangular`] and in `(-1, 1)` for
    /// [`Triangular`]. Multiply it by the step of the quantizer.
    ///
    /// [`Rectangular`]: DitherShape::Rectangular
    /// [`Triangular`]: DitherShape::Triangular
    #[inline]
    pub fn tick(&mut self, shape: DitherShape) -> F {
        let half = F::lit(0.5);
        match shape {
            DitherShape::Rectangular => self.white.tick() * half,
            DitherShape::Triangular => {
                let first = self.white.tick();
                (first + self.white.tick()) * half
            }
        }
    }

    /// Adds a draw of `shape` times `step` to every sample of `signal`, in order. No allocation.
    pub fn process(&mut self, shape: DitherShape, step: Amplitude, signal: &mut [F]) {
        let step = F::from_unit(step);
        for s in signal {
            *s += self.tick(shape) * step;
        }
    }
}

#[cfg(test)]
mod tests;
