//! [`Curve`]: the memoryless waveshaping curves, each a few lines of arithmetic.

use tutti_units::{Drive, Real};

mod adaa;

pub(crate) use adaa::{Guard, History, each_frame};

/// A memoryless waveshaping curve: a function `y = g(x)` applied to each sample alone
/// (Zavalishin, *The Art of VA Filter Design*, 6.1 "Waveshaping" and 6.2 "Saturators").
///
/// Every curve passes `0` to `0`, and every curve but [`TanhClip`](Self::TanhClip) is odd
/// (`g(-x) = -g(x)`, the staircases too), so a sine gains only odd harmonics; `TanhClip` has
/// different positive and negative knees, so a sine gains even harmonics as well and a mean (a DC
/// offset), which no curve removes: follow it with a DC blocker
/// ([`FirstOrder::dc_blocker`](tutti_dsp_section::FirstOrder::dc_blocker)). The saturators `Tanh`, `Atan` and `Softsign` have unit slope at the
/// origin, so at drive 1 a small signal passes unchanged and a larger one is bent toward `+-1`.
/// There is no `Default`: every use picks a curve.
///
/// The drive is the gain into the curve, floored at 0. For the two staircases it is instead the
/// number of levels per unit, floored at 1 (fewer than one level per unit is not a staircase).
///
/// # Examples
///
/// ```
/// use tutti_dsp_nonlinear::Curve;
/// use tutti_units::Drive;
///
/// // `softsign` of `x = 1` is `x / (1 + |x|) = 1/2`.
/// assert_eq!(Curve::Softsign.apply(1.0f64, Drive::UNITY), 0.5);
/// // The hard clip stops at 1.
/// assert_eq!(Curve::HardClip.apply(0.75f64, Drive::new(2.0)), 1.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Curve {
    /// `tanh(d x)`: smooth, tube-like saturation.
    Tanh,
    /// `2 / pi atan(pi / 2 d x)`: a slightly harder knee than `Tanh`, rescaled to saturate at
    /// `+-1` with unit slope at the origin.
    Atan,
    /// `d x / (1 + |d x|)`: a gentle saturation.
    Softsign,
    /// `clamp(d x, -1, 1)`: the hard clip.
    HardClip,
    /// The triangle fold (a wavefolder): the input, at the drive, reflected back into `-1..=1`
    /// at each edge instead of stopping there, so it is the identity inside `-1..=1`, `2 - u`
    /// from 1 to 3, `u - 4` from 3 to 5, and so on with a period of 4 (`2 / pi asin(sin(pi u /
    /// 2))`, `u = d x`). Unlike the clip it stays in range by turning, so a driven signal gains
    /// harmonics as it folds.
    TriangleFold,
    /// A staircase of `d` levels per unit: `round(d x) / d`, the quantizer of a bit crusher.
    Crush,
    /// A smoothed staircase: each step of `Crush` joined by the ninth-order smoothstep, so every
    /// step is a smooth S rather than a jump.
    SoftCrush,
    /// An asymmetric saturator: `tanh(d x)` for `x >= 0` and `clamp(d x, -1, 1)` below, so the
    /// positive half bends softly toward `+1` and the negative half runs straight to a hard stop
    /// at `-1`. The shape of the static transfer of a tube stage, which rounds off toward one
    /// limit and stops sharply at the other, after the asymmetric static nonlinearities Pakarinen
    /// and Yeh review ("A Review of Digital Techniques for Modeling Vacuum-Tube Guitar
    /// Amplifiers", *Computer Music Journal* 33(2), 2009). The slope is 1 at the origin on both
    /// sides and the curve is continuous with a continuous first derivative there, so a small
    /// signal passes unchanged at drive 1.
    ///
    /// It is not odd, so a sine of amplitude `A` gains even harmonics: for `A d` small the second
    /// is `4 A^3 d^3 / (15 pi)` and the mean (the DC offset of the output) is `-2 A^3 d^3 / (9 pi)`
    /// (the cubic term of `tanh`, `-u^3 / 3`, acts on the positive half-cycle alone), growing with
    /// the amplitude; the offset is part of the output and the curve does not remove it. It has
    /// the first order of [`Antialiasing`](crate::Antialiasing) and no second.
    TanhClip,
}

impl Curve {
    /// Shapes one sample: `x` through this curve at `drive`, in the float `F`.
    ///
    /// Gives a finite result for every finite `x` and any drive.
    #[inline]
    #[must_use]
    pub fn apply<F: Real>(self, x: F, drive: Drive) -> F {
        self.at_hardness(self.hardness(F::from_unit(drive)), x)
    }

    /// The hardness the curve runs at for `drive`, floored the way the curve needs.
    #[inline(always)]
    pub(crate) fn hardness<F: Real>(self, drive: F) -> F {
        let drive = drive.max(F::ZERO);
        match self {
            Self::Crush | Self::SoftCrush => drive.max(F::ONE),
            _ => drive,
        }
    }

    /// The curve at a hardness from [`hardness`](Self::hardness).
    #[inline(always)]
    pub(crate) fn at_hardness<F: Real>(self, hardness: F, x: F) -> F {
        let (half, one) = (F::lit(0.5), F::ONE);
        match self {
            Self::Tanh => (x * hardness).tanh(),
            // Rescaled to saturate at ±1 while keeping unit slope at the origin.
            Self::Atan => (x * (hardness * F::PI * half)).atan() * (F::lit(2.0) / F::PI),
            Self::Softsign => {
                // Clamped to the float's range: a product that overflows reads as its end.
                let y = (x * hardness).clamp(-F::MAX, F::MAX);
                y / (one + y.abs())
            }
            Self::HardClip => (x * hardness).clamp(-one, one),
            Self::TriangleFold => triangle_fold(x * hardness),
            Self::Crush => {
                let y = x * hardness;
                // A product past the float's range is far past its integers: the step is `x`.
                if y.is_finite() {
                    y.round() / hardness
                } else {
                    x
                }
            }
            Self::SoftCrush => {
                let y = x * hardness;
                if y.is_finite() {
                    let step = y.floor();
                    (step + smooth9(y - step)) / hardness
                } else {
                    x
                }
            }
            Self::TanhClip => {
                let u = x * hardness;
                if u >= F::ZERO {
                    u.tanh()
                } else {
                    u.clamp(-one, one)
                }
            }
        }
    }

    /// Runs `body` with this curve as a **constant**, one arm per curve, so a loop inside `body`
    /// is compiled for its own curve: the `match` in [`at_hardness`](Self::at_hardness) folds
    /// away instead of running per sample.
    #[inline(always)]
    pub(crate) fn specialize<R>(self, body: impl FnOnce(Self) -> R) -> R {
        match self {
            Self::Tanh => body(Self::Tanh),
            Self::Atan => body(Self::Atan),
            Self::Softsign => body(Self::Softsign),
            Self::HardClip => body(Self::HardClip),
            Self::TriangleFold => body(Self::TriangleFold),
            Self::Crush => body(Self::Crush),
            Self::SoftCrush => body(Self::SoftCrush),
            Self::TanhClip => body(Self::TanhClip),
        }
    }

    /// `input` through the curve at one `hardness`, into `output`. The loop is compiled for the
    /// curve, so the curve inlines.
    #[inline(always)]
    pub(crate) fn shape_steady<F: Real>(self, hardness: F, input: &[F], output: &mut [F]) {
        self.specialize(|k| {
            for (o, &x) in output.iter_mut().zip(input) {
                *o = k.at_hardness(hardness, x);
            }
        });
    }

    /// `input` through the curve at a hardness per frame, into `output`.
    #[inline(always)]
    pub(crate) fn shape_each<F: Real>(self, hardness: &[F], input: &[F], output: &mut [F]) {
        self.specialize(|k| {
            for ((o, &x), &h) in output.iter_mut().zip(input).zip(hardness) {
                *o = k.at_hardness(h, x);
            }
        });
    }
}

/// `u` reduced by whole periods of the triangle fold to `-2..=2`: `u - 4 round(u / 4)`, exact
/// (each step is a power-of-two scaling, a rounding to a whole number, or a subtraction of two
/// floats within a factor of two). A `u` past the float's range reads as its end, so a finite
/// input never makes a non-finite fold.
#[inline(always)]
pub(crate) fn fold_phase<F: Real>(u: F) -> F {
    let u = u.clamp(-F::MAX * F::lit(0.25), F::MAX * F::lit(0.25));
    u - F::lit(4.0) * (u * F::lit(0.25)).round()
}

/// The triangle fold of `u`: the triangle wave of period 4 and amplitude 1 that is `u` on
/// `-1..=1`, `2 - u` on `1..=3`, and odd.
#[inline(always)]
pub(crate) fn triangle_fold<F: Real>(u: F) -> F {
    let (w, one) = (fold_phase(u), F::ONE);
    if w > one {
        F::lit(2.0) - w
    } else if w < -one {
        F::lit(-2.0) - w
    } else {
        w
    }
}

/// The ninth-order smoothstep: `0 -> 0`, `1 -> 1`, with the first four derivatives zero at both
/// ends, so each [`Curve::SoftCrush`] step is a smooth S rather than a jump. The coefficients are
/// exact in both widths.
#[inline]
pub(crate) fn smooth9<F: Real>(x: F) -> F {
    let x2 = x * x;
    ((((F::lit(70.0) * x - F::lit(315.0)) * x + F::lit(540.0)) * x - F::lit(420.0)) * x
        + F::lit(126.0))
        * x2
        * x2
        * x
}

#[cfg(test)]
pub(crate) mod tests;
