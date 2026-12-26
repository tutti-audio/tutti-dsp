use tutti_units::{Drive, Real};

use crate::WaveshaperControls;

mod adaa;

pub(crate) use adaa::{Guard, History, each_frame};

/// A shape that bends each sample: the simplest kind of distortion.
///
/// A curve is a function `y = g(x)` applied to one sample at a time. It leaves quiet samples nearly
/// alone and squashes loud ones, which adds *harmonics*: new tones at multiples of the note's
/// frequency. The *drive* is a gain on the way in, so more drive means more distortion.
///
/// # Examples
///
/// A quiet sample passes `tanh` almost unchanged, and a loud one is bent toward 1:
///
/// ```
/// use tutti_dsp_nonlinear::Curve;
/// use tutti_units::Drive;
///
/// let quiet = Curve::Tanh.apply(0.01f64, Drive::UNITY);
/// assert!((quiet - 0.01).abs() < 1e-6);
/// let loud = Curve::Tanh.apply(2.0f64, Drive::UNITY);
/// assert!(loud > 0.96 && loud < 1.0);
///
/// // `softsign` of 1 is 1 / (1 + 1), and the hard clip stops at 1.
/// assert_eq!(Curve::Softsign.apply(1.0f64, Drive::UNITY), 0.5);
/// assert_eq!(Curve::HardClip.apply(0.75f64, Drive::new(2.0)), 1.0);
/// ```
///
/// # Which curves add what
///
/// Every curve maps 0 to 0. All but [`TanhClip`](Self::TanhClip) treat both signs alike, so they
/// add only *odd* harmonics (3, 5, ...). `TanhClip` adds even ones too, and a *DC offset* (the
/// average moves off 0). Remove that with a DC blocker after it
/// ([`FirstOrder::dc_blocker`](tutti_dsp_section::FirstOrder::dc_blocker)).
///
/// At drive 1, `Tanh`, `Atan` and `Softsign` have slope 1 at 0. For the two staircases the drive is
/// instead the number of steps per unit, at least 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Curve {
    /// `tanh(d x)`: smooth, tube-like saturation.
    Tanh,
    /// `2 / pi atan(pi / 2 d x)`: a slightly harder corner than `Tanh`.
    Atan,
    /// `d x / (1 + |d x|)`: a gentle saturation.
    Softsign,
    /// `clamp(d x, -1, 1)`: the hard clip, which cuts off the tops.
    HardClip,
    /// The triangle fold: a sample past 1 is reflected back instead of stopping there.
    ///
    /// Inside -1 to 1 it changes nothing. From 1 to 3 it gives `2 - u`, from 3 to 5 `u - 4`, and so
    /// on every 4, with `u = d x`. A driven signal gains more harmonics the more it folds.
    TriangleFold,
    /// A staircase of `d` steps per unit, `round(d x) / d`: the sound of a bit crusher.
    Crush,
    /// The staircase of [`Crush`](Self::Crush) with each step rounded into a smooth S (the
    /// ninth-order smoothstep).
    SoftCrush,
    /// An asymmetric saturator: `tanh(d x)` above 0 and a hard clip below.
    ///
    /// The top bends softly toward 1 and the bottom stops dead at -1. Small signals pass unchanged
    /// at drive 1. Because the two halves differ, it adds even harmonics and a DC offset. It has no
    /// second-order [`Antialiasing`](crate::Antialiasing).
    // It is not odd, so a sine of amplitude `A` gains even harmonics: for `A d` small the second
    // is `4 A^3 d^3 / (15 pi)` and the mean (the DC offset of the output) is `-2 A^3 d^3 / (9 pi)`
    // (the cubic term of `tanh`, `-u^3 / 3`, acts on the positive half-cycle alone), growing with
    // the amplitude; the offset is part of the output and the curve does not remove it. It has
    // the first order of [`Antialiasing`](crate::Antialiasing) and no second.
    TanhClip,
}

impl Curve {
    /// Returns `x` shaped by this curve at `drive`.
    ///
    /// The result is finite for every finite `x`. A drive outside
    /// [`MIN_DRIVE`](crate::WaveshaperControls::MIN_DRIVE) to
    /// [`MAX_DRIVE`](crate::WaveshaperControls::MAX_DRIVE) is moved to the nearer end, and a NaN to
    /// the lower one.
    ///
    /// See [`Curve`] for an example.
    #[inline]
    #[must_use]
    pub fn apply<F: Real>(self, x: F, drive: Drive) -> F {
        self.at_hardness(self.hardness(F::from_unit(drive)), x)
    }

    /// The hardness the curve runs at for `drive`, floored the way the curve needs.
    #[inline(always)]
    pub(crate) fn hardness<F: Real>(self, drive: F) -> F {
        let drive = drive
            .max(F::from_unit(WaveshaperControls::MIN_DRIVE))
            .min(F::from_unit(WaveshaperControls::MAX_DRIVE));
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
