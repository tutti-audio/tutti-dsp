use alloc::vec::Vec;

use tutti_buffers::{AmbisonicFormat, AmbisonicNormalization};
use tutti_units::Real;

use super::{FoldError, Rows};
use crate::ambisonic::{degree_of, n3d_over_sn3d};

/// The square of MaxN's gain over SN3D, as a ratio, per ACN harmonic: the reciprocal of the square of
/// the harmonic's peak over the sphere. Degrees 0 and 1 peak at one; degree 2 is `4/3` except `R` (1);
/// degree 3 is `8/5` for `P` and `Q`, `9/5` for `N` and `O`, `45/32` for `L` and `M`, and 1 for `K`.
/// The tests measure each peak over the sphere.
const MAXN_SQUARED: [(u32, u32); 16] = [
    (1, 1),
    (1, 1),
    (1, 1),
    (1, 1),
    (4, 3),
    (4, 3),
    (1, 1),
    (4, 3),
    (4, 3),
    (8, 5),
    (9, 5),
    (45, 32),
    (1, 1),
    (45, 32),
    (9, 5),
    (8, 5),
];

/// A full-sphere normalization: the four whose scales over SN3D are defined for every harmonic.
#[derive(Clone, Copy)]
enum Scale {
    Sn3d,
    N3d,
    MaxN,
    FuMa,
}

impl Scale {
    /// The full-sphere scale of `normalization`, or `None` for a 2D one.
    fn from_normalization(normalization: AmbisonicNormalization) -> Option<Self> {
        use AmbisonicNormalization as N;
        match normalization {
            N::Sn3d => Some(Self::Sn3d),
            N::N3d => Some(Self::N3d),
            N::MaxN => Some(Self::MaxN),
            N::FuMa => Some(Self::FuMa),
            N::Sn2d | N::N2d => None,
        }
    }

    /// What multiplies an SN3D channel to give ACN harmonic `n` in this scale.
    fn over_sn3d(self, n: usize) -> f64 {
        let maxn = || {
            let (numerator, den) = MAXN_SQUARED[n];
            <f64 as Real>::sqrt(f64::from(numerator) / f64::from(den))
        };
        match self {
            Self::Sn3d => 1.0,
            Self::N3d => n3d_over_sn3d(degree_of(n)),
            Self::MaxN => maxn(),
            // FuMa is MaxN with W at -3 dB.
            Self::FuMa if n == 0 => maxn() * core::f64::consts::FRAC_1_SQRT_2,
            Self::FuMa => maxn(),
        }
    }
}

/// One destination channel per component of `dst`, in its channel order: the source channel that
/// holds the same harmonic (the same ACN number) scaled by the ratio of the two normalizations, or
/// silent where the source has no such component. A source component that `dst` lacks is not read.
///
/// The two formats list their own [`components`](AmbisonicFormat::components), so a mixed-order
/// format, which leaves some harmonics of its order out, is placed like any other.
///
/// A 2D normalization ([`Sn2d`](AmbisonicNormalization::Sn2d), [`N2d`](AmbisonicNormalization::N2d)) is
/// defined for the horizontal harmonics only, while the set holds every channel of its order; it
/// converts to itself (a reorder, drop or zero-fill) and to nothing else, and any other pairing is
/// [`FoldError::PlanarNormalization`].
pub(super) fn rows(src: AmbisonicFormat, dst: AmbisonicFormat) -> Result<Rows, FoldError> {
    let (from, to) = (src.normalization(), dst.normalization());
    // `None` is one scale on both sides, a plain reorder; `Some` holds both full-sphere scales.
    let scales = if from == to {
        None
    } else {
        match (
            Scale::from_normalization(from),
            Scale::from_normalization(to),
        ) {
            (Some(f), Some(t)) => Some((f, t)),
            _ => {
                return Err(FoldError::PlanarNormalization {
                    input: from,
                    output: to,
                });
            }
        }
    };
    let sources = src.components();
    Ok(dst
        .components()
        .map(|component| {
            let n = component.acn();
            let Some(source) = sources.clone().position(|s| s.acn() == n) else {
                return Vec::new();
            };
            let n = usize::from(n);
            let gain = scales.map_or(1.0, |(f, t)| t.over_sn3d(n) / f.over_sn3d(n));
            alloc::vec![(source, gain)]
        })
        .collect())
}
