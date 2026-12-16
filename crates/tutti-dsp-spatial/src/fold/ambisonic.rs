//! The ambisonic fold: reorder, rescale, drop or zero-fill, by harmonic.
//!
//! A channel is one real spherical harmonic, named by its ACN index `n = l² + l + m` (degree `l`,
//! `m` in `-l..=l`). A format stores the harmonics in an order ([`AmbisonicOrdering`]) and scales each
//! by a normalization ([`AmbisonicNormalization`]); a conversion reads every destination harmonic from
//! the source channel that holds it, times the ratio of the two scales, or silence where the source has
//! no such harmonic.

use alloc::vec::Vec;

use tutti_buffers::{AmbisonicFormat, AmbisonicNormalization, AmbisonicOrdering};

use super::{FoldError, Rows};

/// The ACN index held by FuMa channel `i` (`W X Y Z R S T U V K L M N O P Q`).
///
/// Furse-Malham exists to third order, the highest an
/// [`AmbisonicOrder`](tutti_buffers::AmbisonicOrder) holds, so no format asks for a FuMa channel past
/// `Q`.
const FUMA_TO_ACN: [usize; 16] = [0, 3, 1, 2, 6, 7, 5, 8, 4, 12, 13, 11, 14, 10, 15, 9];

/// The FuMa channel holding ACN harmonic `n`: the inverse of [`FUMA_TO_ACN`] (`W Y Z X V T R S U Q O M K
/// L N P` in ACN order).
const ACN_TO_FUMA: [usize; 16] = [0, 2, 3, 1, 8, 6, 4, 5, 7, 15, 13, 11, 9, 10, 12, 14];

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

/// The degree `l` of ACN harmonic `n`: `⌊√n⌋`.
fn degree(n: usize) -> usize {
    n.isqrt()
}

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
    fn of(normalization: AmbisonicNormalization) -> Option<Self> {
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
            let (num, den) = MAXN_SQUARED[n];
            libm::sqrt(f64::from(num) / f64::from(den))
        };
        match self {
            Self::Sn3d => 1.0,
            Self::N3d => libm::sqrt((2 * degree(n) + 1) as f64),
            Self::MaxN => maxn(),
            // FuMa is MaxN with W at -3 dB.
            Self::FuMa if n == 0 => maxn() * core::f64::consts::FRAC_1_SQRT_2,
            Self::FuMa => maxn(),
        }
    }
}

/// The ACN harmonic stored in channel `i` of `ordering`.
fn acn(ordering: AmbisonicOrdering, i: usize) -> usize {
    match ordering {
        AmbisonicOrdering::Acn => i,
        AmbisonicOrdering::FuMa => FUMA_TO_ACN[i],
    }
}

/// The channel of `ordering` that holds ACN harmonic `n`.
fn channel(ordering: AmbisonicOrdering, n: usize) -> usize {
    match ordering {
        AmbisonicOrdering::Acn => n,
        AmbisonicOrdering::FuMa => ACN_TO_FUMA[n],
    }
}

/// One destination channel per harmonic of `dst`: the source channel holding it scaled by the ratio of
/// the two normalizations, or silent past the source's order. Orders above the destination's are not
/// read.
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
        match (Scale::of(from), Scale::of(to)) {
            (Some(f), Some(t)) => Some((f, t)),
            _ => return Err(FoldError::PlanarNormalization { src: from, dst: to }),
        }
    };
    let src_width = src.channels().count();
    Ok((0..dst.channels().count())
        .map(|j| {
            let n = acn(dst.ordering(), j);
            if n >= src_width {
                return Vec::new();
            }
            let gain = scales.map_or(1.0, |(f, t)| t.over_sn3d(n) / f.over_sn3d(n));
            alloc::vec![(channel(src.ordering(), n), gain)]
        })
        .collect())
}
