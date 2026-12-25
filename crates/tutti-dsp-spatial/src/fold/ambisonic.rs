use alloc::vec::Vec;

use tutti_buffers::{AmbisonicFormat, AmbisonicNormalization};
use tutti_units::{Azimuth, Direction, Elevation, Real};

use super::{FoldError, Rows};
use crate::ambisonic::{degree_of, n3d_over_sn3d, sn3d};

/// The square of MaxN's gain over SN3D, as a ratio, per ACN harmonic up to degree 3: the reciprocal
/// of the square of the harmonic's peak over the sphere. Degrees 0 and 1 peak at one; degree 2 is
/// `4/3` except `R` (1); degree 3 is `8/5` for `P` and `Q`, `9/5` for `N` and `O`, `45/32` for `L`
/// and `M`, and 1 for `K`. Above degree 3 the peaks are not ratios of small integers, and
/// [`peak`] searches for them. The tests measure each peak over the sphere.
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

/// The largest magnitude over the sphere of the SN3D harmonic of ACN number `n`, to within the
/// rounding of its evaluation, some `1e-14`.
///
/// Its azimuth factor peaks at one, so the search is over the elevation alone, at the azimuth 0 of
/// the cosine harmonic of the same degree and index. The lobes of a harmonic of degree 7 or under
/// are over 20 degrees wide: every local maximum of a grid of one degree is refined by a golden
/// section.
fn peak(n: usize) -> f64 {
    let degree = degree_of(n);
    let centre = usize::from(degree) * usize::from(degree) + usize::from(degree);
    let cosine = centre + n.abs_diff(centre);
    let at = |elevation: f64| {
        // Past a pole the harmonic mirrors itself, so a clamp to the pole finds the same peak.
        let direction = Direction::new(Azimuth::new(0.0), Elevation::clamped(elevation));
        sn3d(degree, direction)[cosine].abs()
    };
    let golden = (<f64 as Real>::sqrt(5.0) - 1.0) / 2.0;
    let mut best = 0.0;
    for i in -90i32..=90 {
        let here = f64::from(i);
        let value = at(here);
        if value < at(here - 1.0) || value < at(here + 1.0) {
            continue;
        }
        let (mut low, mut high) = (here - 1.0, here + 1.0);
        // 40 steps leave a bracket of 1e-8 degrees, where the harmonic is flat to the rounding.
        for _ in 0..40 {
            let (a, b) = (high - golden * (high - low), low + golden * (high - low));
            if at(a) < at(b) {
                low = a;
            } else {
                high = b;
            }
        }
        best = <f64 as Real>::max(best, <f64 as Real>::max(value, at(low)));
    }
    best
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
        let maxn = || match MAXN_SQUARED.get(n) {
            Some(&(numerator, den)) => <f64 as Real>::sqrt(f64::from(numerator) / f64::from(den)),
            None => 1.0 / peak(n),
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
