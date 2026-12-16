//! How long a section rings: the tail of a pole radius.

use tutti_units::{Db, Real, Samples, Tail};

/// The tail of a section whose slowest pole has modulus `radius`, whose response is
/// `n^(multiplicity - 1) radius^n` at its slowest (a pole repeated `multiplicity` times) and
/// whose numerator reaches `delays` frames back.
///
/// The frames are those until that envelope falls to `floor`, plus one time constant of the pole
/// (`1 / -ln radius`), because the response of a section peaks some frames in and not at the
/// first one, and plus the `delays` of the numerator. It errs long. A radius that is NaN or at
/// least 1 is [`Tail::Unbounded`]; a radius of 0 or less has only the `delays`.
pub(crate) fn ring_out(radius: f64, multiplicity: u32, delays: u32, floor: Db) -> Tail {
    if radius.is_nan() || radius >= 1.0 {
        return Tail::Unbounded;
    }
    let delays = f64::from(delays);
    let frames = if radius <= 0.0 {
        delays
    } else {
        let eps = <f64 as Real>::ln(floor.to_amplitude().get());
        let per_frame = -<f64 as Real>::ln(radius);
        let mut frames = eps / -per_frame;
        for _ in 0..3 {
            let poly = f64::from(multiplicity.saturating_sub(1))
                * <f64 as Real>::ln(Real::max(frames, 2.0));
            frames = (eps.abs() + poly) / per_frame;
        }
        Real::max(frames, 0.0) + 1.0 / per_frame + delays
    };
    if frames >= usize::MAX as f64 {
        return Tail::Unbounded;
    }
    // `as` saturates, and the count is non-negative.
    let frames = <f64 as Real>::ceil(frames) as usize;
    if frames == 0 {
        Tail::None
    } else {
        Tail::Finite(Samples::new(frames))
    }
}
