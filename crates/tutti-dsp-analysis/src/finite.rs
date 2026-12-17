//! The first value of a slice that is not finite.

use tutti_units::Real;

/// The index of the first NaN or infinity in `values`, or `None` when every value is finite.
pub(crate) fn first_non_finite<F: Real>(values: &[F]) -> Option<usize> {
    values.iter().position(|&v| {
        let v: f64 = v.into();
        !v.is_finite()
    })
}

#[cfg(test)]
mod tests;
