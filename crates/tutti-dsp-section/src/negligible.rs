use tutti_units::Real;

/// The magnitude under which a value that is on its way to 0 is taken to be there: 1e-19 in `f32`
/// and 1e-150 in `f64`, 380 dB and more under a full-scale signal, so no sample of 1e-3 or more can
/// round differently for it.
///
/// Under flush-to-zero (the renderer runs in `flush_denormals::with_no_denormals`) a recurrence
/// that adds a step to its state stops shrinking where the step falls under the smallest normal
/// float while the state is still normal, and a ring ends in a fixed value or a slow rotation
/// near 1e-38 in `f32` instead of at 0. [`SvfCoefficients::tick`](crate::SvfCoefficients::tick)
/// and [`OnePole::step`](crate::OnePole::step) take the state to its rest, 0 or the target, once
/// it is under this level, so a ring ends at exactly 0.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::negligible;
///
/// assert_eq!(negligible::<f32>(), 1e-19);
/// assert_eq!(negligible::<f64>(), 1e-150);
/// ```
#[must_use]
pub fn negligible<F: Real>() -> F {
    F::from_design(if core::mem::size_of::<F>() <= 4 {
        1e-19
    } else {
        1e-150
    })
}
