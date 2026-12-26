use tutti_units::Real;

/// Returns the size below which a fading value counts as zero: 1e-19 in `f32`, 1e-150 in `f64`.
///
/// That is 380 dB or more below full scale, so it cannot change how a sample of 1e-3 or more
/// rounds.
///
/// The filters here set a fading state to zero once it is below this. With flush-to-zero on, a
/// state would otherwise stop shrinking just above the smallest normal float and never reach zero.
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
