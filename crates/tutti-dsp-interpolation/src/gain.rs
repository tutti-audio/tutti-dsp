use tutti_buffers::{Float, FloatWidth};
use tutti_units::Real;

/// `log2(10) / 20`: the binary logarithm of the gain of one decibel.
const LOG2_GAIN_PER_DB: f64 = core::f64::consts::LOG2_10 / 20.0;

/// Returns the number to multiply by for a change of `db` decibels, `10^(db / 20)`.
///
/// Decibels measure level on a logarithmic scale: 0 dB leaves a signal as it is, -6 dB about halves
/// it, and +20 dB makes it ten times as large. `-inf` gives 0, a level too high for the float gives
/// infinity, and NaN gives NaN.
///
/// # Examples
///
/// ```
/// use tutti_dsp_interpolation::db_to_gain;
///
/// assert_eq!(db_to_gain(0.0_f32), 1.0);
/// assert!((db_to_gain(-6.0_f32) - 0.501_187).abs() < 1e-6);
/// assert_eq!(db_to_gain(f32::NEG_INFINITY), 0.0);
/// ```
///
/// # Precision
///
/// In `f32` it is taken as `2^(db log2(10) / 20)` in `f64` and rounded once, within 0.51 ulp. In
/// `f64` it is `10^(db / 20)`, within a relative 5e-15 for `db` within 200 either way.
#[inline]
#[must_use]
pub fn db_to_gain<F: Float>(db: F) -> F {
    match F::WIDTH {
        FloatWidth::F32 => {
            let gain = <f64 as Real>::exp2(db.into() * LOG2_GAIN_PER_DB);
            F::from_f32(gain as f32)
        }
        FloatWidth::F64 => F::lit(10.0).powf(db / F::lit(20.0)),
    }
}

#[cfg(test)]
mod tests;
