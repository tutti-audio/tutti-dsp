use core::f64::consts::PI;

use tutti_dsp_section::DesignError;
use tutti_units::{Hz, SampleRate};

/// The analog frequency the bilinear transform takes `frequency` from: `tan(pi f / fs)`.
///
/// The bilinear transform of Julius O. Smith, *Introduction to Digital Filters* ("Bilinear
/// Transformation"), `s = 2 fs (z - 1) / (z + 1)`, takes the analog frequency `Omega` to the
/// digital frequency `w` by `Omega = 2 fs tan(w / 2)`: the whole analog axis is squeezed into
/// `0..fs / 2`, and a design whose edge is to land on `frequency` must put it at the analog `Omega`
/// of this map (prewarping, Zavalishin, *The Art of VA Filter Design*, "Prewarping").
/// `prewarp` returns that `Omega` over `2 fs`, the gain `g` of a trapezoidal integrator
/// (Zavalishin, "Trapezoidal integration"): the analog frequency in the units of the transform
/// `s = (z - 1) / (z + 1)`, where `w = 2 atan(g)` exactly and the digital response at `f` is the
/// analog response at `g` for the filter whose edge is 1.
///
/// # Errors
///
/// [`DesignError::Cutoff`] for a frequency that is not above 0 Hz and below the Nyquist
/// frequency, where the map has no image (`tan` diverges at Nyquist).
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::prewarp;
/// use tutti_units::{Hz, SampleRate};
///
/// // A quarter of the rate is the digital frequency pi / 2: `tan(pi / 4) = 1`.
/// let g = prewarp(Hz::new(12_000.0), SampleRate::HZ_48000).unwrap();
/// assert!((g - 1.0).abs() < 1e-15);
/// ```
pub fn prewarp(frequency: Hz, rate: SampleRate) -> Result<f64, DesignError> {
    let nyquist = rate.nyquist_scaled(1.0);
    if frequency.get() > 0.0 && frequency < nyquist {
        Ok(libm::tan(PI * frequency.get() / rate.get()))
    } else {
        Err(DesignError::Cutoff {
            cutoff: frequency,
            nyquist,
        })
    }
}

#[cfg(test)]
mod tests;
