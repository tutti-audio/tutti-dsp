use tutti_units::{Hz, Real, SampleRate};

use crate::design::{DesignError, prewarp};
use crate::{Cascade, FirstOrder};

/// The number of sections in a [`pinking`] filter.
pub const PINKING_SECTIONS: usize = 11;

/// The share of the sample rate the pole-zero pairs of a [`pinking`] filter reach up to.
const TOP_OF_RATE: f64 = 0.35;

/// Creates the filter that turns white noise into pink noise.
///
/// *White noise* has equal strength at every frequency. *Pink noise* falls 3 dB with every doubling
/// of the frequency, and sounds more balanced to the ear.
///
/// The gain is 1 at 0 Hz and falls above `corner`. A `corner` of 35 % of the sample rate or higher
/// leaves no room to fall, and the input passes unchanged.
///
/// # Errors
///
/// Returns [`DesignError::Cutoff`] unless `corner` is above 0 Hz and below *Nyquist*, half the
/// sample rate.
///
/// # Accuracy
///
/// From `4 corner` up to 20 kHz (or 0.45 of the sample rate if lower), the response is within 0.3
/// dB of the ideal slope. That holds for a `corner` of 20 Hz to 1 kHz at sample rates of 44.1 to
/// 192 kHz.
///
/// # Algorithm
///
/// First-order sections whose poles and zeros alternate on a logarithmic frequency axis (Julius O.
/// Smith, *Spectral Audio Signal Processing*, "Example: Synthesis of 1/F Noise (Pink Noise)").
///
/// With `N = PINKING_SECTIONS` and `r = (0.35 rate / corner)^(1 / N)`, section `k` has its pole at
/// `corner r^k` and its zero at `corner r^(k + 1/2)`. The sections are direct form, so keep
/// `corner` still.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{Section, pinking};
/// use tutti_units::{Hz, SampleRate};
///
/// let filter = pinking::<f64>(Hz::new(20.0), SampleRate::HZ_48000)?;
/// let mut state = Default::default();
/// let mut last = 0.0;
/// for _ in 0..48_000 {
///     last = filter.tick(&mut state, 1.0);
/// }
/// // A constant passes unchanged.
/// assert!((last - 1.0).abs() < 1e-6);
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
pub fn pinking<F: Real>(
    corner: Hz,
    rate: SampleRate,
) -> Result<Cascade<FirstOrder<F>, PINKING_SECTIONS>, DesignError> {
    prewarp(corner, rate)?;
    let corner = corner.get();
    let span = TOP_OF_RATE * rate.get() / corner;
    let octaves = <f64 as Real>::log2(span) / PINKING_SECTIONS as f64;
    let mut sections = [FirstOrder::IDENTITY; PINKING_SECTIONS];
    if octaves > 0.0 {
        for (k, section) in sections.iter_mut().enumerate() {
            let at = |steps: f64| corner * <f64 as Real>::exp2(octaves * steps);
            let pole = prewarp(Hz::new(at(k as f64)), rate)?;
            let zero = prewarp(Hz::new(at(k as f64 + 0.5)), rate)?;
            // `(s + zero) / (s + pole)` under `s = (z - 1) / (z + 1)`, times `pole / zero`.
            let scale = pole / (zero * (1.0 + pole));
            *section = FirstOrder {
                b0: F::from_design(scale * (1.0 + zero)),
                b1: F::from_design(scale * (zero - 1.0)),
                a1: F::from_design((pole - 1.0) / (pole + 1.0)),
            };
        }
    }
    Ok(Cascade::new(sections))
}

#[cfg(test)]
mod tests;
