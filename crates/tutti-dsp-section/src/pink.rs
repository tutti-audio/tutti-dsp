use tutti_units::{Hz, Real, SampleRate};

use crate::design::{DesignError, prewarp};
use crate::{Cascade, FirstOrder};

/// The sections of a [`pinking`] filter.
pub const PINKING_SECTIONS: usize = 11;

/// The share of the sample rate the pole-zero pairs of a [`pinking`] filter reach up to.
const TOP_OF_RATE: f64 = 0.35;

/// A pinking filter: white noise in gives pink noise out, a gain that falls 3 dB with every
/// doubling of the frequency (10 dB a decade) above `corner`, and 1 at DC.
///
/// A slope of half a pole is no rational function, so it is approximated by first-order sections
/// whose poles and zeros alternate along a logarithmic frequency axis (after Julius O. Smith,
/// *Spectral Audio Signal Processing*, "Example: Synthesis of 1/F Noise (Pink Noise)"): with `N =
/// PINKING_SECTIONS` and `r = (0.35 fs / corner)^(1 / N)`, section `k` has its pole at `corner
/// r^k` and its zero at `corner r^(k + 1/2)`, each placed by the bilinear transform with its
/// frequency prewarped, and is scaled to a gain of 1 at DC. From `4 corner` up to 20 kHz (or
/// `0.45 fs` where that is lower) the response is within 0.3 dB of a straight line of that slope,
/// for a `corner` from 20 Hz to 1 kHz at rates from 44.1 to 192 kHz. A `corner` at or above `0.35 fs` leaves no room for a
/// slope: every section passes its input.
///
/// The sections are direct form, for a corner that holds still.
///
/// # Errors
///
/// [`DesignError::Cutoff`] for a corner that is not above 0 Hz and below the Nyquist frequency.
///
/// # Examples
///
/// ```
/// use tutti_dsp_section::{Section, pinking};
/// use tutti_units::{Hz, SampleRate};
///
/// let filter = pinking::<f64>(Hz::new(20.0), SampleRate::HZ_48000).unwrap();
/// let mut state = Default::default();
/// let mut last = 0.0;
/// for _ in 0..48_000 {
///     last = filter.tick(&mut state, 1.0);
/// }
/// // DC passes.
/// assert!((last - 1.0).abs() < 1e-6);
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
