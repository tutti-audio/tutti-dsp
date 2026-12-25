use alloc::vec::Vec;
use core::f64::consts::TAU;
use core::num::NonZeroUsize;

use tutti_units::{Db, Hz, SampleRate};

use crate::{FirDesign, FirError, FirResponse, Stopband};

/// The stopband attenuation of the windowed sinc that [`min_blep_step`] integrates: 80 dB.
pub const MIN_BLEP_ATTENUATION: Stopband = Stopband::new(Db::new(80.0)).unwrap();

/// The entries to the sample that [`min_blep_step`] is designed with where an app has no figure of
/// its own: 64, the oversampling of figure 4 of E. Brandt, "Hard Sync Without Aliasing", ICMC
/// 2001, to go with [`MIN_BLEP_CROSSINGS`].
pub const MIN_BLEP_OVERSAMPLING: NonZeroUsize = NonZeroUsize::new(64).unwrap();

/// The zero crossings each side of the sinc's centre that [`min_blep_step`] is designed with where
/// an app has no figure of its own: 16, those of figure 4 of E. Brandt, "Hard Sync Without
/// Aliasing", ICMC 2001, to go with [`MIN_BLEP_OVERSAMPLING`].
pub const MIN_BLEP_CROSSINGS: NonZeroUsize = NonZeroUsize::new(16).unwrap();

/// Designs the minimum-phase band-limited step (minBLEP) of E. Brandt, "Hard Sync Without
/// Aliasing", ICMC 2001: a Kaiser-windowed sinc with `crossings` zero crossings each side of its
/// centre, `oversampling` entries to the sample, its cutoff at Nyquist, made minimum phase
/// ([`Fir::to_minimum_phase`](crate::Fir::to_minimum_phase)), integrated, and scaled to end at 1.
///
/// Entry `j` of the result is the step `j / oversampling` samples after the discontinuity.
///
/// The steps are Brandt's (section 4.2 for the windowed sinc, 6.2 for the conversion, 6.3 for the
/// integration); the window is Kaiser, not Blackman, so the stopband is set by
/// [`MIN_BLEP_ATTENUATION`] and the transition width follows from the number of crossings through
/// Kaiser's length formula. The step at index `j` is the sum of the impulse's taps before `j`,
/// over the sum of all of them, so the step starts at exactly 0 and ends at exactly 1. It spans
/// `2 * crossings` samples (one more for the integration's last entry). Brandt's figure 4 uses an
/// oversampling of 64 and 16 crossings with a Blackman window, the pair [`MIN_BLEP_OVERSAMPLING`]
/// and [`MIN_BLEP_CROSSINGS`] name.
///
/// The integral is a running sum, which Brandt notes is not strictly the integral: the deviation
/// is at high frequencies and falls to 0.25 dB two octaves below the step's rate (section 6.1),
/// so the oversampling should be several octaves.
///
/// This allocates and runs transforms of several hundred thousand points: call it at set-up.
///
/// # Examples
///
/// ```
/// use core::num::NonZeroUsize;
/// use tutti_dsp_fir::min_blep_step;
///
/// let (oversampling, crossings) = (NonZeroUsize::new(16).unwrap(), NonZeroUsize::new(8).unwrap());
/// let step = min_blep_step(oversampling, crossings).unwrap();
/// assert_eq!(step.first(), Some(&0.0));
/// assert_eq!(step.last(), Some(&1.0));
/// ```
///
/// # Errors
///
/// A [`FirError`] when the filter design refuses: a transition that does not fit (too few
/// `crossings`), a filter longer than the conversion takes, or a rate that overflows.
pub fn min_blep_step(
    oversampling: NonZeroUsize,
    crossings: NonZeroUsize,
) -> Result<Vec<f64>, FirError> {
    // The design runs at the oversampled rate with the sample rate of the wave as 1 Hz: the
    // cutoff is Nyquist, 1/2 Hz.
    let rate = SampleRate::new(oversampling.get() as f64).ok_or(FirError::RateOverflow)?;
    // Kaiser's length `(A - 7.95) / (2.285 dw)` for `2 * crossings * oversampling` taps, with
    // `dw` the transition in rad per oversampled sample.
    let attenuation = MIN_BLEP_ATTENUATION.get().get();
    let transition = (attenuation - 7.95) / (2.285 * TAU * 2.0 * crossings.get() as f64);
    let linear = FirDesign::new(
        FirResponse::LowPass {
            cutoff: Hz::new(0.5),
        },
        Hz::new(transition),
    )
    .with_attenuation(MIN_BLEP_ATTENUATION)
    .design(rate)?;
    let impulse = linear.to_minimum_phase()?;

    let mut step = Vec::with_capacity(impulse.taps().len() + 1);
    let mut sum = 0.0;
    step.push(0.0);
    for h in impulse.taps() {
        sum += h;
        step.push(sum);
    }
    for v in &mut step {
        *v /= sum;
    }
    Ok(step)
}

#[cfg(test)]
mod tests;
