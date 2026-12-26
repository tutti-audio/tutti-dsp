use alloc::vec::Vec;
use core::f64::consts::TAU;
use core::num::NonZeroUsize;

use tutti_units::{Db, Hz, SampleRate};

use crate::{FirDesign, FirError, FirResponse, Stopband};

/// The attenuation of the windowed sinc inside [`min_blep_step`]: 80 dB.
pub const MIN_BLEP_ATTENUATION: Stopband = Stopband::new(Db::new(80.0)).unwrap();

/// The number of table entries per sample to use for [`min_blep_step`] if you have no figure of
/// your own: 64.
///
/// It goes with [`MIN_BLEP_CROSSINGS`], and is the value of figure 4 of E. Brandt, "Hard Sync
/// Without Aliasing", ICMC 2001.
pub const MIN_BLEP_OVERSAMPLING: NonZeroUsize = NonZeroUsize::new(64).unwrap();

/// The number of zero crossings each side of the sinc to use for [`min_blep_step`] if you have no
/// figure of your own: 16.
///
/// It goes with [`MIN_BLEP_OVERSAMPLING`], and is the value of figure 4 of Brandt's paper.
pub const MIN_BLEP_CROSSINGS: NonZeroUsize = NonZeroUsize::new(16).unwrap();

/// Returns a smooth step for an oscillator to use in place of a sudden jump.
///
/// A square or saw wave jumps, and a jump made of bare samples aliases: it adds harsh, unrelated
/// tones. A *minBLEP* is a band-limited step that rings only after the jump, so it needs no
/// look-ahead.
///
/// Entry `j` is the step `j / oversampling` samples after the jump. It starts at exactly 0 and ends
/// at exactly 1, and spans `2 × crossings` samples plus one entry.
///
/// This allocates and runs large transforms, so call it while setting up.
///
/// # Errors
///
/// Returns [`FirError`] if the filter cannot be designed: too few `crossings` for the transition to
/// fit, too long a filter, or an `oversampling` of 1.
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
/// # Algorithm
///
/// E. Brandt, "Hard Sync Without Aliasing", ICMC 2001: a windowed sinc with its cutoff at Nyquist
/// (section 4.2), made minimum phase (6.2) with
/// [`Fir::to_minimum_phase`](crate::Fir::to_minimum_phase), integrated (6.3) and scaled to end at
/// 1.
///
/// The window is Kaiser rather than Brandt's Blackman, so [`MIN_BLEP_ATTENUATION`] sets the
/// stopband and the crossings set the transition, by Kaiser's length formula. Entry `j` is the sum
/// of the taps before `j` over the sum of all of them.
///
/// The integral is a running sum. Brandt notes it is not quite the integral: the error is at high
/// frequencies and is down to 0.25 dB two octaves below the table's rate (6.1). So use an
/// oversampling of several octaves.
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
