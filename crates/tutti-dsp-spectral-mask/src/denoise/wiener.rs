//! The Wiener gain from the a-priori SNR, with the decision-directed estimate (Ephraim and Malah,
//! 1984).

use alloc::vec;
use alloc::vec::Vec;

use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
use tutti_units::{Real, Unit};

use super::{GainRule, SpectralFloor, check_frames};
use crate::hpss::MaskError;

/// The weight `alpha` of the decision-directed estimate: how much of a bin's a-priori SNR is the
/// last frame's clean estimate rather than this frame's own. 0 uses this frame alone (the plain
/// Wiener gain of a power subtraction); near 1 the estimate follows the signal slowly, which
/// removes the isolated bursts of residual noise a frame-by-frame gain leaves, and slows the
/// attack of a sound that starts.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 0.999, neutral = 0.0))]
pub struct Smoothing(f64);

/// The Wiener gain `xi / (1 + xi)` of each bin, from its a-priori SNR `xi`: the ratio of the
/// signal's power to the noise's, which is estimated from the noisy magnitude `X` and the
/// noise's `N` by the decision-directed rule of Y. Ephraim and D. Malah, "Speech enhancement
/// using a minimum mean-square error short-time spectral amplitude estimator", IEEE Trans. ASSP
/// 32(6), 1984:
///
/// `xi = alpha G'^2 gamma' + (1 - alpha) max(gamma - 1, 0)`
///
/// where `gamma = X^2 / N^2` is the a-posteriori SNR, and `G'^2 gamma'` is the clean-signal
/// estimate of the frame before (its gain squared times its `gamma`). At [`Smoothing`] 0 the gain
/// is that of the power subtraction `max(X^2 - N^2, 0) / X^2`: the Wiener gain of the ML SNR
/// estimate. The gain is at least the floor and at most 1; a bin with no noise has gain 1.
///
/// The rule keeps the previous frame's estimate per bin: it is sized in [`new`](Self::new), and
/// [`reset`](GainRule::reset) clears it. A frame that is refused moves nothing.
///
/// ```
/// use tutti_dsp_spectral_mask::{GainRule, Smoothing, SpectralFloor, Wiener};
/// use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
///
/// let mut rule = Wiener::new(ColumnCount::<Bin>::new(1), Smoothing::new(0.0).unwrap(), SpectralFloor::new(0.0).unwrap());
/// let mut gain = [0.0f64];
/// // A bin at twice the noise has gamma = 4 and xi = 3, so a gain of 3/4.
/// rule.gains(Spectrum::new(&[2.0]), Spectrum::new(&[1.0]), SpectrumMut::new(&mut gain)).unwrap();
/// assert_eq!(gain, [0.75]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Wiener {
    smoothing: Smoothing,
    floor: SpectralFloor,
    /// Per bin, the last frame's estimate of the clean signal's power over the noise's.
    previous: Vec<f64>,
}

impl Wiener {
    /// The rule for frames of `bins` bins. It allocates its state.
    #[must_use]
    pub fn new(bins: ColumnCount<Bin>, smoothing: Smoothing, floor: SpectralFloor) -> Self {
        Self {
            smoothing,
            floor,
            previous: vec![0.0; bins.get()],
        }
    }

    /// The decision-directed weight.
    #[must_use]
    pub const fn smoothing(&self) -> Smoothing {
        self.smoothing
    }

    /// The spectral floor.
    #[must_use]
    pub const fn floor(&self) -> SpectralFloor {
        self.floor
    }

    /// The bins the rule is for.
    #[must_use]
    pub fn bins(&self) -> ColumnCount<Bin> {
        ColumnCount::new(self.previous.len())
    }
}

impl GainRule for Wiener {
    fn gains<F: Real>(
        &mut self,
        noisy: Spectrum<'_, F, Bin>,
        noise: Spectrum<'_, F, Bin>,
        mut gains: SpectrumMut<'_, F, Bin>,
    ) -> Result<(), MaskError> {
        check_frames(self.previous.len(), &noisy, &noise, &gains)?;
        let (alpha, floor) = (self.smoothing.get(), self.floor.get());
        for (((&x, &n), g), previous) in noisy
            .iter()
            .zip(noise.iter())
            .zip(gains.as_mut_slice())
            .zip(&mut self.previous)
        {
            let (x, n): (f64, f64) = (x.into(), n.into());
            let ratio = x / n;
            let posteriori = ratio * ratio;
            let gain = if n <= 0.0 || !posteriori.is_finite() {
                // No noise to measure against (or a noise so small the ratio overflows): nothing
                // to remove, and nothing to carry to the next frame.
                *previous = 0.0;
                1.0
            } else {
                let priori = alpha * *previous + (1.0 - alpha) * (posteriori - 1.0).max(0.0);
                let gain = (priori / (1.0 + priori)).clamp(floor, 1.0);
                *previous = gain * gain * posteriori;
                gain
            };
            *g = F::from_design(gain);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.previous.fill(0.0);
    }
}
