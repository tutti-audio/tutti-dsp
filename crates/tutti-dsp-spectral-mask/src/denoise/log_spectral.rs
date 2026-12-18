//! The log-spectral amplitude gain of Ephraim and Malah (1985).

use super::exponential_integral::exponential_integral;
use super::rule::{DecisionRule, GainLaw};

/// The gain of each bin that minimises the mean-square error of the log of the spectral
/// amplitude, Y. Ephraim and D. Malah, "Speech enhancement using a minimum mean-square error
/// log-spectral amplitude estimator", IEEE Trans. ASSP 33(2), 1985, Eqs. 12, 20 and 21:
///
/// `G = xi / (1 + xi) exp(1/2 E1(v))`, `v = xi gamma / (1 + xi)`
///
/// where `E1` is the exponential integral (`E1(v)` is the integral of `e^-t / t` from `v` on),
/// `gamma = X^2 / N^2` is the a-posteriori SNR of the noisy magnitude `X` and the noise's `N`, and
/// the a-priori SNR `xi` is the decision-directed estimate [`Wiener`](super::Wiener) takes, with
/// the same [`Smoothing`](crate::Smoothing). The gain is the Wiener gain `xi / (1 + xi)` times a factor of at least
/// 1 that is largest at a low `v`, where the Wiener gain would cut deepest, so less of a weak
/// bin is removed than by the Wiener or the power-subtraction gains. The paper shows the gain is
/// always below that of the MMSE amplitude estimator of the 1984 paper (Eq. 22), with a
/// lower residual noise level (Sec. III). The gain is limited to 1 and to the floor, and it
/// tends to 1 as `xi` grows.
///
/// With [`Smoothing`](crate::Smoothing) near 1 the a-priori SNR follows the signal's own history and the isolated
/// bursts of a frame-by-frame gain are removed as well.
///
/// The rule keeps the previous frame's estimate per bin, as [`Wiener`](super::Wiener) does. A
/// frame that is refused moves nothing.
///
/// ```
/// use tutti_dsp_spectral_mask::{GainRule, LogSpectralAmplitude, Smoothing, SpectralFloor};
/// use tutti_spectrum::{Bin, ColumnCount, Spectrum, SpectrumMut};
///
/// let mut rule = LogSpectralAmplitude::new(ColumnCount::<Bin>::new(1), Smoothing::new(0.0).unwrap(), SpectralFloor::new(0.0).unwrap());
/// let mut gain = [0.0f64];
/// // A bin at 1.414 times the noise has gamma = 2 and xi = 1, so v = 1 and G = 1/2 exp(E1(1) / 2).
/// rule.gains(Spectrum::new(&[2.0f64.sqrt()]), Spectrum::new(&[1.0]), SpectrumMut::new(&mut gain)).unwrap();
/// assert!((gain[0] - 0.557_967_136_6).abs() < 1e-9);
/// ```
///
/// With the `serde` feature the rule saves as its bins, [`Smoothing`](crate::Smoothing) and floor, not the previous
/// frame's estimate: a rule that is deserialized starts as if it had just been [`reset`](crate::GainRule::reset). A count of
/// bins past 2^20 is refused.
pub type LogSpectralAmplitude = DecisionRule<LogSpectralLaw>;

/// The gain law of [`LogSpectralAmplitude`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LogSpectralLaw;

impl GainLaw for LogSpectralLaw {
    fn gain(priori: f64, posteriori: f64) -> f64 {
        log_spectral_gain(priori, posteriori)
    }
}

/// `G(xi, gamma)` of the type's docs, before the limits to the floor and 1: 0 where `xi` is 0 (the
/// limit of the gain as `xi` falls is `sqrt(xi / gamma)`, which is 0).
pub(super) fn log_spectral_gain(priori: f64, posteriori: f64) -> f64 {
    let v = priori * posteriori / (1.0 + priori);
    if v <= 0.0 {
        return 0.0;
    }
    priori / (1.0 + priori) * libm::exp(0.5 * exponential_integral(v))
}
