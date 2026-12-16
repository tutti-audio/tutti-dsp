//! [`LinearPhaseDesign`]: a linear-phase FIR from a target magnitude.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use num_complex::Complex64;
use realfft::RealFftPlanner;
use tutti_buffers::{ChannelCount, ChannelIndex};
use tutti_dsp_lti::Lti;
use tutti_dsp_window::{KaiserBeta, KaiserWindow, kaiser_beta};
use tutti_units::{Db, Hz, Real, SampleRate};

use crate::design::{MAX_LEN, kaiser_order, mirrored, odd_up};
use crate::{Fir, FirError, MAX_ATTENUATION};

/// The attenuation a design has until [`LinearPhaseDesign::attenuation`] sets it.
const DEFAULT_ATTENUATION: Db = Db::new(60.0);

/// The largest transform a design takes, in points: `2^21`.
pub const MAX_GRID: usize = 1 << 21;

/// Designs a linear-phase FIR filter whose magnitude response follows a target.
///
/// The target is the product of the magnitude responses of the [`Lti`] bands handed to
/// [`design`](Self::design); their phases are ignored. The recipe holds no sample rate: it is the
/// `resolution`, the narrowest feature of the target the filter reproduces (a finer resolution gives
/// a longer filter), and the attenuation of the window's sidelobes. Build it as
/// `LinearPhaseDesign::new(resolution)` and the option [`attenuation`](Self::attenuation).
///
/// The design is the frequency-sampling method with a window (Julius O. Smith, *Spectral Audio
/// Signal Processing*, "FIR Digital Filter Design", "Frequency-Sampling FIR Filter Design"): the product of the
/// magnitudes of a set of [`Lti`] bands (an equalizer's sections, each a closed form) is the target
/// `|H(f)|`, sampled on a dense grid; its zero-phase inverse transform is windowed with a Kaiser
/// window and shifted by `(N - 1) / 2` frames. The taps are an odd-length, symmetric (type I)
/// [`Fir`] whose response is the target smoothed over the window's transition width and whose phase
/// is exactly linear. Everything here runs on the control side.
///
/// # The length rule
///
/// The `resolution` is the transition width an edge of the target is smoothed over: the finest
/// feature of the target the taps resolve. With the stopband attenuation `A` it fixes the length by
/// Kaiser's formula, `N = (A - 7.95) / (2.285 dw) + 1` for `dw = 2 pi resolution / rate`, rounded up
/// to an odd number (the rule of [`FirDesign`](crate::FirDesign)). A finer resolution is a longer
/// filter, and a length past the supported maximum is refused.
///
/// # The grid
///
/// The target is sampled on a grid of `M` points, a power of two. The inverse transform wraps the
/// target's impulse response around `M`, so the grid is sized so the wrapped part is small: `M` is at
/// least four lengths, and at least twice the frames the bands'
/// [`spectral_radius`](Lti::spectral_radius) `r` takes to decay to `10^(-A/20)`,
/// `ln(10^(-A/20)) / ln r`. A target that needs a grid past [`MAX_GRID`] (a band that rings very
/// long, or not at all) is refused. At the cap, `design` holds about 65 MB while it runs.
///
/// # The error
///
/// The windowed response is the target convolved with the window's spectrum `W`, normalized to unit
/// area. For a target twice differentiable, the error at a frequency is, to second order,
/// `1/2 |H''| mu2` with `mu2 = 4 beta I1(beta) / (I0(beta) (N - 1)^2)` rad^2, the second moment of
/// the window (the Kaiser window's curvature at its centre), and the window's sidelobes add on the
/// order of `10^(-A/20)` of the target's peak.
///
/// # Examples
///
/// ```
/// use tutti_dsp_fir::{FirDesign, FirResponse, LinearPhaseDesign};
/// use tutti_units::{Hz, SampleRate};
///
/// // The target is a low-pass's magnitude: a band is any `Lti` system, here a `Fir`.
/// let rate = SampleRate::HZ_48000;
/// let low_pass = FirDesign::new(FirResponse::LowPass { cutoff: Hz::new(4_000.0) }, Hz::new(1_000.0))
///     .design(rate)
///     .unwrap();
/// let fir = LinearPhaseDesign::new(Hz::new(500.0)).design(rate, &[low_pass]).unwrap();
/// let taps = fir.taps();
/// // An odd length and symmetric taps: the phase is exactly linear.
/// assert_eq!(taps.len() % 2, 1);
/// assert!(taps.iter().eq(taps.iter().rev()));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearPhaseDesign {
    resolution: Hz,
    attenuation: Db,
}

impl LinearPhaseDesign {
    /// A design that resolves features of the target `resolution` wide, at 60 dB of window
    /// attenuation until [`attenuation`](Self::attenuation) sets it.
    #[must_use]
    pub const fn new(resolution: Hz) -> Self {
        Self {
            resolution,
            attenuation: DEFAULT_ATTENUATION,
        }
    }

    /// The window's sidelobe attenuation, in positive dB (see
    /// [`FirDesign::attenuation`](crate::FirDesign::attenuation)).
    #[must_use]
    pub const fn attenuation(mut self, attenuation: Db) -> Self {
        self.attenuation = attenuation;
        self
    }

    /// Designs the taps whose magnitude is the product of `bands`' magnitudes at `rate`.
    ///
    /// Each band is read through [`Lti::frequency_response`] at the grid's frequencies, so the
    /// target is the bands' closed forms, and their phases are discarded. No bands is a flat target
    /// of gain 1. This allocates the grid's transform and its buffers, about 65 MB at [`MAX_GRID`]
    /// and a small multiple of the length for a short filter: call it while setting up, not from the
    /// audio callback.
    ///
    /// # Errors
    ///
    /// - [`FirError::NonPositiveResolution`] or [`FirError::NonPositiveAttenuation`] for a
    ///   resolution or attenuation that is not a positive, finite number.
    /// - [`FirError::ResolutionTooWide`] for a resolution at or above the Nyquist frequency.
    /// - [`FirError::AttenuationTooHigh`] past [`MAX_ATTENUATION`].
    /// - [`FirError::BandShape`] for a band that has not one input and at least one output.
    /// - [`FirError::TooLong`] when the length would exceed the supported maximum.
    /// - [`FirError::NonFiniteTarget`] when a band answers with a value that is not finite (a pole
    ///   on the unit circle at a probed frequency).
    /// - [`FirError::UnstableBand`] when a band has a pole on or outside the unit circle.
    /// - [`FirError::GridTooLarge`] when the bands ring too long for [`MAX_GRID`] points to hold.
    pub fn design<L: Lti>(&self, rate: SampleRate, bands: &[L]) -> Result<Fir, FirError> {
        let resolution = self.resolution.get();
        let attenuation = self.attenuation.get();
        if !(resolution.is_finite() && resolution > 0.0) {
            return Err(FirError::NonPositiveResolution(self.resolution));
        }
        let nyquist = rate.nyquist_scaled(1.0);
        if resolution >= nyquist.get() {
            return Err(FirError::ResolutionTooWide {
                resolution: self.resolution,
                nyquist,
            });
        }
        if !(attenuation.is_finite() && attenuation > 0.0) {
            return Err(FirError::NonPositiveAttenuation(self.attenuation));
        }
        if attenuation > MAX_ATTENUATION.get() {
            return Err(FirError::AttenuationTooHigh {
                attenuation: self.attenuation,
                max: MAX_ATTENUATION,
            });
        }
        for band in bands {
            if band.inputs() != ChannelCount::MONO || band.outputs() == ChannelCount::EMPTY {
                return Err(FirError::BandShape {
                    inputs: band.inputs().count(),
                    outputs: band.outputs().count(),
                });
            }
        }
        let delta_omega = self.resolution.to_radians_per_frame(rate).get();
        let len = odd_up(kaiser_order(attenuation, delta_omega));
        if len > MAX_LEN {
            return Err(FirError::TooLong { len, max: MAX_LEN });
        }

        // A band with no finite response is named before the grid is sized from its decay.
        target_magnitude(rate, bands, 4)?;
        let size = grid_size(len, attenuation, bands)?;
        let target = target_magnitude(rate, bands, size)?;
        Ok(Fir::new(
            taps(&target, len, kaiser_beta(self.attenuation)),
            rate,
        ))
    }
}

/// The transform size for a `len`-tap design at `attenuation` dB over `bands`: a power of two at
/// least four lengths and at least twice the frames the slowest band takes to decay to
/// `10^(-A/20)`, which wraps outside the window. The decay is the poles': a zero nearer the unit
/// circle than every pole (a deep, narrow cut) decays more slowly in `|H|`, so such a cut wraps a
/// small residue the grid does not bound.
fn grid_size<L: Lti>(len: usize, attenuation: f64, bands: &[L]) -> Result<usize, FirError> {
    let radius = bands
        .iter()
        .map(Lti::spectral_radius)
        .fold(
            0.0,
            |a: f64, r| if r.is_nan() { f64::INFINITY } else { a.max(r) },
        );
    let decay = if radius <= 0.0 {
        0.0
    } else {
        // Frames for `radius^n` to reach `10^(-A/20)`: infinite at and past 1.
        Real::ceil(-attenuation / 20.0 * core::f64::consts::LN_10 / Real::ln(radius))
    };
    if radius >= 1.0 || !decay.is_finite() {
        return Err(FirError::UnstableBand);
    }
    let wanted = (4 * len).max(2usize.saturating_mul(decay as usize));
    if wanted > MAX_GRID {
        return Err(FirError::GridTooLarge {
            needed: wanted,
            max: MAX_GRID,
        });
    }
    Ok(wanted.next_power_of_two())
}

/// `prod |H_band(f)|` at the `size / 2 + 1` frequencies `k * rate / size`.
fn target_magnitude<L: Lti>(
    rate: SampleRate,
    bands: &[L],
    size: usize,
) -> Result<Vec<f64>, FirError> {
    let bins = size / 2 + 1;
    let step = rate.get() / size as f64;
    let freqs: Vec<Hz> = (0..bins).map(|k| Hz::new(k as f64 * step)).collect();
    let mut gain = vec![Complex64::new(0.0, 0.0); bins];
    let mut target = vec![1.0; bins];
    let first = ChannelIndex::new(0).expect("channel 0 exists");
    for band in bands {
        // The band has an output, checked before the grid.
        band.frequency_response(first, &freqs, &mut gain)
            .map_err(|_| FirError::NonFiniteTarget)?;
        for (t, g) in target.iter_mut().zip(&gain) {
            *t *= g.norm();
        }
    }
    if target.iter().all(|t| t.is_finite()) {
        Ok(target)
    } else {
        Err(FirError::NonFiniteTarget)
    }
}

/// The `len` taps of the zero-phase response `target` (a real, even spectrum on `target.len()` bins
/// of a `2 (target.len() - 1)`-point transform): the right half of the inverse transform, windowed
/// and mirrored so the taps are symmetric bit for bit.
fn taps(target: &[f64], len: usize, beta: KaiserBeta) -> Box<[f64]> {
    let size = 2 * (target.len() - 1);
    let inverse = RealFftPlanner::<f64>::new().plan_fft_inverse(size);
    let mut bins: Vec<Complex64> = target.iter().map(|&m| Complex64::new(m, 0.0)).collect();
    let mut zero_phase = vec![0.0; size];
    // The target is real, so its imaginary parts at DC and Nyquist are zero and the transform
    // takes it; the lengths are the plan's.
    let done = inverse.process(&mut bins, &mut zero_phase);
    debug_assert!(done.is_ok());

    let m = (len - 1) / 2;
    let kaiser = KaiserWindow::new(beta);
    // `right[k]` is the tap k frames from the centre.
    let right: Vec<f64> = (0..=m)
        .map(|k| zero_phase[k] / size as f64 * kaiser.centred(k as f64 / (2 * m) as f64))
        .collect();
    mirrored(&right)
}

#[cfg(test)]
mod tests;
