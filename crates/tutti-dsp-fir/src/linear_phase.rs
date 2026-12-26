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
use crate::{Fir, FirError, Stopband};

/// The attenuation a design has until [`LinearPhaseDesign::with_attenuation`] sets it.
const DEFAULT_ATTENUATION: Stopband = Stopband::new(Db::new(60.0)).unwrap();

/// The largest transform a [`LinearPhaseDesign`] takes, in points: `2^21`.
pub const MAX_GRID: usize = 1 << 21;

/// Designs an FIR filter that follows the curve of an equalizer without bending the wave's shape.
///
/// You give it *bands*: any systems with a frequency response ([`Lti`]), such as the sections of an
/// equalizer. The product of their gains is the target. Their phases are dropped, and every
/// frequency is delayed alike.
///
/// The one setting that matters is the *resolution*: the narrowest feature of the curve, in hertz,
/// that the taps follow. A finer one gives a longer filter, with more delay.
///
/// # Examples
///
/// Follow the curve of a low-pass:
///
/// ```
/// use tutti_dsp_fir::{FirDesign, FirResponse, LinearPhaseDesign};
/// use tutti_units::{Hz, SampleRate};
///
/// let rate = SampleRate::HZ_48000;
/// let low_pass = FirResponse::LowPass { cutoff: Hz::new(4_000.0) };
/// let target = FirDesign::new(low_pass, Hz::new(1_000.0)).design(rate).unwrap();
/// let fir = LinearPhaseDesign::new(Hz::new(500.0)).design(rate, &[target]).unwrap();
///
/// // An odd length and symmetric taps: the phase is exactly linear.
/// assert_eq!(fir.taps().len() % 2, 1);
/// assert!(fir.taps().iter().eq(fir.taps().iter().rev()));
/// ```
///
/// # Length
///
/// With an attenuation of `A` dB and `dw = 2π × resolution / rate`, the length is
/// `(A − 7.95) / (2.285 dw) + 1` taps, rounded up to an odd number, as for
/// [`FirDesign`](crate::FirDesign).
///
/// # Algorithm
///
/// This is frequency sampling with a window (Julius O. Smith, *Spectral Audio Signal Processing*,
/// "Frequency-Sampling FIR Filter Design"). The target is sampled on a fine grid, transformed back
/// to taps with zero phase, faded by a Kaiser window and delayed by `(N − 1) / 2` frames.
///
/// The grid has `M` points, a power of two: at least four lengths, and at least twice the frames
/// the bands take to decay by `A` dB. A band that rings too long for [`MAX_GRID`] points, or never
/// dies, is refused.
///
/// # Accuracy
///
/// The response is the target smoothed over the resolution. For a smooth target the error at a
/// frequency is about `½ |H''| μ₂`, where `μ₂ = 4β I₁(β) / (I₀(β) (N − 1)²)`. The window adds
/// ripple of about `10^(−A/20)` of the target's peak.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LinearPhaseDesign {
    resolution: Hz,
    attenuation: Stopband,
}

impl LinearPhaseDesign {
    /// Creates a design that follows features `resolution` wide, at 60 dB of attenuation.
    ///
    /// See [`LinearPhaseDesign`] for an example.
    #[must_use]
    pub const fn new(resolution: Hz) -> Self {
        Self {
            resolution,
            attenuation: DEFAULT_ATTENUATION,
        }
    }

    /// Sets how low the window's ripple is, in decibels.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_fir::{Fir, LinearPhaseDesign, Stopband};
    /// use tutti_units::{Db, Hz, SampleRate};
    ///
    /// // With no bands the target is flat, and only the length matters here.
    /// let none: [Fir; 0] = [];
    /// let len = |design: LinearPhaseDesign| design.design(SampleRate::HZ_48000, &none).unwrap().len();
    /// let design = LinearPhaseDesign::new(Hz::new(500.0));
    /// let deeper = design.with_attenuation(Stopband::new(Db::new(90.0)).unwrap());
    /// assert!(len(deeper) > len(design));
    /// ```
    #[must_use]
    pub const fn with_attenuation(mut self, attenuation: Stopband) -> Self {
        self.attenuation = attenuation;
        self
    }

    /// Designs the taps whose gain follows the product of the gains of `bands` at `rate`.
    ///
    /// No bands is a flat target of gain 1. This allocates, about 65 MB for the largest grid and a
    /// small multiple of the length for a short filter, so call it while setting up.
    ///
    /// # Errors
    ///
    /// Returns [`FirError`]:
    ///
    /// - [`NonPositiveResolution`](FirError::NonPositiveResolution) if the resolution is not
    ///   positive and finite.
    /// - [`ResolutionTooWide`](FirError::ResolutionTooWide) if it is at or above Nyquist.
    /// - [`BandShape`](FirError::BandShape) if a band does not have one input and at least one
    ///   output.
    /// - [`TooLong`](FirError::TooLong) if the filter would be too long.
    /// - [`NonFiniteTarget`](FirError::NonFiniteTarget) if a band answers with a value that is not
    ///   finite.
    /// - [`Response`](FirError::Response) if a band refuses to give its response.
    /// - [`UnstableBand`](FirError::UnstableBand) if a band has a pole on or outside the unit
    ///   circle.
    /// - [`GridTooLarge`](FirError::GridTooLarge) if the bands ring too long for [`MAX_GRID`]
    ///   points.
    ///
    /// See [`LinearPhaseDesign`] for an example.
    pub fn design<L: Lti>(&self, rate: SampleRate, bands: &[L]) -> Result<Fir, FirError> {
        let resolution = self.resolution.get();
        let attenuation = self.attenuation.get().get();
        if !(resolution.is_finite() && resolution > 0.0) {
            return Err(FirError::NonPositiveResolution(self.resolution));
        }
        let nyquist = Hz::new(rate.get() / 2.0);
        if resolution >= nyquist.get() {
            return Err(FirError::ResolutionTooWide {
                resolution: self.resolution,
                nyquist,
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
            taps(&target, len, kaiser_beta(self.attenuation.get())),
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
    // A band with no bound on its radius, or a NaN, is unstable here, as a radius of one is.
    let radius = bands
        .iter()
        .map(Lti::spectral_radius)
        .try_fold(0.0, |a: f64, r| r.filter(|r| !r.is_nan()).map(|r| a.max(r)));
    let Some(radius) = radius else {
        return Err(FirError::UnstableBand);
    };
    let decay = if radius <= 0.0 {
        0.0
    } else {
        // Frames for `radius^n` to reach `10^(-A/20)`: infinite at and past 1.
        Real::ceil(-Db::new(attenuation).nepers() / Real::ln(radius))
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
    let frequencies: Vec<Hz> = (0..bins).map(|k| Hz::new(k as f64 * step)).collect();
    let mut gain = vec![Complex64::new(0.0, 0.0); bins];
    let mut target = vec![1.0; bins];
    let first = ChannelIndex::new(0).expect("channel 0 exists");
    for band in bands {
        // The band has an output, checked before the grid.
        band.frequency_response(first, &frequencies, &mut gain)?;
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
