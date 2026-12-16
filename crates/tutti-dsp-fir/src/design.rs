//! [`FirDesign`]: the window method of FIR design.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::f64::consts::PI;

use tutti_dsp_window::{KaiserBeta, KaiserWindow, kaiser_beta};
use tutti_units::{Db, Hz, Real, SampleRate};

use crate::{Fir, FirError};

/// The longest filter a design builds, in taps.
pub(crate) const MAX_LEN: usize = 1 << 20;

/// The attenuation a design has until [`FirDesign::attenuation`] sets it.
const DEFAULT_ATTENUATION: Db = Db::new(60.0);

/// The most stopband attenuation a design takes: `f64` taps resolve about 313 dB below the
/// passband (their epsilon), so a deeper stopband is not representable.
pub const MAX_ATTENUATION: Db = Db::new(300.0);

/// What a [`FirDesign`] passes. Cutoffs are the midpoints of their transition bands, in [`Hz`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum FirResponse {
    /// Passes below `cutoff`.
    LowPass {
        /// The edge, in `(0, Nyquist)`.
        cutoff: Hz,
    },
    /// Passes above `cutoff`.
    HighPass {
        /// The edge, in `(0, Nyquist)`.
        cutoff: Hz,
    },
    /// Passes from `low` to `high`.
    BandPass {
        /// The lower edge, in `(0, high)`.
        low: Hz,
        /// The upper edge, in `(low, Nyquist)`.
        high: Hz,
    },
    /// Stops from `low` to `high`.
    BandStop {
        /// The lower edge, in `(0, high)`.
        low: Hz,
        /// The upper edge, in `(low, Nyquist)`.
        high: Hz,
    },
    /// A low-pass with its cutoff at a quarter of the sample rate, built so that every tap at an
    /// even offset from the centre, other than the centre, is exactly zero: a convolution with it
    /// needs about half the multiplies. The length is `4m + 3` taps and the centre tap is `1/2`.
    HalfBand,
}

/// A recipe for a linear-phase FIR filter, designed by the window method with a Kaiser window.
///
/// The recipe holds no sample rate; [`design`](Self::design) binds one and returns the taps. The
/// window method is Julius O. Smith's, *Spectral Audio Signal Processing*, "FIR Digital Filter
/// Design", "Window Method".
///
/// The ideal response of the [`FirResponse`] is the inverse transform of its brick-wall spectrum, a
/// sum of sinc functions; the window truncates it. Built as `FirDesign::new(response, transition)`
/// and the option [`attenuation`](Self::attenuation); [`design`](Self::design) binds the rate.
///
/// The length and the window shape come from Kaiser's formulas (Kaiser 1974, as scipy's `kaiserord`
/// and `firwin` use them, and after Oppenheim and Schafer, *Discrete-Time Signal Processing*, for
/// the shape): for a stopband attenuation `A` dB and a transition of `dw` rad/frame,
/// `beta = kaiser_beta(A)` and `N = (A - 7.95) / (2.285 dw) + 1`, rounded up to an odd length so
/// the filter is type I (symmetric, a whole-frame delay of `(N - 1) / 2`).
///
/// Each response is scaled the way scipy's `firwin(scale=True)` scales it: a low-pass, band-stop
/// and the half-band to a DC gain of 1, a high-pass to a gain of 1 at Nyquist, a band-pass to a gain
/// of 1 at the middle of its passband.
///
/// # Examples
///
/// ```
/// use tutti_dsp_fir::{FirDesign, FirResponse};
/// use tutti_units::{Db, Hz, SampleRate};
///
/// let fir = FirDesign::new(FirResponse::HighPass { cutoff: Hz::new(1_000.0) }, Hz::new(200.0))
///     .attenuation(Db::new(80.0))
///     .design(SampleRate::HZ_48000)
///     .unwrap();
/// // The taps are symmetric about the centre.
/// let taps = fir.taps();
/// assert_eq!(taps[0], taps[taps.len() - 1]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FirDesign {
    response: FirResponse,
    transition: Hz,
    attenuation: Db,
}

impl FirDesign {
    /// A filter with `response` whose transition bands are `transition` wide, each centred on its
    /// cutoff. The stopband attenuation is 60 dB until [`attenuation`](Self::attenuation) sets it.
    #[must_use]
    pub const fn new(response: FirResponse, transition: Hz) -> Self {
        Self {
            response,
            transition,
            attenuation: DEFAULT_ATTENUATION,
        }
    }

    /// Sets how far below the passband the stopband sits, in positive dB: the stopband sits at about `-attenuation` and the
    /// passband ripple is about `10^(-attenuation/20)`. Kaiser's formulas are estimates, so a design
    /// can miss either by a dB or two, most with a wide transition.
    #[must_use]
    pub const fn attenuation(mut self, attenuation: Db) -> Self {
        self.attenuation = attenuation;
        self
    }

    /// Designs the filter at `rate`.
    ///
    /// # Errors
    ///
    /// - [`FirError::CutoffOutOfRange`] for a cutoff outside `(0, Nyquist)`.
    /// - [`FirError::CutoffsUnordered`] for a band whose `low` is not below its `high`.
    /// - [`FirError::NonPositiveTransition`] or [`FirError::NonPositiveAttenuation`] for a width or
    ///   attenuation that is not a positive, finite number.
    /// - [`FirError::TransitionTooWide`] when a transition band does not fit between its edge and 0,
    ///   Nyquist or the neighbouring edge's band.
    /// - [`FirError::AttenuationTooHigh`] past [`MAX_ATTENUATION`], which `f64` taps cannot resolve.
    /// - [`FirError::TooLong`] when the filter would exceed `2^20` taps.
    pub fn design(&self, rate: SampleRate) -> Result<Fir, FirError> {
        let nyquist_hz = rate.nyquist_scaled(1.0);
        let nyquist = nyquist_hz.get();
        let transition = self.transition.get();
        let attenuation = self.attenuation.get();
        if !(transition.is_finite() && transition > 0.0) {
            return Err(FirError::NonPositiveTransition(self.transition));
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

        let inside = |f: Hz| f.get() > 0.0 && f.get() < nyquist;
        let out_of_range = |cutoff: Hz| FirError::CutoffOutOfRange {
            cutoff,
            nyquist: nyquist_hz,
        };
        let edges: Vec<f64> = match self.response {
            FirResponse::LowPass { cutoff } | FirResponse::HighPass { cutoff } => {
                if !inside(cutoff) {
                    return Err(out_of_range(cutoff));
                }
                alloc::vec![cutoff.get()]
            }
            FirResponse::BandPass { low, high } | FirResponse::BandStop { low, high } => {
                for cutoff in [low, high] {
                    if !inside(cutoff) {
                        return Err(out_of_range(cutoff));
                    }
                }
                if low >= high {
                    return Err(FirError::CutoffsUnordered { low, high });
                }
                alloc::vec![low.get(), high.get()]
            }
            FirResponse::HalfBand => alloc::vec![nyquist / 2.0],
        };

        // The widest transition each neighbour allows: twice the distance to 0 or Nyquist, and the
        // gap between two edges.
        let mut widest = f64::INFINITY;
        for (i, &edge) in edges.iter().enumerate() {
            widest = widest.min(2.0 * edge).min(2.0 * (nyquist - edge));
            if let Some(&next) = edges.get(i + 1) {
                widest = widest.min(next - edge);
            }
        }
        if transition > widest {
            return Err(FirError::TransitionTooWide {
                transition: self.transition,
                widest: Hz::new(widest),
            });
        }

        let delta_omega = self.transition.to_radians_per_frame(rate).get();
        let mut len = odd_up(kaiser_order(attenuation, delta_omega));
        if matches!(self.response, FirResponse::HalfBand) {
            // The centre's offset (len - 1) / 2 is odd, so the outermost taps are not the zeros.
            while len % 4 != 3 {
                len += 2;
            }
        }
        if len > MAX_LEN {
            return Err(FirError::TooLong { len, max: MAX_LEN });
        }

        let omega: Vec<f64> = edges
            .iter()
            .map(|&f| Hz::new(f).to_radians_per_frame(rate).get())
            .collect();
        Ok(Fir::new(
            self.taps(len, &omega, kaiser_beta(self.attenuation)),
            rate,
        ))
    }

    /// The taps of a `len`-tap filter whose edges are `omega` rad/frame: the ideal response, the
    /// Kaiser window, then the scaling.
    fn taps(&self, len: usize, omega: &[f64], beta: KaiserBeta) -> Box<[f64]> {
        let m = (len - 1) / 2;
        let bands: &[(f64, f64)] = match self.response {
            FirResponse::LowPass { .. } | FirResponse::HalfBand => &[(0.0, omega[0])],
            FirResponse::HighPass { .. } => &[(omega[0], PI)],
            FirResponse::BandPass { .. } => &[(omega[0], omega[1])],
            FirResponse::BandStop { .. } => &[(0.0, omega[0]), (omega[1], PI)],
        };
        let half_band = matches!(self.response, FirResponse::HalfBand);
        let kaiser = KaiserWindow::new(beta);

        // `right[k]` is the tap k frames from the centre; the left half is its mirror, so the taps
        // are symmetric bit for bit.
        let mut right: Vec<f64> = (0..=m)
            .map(|k| {
                if half_band && k != 0 && k % 2 == 0 {
                    return 0.0;
                }
                let kf = k as f64;
                let ideal: f64 = bands
                    .iter()
                    .map(|&(a, b)| {
                        if k == 0 {
                            (b - a) / PI
                        } else {
                            (sin_edge(b, kf) - sin_edge(a, kf)) / (PI * kf)
                        }
                    })
                    .sum();
                ideal * kaiser.centred(kf / m as f64 / 2.0)
            })
            .collect();

        if half_band {
            // The odd taps carry half the DC gain, the centre the other half.
            let odd: f64 = right.iter().skip(1).step_by(2).sum();
            for tap in right.iter_mut().skip(1).step_by(2) {
                *tap *= 0.25 / odd;
            }
            right[0] = 0.5;
        } else {
            let reference = match self.response {
                FirResponse::HighPass { .. } => PI,
                FirResponse::BandPass { .. } => 0.5 * (omega[0] + omega[1]),
                _ => 0.0,
            };
            let gain = right[0]
                + 2.0
                    * right
                        .iter()
                        .enumerate()
                        .skip(1)
                        .map(|(k, tap)| tap * Real::cos(reference * k as f64))
                        .sum::<f64>();
            for tap in &mut right {
                *tap /= gain;
            }
        }
        mirrored(&right)
    }
}

/// The taps whose half from the centre out is `right`: the left half is its mirror.
pub(crate) fn mirrored(right: &[f64]) -> Box<[f64]> {
    right.iter().skip(1).rev().chain(right).copied().collect()
}

/// `sin(edge * k)`, exactly zero at the edges 0 and pi (every integer `k`).
fn sin_edge(edge: f64, k: f64) -> f64 {
    if edge == 0.0 || edge == PI {
        0.0
    } else {
        Real::sin(edge * k)
    }
}

/// Kaiser's estimate of the filter length for `attenuation` dB and a transition of `delta_omega`
/// rad/frame (Kaiser 1974): `(A - 7.95) / (2.285 dw) + 1`, rounded up. A small or negative estimate
/// still yields a filter of three taps.
pub(crate) fn kaiser_order(attenuation: f64, delta_omega: f64) -> usize {
    let n = (attenuation - 7.95) / (2.285 * delta_omega) + 1.0;
    Real::ceil(n.max(3.0)) as usize
}

/// `len` if odd, else `len + 1`.
pub(crate) fn odd_up(len: usize) -> usize {
    len | 1
}

#[cfg(test)]
mod tests;
