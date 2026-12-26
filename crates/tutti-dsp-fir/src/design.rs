use alloc::boxed::Box;
use alloc::vec::Vec;
use core::f64::consts::PI;

use tutti_dsp_window::{KaiserBeta, KaiserWindow, kaiser_beta};
use tutti_units::{Db, Hz, Real, SampleRate};

use crate::{Fir, FirError, Stopband};

/// The longest filter a design builds, in taps.
pub(crate) const MAX_LEN: usize = 1 << 20;

/// The attenuation a design has until [`FirDesign::with_attenuation`] sets it.
const DEFAULT_ATTENUATION: Stopband = Stopband::new(Db::new(60.0)).unwrap();

/// What a [`FirDesign`] lets through.
///
/// A *cutoff* is the middle of the transition from passed to removed, in [`Hz`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum FirResponse {
    /// Passes what is below `cutoff`.
    LowPass {
        /// The cutoff, above 0 and below the Nyquist frequency (half the sample rate).
        cutoff: Hz,
    },
    /// Passes what is above `cutoff`.
    HighPass {
        /// The cutoff, above 0 and below the Nyquist frequency.
        cutoff: Hz,
    },
    /// Passes what is between `low` and `high`.
    BandPass {
        /// The lower cutoff, above 0 and below `high`.
        low: Hz,
        /// The upper cutoff, above `low` and below the Nyquist frequency.
        high: Hz,
    },
    /// Removes what is between `low` and `high`.
    BandStop {
        /// The lower cutoff, above 0 and below `high`.
        low: Hz,
        /// The upper cutoff, above `low` and below the Nyquist frequency.
        high: Hz,
    },
    /// A low-pass at a quarter of the sample rate, about half as costly to run.
    ///
    /// Every tap an even distance from the centre is exactly zero, except the centre itself, which
    /// is 1/2. The length is `4m + 3` taps.
    HalfBand,
}

/// A description of an FIR filter: what it passes and how sharply.
///
/// It holds no sample rate. [`design`](Self::design) takes one and returns the taps as a [`Fir`].
///
/// The *transition* is the width of the slope between passed and removed. A narrower one needs a
/// longer filter, and so more work and more delay.
///
/// # Examples
///
/// Cut everything below 1 kHz, with a slope 200 Hz wide and what is removed 80 dB down:
///
/// ```
/// use tutti_dsp_fir::{FirDesign, FirResponse, Stopband};
/// use tutti_units::{Db, Hz, SampleRate};
///
/// let high_pass = FirResponse::HighPass { cutoff: Hz::new(1_000.0) };
/// let fir = FirDesign::new(high_pass, Hz::new(200.0))
///     .with_attenuation(Stopband::new(Db::new(80.0)).unwrap())
///     .design(SampleRate::HZ_48000)
///     .unwrap();
///
/// // A constant signal is the lowest frequency of all, and it is removed: the taps sum to 0.
/// assert!(fir.taps().iter().sum::<f64>().abs() < 1e-3);
/// // The taps are symmetric, which keeps the shape of the wave.
/// assert!(fir.taps().iter().eq(fir.taps().iter().rev()));
/// ```
///
/// # Gain
///
/// A low-pass, band-stop or half-band has a gain of 1 for a constant signal. A high-pass has a gain
/// of 1 at the Nyquist frequency, and a band-pass at the middle of its band. scipy's
/// `firwin(scale=True)` scales the same way:
///
/// ```
/// use tutti_dsp_fir::{FirDesign, FirResponse, Stopband};
/// use tutti_units::{Db, Hz, SampleRate};
///
/// let low_pass = FirResponse::LowPass { cutoff: Hz::new(4_000.0) };
/// let fir = FirDesign::new(low_pass, Hz::new(1_000.0))
///     .with_attenuation(Stopband::new(Db::new(60.0)).unwrap())
///     .design(SampleRate::HZ_48000)
///     .unwrap();
/// let dc: f64 = fir.taps().iter().sum();
/// assert!((dc - 1.0).abs() < 1e-12);
/// ```
///
/// # Algorithm
///
/// This is the *window method*: the ideal filter's response, endless in time, is faded out by a
/// Kaiser window (Julius O. Smith, *Spectral Audio Signal Processing*, "Window Method").
///
/// For an attenuation of `A` dB and a transition of `dw` radians per frame, the window's shape is
/// [`kaiser_beta`](tutti_dsp_window::kaiser_beta) of `A`. The length is
/// `(A - 7.95) / (2.285 dw) + 1`, rounded up to an odd number.
///
/// These are Kaiser's formulas (1974), as scipy's `kaiserord` uses them, with the shape after
/// Oppenheim and Schafer, *Discrete-Time Signal Processing*.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FirDesign {
    response: FirResponse,
    transition: Hz,
    attenuation: Stopband,
}

impl FirDesign {
    /// Creates a design that passes `response`, with slopes `transition` wide, each centred on its
    /// cutoff.
    ///
    /// What is removed is 60 dB down until [`with_attenuation`](Self::with_attenuation) says
    /// otherwise. See [`FirDesign`] for an example.
    #[must_use]
    pub const fn new(response: FirResponse, transition: Hz) -> Self {
        Self {
            response,
            transition,
            attenuation: DEFAULT_ATTENUATION,
        }
    }

    /// Sets how far down, in decibels, the removed frequencies are.
    ///
    /// The passed ones then ripple by about `10^(-attenuation / 20)` of their level. Both figures
    /// are estimates: a design can miss by a decibel or two, most with a wide transition. See
    /// [`FirDesign`] for an example.
    #[must_use]
    pub const fn with_attenuation(mut self, attenuation: Stopband) -> Self {
        self.attenuation = attenuation;
        self
    }

    /// Designs the taps for signals at `rate`.
    ///
    /// This allocates, so call it while setting up.
    ///
    /// # Errors
    ///
    /// Returns [`FirError`]:
    ///
    /// - [`CutoffOutOfRange`](FirError::CutoffOutOfRange) if a cutoff is not above 0 and below
    ///   Nyquist.
    /// - [`CutoffsUnordered`](FirError::CutoffsUnordered) if a band's `low` is not below its
    ///   `high`.
    /// - [`NonPositiveTransition`](FirError::NonPositiveTransition) if the width is not positive
    ///   and finite.
    /// - [`TransitionTooWide`](FirError::TransitionTooWide) if a slope does not fit between its
    ///   cutoff and 0, Nyquist or the other slope.
    /// - [`TooLong`](FirError::TooLong) if the filter would need more than `2^20` taps.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_fir::{FirDesign, FirError, FirResponse};
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let above_nyquist = FirResponse::LowPass { cutoff: Hz::new(30_000.0) };
    /// let refused = FirDesign::new(above_nyquist, Hz::new(1_000.0)).design(SampleRate::HZ_48000);
    /// assert!(matches!(refused, Err(FirError::CutoffOutOfRange { .. })));
    /// ```
    pub fn design(&self, rate: SampleRate) -> Result<Fir, FirError> {
        let attenuation = self.attenuation.get().get();
        let edges = response_edges(self.response, self.transition, rate)?;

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
            self.taps(len, &omega, kaiser_beta(self.attenuation.get())),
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

/// The cutoff edges of `response` in Hz, after checking them and the `transition` against `rate`.
///
/// # Errors
///
/// The cutoff and transition errors of [`FirDesign::design`].
pub(crate) fn response_edges(
    response: FirResponse,
    transition: Hz,
    rate: SampleRate,
) -> Result<Vec<f64>, FirError> {
    let nyquist_hz = Hz::new(rate.get() / 2.0);
    let nyquist = nyquist_hz.get();
    let width = transition.get();
    if !(width.is_finite() && width > 0.0) {
        return Err(FirError::NonPositiveTransition(transition));
    }

    let inside = |f: Hz| f.get() > 0.0 && f.get() < nyquist;
    let out_of_range = |cutoff: Hz| FirError::CutoffOutOfRange {
        cutoff,
        nyquist: nyquist_hz,
    };
    let edges: Vec<f64> = match response {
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
    if width > widest {
        return Err(FirError::TransitionTooWide {
            transition,
            widest: Hz::new(widest),
        });
    }

    Ok(edges)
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
