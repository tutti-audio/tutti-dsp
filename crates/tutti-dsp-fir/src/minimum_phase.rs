use alloc::vec;
use alloc::vec::Vec;

use alloc::boxed::Box;
use num_complex::{Complex, Complex64};
use realfft::RealFftPlanner;
use tutti_buffers::ChannelIndex;
use tutti_dsp_analysis::{Cepstrum, CepstrumSize};
use tutti_dsp_lti::{Lti, ResponseError};
use tutti_spectrum::{Coefficient, SpectrumMut};
use tutti_units::{Db, Hz, Latency, SampleRate, Samples, Tail};

use crate::fir::dtft;
use crate::{Fir, FirError};

/// The transform is this many times the filter's length, rounded up to a power of two: the cepstrum
/// of a magnitude response with cusps decays like `1/n`, and the transform's wrap-around of it
/// leaves an error in the magnitude of the order of `1 / factor` of the cusp's width.
const OVERSAMPLING: usize = 256;

/// The longest filter [`Fir::to_minimum_phase`] takes: its transform stays within `2^22` points.
pub(crate) const MAX_MINIMUM_PHASE_LEN: usize = (1 << 22) / OVERSAMPLING;

impl Fir {
    /// The minimum-phase filter with this filter's magnitude response: the same length, every zero
    /// inside or on the unit circle, and the energy moved to the front of the taps.
    ///
    /// The method is the cepstral one (Julius O. Smith, *Spectral Audio Signal Processing*,
    /// "Minimum-Phase and Causal Cepstra"). A frequency response is minimum phase exactly when its
    /// cepstrum is causal. The real cepstrum `c[n]` of the taps (the inverse transform of
    /// `ln |H|`, from [`Cepstrum`]) is folded onto the causal side,
    /// `c[0]`, `2 c[n]` for `0 < n < M/2`, `c[M/2]` and 0 beyond, for a transform of `M` points, so
    /// every zero outside the unit circle is reflected to its reciprocal and the magnitude stays.
    /// The folded cepstrum is transformed, exponentiated bin by bin and transformed back, and the
    /// first `len` taps are the result. A linear-phase filter of length `len` has `len - 1` zeros, so
    /// the result has no more taps than that and the rest is the transform's rounding.
    ///
    /// The transform has at least 256 points per tap, so the magnitude agrees with the original to
    /// a small fraction of the peak, except next to a zero on the unit circle, where the
    /// logarithm is floored at `1e-12` of the peak and the cepstrum wraps around. The result has
    /// latency 0 and is a [`MinimumPhaseFir`], not a [`Fir`], because it is not symmetric. This allocates the transform's buffers: call it while setting up, not from the
    /// audio callback.
    ///
    /// # Examples
    ///
    /// A low-pass whose energy moves to the front, with the delay gone:
    ///
    /// ```
    /// use tutti_dsp_fir::{FirDesign, FirResponse};
    /// use tutti_dsp_lti::Lti;
    /// use tutti_units::{Hz, SampleRate};
    ///
    /// let linear = FirDesign::new(FirResponse::LowPass { cutoff: Hz::new(4_000.0) }, Hz::new(2_000.0))
    ///     .design(SampleRate::HZ_48000)
    ///     .unwrap();
    /// let minimum = linear.to_minimum_phase().unwrap();
    /// assert_eq!(minimum.len(), linear.len());
    /// assert!(minimum.latency().is_zero());
    /// // Most of the energy is in the first half of the taps.
    /// let energy = |taps: &[f64]| taps.iter().map(|h| h * h).sum::<f64>();
    /// let half = minimum.taps().len() / 2;
    /// assert!(energy(&minimum.taps()[..half]) > 0.95 * energy(minimum.taps()));
    /// ```
    ///
    /// # Errors
    ///
    /// - [`FirError::NoResponse`] when every tap is zero, which has no logarithm.
    /// - [`FirError::TooLong`] when the transform would exceed `2^22` points.
    pub fn to_minimum_phase(&self) -> Result<MinimumPhaseFir, FirError> {
        let len = self.taps().len();
        if len > MAX_MINIMUM_PHASE_LEN {
            return Err(FirError::TooLong {
                len,
                max: MAX_MINIMUM_PHASE_LEN,
            });
        }
        if self.taps().iter().all(|&h| h == 0.0) {
            return Err(FirError::NoResponse);
        }
        let size = (len * OVERSAMPLING).next_power_of_two();
        let half = size / 2;

        let mut folded = vec![0.0f64; size];
        // `size` is a power of two of at least 256, so it is even and `CepstrumSize` takes it.
        let Some(transform) = CepstrumSize::new(size) else {
            return Err(FirError::TooLong {
                len,
                max: MAX_MINIMUM_PHASE_LEN,
            });
        };
        let mut cepstrum = Cepstrum::<f64>::new(transform);
        // The signal is shorter than the transform and the output is its size, so the cepstrum
        // cannot refuse them.
        let done = cepstrum.real(
            self.taps(),
            SpectrumMut::<f64, Coefficient>::new(&mut folded),
        );
        debug_assert!(done.is_ok(), "the sizes are the plan's");
        for c in &mut folded[1..half] {
            *c *= 2.0;
        }
        folded[half + 1..].fill(0.0);

        let mut planner = RealFftPlanner::<f64>::new();
        let forward = planner.plan_fft_forward(size);
        let inverse = planner.plan_fft_inverse(size);
        let mut spectrum: Vec<Complex<f64>> = forward.make_output_vec();
        // The buffers are the planned sizes, so the transforms cannot refuse them.
        let done = forward.process(&mut folded, &mut spectrum);
        debug_assert!(done.is_ok(), "the sizes are the plan's");
        for bin in &mut spectrum {
            *bin = Complex::from_polar(bin.re.exp(), bin.im);
        }
        // The inverse of a real signal's spectrum has no imaginary part at DC or Nyquist.
        spectrum[0].im = 0.0;
        spectrum[half].im = 0.0;
        let mut taps = inverse.make_output_vec();
        let done = inverse.process(&mut spectrum, &mut taps);
        debug_assert!(done.is_ok(), "the sizes are the plan's");
        let scale = 1.0 / size as f64;
        Ok(MinimumPhaseFir {
            taps: taps[..len].iter().map(|h| h * scale).collect(),
            rate: self.sample_rate(),
        })
    }
}

/// The taps of a minimum-phase FIR filter: the filter [`Fir::to_minimum_phase`] returns, whose
/// magnitude response is that of a linear-phase [`Fir`] and whose energy is at the front of the
/// taps.
///
/// Unlike a [`Fir`] it is not symmetric, and its group delay varies with frequency, so it has no
/// centre: its [`latency`](Lti::latency) is 0, the response beginning at the first tap, and its
/// [`tail`](Lti::tail) is every tap after the first. The taps are `f64`; `FirFilter` runs it, as
/// it runs a [`Fir`], narrowed to the format of the signal.
///
/// # Examples
///
/// ```
/// use tutti_dsp_fir::{FirDesign, FirResponse};
/// use tutti_dsp_lti::Lti;
/// use tutti_units::{Db, Hz, SampleRate, Samples, Tail};
///
/// let minimum = FirDesign::new(FirResponse::LowPass { cutoff: Hz::new(4_000.0) }, Hz::new(2_000.0))
///     .design(SampleRate::HZ_48000)
///     .unwrap()
///     .to_minimum_phase()
///     .unwrap();
/// assert!(minimum.latency().is_zero());
/// assert_eq!(minimum.tail(Db::new(-60.0)), Tail::Finite(Samples::new(minimum.taps().len() - 1)));
/// ```
///
/// # Serde
///
/// With the `serde` feature a filter saves as its `taps` and `rate`, and is read back refusing taps
/// that are not finite or are of even length (or none), which no conversion returns.
#[derive(Clone, Debug, PartialEq)]
pub struct MinimumPhaseFir {
    taps: Box<[f64]>,
    rate: SampleRate,
}

impl MinimumPhaseFir {
    /// The taps, in order from the first to reach the output.
    #[must_use]
    pub fn taps(&self) -> &[f64] {
        &self.taps
    }

    /// The number of taps; the length of the [`Fir`] it was made from, which is odd.
    #[must_use]
    pub fn len(&self) -> Samples {
        Samples::new(self.taps.len())
    }

    /// The sample rate the filter was designed at.
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.rate
    }
}

/// The saved form of a [`MinimumPhaseFir`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "MinimumPhaseFir")]
struct MinimumPhaseFirForm {
    taps: Vec<f64>,
    rate: SampleRate,
}

#[cfg(feature = "serde")]
impl serde::Serialize for MinimumPhaseFir {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // The form owns its taps, so the copy is the price of a private owned shape.
        MinimumPhaseFirForm {
            taps: self.taps.to_vec(),
            rate: self.rate,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for MinimumPhaseFir {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let MinimumPhaseFirForm { taps, rate } = MinimumPhaseFirForm::deserialize(deserializer)?;
        match crate::fir::taps_refusal(&taps, false) {
            Some(rule) => Err(serde::de::Error::custom(rule)),
            None => Ok(Self {
                taps: taps.into(),
                rate,
            }),
        }
    }
}

impl AsRef<[f64]> for MinimumPhaseFir {
    fn as_ref(&self) -> &[f64] {
        &self.taps
    }
}

impl<'a> IntoIterator for &'a MinimumPhaseFir {
    type Item = &'a f64;
    type IntoIter = core::slice::Iter<'a, f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.taps.iter()
    }
}

impl Lti for MinimumPhaseFir {
    /// 0: the response begins at the first tap.
    fn latency(&self) -> Latency {
        Latency::ZERO
    }

    /// The taps after the first, whatever `floor` is.
    fn tail(&self, _floor: Db) -> Tail {
        match self.taps.len() - 1 {
            0 => Tail::None,
            n => Tail::Finite(Samples::new(n)),
        }
    }

    fn frequency_response(
        &self,
        output: ChannelIndex,
        frequencies: &[Hz],
        gain: &mut [Complex64],
    ) -> Result<(), ResponseError> {
        self.check_response(output, frequencies, gain)?;
        dtft(&self.taps, self.rate, frequencies, gain);
        Ok(())
    }

    /// A FIR has no poles.
    fn spectral_radius(&self) -> Option<f64> {
        Some(0.0)
    }

    fn l1_norm(&self) -> Option<f64> {
        Some(self.taps.iter().map(|h| h.abs()).sum())
    }
}

#[cfg(test)]
mod tests;
