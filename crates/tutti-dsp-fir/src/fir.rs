//! [`Fir`]: the taps of a FIR filter, linear-phase or minimum-phase, and the queries of it as a
//! system.

use alloc::boxed::Box;
use num_complex::Complex64;
use tutti_buffers::ChannelIndex;
use tutti_dsp_lti::{Lti, ResponseError};
use tutti_units::{Db, Hz, Latency, Real, SampleRate, Samples, Tail};

/// The designed taps of a FIR filter, of odd length, in one of two phases.
///
/// A **linear-phase** filter (Julius O. Smith, *Introduction to Digital Filters*, "Linear Phase
/// Filters") is a type I filter, symmetric about its centre, so its phase is exactly linear and its
/// group delay is `(N - 1) / 2` frames at every frequency. Every design returns one.
/// A **minimum-phase** filter, which `minimum_phase` (with the `fft` feature) returns, has the same
/// magnitude response with its energy at the front of the taps: it is not symmetric, its group delay
/// varies with frequency, and its [`delay`](Self::delay) and latency are 0, the response beginning at
/// the first tap.
///
/// A design ([`FirDesign`](crate::FirDesign), `LinearPhaseDesign`) returns one, together with the
/// rate it was designed at. The taps are `f64`; a caller narrows them to the format its signal runs
/// in. A `Fir` is a system ([`Lti`]): its frequency response is the DTFT of the taps, its latency
/// the group delay and its tail the frames after the centre.
///
/// # Examples
///
/// ```
/// use tutti_dsp_fir::{Fir, FirDesign, FirResponse, Stopband};
/// use tutti_dsp_lti::Lti;
/// use tutti_units::{Db, Hz, SampleRate, Samples};
///
/// let fir = FirDesign::new(FirResponse::LowPass { cutoff: Hz::new(4_000.0) }, Hz::new(1_000.0))
///     .attenuation(Stopband::new(Db::new(60.0)).unwrap())
///     .design(SampleRate::HZ_48000)
///     .unwrap();
/// // An odd length, so the delay is a whole number of frames.
/// assert_eq!(fir.len().get() % 2, 1);
/// assert_eq!(fir.delay(), Samples::new((fir.len().get() - 1) / 2));
/// assert_eq!(fir.latency().samples(), fir.delay());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Fir {
    taps: Box<[f64]>,
    rate: SampleRate,
    phase: Phase,
}

/// How a [`Fir`]'s taps are arranged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Odd length and symmetric about the centre tap.
    Linear,
    /// The taps of a filter with every zero inside or on the unit circle.
    #[cfg_attr(not(feature = "fft"), expect(dead_code))]
    Minimum,
}

impl Fir {
    /// The filter of `taps`, symmetric and of odd length, designed at `rate`. A design builds it.
    pub(crate) fn new(taps: Box<[f64]>, rate: SampleRate) -> Self {
        debug_assert!(taps.len() % 2 == 1);
        debug_assert!(taps.iter().eq(taps.iter().rev()));
        Self {
            taps,
            rate,
            phase: Phase::Linear,
        }
    }

    /// The filter of the minimum-phase `taps`, of odd length, designed at `rate`.
    #[cfg(feature = "fft")]
    pub(crate) fn new_minimum_phase(taps: Box<[f64]>, rate: SampleRate) -> Self {
        debug_assert!(taps.len() % 2 == 1);
        Self {
            taps,
            rate,
            phase: Phase::Minimum,
        }
    }

    /// Whether the taps are symmetric, so the phase is exactly linear; `false` for a
    /// minimum-phase filter.
    #[must_use]
    pub fn is_linear_phase(&self) -> bool {
        self.phase == Phase::Linear
    }

    /// The taps, in order from the first to reach the output: filter coefficients, designed in
    /// `f64`.
    #[must_use]
    pub fn taps(&self) -> &[f64] {
        &self.taps
    }

    /// The number of taps; always odd.
    #[must_use]
    pub fn len(&self) -> Samples {
        Samples::new(self.taps.len())
    }

    /// The frames from the input to where the response peaks: the group delay, `(len - 1) / 2`
    /// frames at every frequency, of a linear-phase filter and 0 for a minimum-phase one.
    #[must_use]
    pub fn delay(&self) -> Samples {
        match self.phase {
            Phase::Linear => Samples::new((self.taps.len() - 1) / 2),
            Phase::Minimum => Samples::ZERO,
        }
    }

    /// The sample rate the filter was designed at.
    #[must_use]
    pub fn rate(&self) -> SampleRate {
        self.rate
    }
}

impl Lti for Fir {
    /// The frames from the input to the centre tap of a linear-phase filter, where the response
    /// peaks; 0 for a minimum-phase filter.
    fn latency(&self) -> Latency {
        Latency::new(self.delay())
    }

    /// The frames after the latency: the taps past the centre of a linear-phase filter, all the
    /// taps after the first of a minimum-phase one, whatever `floor` is.
    fn tail(&self, _floor: Db) -> Tail {
        match self.taps.len() - 1 - self.delay().get() {
            0 => Tail::None,
            n => Tail::Finite(Samples::new(n)),
        }
    }

    fn frequency_response(
        &self,
        output: ChannelIndex,
        freqs: &[Hz],
        gain: &mut [Complex64],
    ) -> Result<(), ResponseError> {
        self.check_response(output, freqs, gain)?;
        for (g, f) in gain.iter_mut().zip(freqs) {
            let w = f.to_radians_per_frame(self.rate).get();
            let (mut re, mut im) = (0.0, 0.0);
            for (n, &h) in self.taps.iter().enumerate() {
                let a = w * n as f64;
                re += h * Real::cos(a);
                im -= h * Real::sin(a);
            }
            *g = Complex64::new(re, im);
        }
        Ok(())
    }

    /// A FIR has no poles.
    fn spectral_radius(&self) -> f64 {
        0.0
    }

    fn l1_norm(&self) -> f64 {
        self.taps.iter().map(|h| h.abs()).sum()
    }
}

#[cfg(test)]
mod tests;
