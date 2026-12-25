use alloc::boxed::Box;
use num_complex::Complex64;
use tutti_buffers::ChannelIndex;
use tutti_dsp_lti::{Lti, ResponseError};
use tutti_units::{Db, Hz, Latency, Real, SampleRate, Samples, Tail};

/// The designed taps of a linear-phase FIR filter (Julius O. Smith, *Introduction to Digital
/// Filters*, "Linear Phase Filters"): a type I filter, of odd length and symmetric about its centre,
/// so its phase is exactly linear and its group delay is `(N - 1) / 2` frames at every frequency.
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
///     .with_attenuation(Stopband::new(Db::new(60.0)).unwrap())
///     .design(SampleRate::HZ_48000)
///     .unwrap();
/// // An odd length, so the delay is a whole number of frames.
/// assert_eq!(fir.len().get() % 2, 1);
/// assert_eq!(fir.delay(), Samples::new((fir.len().get() - 1) / 2));
/// assert_eq!(fir.latency().get(), fir.delay());
/// ```
///
/// # Serde
///
/// With the `serde` feature a filter saves as its `taps` and `rate`, and is read back refusing taps
/// that are not finite, are of even length (or none) or are not symmetric about their centre: a
/// filter that no design returns.
#[derive(Clone, Debug, PartialEq)]
pub struct Fir {
    taps: Box<[f64]>,
    rate: SampleRate,
}

impl Fir {
    /// The filter of `taps`, symmetric and of odd length, designed at `rate`. A design builds it.
    pub(crate) fn new(taps: Box<[f64]>, rate: SampleRate) -> Self {
        debug_assert!(taps.len() % 2 == 1);
        debug_assert!(taps.iter().eq(taps.iter().rev()));
        Self { taps, rate }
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

    /// The group delay, `(len - 1) / 2` frames at every frequency.
    #[must_use]
    pub fn delay(&self) -> Samples {
        Samples::new((self.taps.len() - 1) / 2)
    }

    /// The sample rate the filter was designed at.
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.rate
    }
}

/// Why saved taps are not those of a filter: the text names the broken rule.
#[cfg(feature = "serde")]
pub(crate) fn taps_refusal(taps: &[f64], symmetric: bool) -> Option<&'static str> {
    if taps.len().is_multiple_of(2) {
        return Some("the taps are of odd length");
    }
    if !taps.iter().all(|h| h.is_finite()) {
        return Some("every tap is finite");
    }
    if symmetric && !taps.iter().eq(taps.iter().rev()) {
        return Some("the taps are symmetric about their centre");
    }
    None
}

/// The saved form of a [`Fir`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "Fir")]
struct FirForm {
    taps: alloc::vec::Vec<f64>,
    rate: SampleRate,
}

#[cfg(feature = "serde")]
impl serde::Serialize for Fir {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // The form owns its taps, so the copy is the price of a private owned shape.
        FirForm {
            taps: self.taps.to_vec(),
            rate: self.rate,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Fir {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let FirForm { taps, rate } = FirForm::deserialize(deserializer)?;
        match taps_refusal(&taps, true) {
            Some(rule) => Err(serde::de::Error::custom(rule)),
            None => Ok(Self::new(taps.into(), rate)),
        }
    }
}

impl Lti for Fir {
    /// The group delay: the frames from the input to the centre tap, where the response peaks.
    fn latency(&self) -> Latency {
        Latency::new(self.delay())
            .expect("a filter has far under 2^33 taps, so its group delay is far under 2^32 frames")
    }

    /// The frames after the centre tap: the taps past it, whatever `floor` is.
    fn tail(&self, _floor: Db) -> Tail {
        match self.delay() {
            n if n.get() == 0 => Tail::None,
            n => Tail::Finite(n),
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

impl AsRef<[f64]> for Fir {
    fn as_ref(&self) -> &[f64] {
        &self.taps
    }
}

impl<'a> IntoIterator for &'a Fir {
    type Item = &'a f64;
    type IntoIter = core::slice::Iter<'a, f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.taps.iter()
    }
}

/// Writes the DTFT of `taps`, `sum h[n] e^(-jwn)`, at each of `frequencies` into `gain`, which is as
/// long as `frequencies`.
pub(crate) fn dtft(taps: &[f64], rate: SampleRate, frequencies: &[Hz], gain: &mut [Complex64]) {
    for (g, f) in gain.iter_mut().zip(frequencies) {
        let w = f.to_radians_per_frame(rate).get();
        let (mut re, mut im) = (0.0, 0.0);
        for (n, &h) in taps.iter().enumerate() {
            let a = w * n as f64;
            re += h * Real::cos(a);
            im -= h * Real::sin(a);
        }
        *g = Complex64::new(re, im);
    }
}

#[cfg(test)]
mod tests;
