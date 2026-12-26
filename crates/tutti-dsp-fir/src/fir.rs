use alloc::boxed::Box;
use num_complex::Complex64;
use tutti_buffers::ChannelIndex;
use tutti_dsp_lti::{Lti, ResponseError};
use tutti_units::{Db, Hz, Latency, Real, SampleRate, Samples, Tail};

/// The taps of a designed filter, which keeps the shape of a wave.
///
/// The taps are symmetric and odd in number, so every frequency is delayed by the same
/// `(len - 1) / 2` frames (*linear phase*). [`FirDesign`](crate::FirDesign) and the other designs
/// return one, with the sample rate it was made for.
///
/// To run it on audio, use [`FirFilter`](crate::FirFilter). To ask what it does at a frequency, use
/// its [`Lti`] methods.
///
/// # Examples
///
/// ```
/// use tutti_dsp_fir::{FirDesign, FirResponse};
/// use tutti_dsp_lti::Lti;
/// use tutti_units::{Hz, SampleRate, Samples};
///
/// let low_pass = FirResponse::LowPass { cutoff: Hz::new(4_000.0) };
/// let fir = FirDesign::new(low_pass, Hz::new(1_000.0))
///     .design(SampleRate::HZ_48000)
///     .unwrap();
///
/// // An odd length, so the delay is a whole number of frames.
/// assert_eq!(fir.len().get() % 2, 1);
/// assert_eq!(fir.delay(), Samples::new((fir.len().get() - 1) / 2));
/// assert_eq!(fir.latency().get(), fir.delay());
/// ```
///
/// # As a system
///
/// The frequency response is the Fourier transform of the taps. The latency is the delay, and the
/// tail (how long it sounds after the input stops) is the taps past the centre.
///
/// The taps are `f64`. A runner narrows them to the float of its audio. See Julius O. Smith,
/// *Introduction to Digital Filters*, "Linear Phase Filters".
///
/// # Serde
///
/// With the `serde` feature a filter saves as its `taps` and `rate`. Reading refuses taps that are
/// not finite, even in number (or none), or not symmetric.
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

    /// Returns the taps, the first to reach the output first.
    #[must_use]
    pub fn taps(&self) -> &[f64] {
        &self.taps
    }

    /// Returns the number of taps, which is odd.
    #[must_use]
    pub fn len(&self) -> Samples {
        Samples::new(self.taps.len())
    }

    /// Returns how many frames late the sound comes out: `(len - 1) / 2`.
    ///
    /// It is the same at every frequency (the *group delay*). See [`Fir`] for an example.
    #[must_use]
    pub fn delay(&self) -> Samples {
        Samples::new((self.taps.len() - 1) / 2)
    }

    /// Returns the sample rate the filter was designed for.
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
    /// Returns the [`delay`](Fir::delay): where the response to a click peaks.
    fn latency(&self) -> Latency {
        Latency::new(self.delay())
            .expect("a filter has far under 2^33 taps, so its group delay is far under 2^32 frames")
    }

    /// Returns the taps past the centre, whatever `floor` is.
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

/// Writes the DTFT of `taps`, `sum h[n] e^(-jwn)`, at each of `frequencies` into `gain`, which is
/// as long as `frequencies`.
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
