use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use num_complex::Complex64;
use realfft::RealFftPlanner;
use tutti_buffers::{ChannelCount, Float, Planes, Sample};
use tutti_dsp_fir::{
    FftFloat, MatrixResponse, MatrixResponseError, PartitionedResponse, PartitionedResponseError,
};
use tutti_units::{Real, SampleRate, Samples, Unit};

use crate::hrtf::{HrtfMeasurement, resample};

/// The longest filter a design makes, in taps.
const MAX_LENGTH: usize = 1 << 16;

/// The weight `β` of the loudspeakers' effort against the error at the ears in the cost
/// `|w - e|² + β |v|²` of a [`CrosstalkFilters`] design, above 0. The plant is taken at the level
/// of the measurement (a head-related response peaks near 1), so `β` is a power ratio to that:
/// 0.001 is light regularisation and 0.1 is heavy.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::Regularisation;
///
/// assert_eq!(Regularisation::new(0.0), None);
/// assert_eq!(Regularisation::new(0.01).unwrap().get(), 0.01);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Unit)]
#[unit(range(
    what = "a finite regularisation above 0",
    valid = |raw| raw.is_finite() && raw > 0.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Regularisation(f64);

impl Regularisation {
    /// 0.01.
    pub const DEFAULT: Self = Self(0.01);
}

impl Default for Regularisation {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The size of a [`CrosstalkFilters`] design.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CrosstalkDesign {
    /// The taps of each filter, which is also the size of the transform the inverse is taken at. At
    /// least as long as the plant and a few times the delay of the far path; the longer the filter,
    /// the less of the inverse wraps round.
    pub length: Samples,
    /// The weight of the effort. A design takes one below `1e-100` as `1e-100` and one above
    /// `1e100` as `1e100`.
    pub regularisation: Regularisation,
    /// The modelling delay `m` in frames, at most `length - 1`: the inverse is of the plant
    /// followed by `m` frames of delay, so the part of the inverse that precedes the impulse falls
    /// in the filter instead of wrapping to its end.
    pub delay: Samples,
}

impl CrosstalkDesign {
    /// A design of `length` taps, the default regularisation and a modelling delay of half the
    /// filter.
    #[must_use]
    pub fn new(length: Samples) -> Self {
        Self {
            length,
            regularisation: Regularisation::DEFAULT,
            delay: Samples::new(length.get() / 2),
        }
    }
}

/// A plant that cannot be inverted into filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum CrosstalkError {
    /// The responses have no frames.
    #[error("the responses have no frames")]
    Empty,
    /// A response is not as long as the first.
    #[error("a response of {found} frames, but the first has {expected}")]
    Length {
        /// The first response's length.
        expected: usize,
        /// The length found.
        found: usize,
    },
    /// A response holds a NaN or an infinity.
    #[error("a response holds a sample that is not finite")]
    NotFinite,
    /// The filter is shorter than the plant at the rate, or longer than the longest design.
    #[error("a filter of {length} taps cannot invert a plant of {plant} frames (at most {max})")]
    FilterLength {
        /// The taps asked for.
        length: usize,
        /// The plant's frames at the rate.
        plant: usize,
        /// The most taps a design makes.
        max: usize,
    },
    /// A modelling delay that is not inside the filter.
    #[error("a modelling delay of {delay} frames is not inside a filter of {length} taps")]
    Delay {
        /// The delay given.
        delay: usize,
        /// The taps of the filter.
        length: usize,
    },
    /// The filters could not be set up for convolution.
    #[error("the filters cannot be convolved: {0}")]
    Convolver(#[from] PartitionedResponseError),
    /// The filters could not be made a matrix.
    #[error("the filters cannot be a matrix: {0}")]
    Matrix(#[from] MatrixResponseError),
}

/// The 2 by 2 matrix of filters that cancels the crosstalk of a measured pair of loudspeakers: the
/// regularised least-squares inverse of the plant, as impulse responses.
///
/// The plant `C` and the canceller `K` are those of [`ShadowCanceller`](crate::ShadowCanceller),
/// which is the recursive form for a symmetric head-shadow plant.
///
/// **The plant.** `C(ω)` has row `i` for ear `i` (left, right) and column `j` for loudspeaker `j`
/// (left, right): the Fourier transform of the response of loudspeaker `j` at ear `i`. A
/// [`HrtfMeasurement`] of a loudspeaker's direction gives its column: `left` at the left ear and
/// `right` at the right.
///
/// **The inverse.** The filter `K` takes the ears' signals `e` to the loudspeaker feeds `v = K e`.
/// The feeds that minimise the cost `|C v - z^-m e|² + β |v|²` are `v = K e` with, at each
/// frequency,
///
/// ```text
/// K(ω) = (Cᴴ C + β I)⁻¹ Cᴴ · e^{-jωm}
/// ```
///
/// (the form given for crosstalk cancellation by Masiero and Vorländer, "A Framework for the
/// Calculation of Dynamic Crosstalk Cancellation Filters", IEEE/ACM Trans. Audio Speech Lang.
/// Process. 2014, eqs. (9)-(11), who credit it to Kirkeby, Nelson, Hamada and Orduna-Bustamante,
/// "Fast deconvolution of multichannel systems using regularization", IEEE Trans. Speech Audio
/// Process. 6(2), 1998). It is inverted at each bin of an FFT of
/// `length` points and brought back by the inverse FFT, a 2 by 2 complex inversion a bin.
///
/// **The error.** `C (Cᴴ C + β I)⁻¹ Cᴴ = I - β (C Cᴴ + β I)⁻¹`, so at every bin of the transform
///
/// ```text
/// C(ω) K(ω) e^{jωm} = I - β (C Cᴴ + β I)⁻¹
/// ```
///
/// whose largest singular value is `β / (σ² + β)` for `σ` the plant's smallest singular value
/// there: the cancellation is exact where the plant is well conditioned (`σ² >> β`) and gives way
/// where it is not, in exchange for an effort `‖K‖ <= σ / (σ² + β) <= 1 / (2 √β)`, which is what
/// keeps the feeds from the huge gains the exact inverse has at the frequencies where the plant is
/// nearly singular. The effort falls as `β` rises. The error is that of the transform's bins: the
/// response between bins is that of the filter's `length` taps, and the parts of the inverse beyond
/// them have wrapped round.
///
/// A symmetric plant (`C₀₀ = C₁₁`, `C₀₁ = C₁₀`) has a symmetric inverse.
///
/// **Running it.** [`response`](Self::response) makes the [`MatrixResponse`] a `MatrixConvolver`
/// applies the filters to a stereo block with: input `i` (ear `i`) to output `o` (loudspeaker `o`)
/// is the filter `K[o][i]`, [`taps`](Self::taps)`(i, o)`. The output is the input delayed by the
/// design's modelling delay, [`delay`](Self::delay) frames, once the plant has been through it. The
/// convolver has no latency of its own beyond that delay (a zero-latency partitioned response).
///
/// # Examples
///
/// A plant of a head's shadow, the far ear hearing each speaker 3 frames late at 0.7:
///
/// ```
/// use tutti_dsp_spatial::{CrosstalkDesign, CrosstalkFilters, HrtfMeasurement};
/// use tutti_units::{Azimuth, Direction, Elevation, SampleRate, Samples};
///
/// let direction = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
/// let (mut near, mut far) = ([0.0f64; 8], [0.0f64; 8]);
/// near[0] = 1.0;
/// far[3] = 0.7;
/// let left_speaker = HrtfMeasurement { direction: direction(30.0), left: &near[..], right: &far[..] };
/// let right_speaker = HrtfMeasurement { direction: direction(-30.0), left: &far[..], right: &near[..] };
/// let rate = SampleRate::HZ_48000;
/// let filters = CrosstalkFilters::design(
///     &left_speaker,
///     &right_speaker,
///     rate,
///     rate,
///     &CrosstalkDesign::new(Samples::new(256)),
/// )
/// .unwrap();
/// // The left ear's signal is sent mostly to the left speaker, and a little, inverted, to the right.
/// let left_to_left = filters.taps(0, 0).unwrap();
/// let left_to_right = filters.taps(0, 1).unwrap();
/// assert!(left_to_left[128] > 0.9);
/// assert!(left_to_right[128 + 3] < -0.5);
/// ```
///
/// With the `serde` feature the filters save as their four impulse responses and their modelling
/// delay, so a design made from a measurement is kept without it: the measured plant is not kept,
/// and the design cannot be made again from the filters. A read refuses what no
/// [`design`](Self::design) gives: responses of unequal lengths or of a length outside `2` to
/// `65536`, a sample that is not finite, and a delay not inside the filter.
#[derive(Clone, Debug)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "CrosstalkFiltersForm", try_from = "CrosstalkFiltersForm")
)]
pub struct CrosstalkFilters {
    /// Input-major, as a `MatrixConvolver` takes them: path `(i, o)` is `paths[2 * i + o]`.
    paths: [Vec<f64>; 4],
    delay: usize,
    rate: SampleRate,
}

/// The regularisations a design tells apart: `β²` and `β ‖C‖²` stay numbers between them.
const BETA_RANGE: (f64, f64) = (1e-100, 1e100);

/// `(Cᴴ C + β I)⁻¹ Cᴴ` for a 2 by 2 complex `c`, row by column, as
/// `(conj(Δ) adj(C) + β Cᴴ) / (|Δ|² + β ‖C‖² + β²)` with `Δ = det C` and `‖C‖` the Frobenius
/// norm. No term of the divisor is negative, so a singular `c` loses nothing to cancellation.
fn regularised_inverse(c: [[Complex64; 2]; 2], beta: f64) -> [[Complex64; 2]; 2] {
    let beta = beta.clamp(BETA_RANGE.0, BETA_RANGE.1);
    let determinant = c[0][0] * c[1][1] - c[0][1] * c[1][0];
    let norm: f64 = c.iter().flatten().map(|z| z.norm_sqr()).sum();
    let divisor = determinant.norm_sqr() + beta * norm + beta * beta;
    let adjugate = [[c[1][1], -c[0][1]], [-c[1][0], c[0][0]]];
    let mut k = [[Complex64::new(0.0, 0.0); 2]; 2];
    for (o, row) in k.iter_mut().enumerate() {
        for (i, entry) in row.iter_mut().enumerate() {
            *entry = (determinant.conj() * adjugate[o][i] + c[i][o].conj() * beta) / divisor;
        }
    }
    k
}

impl CrosstalkFilters {
    /// The filters for the pair of loudspeakers measured by `left_speaker` and `right_speaker`,
    /// whose responses were measured at the rate `measured` and are brought to `rate` by
    /// windowed-sinc interpolation when the two differ, as [`HrtfSet::new`](crate::HrtfSet::new)
    /// does. This allocates; design while setting up.
    ///
    /// # Errors
    ///
    /// [`CrosstalkError::Empty`], [`CrosstalkError::Length`] and [`CrosstalkError::NotFinite`] for
    /// responses with no frames, of unequal length or with a sample that is not finite;
    /// [`CrosstalkError::FilterLength`] for a filter shorter than the plant (at `rate`) or longer
    /// than 65536 taps; [`CrosstalkError::Delay`] for a modelling delay outside the filter.
    pub fn design<S: Sample>(
        left_speaker: &HrtfMeasurement<'_, S>,
        right_speaker: &HrtfMeasurement<'_, S>,
        measured: SampleRate,
        rate: SampleRate,
        design: &CrosstalkDesign,
    ) -> Result<Self, CrosstalkError> {
        let expected = left_speaker.left.len();
        if expected == 0 {
            return Err(CrosstalkError::Empty);
        }
        // `plant[i][j]`: loudspeaker `j` at ear `i`.
        let mut plant: [[Vec<f64>; 2]; 2] = Default::default();
        for (j, m) in [left_speaker, right_speaker].into_iter().enumerate() {
            for (i, ir) in [m.left, m.right].into_iter().enumerate() {
                if ir.len() != expected {
                    return Err(CrosstalkError::Length {
                        expected,
                        found: ir.len(),
                    });
                }
                let samples: Vec<f64> = ir.iter().map(|s| s.to_f64()).collect();
                if samples.iter().any(|s| !s.is_finite()) {
                    return Err(CrosstalkError::NotFinite);
                }
                plant[i][j] = resample(&samples, measured, rate);
            }
        }
        let length = design.length.get();
        let plant_len = plant[0][0].len();
        if length < plant_len || !(2..=MAX_LENGTH).contains(&length) {
            return Err(CrosstalkError::FilterLength {
                length,
                plant: plant_len,
                max: MAX_LENGTH,
            });
        }
        let delay = design.delay.get();
        if delay >= length {
            return Err(CrosstalkError::Delay { delay, length });
        }

        let mut planner = RealFftPlanner::<f64>::new();
        let forward = planner.plan_fft_forward(length);
        let inverse = planner.plan_fft_inverse(length);
        let bins = length / 2 + 1;
        let mut spectra: [[Vec<Complex64>; 2]; 2] = Default::default();
        for i in 0..2 {
            for j in 0..2 {
                let mut padded = vec![0.0; length];
                padded[..plant_len].copy_from_slice(&plant[i][j]);
                let mut spectrum = forward.make_output_vec();
                // The input and output lengths are those the plan made.
                let done = forward.process(&mut padded, &mut spectrum);
                debug_assert!(done.is_ok(), "buffers of the planned lengths");
                spectra[i][j] = spectrum;
            }
        }
        let beta = design.regularisation.get();
        let mut k_spectra: [Vec<Complex64>; 4] =
            core::array::from_fn(|_| vec![Complex64::new(0.0, 0.0); bins]);
        for bin in 0..bins {
            let c = [
                [spectra[0][0][bin], spectra[0][1][bin]],
                [spectra[1][0][bin], spectra[1][1][bin]],
            ];
            let k = regularised_inverse(c, beta);
            // `e^{-jωm}` at `ω = 2π bin / length`.
            let angle =
                -2.0 * core::f64::consts::PI * ((bin * delay) % length) as f64 / length as f64;
            let shift = Complex64::new(<f64 as Real>::cos(angle), <f64 as Real>::sin(angle));
            for o in 0..2 {
                for i in 0..2 {
                    k_spectra[2 * i + o][bin] = k[o][i] * shift;
                }
            }
        }
        let mut paths: [Vec<f64>; 4] = Default::default();
        for (path, mut spectrum) in paths.iter_mut().zip(k_spectra) {
            // The responses are real, so the spectrum is Hermitian: its DC and Nyquist bins are real.
            spectrum[0].im = 0.0;
            if length.is_multiple_of(2) {
                spectrum[bins - 1].im = 0.0;
            }
            let mut taps = inverse.make_output_vec();
            let done = inverse.process(&mut spectrum, &mut taps);
            debug_assert!(done.is_ok(), "buffers of the planned lengths");
            for tap in &mut taps {
                *tap /= length as f64;
            }
            *path = taps;
        }
        Ok(Self { paths, delay, rate })
    }

    /// The sample rate the filters were designed at.
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.rate
    }

    /// The taps of each filter.
    #[must_use]
    pub fn len(&self) -> Samples {
        Samples::new(self.paths[0].len())
    }

    /// Whether the filters have no taps: never.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.paths[0].is_empty()
    }

    /// The modelling delay: the frames by which the output at the ears lags the input.
    #[must_use]
    pub fn delay(&self) -> Samples {
        Samples::new(self.delay)
    }

    /// The filter from ear signal `input` to loudspeaker `output` (0 left, 1 right), or `None` for
    /// either past 1.
    #[must_use]
    pub fn taps(&self, input: usize, output: usize) -> Option<&[f64]> {
        (input < 2 && output < 2).then(|| self.paths[2 * input + output].as_slice())
    }

    /// The matrix of responses a `MatrixConvolver` applies the filters to a stereo block with, cut
    /// into partitions of `partition` frames with the first `partition` taps run directly, so it
    /// has no latency of its own. This allocates; build it while setting up.
    /// `MatrixConvolver::new(&response)` is the runner.
    ///
    /// # Errors
    ///
    /// [`CrosstalkError::Convolver`] when the partition is not one the convolver takes.
    pub fn response<F: Float + FftFloat>(
        &self,
        partition: Samples,
    ) -> Result<MatrixResponse<F>, CrosstalkError> {
        let responses = self
            .paths
            .iter()
            .map(|taps| {
                PartitionedResponse::<F>::zero_latency(&Planes::mono(taps), self.rate, partition)
                    .map(Arc::new)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(MatrixResponse::new(
            ChannelCount::STEREO,
            ChannelCount::STEREO,
            &responses,
        )?)
    }
}

/// The saved form of [`CrosstalkFilters`]: the four responses, in the order of
/// [`taps`](CrosstalkFilters::taps) with `2 * input + output`, the delay and the rate.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "CrosstalkFilters")]
struct CrosstalkFiltersForm {
    paths: [Vec<f64>; 4],
    delay: usize,
    rate: SampleRate,
}

/// Why saved crosstalk filters are refused.
#[cfg(feature = "serde")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
enum SavedFiltersError {
    #[error("a response of {found} taps, but the first has {expected}")]
    Length { expected: usize, found: usize },
    #[error("a filter of {length} taps is not between 2 and {MAX_LENGTH}")]
    Size { length: usize },
    #[error("a response holds a sample that is not finite")]
    NotFinite,
    #[error("a modelling delay of {delay} frames is not inside a filter of {length} taps")]
    Delay { delay: usize, length: usize },
}

#[cfg(feature = "serde")]
impl From<CrosstalkFilters> for CrosstalkFiltersForm {
    fn from(filters: CrosstalkFilters) -> Self {
        Self {
            paths: filters.paths,
            delay: filters.delay,
            rate: filters.rate,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<CrosstalkFiltersForm> for CrosstalkFilters {
    type Error = SavedFiltersError;

    fn try_from(form: CrosstalkFiltersForm) -> Result<Self, SavedFiltersError> {
        let length = form.paths[0].len();
        if let Some(other) = form.paths.iter().find(|path| path.len() != length) {
            return Err(SavedFiltersError::Length {
                expected: length,
                found: other.len(),
            });
        }
        if !(2..=MAX_LENGTH).contains(&length) {
            return Err(SavedFiltersError::Size { length });
        }
        if form.paths.iter().flatten().any(|tap| !tap.is_finite()) {
            return Err(SavedFiltersError::NotFinite);
        }
        if form.delay >= length {
            return Err(SavedFiltersError::Delay {
                delay: form.delay,
                length,
            });
        }
        Ok(Self {
            paths: form.paths,
            delay: form.delay,
            rate: form.rate,
        })
    }
}
#[cfg(test)]
mod tests;
