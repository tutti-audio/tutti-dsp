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

/// How hard a [`CrosstalkFilters`] design holds back the loudspeakers, above 0.
///
/// Exact cancellation can ask for huge signals at some frequencies. This number (`β`) trades
/// cancellation for effort. The plant is at the level of the measurement, where a head-related
/// response peaks near 1: 0.001 is light and 0.1 heavy.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spatial::Regularisation;
///
/// assert_eq!(Regularisation::new(0.0), None);
/// assert_eq!(Regularisation::DEFAULT.get(), 0.01);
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

/// The size and tuning of a [`CrosstalkFilters`] design.
///
/// See [`CrosstalkFilters`] for an example.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CrosstalkDesign {
    /// The number of taps (samples) of each filter.
    ///
    /// It is also the size of the transform used. It must be at least as long as the plant; a few
    /// times the delay of the far path is better. The longer the filter, the less of the inverse
    /// wraps around.
    pub length: Samples,
    /// How hard to hold back the loudspeakers. A value below `1e-100` counts as `1e-100`, and one
    /// above `1e100` as `1e100`.
    pub regularisation: Regularisation,
    /// The delay in frames that the output may lag by, at most `length - 1`.
    ///
    /// The inverse reaches back in time, and this delay makes room for that part in the filter
    /// instead of wrapping it to the end.
    pub delay: Samples,
}

impl CrosstalkDesign {
    /// Creates a design of `length` taps, with the default regularisation and a delay of half the
    /// filter.
    ///
    /// See [`CrosstalkFilters`] for an example.
    #[must_use]
    pub fn new(length: Samples) -> Self {
        Self {
            length,
            regularisation: Regularisation::DEFAULT,
            delay: Samples::new(length.get() / 2),
        }
    }
}

/// The error for designing or preparing [`CrosstalkFilters`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum CrosstalkError {
    /// The responses have no frames.
    #[error("the responses have no frames")]
    Empty,
    /// A response is not as long as the first.
    #[error("a response of {found} frames, but the first has {expected}")]
    Length {
        /// The length of the first response.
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
    /// The delay is not inside the filter.
    #[error("a modelling delay of {delay} frames is not inside a filter of {length} taps")]
    Delay {
        /// The delay given.
        delay: usize,
        /// The taps of the filter.
        length: usize,
    },
    /// The filters could not be prepared for convolution.
    #[error("the filters cannot be convolved: {0}")]
    Convolver(#[from] PartitionedResponseError),
    /// The filters could not be made into a matrix.
    #[error("the filters cannot be a matrix: {0}")]
    Matrix(#[from] MatrixResponseError),
}

/// Filters that let two loudspeakers deliver each channel to one ear, built from measurements.
///
/// Over loudspeakers, each ear hears both of them, which spoils headphone-style recordings. These
/// four filters cancel the sound that crosses the head, for a pair of speakers measured at the
/// listener. For a simple model of a head with no measurement, use
/// [`ShadowCanceller`](crate::ShadowCanceller).
///
/// # Examples
///
/// Each ear hears the far speaker 3 frames late, at 0.7:
///
/// ```
/// use tutti_dsp_spatial::{CrosstalkDesign, CrosstalkFilters, HrtfMeasurement};
/// use tutti_units::{Azimuth, Direction, Elevation, SampleRate, Samples};
///
/// let at = |azimuth| Direction::new(Azimuth::new(azimuth), Elevation::default());
/// let (mut near, mut far) = ([0.0f64; 8], [0.0f64; 8]);
/// near[0] = 1.0;
/// far[3] = 0.7;
/// let left_speaker = HrtfMeasurement { direction: at(30.0), left: &near[..], right: &far[..] };
/// let right_speaker = HrtfMeasurement { direction: at(-30.0), left: &far[..], right: &near[..] };
///
/// let rate = SampleRate::HZ_48000;
/// let design = CrosstalkDesign::new(Samples::new(256));
/// let filters =
///     CrosstalkFilters::design(&left_speaker, &right_speaker, rate, rate, &design).unwrap();
///
/// // The left ear's signal goes mostly to the left speaker, and a little, inverted, to the right.
/// let left_to_left = filters.taps(0, 0).unwrap();
/// let left_to_right = filters.taps(0, 1).unwrap();
/// assert!(left_to_left[128] > 0.9); // 128: the design's delay
/// assert!(left_to_right[128 + 3] < -0.5);
/// assert_eq!(filters.delay(), Samples::new(128));
///
/// // For processing, turn them into a matrix for `tutti-dsp-fir`'s `MatrixConvolver`.
/// assert!(filters.response::<f32>(Samples::new(64)).is_ok());
/// ```
///
/// # Running it
///
/// [`response`](Self::response) makes the `MatrixResponse` that a `MatrixConvolver` applies to a
/// stereo block. Input `i` (ear `i`) to output `o` (loudspeaker `o`) is the filter
/// [`taps`](Self::taps)`(i, o)`. What reaches the ears is the input delayed by
/// [`delay`](Self::delay) frames. The convolver adds no delay of its own.
///
/// # Algorithm
///
/// The *plant* `C(ω)` has a row for each ear and a column for each loudspeaker: the Fourier
/// transform of the response of loudspeaker `j` at ear `i`. A measurement of a loudspeaker's
/// direction gives its column, `left` at the left ear and `right` at the right.
///
/// The feeds `v = K e` that minimise `|C v - z^-m e|² + β |v|²` come from
///
/// ```text
/// K(ω) = (Cᴴ C + β I)⁻¹ Cᴴ · e^{-jωm}
/// ```
///
/// inverted at each bin (frequency step) of an FFT of `length` points, and brought back by the
/// inverse FFT.
///
/// At every bin, `C K e^{jωm} = I - β (C Cᴴ + β I)⁻¹`. The error's largest singular value is
/// `β / (σ² + β)`, for `σ` the plant's smallest singular value there. So cancellation is exact
/// where the plant is well conditioned (`σ² >> β`) and gives way where it is not. In exchange the
/// effort `‖K‖` is at most `σ / (σ² + β) <= 1 / (2 √β)`, and falls as `β` rises. Between the bins
/// the response is that of the `length` taps, and what lies beyond them has wrapped around. A
/// symmetric plant has a symmetric inverse.
///
/// # Background
///
/// Masiero and Vorländer, "A Framework for the Calculation of Dynamic Crosstalk Cancellation
/// Filters", IEEE/ACM Trans. Audio Speech Lang. Process. 2014, equations 9 to 11, who credit
/// Kirkeby, Nelson, Hamada and Orduna-Bustamante, "Fast deconvolution of multichannel systems using
/// regularization", IEEE Trans. Speech Audio Process. 6(2), 1998.
///
/// # Saving
///
/// With the `serde` feature the filters save as their four responses, delay and rate. The
/// measurement is not kept, so the design cannot be made again. Reading refuses what no design
/// gives: responses of unequal length or of a length outside 2 to 65536, a sample that is not
/// finite, and a delay not inside the filter.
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
    /// Designs the filters for two loudspeakers measured by `left_speaker` and `right_speaker`.
    ///
    /// The responses were recorded at the rate `measured`, and are resampled to `rate` if the two
    /// differ, as [`HrtfSet::new`](crate::HrtfSet::new) does. This allocates. See
    /// [`CrosstalkFilters`] for an example.
    ///
    /// # Errors
    ///
    /// - [`CrosstalkError::Empty`], [`CrosstalkError::Length`] and [`CrosstalkError::NotFinite`]
    ///   for responses with no frames, unequal lengths or a sample that is not finite.
    /// - [`CrosstalkError::FilterLength`] for a filter shorter than the plant (at `rate`) or longer
    ///   than 65536 taps.
    /// - [`CrosstalkError::Delay`] for a delay outside the filter.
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

    /// Returns the sample rate the filters were designed for.
    #[must_use]
    pub fn sample_rate(&self) -> SampleRate {
        self.rate
    }

    /// Returns the number of taps of each filter.
    #[must_use]
    pub fn len(&self) -> Samples {
        Samples::new(self.paths[0].len())
    }

    /// Returns `false`: the filters have taps.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.paths[0].is_empty()
    }

    /// Returns the frames by which the sound at the ears lags the input.
    #[must_use]
    pub fn delay(&self) -> Samples {
        Samples::new(self.delay)
    }

    /// Returns the filter from ear signal `input` to loudspeaker `output` (0 left, 1 right), or
    /// `None` if either is past 1.
    ///
    /// See [`CrosstalkFilters`] for an example.
    #[must_use]
    pub fn taps(&self, input: usize, output: usize) -> Option<&[f64]> {
        (input < 2 && output < 2).then(|| self.paths[2 * input + output].as_slice())
    }

    /// Prepares the filters for a `MatrixConvolver`, cut into partitions of `partition` frames.
    ///
    /// The first `partition` taps run directly, so there is no extra delay. This allocates. Build
    /// the convolver with `MatrixConvolver::new(&response)`. See [`CrosstalkFilters`] for an
    /// example.
    ///
    /// # Errors
    ///
    /// Returns [`CrosstalkError::Convolver`] if the partition is not one the convolver takes.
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
