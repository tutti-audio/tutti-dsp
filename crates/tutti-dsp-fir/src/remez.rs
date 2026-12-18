//! [`RemezDesign`]: the equiripple linear-phase design of Parks and McClellan.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;
use core::num::NonZeroUsize;

use tutti_units::{Amplitude, Gain, Hz, Real, SampleRate, Unit};

use crate::design::{mirrored, response_edges};
use crate::{Fir, FirError, FirResponse};

/// The most Remez exchanges a design runs before it gives up.
pub const MAX_ITERATIONS: usize = 100;

/// Frequency-grid points per free coefficient, over the bands.
const GRID_DENSITY: usize = 16;

/// The relative gap between the largest error on the grid and the level of the reference set at
/// which the exchange stops.
const TOLERANCE: f64 = 1e-9;

/// The number of taps of a [`RemezDesign`]: odd, from 3 to 8191.
///
/// An odd length is a type I filter, whose group delay is a whole number of frames. [`new`](Self::new)
/// refuses anything else and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_fir::RemezLength;
///
/// assert_eq!(RemezLength::new(31).map(RemezLength::get), Some(31));
/// assert_eq!(RemezLength::new(30), None);
/// assert_eq!(RemezLength::new(1), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(
    what = "an odd number of taps from 3 to 8191",
    valid = |raw| raw % 2 == 1 && raw >= 3 && raw <= 8191
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct RemezLength(usize);

/// How much a [`RemezBand`]'s error counts against the other bands': finite and above 0.
///
/// The design minimises the largest of `weight * |error|` over the bands, so a band with twice the
/// weight ends with half the ripple. [`new`](Self::new) refuses anything else and never clamps.
///
/// # Examples
///
/// ```
/// use tutti_dsp_fir::RemezWeight;
///
/// assert!(RemezWeight::new(10.0).is_some());
/// assert_eq!(RemezWeight::new(0.0), None);
/// assert_eq!(RemezWeight::new(f64::NAN), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Unit)]
#[unit(range(
    what = "a weight above 0 and finite",
    valid = |raw| raw.is_finite() && raw > 0.0
))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct RemezWeight(f64);

impl RemezWeight {
    /// The weight 1, which counts every band alike.
    pub const UNIT: Self = Self(1.0);
}

/// One band of a [`RemezDesign`]: from `low` to `high`, whose gain is the constant `gain`.
///
/// `low` equals `high` for a band of one frequency. The gaps between bands are the transition
/// bands, where the design asks for nothing.
///
/// # Examples
///
/// ```
/// use tutti_dsp_fir::{RemezBand, RemezWeight};
/// use tutti_units::{Gain, Hz};
///
/// let stop = RemezBand::new(Hz::new(8_000.0), Hz::new(24_000.0), Gain::SILENT)
///     .weight(RemezWeight::new(10.0).unwrap());
/// assert_eq!(stop.weight_of().get(), 10.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RemezBand {
    low: Hz,
    high: Hz,
    gain: Gain,
    weight: RemezWeight,
}

impl RemezBand {
    /// A band from `low` to `high` that asks for `gain`, with the weight 1.
    #[must_use]
    pub const fn new(low: Hz, high: Hz, gain: Gain) -> Self {
        Self {
            low,
            high,
            gain,
            weight: RemezWeight::UNIT,
        }
    }

    /// Sets the weight of the band's error.
    #[must_use]
    pub const fn weight(mut self, weight: RemezWeight) -> Self {
        self.weight = weight;
        self
    }

    /// The weight of the band's error.
    #[must_use]
    pub const fn weight_of(&self) -> RemezWeight {
        self.weight
    }
}

/// A recipe for the equiripple linear-phase filter of Parks and McClellan.
///
/// The filter is the one of a given odd length whose amplitude response `A(w) = sum a_k cos(kw)`
/// minimises the largest weighted error `W(w) |A(w) - D(w)|` over the bands (the Chebyshev
/// criterion), found by the Remez exchange, the algorithm Parks and McClellan introduced for
/// linear-phase FIR design. By the alternation theorem the best approximation has an error that
/// reaches its largest size, with alternating signs, at `L + 2` frequencies of the bands, where
/// `L = (len - 1) / 2` is the degree of the cosine sum. The exchange starts from `L + 2`
/// frequencies spread over a grid of the bands, interpolates the response through them in
/// barycentric form with the level `delta` that makes their errors alternate (the form of Filip,
/// "The Parks McClellan algorithm: a scalable approach for designing FIR filters", lecture
/// slides, 2015), moves the frequencies to the peaks of the error and repeats until the largest
/// error on the grid is within `1e-9` of `delta`, or the peaks no longer move. The grid has 16
/// points per free coefficient, so the ripple found is the minimum over the grid: it is at most
/// the continuous minimum, and the continuous ripple of the taps exceeds it by about a percent
/// where the peaks beside a band edge fall between points.
///
/// Only the odd length (type I) is designed: the other three linear-phase types have a delay of a
/// half frame, which a [`Fir`] does not represent. [`design`](Self::design) returns the
/// [`Equiripple`] filter, or [`FirError::NotConverged`] with the error reached when the exchange
/// does not converge in [`MAX_ITERATIONS`] steps.
///
/// # Examples
///
/// A low-pass whose stopband error counts ten times as much as its passband's:
///
/// ```
/// use tutti_dsp_fir::{RemezBand, RemezDesign, RemezLength, RemezWeight};
/// use tutti_units::{Gain, Hz, SampleRate};
///
/// let design = RemezDesign::new(
///     RemezLength::new(31).unwrap(),
///     [
///         RemezBand::new(Hz::new(0.0), Hz::new(4_000.0), Gain::UNITY),
///         RemezBand::new(Hz::new(8_000.0), Hz::new(24_000.0), Gain::SILENT)
///             .weight(RemezWeight::new(10.0).unwrap()),
///     ],
/// );
/// let filter = design.design(SampleRate::HZ_48000).unwrap();
/// // The stopband ripple is a tenth of the passband's.
/// let [pass, stop] = [filter.ripple()[0].get(), filter.ripple()[1].get()];
/// assert!((pass / stop - 10.0).abs() < 1e-3);
/// ```
///
/// # Serde
///
/// With the `serde` feature a recipe saves as its `len`, `bands` and `iterations`. The count of
/// exchanges is read back under the rule of [`iterations`](Self::iterations): a count of 0 or above
/// [`MAX_ITERATIONS`] is refused. The bands are checked by [`design`](Self::design), as for a recipe
/// built in code.
#[derive(Clone, Debug, PartialEq)]
pub struct RemezDesign {
    len: RemezLength,
    bands: Vec<RemezBand>,
    iterations: usize,
}

impl RemezDesign {
    /// A filter of `len` taps approximating the constant gain of each of `bands`, which are in
    /// increasing order of frequency.
    #[must_use]
    pub fn new(len: RemezLength, bands: impl IntoIterator<Item = RemezBand>) -> Self {
        Self {
            len,
            bands: bands.into_iter().collect(),
            iterations: MAX_ITERATIONS,
        }
    }

    /// Sets how many exchanges the design runs before it gives up, at most [`MAX_ITERATIONS`]
    /// (more are taken as that many). A design that has not converged by then is a
    /// [`FirError::NotConverged`].
    #[must_use]
    pub fn iterations(mut self, iterations: NonZeroUsize) -> Self {
        self.iterations = iterations.get().min(MAX_ITERATIONS);
        self
    }

    /// A filter of `len` taps for a [`FirResponse`], as [`FirDesign`](crate::FirDesign) reads it:
    /// a gain of 1 in the passbands and 0 in the stopbands, each transition band `transition` wide
    /// and centred on its cutoff, every weight 1.
    ///
    /// # Errors
    ///
    /// The cutoff and transition errors of [`FirDesign::design`](crate::FirDesign::design).
    pub fn from_response(
        len: RemezLength,
        response: FirResponse,
        transition: Hz,
        rate: SampleRate,
    ) -> Result<Self, FirError> {
        let edges = response_edges(response, transition, rate)?;
        let half = transition.get() / 2.0;
        let nyquist = rate.get() / 2.0;
        let band =
            |low: f64, high: f64, gain: Gain| RemezBand::new(Hz::new(low), Hz::new(high), gain);
        let bands = match response {
            FirResponse::LowPass { .. } | FirResponse::HalfBand => vec![
                band(0.0, edges[0] - half, Gain::UNITY),
                band(edges[0] + half, nyquist, Gain::SILENT),
            ],
            FirResponse::HighPass { .. } => vec![
                band(0.0, edges[0] - half, Gain::SILENT),
                band(edges[0] + half, nyquist, Gain::UNITY),
            ],
            FirResponse::BandPass { .. } => vec![
                band(0.0, edges[0] - half, Gain::SILENT),
                band(edges[0] + half, edges[1] - half, Gain::UNITY),
                band(edges[1] + half, nyquist, Gain::SILENT),
            ],
            FirResponse::BandStop { .. } => vec![
                band(0.0, edges[0] - half, Gain::UNITY),
                band(edges[0] + half, edges[1] - half, Gain::SILENT),
                band(edges[1] + half, nyquist, Gain::UNITY),
            ],
        };
        Ok(Self::new(len, bands))
    }

    /// Designs the filter at `rate`. This allocates the frequency grid, about `16 (len - 1) / 2`
    /// points: call it while setting up, not from the audio callback.
    ///
    /// # Errors
    ///
    /// - [`FirError::NoBands`] for no bands.
    /// - [`FirError::CutoffOutOfRange`] for a band edge outside `[0, Nyquist]` or not a number.
    /// - [`FirError::CutoffsUnordered`] for a band whose `low` is above its `high`, or one that
    ///   does not start above the band before it.
    /// - [`FirError::NonFiniteTarget`] for a gain that is not finite.
    /// - [`FirError::BandsTooNarrow`] when the bands cover too few grid points to fix the filter.
    /// - [`FirError::NotConverged`] when the exchange does not converge within its iterations
    ///   ([`MAX_ITERATIONS`] unless [`iterations`](Self::iterations) sets fewer).
    pub fn design(&self, rate: SampleRate) -> Result<Equiripple, FirError> {
        let grid = Grid::new(&self.bands, self.len.get(), rate)?;
        let degree = (self.len.get() - 1) / 2;
        let solution = exchange(&grid, degree, self.iterations)?;
        let ripple = grid
            .spans
            .iter()
            .map(|span| {
                let worst = span
                    .clone()
                    .map(|i| (solution.response[i] - grid.desired[i]).abs())
                    .fold(0.0, f64::max);
                Amplitude::new(worst).unwrap_or(Amplitude::SILENT)
            })
            .collect();
        let taps = taps(&solution, degree);
        Ok(Equiripple {
            fir: Fir::new(taps, rate),
            ripple,
            error: solution.error,
            iterations: solution.iterations,
        })
    }
}

/// The saved form of a [`RemezDesign`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "RemezDesign")]
struct RemezDesignForm {
    len: RemezLength,
    bands: Vec<RemezBand>,
    iterations: usize,
}

#[cfg(feature = "serde")]
impl serde::Serialize for RemezDesign {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // The form owns its bands, so the clone is the price of a private owned shape.
        RemezDesignForm {
            len: self.len,
            bands: self.bands.clone(),
            iterations: self.iterations,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for RemezDesign {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let RemezDesignForm {
            len,
            bands,
            iterations,
        } = RemezDesignForm::deserialize(deserializer)?;
        if !(1..=MAX_ITERATIONS).contains(&iterations) {
            return Err(serde::de::Error::custom(format_args!(
                "{iterations} exchanges is not from 1 to {MAX_ITERATIONS}"
            )));
        }
        Ok(Self {
            len,
            bands,
            iterations,
        })
    }
}

/// The result of a [`RemezDesign`]: the filter and how well it meets the bands.
#[derive(Clone, Debug, PartialEq)]
pub struct Equiripple {
    fir: Fir,
    ripple: Vec<Amplitude>,
    error: f64,
    iterations: usize,
}

impl Equiripple {
    /// The filter.
    #[must_use]
    pub fn fir(&self) -> &Fir {
        &self.fir
    }

    /// The filter, by value.
    #[must_use]
    pub fn into_fir(self) -> Fir {
        self.fir
    }

    /// The largest distance of the amplitude response from the band's gain, per band, in the order
    /// of the bands: the ripple of each, found over the design's grid.
    #[must_use]
    pub fn ripple(&self) -> &[Amplitude] {
        &self.ripple
    }

    /// The largest weighted error `W |A - D|` over the bands, the figure the design minimises.
    #[must_use]
    pub fn weighted_error(&self) -> f64 {
        self.error
    }

    /// The number of exchanges the design took.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.iterations
    }
}

/// The frequency grid of the bands: for every point, `x = cos w`, the gain wanted and the weight.
struct Grid {
    x: Vec<f64>,
    desired: Vec<f64>,
    weight: Vec<f64>,
    /// The points of each band.
    spans: Vec<core::ops::Range<usize>>,
}

impl Grid {
    fn new(bands: &[RemezBand], len: usize, rate: SampleRate) -> Result<Self, FirError> {
        if bands.is_empty() {
            return Err(FirError::NoBands);
        }
        let nyquist = Hz::new(rate.get() / 2.0);
        let mut previous_high = f64::NEG_INFINITY;
        let mut covered = 0.0;
        for band in bands {
            for edge in [band.low, band.high] {
                if !(edge.get() >= 0.0 && edge.get() <= nyquist.get()) {
                    return Err(FirError::CutoffOutOfRange {
                        cutoff: edge,
                        nyquist,
                    });
                }
            }
            if band.low > band.high || band.low.get() <= previous_high {
                return Err(FirError::CutoffsUnordered {
                    low: band.low,
                    high: band.high,
                });
            }
            if !band.gain.get().is_finite() {
                return Err(FirError::NonFiniteTarget);
            }
            previous_high = band.high.get();
            covered += band.high.get() - band.low.get();
        }
        // Point of the grid: a band of width `width` gets `width / covered` of `target` points.
        let degree = (len - 1) / 2;
        let target = GRID_DENSITY * (degree + 1);
        let (mut x, mut desired, mut weight, mut spans) = (vec![], vec![], vec![], vec![]);
        for band in bands {
            let (low, high) = (
                band.low.to_radians_per_frame(rate).get(),
                band.high.to_radians_per_frame(rate).get(),
            );
            let share = if covered > 0.0 {
                (band.high.get() - band.low.get()) / covered
            } else {
                0.0
            };
            let points = if band.low == band.high {
                1
            } else {
                (Real::ceil(share * target as f64) as usize).max(2)
            };
            let start = x.len();
            for i in 0..points {
                let w = if points == 1 {
                    low
                } else {
                    low + (high - low) * i as f64 / (points - 1) as f64
                };
                x.push(Real::cos(w));
                desired.push(band.gain.get());
                weight.push(band.weight.get());
            }
            spans.push(start..x.len());
        }
        if x.len() < degree + 2 {
            return Err(FirError::BandsTooNarrow {
                points: x.len(),
                needed: degree + 2,
            });
        }
        Ok(Self {
            x,
            desired,
            weight,
            spans,
        })
    }
}

/// The converged exchange: the interpolated response on the grid and what fixes it.
struct Solution {
    /// `A` at the grid's points.
    response: Vec<f64>,
    /// The first `degree + 1` reference points (their `x`) and the values `A` takes there.
    nodes: Vec<f64>,
    values: Vec<f64>,
    error: f64,
    iterations: usize,
}

/// The barycentric weights `1 / prod (x_k - x_i)` of `nodes`, scaled together by a common factor
/// so that none over- or underflows (they enter only as ratios).
fn barycentric_weights(nodes: &[f64]) -> Vec<f64> {
    let mut logs = Vec::with_capacity(nodes.len());
    let mut signs = Vec::with_capacity(nodes.len());
    for (k, &xk) in nodes.iter().enumerate() {
        let (mut log, mut sign) = (0.0, 1.0);
        for (i, &xi) in nodes.iter().enumerate() {
            if i != k {
                let d = xk - xi;
                log -= Real::ln(d.abs());
                if d < 0.0 {
                    sign = -sign;
                }
            }
        }
        logs.push(log);
        signs.push(sign);
    }
    let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    logs.iter()
        .zip(signs)
        .map(|(&l, s)| s * Real::exp(l - top))
        .collect()
}

/// The value at `x` of the polynomial through `(nodes[k], values[k])`, whose barycentric weights
/// are `weights`.
fn interpolate(x: f64, nodes: &[f64], weights: &[f64], values: &[f64]) -> f64 {
    let (mut numerator, mut denominator) = (0.0, 0.0);
    for ((&xk, &wk), &vk) in nodes.iter().zip(weights).zip(values) {
        if x == xk {
            return vk;
        }
        let t = wk / (x - xk);
        numerator += t * vk;
        denominator += t;
    }
    numerator / denominator
}

/// The Remez exchange over `grid` for a cosine sum of degree `degree`.
fn exchange(grid: &Grid, degree: usize, iterations: usize) -> Result<Solution, FirError> {
    let points = grid.x.len();
    let count = degree + 2;
    // The first reference set: spread evenly over the grid.
    let mut reference: Vec<usize> = (0..count)
        .map(|k| (k * (points - 1)) / (count - 1))
        .collect();
    let mut error = vec![0.0; points];
    let mut response = vec![0.0; points];
    let mut level = 0.0;
    for iteration in 1..=iterations {
        let nodes: Vec<f64> = reference.iter().map(|&i| grid.x[i]).collect();
        let weights = barycentric_weights(&nodes);
        let (mut num, mut den) = (0.0, 0.0);
        for (k, &i) in reference.iter().enumerate() {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            num += weights[k] * grid.desired[i];
            den += sign * weights[k] / grid.weight[i];
        }
        level = num / den;
        // The response takes `D - (-1)^k delta / W` at the reference points; the polynomial of
        // degree `degree` through the first `degree + 1` of them passes through the last as well.
        let values: Vec<f64> = reference
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                grid.desired[i] - sign * level / grid.weight[i]
            })
            .collect();
        let interior = &nodes[..count - 1];
        let interior_weights = barycentric_weights(interior);
        for i in 0..points {
            response[i] = interpolate(grid.x[i], interior, &interior_weights, &values[..count - 1]);
            error[i] = grid.weight[i] * (grid.desired[i] - response[i]);
        }
        let largest = error.iter().map(|e| e.abs()).fold(0.0, f64::max);
        if !(level.is_finite() && largest.is_finite()) {
            return Err(FirError::NotConverged {
                error: largest,
                iterations: iteration,
            });
        }
        let next = peaks(grid, &error, count);
        let converged = (largest - level.abs()) <= TOLERANCE * largest;
        if next.as_deref() == Some(&reference[..]) || converged {
            return Ok(Solution {
                response,
                nodes: interior.to_vec(),
                values: values[..count - 1].to_vec(),
                error: largest,
                iterations: iteration,
            });
        }
        match next {
            Some(set) => reference = set,
            None => {
                return Err(FirError::NotConverged {
                    error: largest,
                    iterations: iteration,
                });
            }
        }
    }
    Err(FirError::NotConverged {
        error: error.iter().map(|e| e.abs()).fold(level.abs(), f64::max),
        iterations,
    })
}

/// The new reference set: the `count` alternating extrema of `error`, the peaks of the error in
/// each band, or `None` when it has fewer than `count`.
///
/// The extrema of one sign next to each other keep the larger; past `count` the smaller end is
/// dropped until `count` remain.
fn peaks(grid: &Grid, error: &[f64], count: usize) -> Option<Vec<usize>> {
    let mut found: Vec<usize> = Vec::new();
    for span in &grid.spans {
        for i in span.clone() {
            let here = error[i];
            let left = (i > span.start).then(|| error[i - 1]);
            let right = (i + 1 < span.end).then(|| error[i + 1]);
            let top =
                here > 0.0 && left.is_none_or(|l| here > l) && right.is_none_or(|r| here >= r);
            let bottom =
                here < 0.0 && left.is_none_or(|l| here < l) && right.is_none_or(|r| here <= r);
            if !(top || bottom) {
                continue;
            }
            match found.last().copied() {
                Some(last) if (error[last] > 0.0) == (here > 0.0) => {
                    if here.abs() > error[last].abs() {
                        *found.last_mut().unwrap() = i;
                    }
                }
                _ => found.push(i),
            }
        }
    }
    while found.len() > count {
        let (first, last) = (found[0], found[found.len() - 1]);
        if error[first].abs() < error[last].abs() {
            found.remove(0);
        } else {
            found.pop();
        }
    }
    (found.len() == count).then_some(found)
}

/// The taps of the cosine sum through `solution`: its `degree + 1` equally spaced samples of the
/// amplitude response, inverse-transformed.
fn taps(solution: &Solution, degree: usize) -> alloc::boxed::Box<[f64]> {
    let len = 2 * degree + 1;
    let weights = barycentric_weights(&solution.nodes);
    let samples: Vec<f64> = (0..=degree)
        .map(|j| {
            let w = 2.0 * PI * j as f64 / len as f64;
            interpolate(Real::cos(w), &solution.nodes, &weights, &solution.values)
        })
        .collect();
    let right: Vec<f64> = (0..=degree)
        .map(|k| {
            let ripple: f64 = (1..=degree)
                .map(|j| samples[j] * Real::cos(2.0 * PI * (j * k) as f64 / len as f64))
                .sum();
            (samples[0] + 2.0 * ripple) / len as f64
        })
        .collect();
    mirrored(&right)
}

#[cfg(test)]
mod tests;
