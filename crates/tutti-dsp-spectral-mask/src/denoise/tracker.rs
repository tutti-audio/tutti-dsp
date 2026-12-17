//! A noise tracker by minimum statistics (Martin, 2001).

use alloc::vec;
use alloc::vec::Vec;

use tutti_spectrum::{Bin, ColumnCount, FrameCount, GridError, Spectrum};
use tutti_units::Real;

use super::{NoiseProfile, NoiseSource};
use crate::hpss::{MaskError, is_magnitude};

/// The upper limit of the smoothing parameter (Martin 2001, eq. 9).
const ALPHA_MAX: f64 = 0.96;
/// The lower limit of the smoothing parameter (see the type's docs).
const ALPHA_MIN: f64 = 0.05;
/// The weight of the previous frame in the correction factor's smoothing (eq. 11).
const CORRECTION_MEMORY: f64 = 0.7;
/// The least value of the correction factor's raw reading (eq. 11).
const CORRECTION_FLOOR: f64 = 0.7;
/// The ceiling of the variance's own smoothing weight `beta = min(alpha^2, .)`.
const BETA_MAX: f64 = 0.8;
/// `a_v` of the overall bias factor `B_c = 1 + a_v sqrt(mean Q_eq^-1)` (eq. 23).
const BIAS_GAIN: f64 = 2.12;
/// The ceiling of `1/Q_eq`: a periodogram that is not smoothed (chi-square with 2 degrees of
/// freedom) has `Q_eq = 2`.
const INVERSE_DEGREES_MAX: f64 = 0.5;
/// The floor of `1/Q_eq`; it keeps the bias factor above 1 and the divisions finite.
const INVERSE_DEGREES_MIN: f64 = 1e-3;

/// The length of the minimum search of [`MinimumStatistics`]: `D = U V` frames, in `U` sub-windows
/// of `V` frames each. The estimate keeps the smallest smoothed power of the last `D` frames, at
/// most `D - 1` and at least `(U - 1) V`: a rise in the noise is followed within `D` frames.
/// A longer window rides over the pauses of a speaker longer; a shorter one follows a changing
/// noise sooner.
///
/// The default is Martin's, `U = 8` and `V = 12` (`D = 96`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchWindow {
    sub_windows: usize,
    sub_window_frames: usize,
}

impl SearchWindow {
    /// `sub_windows` (`U`) of `sub_window_frames` (`V`) frames each; `None` unless `U` is at
    /// least 2 and `V` at least 1.
    #[must_use]
    pub const fn new(sub_windows: usize, sub_window_frames: usize) -> Option<Self> {
        if sub_windows < 2 || sub_window_frames == 0 {
            return None;
        }
        Some(Self {
            sub_windows,
            sub_window_frames,
        })
    }

    /// The number of sub-windows, `U`.
    #[must_use]
    pub const fn sub_windows(self) -> usize {
        self.sub_windows
    }

    /// The frames of a sub-window, `V`.
    #[must_use]
    pub const fn sub_window_frames(self) -> usize {
        self.sub_window_frames
    }

    /// The frames of the whole search, `D = U V`.
    #[must_use]
    pub const fn frames(self) -> FrameCount {
        FrameCount::new(self.sub_windows * self.sub_window_frames)
    }
}

impl Default for SearchWindow {
    fn default() -> Self {
        Self {
            sub_windows: 8,
            sub_window_frames: 12,
        }
    }
}

/// `D` and `M(D)` of Martin's table of the mean of the minimum of `D` smoothed periodograms
/// (eq. 17): the figure that turns the variance-derived `Q_eq` into the equivalent degrees of
/// freedom of a minimum over correlated frames. `M(1) = 0`.
const M_TABLE: [(f64, f64); 14] = [
    (1.0, 0.0),
    (2.0, 0.26),
    (5.0, 0.48),
    (8.0, 0.58),
    (10.0, 0.61),
    (15.0, 0.668),
    (20.0, 0.705),
    (30.0, 0.762),
    (40.0, 0.8),
    (60.0, 0.841),
    (80.0, 0.865),
    (120.0, 0.89),
    (140.0, 0.9),
    (160.0, 0.91),
];

/// `M(D)`: the table's value, interpolated linearly in `D` between its rows and clamped at the ends.
fn table_m(frames: f64) -> f64 {
    let mut previous = M_TABLE[0];
    for &(d, m) in &M_TABLE[1..] {
        if frames <= d {
            return previous.1 + (m - previous.1) * (frames - previous.0) / (d - previous.0);
        }
        previous = (d, m);
    }
    previous.1
}

/// The bias of the minimum of `D` smoothed periodograms, from their `1/Q_eq`: `1 + 2 (D - 1)
/// / Q~` with `Q~ = (Q_eq - 2 M(D)) / (1 - M(D))` (Martin 2001, eqs. 16 and 17). At `Q_eq = 2`,
/// the unsmoothed periodogram, `Q~ = 2` and the bias is `D`, the exact mean of the minimum of `D`
/// independent exponentials.
fn minimum_bias(window: SearchWindow, inverse_degrees: f64) -> f64 {
    let frames = window.frames().get() as f64;
    let m = table_m(frames);
    let degrees = (1.0 / inverse_degrees - 2.0 * m) / (1.0 - m);
    1.0 + 2.0 * (frames - 1.0) / degrees
}

/// A noise tracker by minimum statistics: the noise power in each bin follows from the smallest
/// smoothed power the bin shows within a window of frames, with no frame marked as noise.
///
/// R. Martin, "Noise power spectral density estimation based on optimal smoothing and minimum
/// statistics", IEEE Trans. Speech and Audio Processing 9(5), 2001. A bin of speech or music
/// falls to the noise between its sounds, so the minimum of its smoothed power over a window
/// longer than a sound is the noise's, below the noise's mean by a bias the tracker corrects.
/// Per frame and per bin:
///
/// 1. The periodogram `|Y|^2` is smoothed by `P = alpha P + (1 - alpha) |Y|^2` with the
///    time-varying `alpha = alpha_max alpha_c alpha_opt` (eqs. 9 to 11). `alpha_opt = 1 / (1 +
///    (P / sigma^2 - 1)^2)` is the smoothing for the noise estimate `sigma^2` of the frame
///    before, and `alpha_c` slows `alpha` when the frame's power departs from the smoothed power
///    summed over the bins. `alpha_max` is 0.96.
/// 2. The variance of `P` is tracked by recursive means of `P` and `P^2` with the weight `beta =
///    min(alpha^2, 0.8)` (eqs. 14 and 15), which gives `1/Q_eq = var(P) / (2 sigma^4)`, limited
///    to 0.001 to 0.5.
/// 3. The minimum of `P` is searched over the [`SearchWindow`]: the running minimum of the
///    current sub-window and the minima of the `U - 1` sub-windows before it.
/// 4. The estimate is the minimum times the bias compensation `B_min B_c`. `B_min = 1 + 2 (D - 1)
///    / Q~` with `Q~ = (Q_eq - 2 M(D)) / (1 - M(D))` (eqs. 16 and 17) is the bias of the minimum
///    of `D` frames, and `B_c = 1 + 2.12 sqrt(mean over the bins of 1/Q_eq)` (eq. 23) is the
///    factor for the variance of the estimate when `alpha` varies.
///
/// It differs from the paper in these:
///
/// - A lower limit `alpha >= 0.05` that the paper does not state. Without it `alpha_opt` goes to
///   0 when `sigma^2` is far below `P`, the variance estimate collapses and the estimate of a
///   steady noise sits 1 dB low (measured over 3000 frames of exponential periodograms; at
///   0.05 it is 0.1 dB high and a tenfold rise in the noise is followed within 100 frames).
/// - `M(D)` is read from the table of the paper's eq. 17 by linear interpolation in `D`, and the
///   last row's value is used beyond `D = 160`.
/// - There is no local-minimum shortcut (the paper's `noise_slope_max`), which lets an estimate
///   rise before the window has passed. A rise is followed when the window has passed.
/// - The equation numbers, the table of `M(D)` and the constants `alpha_max`, `beta`, `a_v` and
///   the limits of `1/Q_eq` are as the author remembers them; the paper's text was not at hand.
///   The steady-state bias of the white noise test (about 0.1 dB, and 0.2 dB low through a real
///   transform) corroborates the table and `B_min`, `B_c`.
///
/// It reads magnitudes and squares them, so it is on the scale of the frames it is given; the
/// [`profile`](NoiseSource::profile) it writes is the square root of the power estimate, a
/// magnitude. A frame with a bin that is negative, non-finite or whose square overflows is
/// refused and the tracker starts again: its profile is silent until the next frame. It
/// allocates in [`new`](Self::new) and never after.
///
/// A stationary tone in a bin is not noise and raises that bin's estimate toward the tone's
/// power: the minimum of a steady power is that power. The estimate does not exceed the power the
/// bin shows.
///
/// ```
/// use tutti_dsp_spectral_mask::{MinimumStatistics, NoiseSource, SearchWindow};
/// use tutti_spectrum::{Bin, ColumnCount, Spectrum};
///
/// let mut tracker = MinimumStatistics::<f64>::new(ColumnCount::<Bin>::new(2), SearchWindow::default());
/// tracker.observe(Spectrum::new(&[3.0, 0.5])).unwrap();
/// // The first frame is all the tracker knows: its magnitude is the estimate.
/// assert_eq!(tracker.profile().as_spectrum().as_slice(), [3.0, 0.5]);
/// ```
#[derive(Clone, Debug)]
pub struct MinimumStatistics<F> {
    window: SearchWindow,
    /// The periodogram `|Y|^2` of the frame in hand.
    power: Vec<f64>,
    /// The smoothed periodogram `P`.
    smoothed: Vec<f64>,
    /// The recursive mean of `P` and of `P^2`.
    mean: Vec<f64>,
    mean_square: Vec<f64>,
    /// The noise power estimate of the frame before, `sigma^2`.
    noise_power: Vec<f64>,
    /// The bias factor `B_min` of each bin, for the frame in hand.
    bias: Vec<f64>,
    /// The minimum of `P` over the frames of the current sub-window.
    running_minimum: Vec<f64>,
    /// The minima of the last `U - 1` sub-windows, one row of bins each, a ring.
    sub_minima: Vec<f64>,
    /// The ring's next row to overwrite, and the frames of the current sub-window so far.
    next_row: usize,
    frames_in_sub_window: usize,
    /// `alpha_c` of the frame before.
    correction: f64,
    started: bool,
    profile: NoiseProfile<F>,
}

impl<F: Real> MinimumStatistics<F> {
    /// A tracker of frames of `bins` bins over `window`. It allocates.
    #[must_use]
    pub fn new(bins: ColumnCount<Bin>, window: SearchWindow) -> Self {
        let n = bins.get();
        Self {
            window,
            power: vec![0.0; n],
            smoothed: vec![0.0; n],
            mean: vec![0.0; n],
            mean_square: vec![0.0; n],
            noise_power: vec![0.0; n],
            bias: vec![1.0; n],
            running_minimum: vec![f64::INFINITY; n],
            sub_minima: vec![f64::INFINITY; (window.sub_windows - 1) * n],
            next_row: 0,
            frames_in_sub_window: 0,
            correction: 1.0,
            started: false,
            profile: NoiseProfile::silent(bins),
        }
    }

    /// The search window.
    #[must_use]
    pub const fn window(&self) -> SearchWindow {
        self.window
    }

    /// Forgets the frames: the profile is silent and the next frame starts the tracker.
    fn clear(&mut self) {
        self.started = false;
        self.next_row = 0;
        self.frames_in_sub_window = 0;
        self.correction = 1.0;
        self.sub_minima.fill(f64::INFINITY);
        self.running_minimum.fill(f64::INFINITY);
        self.profile.magnitudes_mut().fill(F::ZERO);
    }

    /// The first frame: its power is every estimate.
    fn start(&mut self) {
        for (k, &p) in self.power.iter().enumerate() {
            self.smoothed[k] = p;
            self.mean[k] = p;
            self.mean_square[k] = p * p;
            self.noise_power[k] = p;
            self.running_minimum[k] = p;
        }
        self.frames_in_sub_window = 1;
        self.started = true;
    }

    /// A frame after the first, by the steps of the type's docs.
    fn track(&mut self) {
        let (bins, power) = (self.power.len(), &self.power);
        // The correction factor: the smoothed power of the frame before against this frame's.
        let smoothed_sum: f64 = self.smoothed.iter().sum();
        let power_sum: f64 = power.iter().sum();
        let raw = if power_sum > 0.0 {
            let departure = smoothed_sum / power_sum - 1.0;
            1.0 / (1.0 + departure * departure)
        } else if smoothed_sum > 0.0 {
            0.0
        } else {
            1.0
        };
        self.correction = CORRECTION_MEMORY * self.correction
            + (1.0 - CORRECTION_MEMORY) * raw.max(CORRECTION_FLOOR);

        let mut inverse_sum = 0.0;
        for k in 0..bins {
            let noise = self.noise_power[k];
            let optimal = if noise > 0.0 {
                let departure = self.smoothed[k] / noise - 1.0;
                1.0 / (1.0 + departure * departure)
            } else if self.smoothed[k] > 0.0 {
                0.0
            } else {
                1.0
            };
            let alpha = (ALPHA_MAX * self.correction * optimal).clamp(ALPHA_MIN, ALPHA_MAX);
            let smoothed = alpha * self.smoothed[k] + (1.0 - alpha) * power[k];
            self.smoothed[k] = smoothed;

            let beta = (alpha * alpha).min(BETA_MAX);
            self.mean[k] = beta * self.mean[k] + (1.0 - beta) * smoothed;
            self.mean_square[k] = beta * self.mean_square[k] + (1.0 - beta) * smoothed * smoothed;
            let variance = (self.mean_square[k] - self.mean[k] * self.mean[k]).max(0.0);
            let inverse_degrees = if noise > 0.0 {
                (variance / (2.0 * noise * noise)).clamp(INVERSE_DEGREES_MIN, INVERSE_DEGREES_MAX)
            } else {
                INVERSE_DEGREES_MIN
            };
            inverse_sum += inverse_degrees;
            self.bias[k] = minimum_bias(self.window, inverse_degrees);
            if smoothed < self.running_minimum[k] {
                self.running_minimum[k] = smoothed;
            }
        }
        self.frames_in_sub_window += 1;
        if self.frames_in_sub_window == self.window.sub_window_frames {
            let row = &mut self.sub_minima[self.next_row * bins..][..bins];
            row.copy_from_slice(&self.running_minimum);
            self.next_row = (self.next_row + 1) % (self.window.sub_windows - 1);
            self.running_minimum.fill(f64::INFINITY);
            self.frames_in_sub_window = 0;
        }

        let overall = 1.0 + BIAS_GAIN * libm::sqrt(inverse_sum / bins as f64);
        for k in 0..bins {
            let mut minimum = self.running_minimum[k];
            for row in self.sub_minima.chunks_exact(bins) {
                minimum = minimum.min(row[k]);
            }
            self.noise_power[k] = self.bias[k] * overall * minimum;
        }
    }
}

impl<F: Real> NoiseSource<F> for MinimumStatistics<F> {
    fn bins(&self) -> ColumnCount<Bin> {
        self.profile.bins()
    }

    fn observe(&mut self, noisy: Spectrum<'_, F, Bin>) -> Result<(), MaskError> {
        let bins = self.smoothed.len();
        if noisy.len().get() != bins {
            return Err(GridError::Width {
                axis: "bin",
                expected: bins,
                found: noisy.len().get(),
            }
            .into());
        }
        let squared = |m: F| {
            let m: f64 = m.into();
            m * m
        };
        if let Some(bin) = noisy
            .iter()
            .position(|&m| !is_magnitude(m) || !squared(m).is_finite())
        {
            self.clear();
            return Err(MaskError::NotAMagnitude { frame: 0, bin });
        }
        for (p, &m) in self.power.iter_mut().zip(noisy.iter()) {
            *p = squared(m);
        }
        if self.started {
            self.track();
        } else {
            self.start();
        }
        for (m, &power) in self
            .profile
            .magnitudes_mut()
            .iter_mut()
            .zip(&self.noise_power)
        {
            *m = F::from_design(libm::sqrt(power));
        }
        Ok(())
    }

    fn profile(&self) -> &NoiseProfile<F> {
        &self.profile
    }

    fn reset(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
mod tests;
