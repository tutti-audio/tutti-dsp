//! A noise tracker by minimum statistics (Martin, 2001).
//!
//! R. Martin, "Noise power spectral density estimation based on optimal smoothing and minimum
//! statistics", IEEE Trans. Speech and Audio Processing 9(5), 504-512, July 2001. Equation, table
//! and figure numbers below are that paper's.

use alloc::vec;
use alloc::vec::Vec;

use tutti_spectrum::{Bin, ColumnCount, FrameCount, GridError, Spectrum};
use tutti_units::{Real, Seconds};

use super::{NoiseProfile, NoiseSource};
use crate::hpss::{MaskError, is_magnitude};

/// `alpha_max`, "e.g., alpha_max = 0.96" (Sec. III-B, after eq. 7).
const ALPHA_MAX: f64 = 0.96;
/// The ceiling of `alpha_min` (eq. 12).
const ALPHA_MIN_CEILING: f64 = 0.3;
/// The time `alpha_min` lets a speech peak decay in: "about 64 ms" (Sec. III-B, before eq. 12).
const DECAY_SECONDS: f64 = 0.064;
/// The weight of the previous frame in the correction factor's smoothing (eq. 10).
const CORRECTION_MEMORY: f64 = 0.7;
/// The least value of the correction factor's raw reading (eq. 10).
const CORRECTION_FLOOR: f64 = 0.7;
/// The ceiling of `beta = min(alpha^2, .)`: "limiting beta to values less or equal to 0.8"
/// (Sec. V, after eq. 22).
const BETA_MAX: f64 = 0.8;
/// `a_v` of `B_c = 1 + a_v sqrt(mean 1/Q_eq)`: "typically set to a_v = 2.12" (Sec. V).
const BIAS_GAIN: f64 = 2.12;
/// The ceiling of `1/Q_eq`, "limited to a maximum of 0.5 corresponding to Q_eq = 2" (Sec. V,
/// after eq. 23).
const INVERSE_DEGREES_MAX: f64 = 0.5;
/// The floor of `1/Q_eq`. The paper states none: it is this tracker's, which keeps the bias
/// factors finite and at least 1.
const INVERSE_DEGREES_MIN: f64 = 1e-3;

/// The length of the minimum search of [`MinimumStatistics`]: `D = U V` frames, in `U` sub-windows
/// of `V` frames each. The estimate keeps the smallest smoothed power of the last `U` sub-windows
/// and the current one: a rise in the noise is followed with a delay of `D + V` frames (Sec. VI, "Efficient
/// implementation of the minimum search").
/// A longer window rides over the pauses of a speaker longer; a shorter one follows a changing
/// noise sooner.
///
/// The default is Martin's, `U = 8` and `V = 12` (`D = 96`).
///
/// The search is at most [`MAX_FRAMES`](Self::MAX_FRAMES) frames, so the tracker's memory,
/// `U` rows of a frame's bins, is bounded by what the caller asks of it and the product `U V`
/// never overflows.
///
/// With the `serde` feature a window saves as its two counts and is read back through
/// [`new`](Self::new), so a saved window is refused for the same reasons as a built one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(try_from = "SearchWindowForm", into = "SearchWindowForm")
)]
pub struct SearchWindow {
    sub_windows: usize,
    sub_window_frames: usize,
}

/// What [`SearchWindow::new`] refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SearchWindowError {
    /// Fewer than 2 sub-windows: the search needs the current one and a past one.
    #[error("a search window has at least 2 sub-windows, not {0}")]
    TooFewSubWindows(usize),
    /// A sub-window of no frames.
    #[error("a sub-window has at least 1 frame")]
    EmptySubWindow,
    /// A search longer than [`SearchWindow::MAX_FRAMES`], or one whose length does not fit a
    /// count.
    #[error("{sub_windows} sub-windows of {sub_window_frames} frames is past the most a search has, {max} frames", max = SearchWindow::MAX_FRAMES)]
    TooLong {
        /// The sub-windows asked for.
        sub_windows: usize,
        /// The frames of each.
        sub_window_frames: usize,
    },
}

impl SearchWindow {
    /// The longest search, `D = U V`, a window has: 65536 frames, over 5 minutes at a 5 ms hop
    /// and 400 times Martin's longest table entry (`D = 160`).
    pub const MAX_FRAMES: usize = 1 << 16;

    /// `sub_windows` (`U`) of `sub_window_frames` (`V`) frames each.
    ///
    /// # Errors
    ///
    /// [`SearchWindowError`] unless `U` is at least 2, `V` at least 1 and `U V` at most
    /// [`MAX_FRAMES`](Self::MAX_FRAMES).
    pub const fn new(
        sub_windows: usize,
        sub_window_frames: usize,
    ) -> Result<Self, SearchWindowError> {
        if sub_windows < 2 {
            return Err(SearchWindowError::TooFewSubWindows(sub_windows));
        }
        if sub_window_frames == 0 {
            return Err(SearchWindowError::EmptySubWindow);
        }
        match sub_windows.checked_mul(sub_window_frames) {
            Some(frames) if frames <= Self::MAX_FRAMES => Ok(Self {
                sub_windows,
                sub_window_frames,
            }),
            _ => Err(SearchWindowError::TooLong {
                sub_windows,
                sub_window_frames,
            }),
        }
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

    /// The frames of the whole search, `D = U V`, at most [`MAX_FRAMES`](Self::MAX_FRAMES).
    #[must_use]
    pub const fn frames(self) -> FrameCount {
        FrameCount::new(self.sub_windows * self.sub_window_frames)
    }
}

/// The saved form of [`SearchWindow`]: its two counts.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "SearchWindow")]
struct SearchWindowForm {
    sub_windows: usize,
    sub_window_frames: usize,
}

#[cfg(feature = "serde")]
impl From<SearchWindow> for SearchWindowForm {
    fn from(window: SearchWindow) -> Self {
        Self {
            sub_windows: window.sub_windows,
            sub_window_frames: window.sub_window_frames,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<SearchWindowForm> for SearchWindow {
    type Error = SearchWindowError;

    fn try_from(form: SearchWindowForm) -> Result<Self, Self::Error> {
        Self::new(form.sub_windows, form.sub_window_frames)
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

/// The bias of the minimum of `frames` smoothed periodograms, from their `1/Q_eq`: the simplified
/// eq. 17, `1 + 2 (D - 1) / Q~`, with `Q~ = (Q_eq - 2 M(D)) / (1 - M(D))` (eq. 16). At `Q_eq = 2`,
/// the unsmoothed periodogram, `Q~ = 2` and the bias is `D`, the exact mean of the minimum of `D`
/// independent exponentials (Appendix I).
fn minimum_bias(frames: usize, inverse_degrees: f64) -> f64 {
    let frames = frames as f64;
    let m = table_m(frames);
    let degrees = (1.0 / inverse_degrees - 2.0 * m) / (1.0 - m);
    1.0 + 2.0 * (frames - 1.0) / degrees
}

/// `noise_slope_max` of Fig. 5, from the mean `1/Q_eq` of the frame: the search range for a local
/// minimum, 8 (a steady frame) down to 1.2 (a frame whose short-term estimate varies much).
fn noise_slope_max(mean_inverse_degrees: f64) -> f64 {
    if mean_inverse_degrees < 0.03 {
        8.0
    } else if mean_inverse_degrees < 0.05 {
        4.0
    } else if mean_inverse_degrees < 0.06 {
        2.0
    } else {
        1.2
    }
}

/// A noise tracker by minimum statistics: the noise power in each bin follows from the smallest
/// smoothed power the bin shows within a window of frames, with no frame marked as noise.
///
/// R. Martin, "Noise power spectral density estimation based on optimal smoothing and minimum
/// statistics", IEEE Trans. Speech and Audio Processing 9(5), 2001. A bin of speech or music
/// falls to the noise between its sounds, so the minimum of its smoothed power over a window
/// longer than a sound is the noise's, below the noise's mean by a bias the tracker corrects.
/// The tracker is the algorithm of the paper's Fig. 5, per frame and per bin:
///
/// 1. The periodogram `|Y|^2` is smoothed by `P = alpha P + (1 - alpha) |Y|^2` (eq. 4) with the
///    time-varying `alpha = max(alpha_hat, alpha_min)`. `alpha_hat = alpha_max alpha_c / (1 + (P /
///    sigma^2 - 1)^2)` (eqs. 7 and 11) is the optimal smoothing for the noise estimate `sigma^2` of
///    the frame before, with `alpha_max = 0.96`, times the correction `alpha_c` (eqs. 9 and 10),
///    which slows `alpha` when the frame's power, summed over the bins, departs from the smoothed
///    power summed over the bins. `alpha_min = min(0.3, SNR^(-R / (0.064 f_s)))` (eq. 12) limits
///    how fast `P` rises and falls; `R / f_s` is the frame period and the SNR is read from the
///    tracker's own state, the smoothed power summed over the bins over the noise estimate
///    summed over the bins.
/// 2. The variance of `P` is the recursive means of `P` and `P^2` with `beta = min(alpha^2, 0.8)`
///    (eqs. 20 to 22), which gives `1/Q_eq = var(P) / (2 sigma^4)` (eq. 23), limited to 0.5.
/// 3. The bias of a minimum of `D` frames is `B_min = 1 + 2 (D - 1) / Q~` with `Q~ = (Q_eq - 2
///    M(D)) / (1 - M(D))` (eqs. 17 and 16, the simplified form of eq. 15), `M(D)` from Table III
///    (Appendix II) by linear interpolation. `B_min_sub` is the same for the `V` frames of a
///    sub-window. `B_c = 1 + 2.12 sqrt(mean over the bins of 1/Q_eq)` (Sec. V) is the factor for
///    the variance of the bias.
/// 4. Each frame `P B_min B_c` goes to the running minimum of the current sub-window (and `P
///    B_min_sub B_c` to the sub-window's own). Every `V` frames the sub-window's minimum is
///    stored, the overall minimum is the minimum of the last `U` stored ones, and a local minimum
///    of the sub-window (one not reached at its first or last frame) that is above the overall
///    minimum but under `noise_slope_max` times it replaces the stored minima: `noise_slope_max`
///    is 8, 4, 2 or 1.2 as the mean `1/Q_eq` is under 0.03, 0.05, 0.06 or above (Fig. 5).
///    The estimate is the smaller of the overall minimum and the sub-window's.
///
/// A rise in the noise is followed with a delay of `D + V` frames (Sec. VI, the minimum search), sooner where a
/// local minimum is found. The window `D = U V` is the [`SearchWindow`].
///
/// Choices of this tracker, where the paper is silent or one value is needed:
///
/// - `1/Q_eq` is limited below by 0.001 (the paper limits it above only).
/// - `M(D)` past the table's last row, `D = 160`, is that row's value.
/// - The first frame is the estimate itself: the paper does not say how the smoothed state starts.
/// - `B_min` takes `Q_eq` of the frame in hand, which Fig. 5 computes per frame, so the
///   minimum is of bias-corrected values.
/// - The estimate of the frame that starts a sub-window is the one before it, as Fig. 5 has it.
///
/// It reads magnitudes and squares them, so it is on the scale of the frames it is given; the
/// [`profile`](NoiseSource::profile) it writes is the square root of the power estimate, a
/// magnitude. A frame with a bin that is negative, non-finite or whose square overflows is
/// refused and the tracker starts again: its profile is silent until the next frame. It
/// allocates in [`new`](Self::new) and never after.
///
/// A stationary tone in a bin is not noise and raises that bin's estimate toward the tone's
/// power: the minimum of a steady power is that power. The estimate does not exceed the power the
/// bin shows by more than the bias factors.
///
/// ```
/// use tutti_dsp_spectral_mask::{MinimumStatistics, NoiseSource, SearchWindow};
/// use tutti_spectrum::{Bin, ColumnCount, Spectrum};
/// use tutti_units::Seconds;
///
/// let mut tracker = MinimumStatistics::<f64>::new(
///     ColumnCount::<Bin>::new(2),
///     SearchWindow::default(),
///     Seconds::new(0.016),
/// );
/// tracker.observe(Spectrum::new(&[3.0, 0.5])).unwrap();
/// // The first frame is all the tracker knows: its magnitude is the estimate.
/// assert_eq!(tracker.profile().as_spectrum().as_slice(), [3.0, 0.5]);
/// ```
#[derive(Clone, Debug)]
pub struct MinimumStatistics<F> {
    window: SearchWindow,
    /// `R / (0.064 f_s)`, the exponent of eq. 12.
    decay_exponent: f64,
    /// The periodogram `|Y|^2` of the frame in hand.
    power: Vec<f64>,
    /// The smoothed periodogram `P`.
    smoothed: Vec<f64>,
    /// The recursive mean of `P` and of `P^2`.
    mean: Vec<f64>,
    mean_square: Vec<f64>,
    /// The noise power estimate `sigma^2`, of the frame before until this frame's is made.
    noise_power: Vec<f64>,
    /// `B_min` and `B_min_sub` of each bin, for the frame in hand.
    bias: Vec<f64>,
    bias_sub: Vec<f64>,
    /// `actmin` and `actmin_sub`: the minimum over the current sub-window of `P B_min B_c` and of
    /// `P B_min_sub B_c`.
    actmin: Vec<f64>,
    actmin_sub: Vec<f64>,
    /// `P_min_u`, the overall minimum.
    overall: Vec<f64>,
    /// The last `U` stored `actmin` of each bin, one row of bins each, a ring.
    stored: Vec<f64>,
    /// `k_mod`: this frame took the running minimum. `lmin_flag`: the sub-window's minimum is a
    /// local minimum candidate.
    took_minimum: Vec<bool>,
    local_minimum: Vec<bool>,
    next_row: usize,
    /// `subwc`, the frame's place in its sub-window, 1 to `V`.
    sub_window_count: usize,
    /// `alpha_c` of the frame before.
    correction: f64,
    started: bool,
    profile: NoiseProfile<F>,
}

impl<F: Real> MinimumStatistics<F> {
    /// A tracker of frames of `bins` bins over `window`, whose frames are `frame_period` apart
    /// (the hop of the transform, which sets how fast the smoothed power may fall: the `alpha_min` of
    /// eq. 12, Sec. III-B). It allocates.
    #[must_use]
    pub fn new(bins: ColumnCount<Bin>, window: SearchWindow, frame_period: Seconds) -> Self {
        let n = bins.get();
        Self {
            window,
            decay_exponent: frame_period.get() / DECAY_SECONDS,
            power: vec![0.0; n],
            smoothed: vec![0.0; n],
            mean: vec![0.0; n],
            mean_square: vec![0.0; n],
            noise_power: vec![0.0; n],
            bias: vec![1.0; n],
            bias_sub: vec![1.0; n],
            actmin: vec![f64::MAX; n],
            actmin_sub: vec![f64::MAX; n],
            overall: vec![f64::MAX; n],
            stored: vec![f64::MAX; window.sub_windows * n],
            took_minimum: vec![false; n],
            local_minimum: vec![false; n],
            next_row: 0,
            sub_window_count: window.sub_window_frames,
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
        self.sub_window_count = self.window.sub_window_frames;
        self.correction = 1.0;
        self.stored.fill(f64::MAX);
        self.actmin.fill(f64::MAX);
        self.actmin_sub.fill(f64::MAX);
        self.overall.fill(f64::MAX);
        self.local_minimum.fill(false);
        self.profile.magnitudes_mut().fill(F::ZERO);
    }

    /// The first frame: its power is every estimate.
    fn start(&mut self) {
        for (k, &p) in self.power.iter().enumerate() {
            self.smoothed[k] = p;
            self.mean[k] = p;
            self.mean_square[k] = p * p;
            self.noise_power[k] = p;
            self.overall[k] = p;
        }
        self.started = true;
    }

    /// A frame after the first: Fig. 5.
    fn track(&mut self) {
        let (bins, power) = (self.power.len(), &self.power);
        let (depth, sub_frames) = (self.window.frames().get(), self.window.sub_window_frames);
        // The correction factor (eqs. 9 and 10): the smoothed power of the frame before against
        // this frame's, summed over the bins.
        let smoothed_sum: f64 = self.smoothed.iter().sum();
        let noise_sum: f64 = self.noise_power.iter().sum();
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
        // The lower limit of the smoothing parameter (eq. 12), from the SNR of the frame before.
        let snr = if noise_sum > 0.0 {
            smoothed_sum / noise_sum
        } else if smoothed_sum > 0.0 {
            f64::INFINITY
        } else {
            1.0
        };
        let alpha_min = ALPHA_MIN_CEILING.min(Real::powf(snr, -self.decay_exponent));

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
            let alpha = (ALPHA_MAX * self.correction * optimal).clamp(alpha_min, ALPHA_MAX);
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
            self.bias[k] = minimum_bias(depth, inverse_degrees);
            self.bias_sub[k] = minimum_bias(sub_frames, inverse_degrees);
        }
        let mean_inverse = inverse_sum / bins as f64;
        let overall_bias = 1.0 + BIAS_GAIN * Real::sqrt(mean_inverse);

        // The running minima of the sub-window.
        for k in 0..bins {
            self.took_minimum[k] = false;
            let candidate = self.smoothed[k] * self.bias[k] * overall_bias;
            if candidate < self.actmin[k] {
                self.actmin[k] = candidate;
                self.actmin_sub[k] = self.smoothed[k] * self.bias_sub[k] * overall_bias;
                self.took_minimum[k] = true;
            }
        }

        if self.sub_window_count == sub_frames {
            // The sub-window ends: store its minimum, take the overall minimum and look for a
            // local minimum.
            let slope = noise_slope_max(mean_inverse);
            let row = self.next_row * bins;
            for k in 0..bins {
                if self.took_minimum[k] {
                    self.local_minimum[k] = false;
                }
                self.stored[row + k] = self.actmin[k];
            }
            self.next_row = (self.next_row + 1) % self.window.sub_windows;
            for k in 0..bins {
                let mut overall = f64::MAX;
                for stored in self.stored.chunks_exact(bins) {
                    overall = overall.min(stored[k]);
                }
                if self.local_minimum[k]
                    && self.actmin_sub[k] < slope * overall
                    && self.actmin_sub[k] > overall
                {
                    overall = self.actmin_sub[k];
                    for stored in self.stored.chunks_exact_mut(bins) {
                        stored[k] = overall;
                    }
                    self.local_minimum[k] = false;
                }
                self.overall[k] = overall;
                self.actmin[k] = f64::MAX;
                self.actmin_sub[k] = f64::MAX;
            }
            self.sub_window_count = 1;
        } else {
            if self.sub_window_count > 1 {
                for k in 0..bins {
                    if self.took_minimum[k] {
                        self.local_minimum[k] = true;
                    }
                    let estimate = self.actmin_sub[k].min(self.overall[k]);
                    self.noise_power[k] = estimate;
                    self.overall[k] = estimate;
                }
            }
            self.sub_window_count += 1;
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
            *m = F::from_design(Real::sqrt(power));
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
