//! The constant-Q transform by the sparse spectral kernel of Brown and Puckette.
//!
//! # The transform
//!
//! A constant-Q transform has bins on a logarithmic frequency axis, `B` to the octave, centred at
//! `f_k = f_min 2^(k / B)`, each as narrow, in proportion to its frequency, as its neighbours are
//! far: its quality `Q = f_k / (f_{k+1} - f_k) = 1 / (2^(1/B) - 1)` is the same for every bin
//! (Brown, "Calculation of a constant Q spectral transform", *J. Acoust. Soc. Am.* 89(1), 1991).
//! Bin `k` is the inner product of the signal with an atom: a window of
//! `N_k = ceil(Q rate / f_k)` samples times the exponential at `f_k`,
//! `a_k[n] = w[n] e^{j 2 pi f_k n / rate} / N_k`, so a low bin averages over a long span and a
//! high one over a short span, and every atom holds the same number of cycles.
//!
//! # The sparse kernel
//!
//! Brown and Puckette ("An efficient algorithm for the calculation of a constant Q transform",
//! *J. Acoust. Soc. Am.* 92(5), 1992) read the inner product in the frequency domain. By
//! Parseval's relation `sum_n x[n] conj(a_k[n]) = (1/N) sum_m X[m] conj(A_k[m])`, where `X` is the
//! transform of the frame and `A_k` that of the atom; an atom is a short window times a
//! sinusoid, so `A_k` is concentrated on the few bins around `f_k` and the sum over `m` has only
//! those terms. [`Cqt::new`] computes each atom's spectrum once, keeps the bins whose
//! magnitude is above [`threshold`](CqtConfig::threshold) of the peak, and a frame is then the
//! sparse product of its spectrum with that kernel: `O(nonzeros)` per frame, with no further FFT.
//!
//! The atoms are centred in the frame, with their phase referred to the frame's centre sample,
//! so a bin's argument is the phase of the signal's component at that sample. The kernel reads
//! the half spectrum of a real signal, `DC..=Nyquist`, as a real FFT gives it: a frame of
//! `N = 2 (bins - 1)` samples, transformed **without a window** (the atoms carry theirs).
//!
//! # The lowest usable bin
//!
//! An atom cannot be longer than the frame, `N_k <= N`, which holds when
//! `f_k >= Q rate / N = Q * bin_width`: **the lowest usable frequency is `Q` bins of the
//! spectrum**, and [`CqtConfig::lowest_usable`] is that frequency. At 12 bins to the octave
//! `Q` is 16.8, so a frame of 16384 samples at 44.1 kHz (`bin_width` 2.69 Hz) reads from 45 Hz up;
//! at 24 bins to the octave `Q` is 34.1 and the figure is 92 Hz. [`Cqt::new`] refuses a lowest
//! bin below it. The top of the highest bin's band, `f_k 2^(1/B)`, must be at most Nyquist.
//!
//! # Scale
//!
//! A sinusoid of amplitude `A` at a bin's centre reads `A * mean(w) / 2` in magnitude, where
//! `mean(w) = sum(w) / N_k` is the window's coherent gain (a half for Hann): the factor of two is
//! the real signal's other half, at the negative frequency. The same tone an octave up reads the
//! same magnitude `B` bins higher.
//!
//! A bin more than a few atom bandwidths above the others of a loud one is affected by the
//! window's sidelobes, whose figure is the window's (see `tutti-dsp-window`).
//!
//! # Non-finite input
//!
//! A spectrum with a NaN or an infinity reads zero in every bin. The transform has no state, so
//! nothing carries into the next frame.

use alloc::vec::Vec;

use tutti_dsp_window::Window;
use tutti_spectrum::{Band, Bin, ColumnCount, Complex, GridError, Spectrum, SpectrumMut};
use tutti_units::{Hz, Normalized, Real};

/// The slack in `Q rate / f_k` before its ceiling, so an atom that is exactly the frame's length
/// is not made one sample too long by rounding.
const LENGTH_SLACK: f64 = 1e-9;

/// What a [`Cqt`] refuses at construction.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum CqtError {
    /// No bins.
    #[error("a constant-Q transform needs at least one bin")]
    NoBands,
    /// No bins to the octave.
    #[error("a constant-Q transform needs at least one bin to the octave")]
    NoBinsPerOctave,
    /// The lowest frequency is not positive and finite.
    #[error("lowest frequency {0} is not positive and finite")]
    NonPositiveLowest(Hz),
    /// The spectrum's bin width is not positive and finite.
    #[error("bin width {0} is not positive and finite")]
    NonPositiveBinWidth(Hz),
    /// A spectrum of fewer than two bins, which is no frame.
    #[error("a spectrum of {0} bins has no frame behind it")]
    TooFewSpectrumBins(usize),
    /// The lowest bin's atom is longer than the frame.
    #[error("lowest frequency {lowest} is under {usable}, the lowest the frame is long enough for")]
    LowestBinTooLow {
        /// The lowest frequency asked for.
        lowest: Hz,
        /// The lowest usable frequency, [`CqtConfig::lowest_usable`].
        usable: Hz,
    },
    /// The top of a bin's band is above Nyquist.
    #[error("bin {band} reaches {upper}, above Nyquist {nyquist}")]
    AboveNyquist {
        /// The first bin whose upper edge is above Nyquist.
        band: usize,
        /// That edge, `f_k 2^(1/B)`.
        upper: Hz,
        /// The frequency of the spectrum's last bin.
        nyquist: Hz,
    },
}

/// What a [`Cqt`] is made from: its bins on the frequency axis and the spectrum it reads.
///
/// [`CqtConfig::new`] takes a [`threshold`](Self::threshold) of `1e-4` (-80 dB); the field is
/// public and assigned to change it. `Cqt::new(config, &window)` designs the kernel.
///
/// ```
/// use tutti_dsp_analysis::CqtConfig;
/// use tutti_spectrum::{Band, Bin, ColumnCount};
/// use tutti_units::Hz;
///
/// // Seven octaves from 55 Hz at 12 to the octave, over 8192-point frames at 44.1 kHz.
/// let config = CqtConfig::new(
///     ColumnCount::<Band>::new(84),
///     12,
///     Hz::new(55.0),
///     ColumnCount::<Bin>::new(4097),
///     Hz::new(44_100.0 / 8192.0),
/// );
/// // The frame is too short for anything under about 91 Hz.
/// assert!((config.lowest_usable().get() - 90.6).abs() < 0.1);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CqtConfig {
    /// How many bins.
    pub bands: ColumnCount<Band>,
    /// The bins to the octave, `B`.
    pub bins_per_octave: usize,
    /// The centre frequency of the first bin.
    pub lowest: Hz,
    /// The width of the spectrum the transform reads, in bins: `frame / 2 + 1` for a real FFT of
    /// a frame of `frame` samples.
    pub bins: ColumnCount<Bin>,
    /// The spacing of the spectrum's bins (`sample_rate / frame`).
    pub bin_width: Hz,
    /// The magnitude, as a fraction of an atom's peak, under which a bin of its spectrum is left
    /// out of the kernel: smaller is more exact and has more terms.
    pub threshold: Normalized,
}

impl CqtConfig {
    /// `bands` bins at `bins_per_octave` to the octave from `lowest`, over a spectrum of `bins`
    /// bins `bin_width` apart (`sample_rate / frame`).
    #[must_use]
    pub fn new(
        bands: ColumnCount<Band>,
        bins_per_octave: usize,
        lowest: Hz,
        bins: ColumnCount<Bin>,
        bin_width: Hz,
    ) -> Self {
        Self {
            bands,
            bins_per_octave,
            lowest,
            bins,
            bin_width,
            threshold: const { Normalized::new(1e-4).unwrap() },
        }
    }

    /// The quality `Q = 1 / (2^(1/B) - 1)`, the centre frequency of a bin over its spacing, the
    /// same for every bin. Zero for `bins_per_octave` of 0.
    #[must_use]
    pub fn quality(&self) -> f64 {
        quality(self.bins_per_octave)
    }

    /// The lowest frequency a bin can have for the frame to hold its atom: `Q` bins of the
    /// spectrum, `quality() * bin_width`.
    #[must_use]
    pub fn lowest_usable(&self) -> Hz {
        Hz::new(self.quality() * self.bin_width.get())
    }
}

fn quality(bins_per_octave: usize) -> f64 {
    1.0 / Real::exp_m1(core::f64::consts::LN_2 / bins_per_octave as f64)
}

/// The constant-Q transform of the spectrum of a frame, by the sparse kernel of Brown and Puckette
/// (1992).
///
/// The kernel is built in [`new`](Self::new), which allocates; [`process`](Self::process) is a
/// sparse product that allocates nothing. See the module text above for the transform, the
/// scale and [the lowest usable bin](CqtConfig::lowest_usable).
///
/// # Examples
///
/// A tone at a bin's centre lands in that bin, at `A * mean(w) / 2`, a quarter of the amplitude
/// under a Hann window:
///
/// ```
/// use tutti_dsp_analysis::{Cqt, CqtConfig};
/// use tutti_dsp_window::CosineWindow;
/// use tutti_spectrum::{Band, Bin, ColumnCount, Complex, Spectrum, SpectrumMut};
/// use tutti_units::Hz;
///
/// let (rate, frame) = (8000.0f64, 1024usize);
/// let config = CqtConfig::new(
///     ColumnCount::<Band>::new(24),
///     12,
///     Hz::new(200.0),
///     ColumnCount::<Bin>::new(frame / 2 + 1),
///     Hz::new(rate / frame as f64),
/// );
/// let cqt = Cqt::new(config, &CosineWindow::HANN).unwrap();
///
/// // The spectrum of a unit sine at the centre of bin 12 (400 Hz), by the direct sum.
/// let f = cqt.centre(12).unwrap().get();
/// let spectrum: Vec<Complex<f64>> = (0..=frame / 2)
///     .map(|m| {
///         (0..frame).fold(Complex::new(0.0, 0.0), |acc, n| {
///             let x = (std::f64::consts::TAU * f * n as f64 / rate).sin();
///             let w = -std::f64::consts::TAU * (m * n) as f64 / frame as f64;
///             acc + Complex::new(x * w.cos(), x * w.sin())
///         })
///     })
///     .collect();
///
/// let mut out = vec![Complex::new(0.0, 0.0); 24];
/// cqt.process(Spectrum::new(&spectrum), SpectrumMut::new(&mut out)).unwrap();
/// let peak = (0..24).max_by(|&i, &j| out[i].norm_sqr().total_cmp(&out[j].norm_sqr())).unwrap();
/// assert_eq!(peak, 12);
/// assert!((out[12].norm() - 0.25).abs() < 1e-3);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Cqt {
    config: CqtConfig,
    /// The atom length of each bin, in samples.
    lengths: Vec<usize>,
    /// The spectrum bin of the first weight of each bin.
    starts: Vec<usize>,
    /// Where each bin's weights begin in `weights`; one more than the bins.
    offsets: Vec<usize>,
    /// The kernel: `conj(A_k[m]) / N` over each bin's run of spectrum bins.
    weights: Vec<Complex<f64>>,
}

impl Cqt {
    /// Builds the kernel of `config` from atoms shaped by `window`.
    ///
    /// # Errors
    ///
    /// [`CqtError::NoBands`], [`CqtError::NoBinsPerOctave`], [`CqtError::NonPositiveLowest`],
    /// [`CqtError::NonPositiveBinWidth`] and [`CqtError::TooFewSpectrumBins`] for a config that
    /// names nothing; [`CqtError::LowestBinTooLow`] when the first atom is longer than the frame
    /// and [`CqtError::AboveNyquist`] when a bin's band reaches past Nyquist.
    pub fn new(config: CqtConfig, window: &impl Window) -> Result<Self, CqtError> {
        let bands = config.bands.get();
        let octave = config.bins_per_octave;
        let (lowest, width) = (config.lowest.get(), config.bin_width.get());
        if bands == 0 {
            return Err(CqtError::NoBands);
        }
        if octave == 0 {
            return Err(CqtError::NoBinsPerOctave);
        }
        if !(lowest.is_finite() && lowest > 0.0) {
            return Err(CqtError::NonPositiveLowest(config.lowest));
        }
        if !(width.is_finite() && width > 0.0) {
            return Err(CqtError::NonPositiveBinWidth(config.bin_width));
        }
        let bins = config.bins.get();
        if bins < 2 {
            return Err(CqtError::TooFewSpectrumBins(bins));
        }
        let frame = 2 * (bins - 1);
        let rate = width * frame as f64;
        let nyquist = width * (bins - 1) as f64;
        let q = config.quality();
        let threshold = config.threshold.get();

        let mut cqt = Self {
            config,
            lengths: Vec::with_capacity(bands),
            starts: Vec::with_capacity(bands),
            offsets: Vec::with_capacity(bands + 1),
            weights: Vec::new(),
        };
        cqt.offsets.push(0);
        for band in 0..bands {
            let centre = config.lowest.get() * Real::exp2(band as f64 / octave as f64);
            let upper = centre * Real::exp2(1.0 / octave as f64);
            if upper > nyquist {
                return Err(CqtError::AboveNyquist {
                    band,
                    upper: Hz::new(upper),
                    nyquist: Hz::new(nyquist),
                });
            }
            let length = Real::ceil(q * rate / centre - LENGTH_SLACK).max(1.0) as usize;
            if length > frame {
                return Err(CqtError::LowestBinTooLow {
                    lowest: config.lowest,
                    usable: config.lowest_usable(),
                });
            }
            let (start, run) = atom_kernel(window, length, frame, centre / width, bins, threshold);
            cqt.lengths.push(length);
            cqt.starts.push(start);
            cqt.weights.extend(run);
            cqt.offsets.push(cqt.weights.len());
        }
        Ok(cqt)
    }

    /// The config the kernel was built from.
    #[must_use]
    pub fn config(&self) -> &CqtConfig {
        &self.config
    }

    /// The number of bins written.
    #[must_use]
    pub fn bands(&self) -> ColumnCount<Band> {
        self.config.bands
    }

    /// The width of the spectrum read.
    #[must_use]
    pub fn bins(&self) -> ColumnCount<Bin> {
        self.config.bins
    }

    /// The centre frequency of `band`, `lowest * 2^(band / B)`; `None` past the last bin.
    #[must_use]
    pub fn centre(&self, band: usize) -> Option<Hz> {
        (band < self.lengths.len()).then(|| {
            Hz::new(
                self.config.lowest.get()
                    * Real::exp2(band as f64 / self.config.bins_per_octave as f64),
            )
        })
    }

    /// The length in samples of the atom of `band`, `ceil(Q rate / f_k)`; `None` past the last
    /// bin. The first is at most the frame.
    #[must_use]
    pub fn atom_length(&self, band: usize) -> Option<usize> {
        self.lengths.get(band).copied()
    }

    /// The terms of the kernel, the sum over bins of the spectrum bins each reads.
    #[must_use]
    pub fn nonzeros(&self) -> usize {
        self.weights.len()
    }

    /// Writes the constant-Q coefficients of `spectrum`, the half spectrum of an unwindowed frame,
    /// into `out`, one complex value per bin. Allocates nothing; the sums are in `f64`.
    ///
    /// A spectrum with a non-finite value reads zero in every bin.
    ///
    /// # Errors
    ///
    /// [`GridError::Width`] when `spectrum` is not [`bins`](Self::bins) wide or `out` is not
    /// [`bands`](Self::bands) wide.
    pub fn process<F: Real>(
        &self,
        spectrum: Spectrum<'_, Complex<F>, Bin>,
        mut out: SpectrumMut<'_, Complex<F>, Band>,
    ) -> Result<(), GridError> {
        if spectrum.len() != self.config.bins {
            return Err(GridError::Width {
                axis: "bin",
                expected: self.config.bins.get(),
                found: spectrum.len().get(),
            });
        }
        if out.len() != self.config.bands {
            return Err(GridError::Width {
                axis: "band",
                expected: self.config.bands.get(),
                found: out.len().get(),
            });
        }
        let silent = Complex::new(F::ZERO, F::ZERO);
        if !spectrum
            .iter()
            .all(|c| c.re.is_finite() && c.im.is_finite())
        {
            out.fill(silent);
            return Ok(());
        }
        let bins = spectrum.as_slice();
        for (band, value) in out.iter_mut().enumerate() {
            let run = &self.weights[self.offsets[band]..self.offsets[band + 1]];
            let at = &bins[self.starts[band]..][..run.len()];
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (w, x) in run.iter().zip(at) {
                let (xr, xi): (f64, f64) = (x.re.into(), x.im.into());
                re += w.re * xr - w.im * xi;
                im += w.re * xi + w.im * xr;
            }
            *value = Complex::new(F::from_design(re), F::from_design(im));
        }
        Ok(())
    }
}

/// The kernel of one atom: the bin of its first retained weight and the weights
/// `conj(A[m]) / frame` of the run of spectrum bins around `position` (the atom's frequency in
/// bins) whose magnitude is at least `threshold` of the window's peak response.
///
/// The atom is `window(i / length) e^{j 2 pi position (n - frame / 2) / frame} / length` over
/// `n = start + i`, centred in the frame.
fn atom_kernel(
    window: &impl Window,
    length: usize,
    frame: usize,
    position: f64,
    bins: usize,
    threshold: f64,
) -> (usize, Vec<Complex<f64>>) {
    use core::f64::consts::{PI, TAU};

    let samples: Vec<f64> = (0..length)
        .map(|i| window.at(i as f64 / length as f64) / length as f64)
        .collect();
    // The response at the atom's own frequency is the largest the window gives.
    let peak: f64 = samples.iter().sum::<f64>().abs();
    let first = (frame - length) / 2;
    let last_bin = bins - 1;

    // The atom's spectrum at bin `m`: the window times a phasor that turns by `TAU * (m -
    // position) / frame` a sample, from the atom's first sample in the frame.
    let at = |m: usize| -> Complex<f64> {
        let turn = -TAU * (m as f64 - position) / frame as f64;
        let (sin, cos) = (Real::sin(turn), Real::cos(turn));
        let (mut re, mut im) = (
            Real::cos(turn * first as f64),
            Real::sin(turn * first as f64),
        );
        let (mut sum_re, mut sum_im) = (0.0, 0.0);
        for &w in &samples {
            sum_re += w * re;
            sum_im += w * im;
            (re, im) = (re * cos - im * sin, re * sin + im * cos);
        }
        // The factor that refers the atom's phase to the frame's centre sample.
        let (c, s) = (Real::cos(-PI * position), Real::sin(-PI * position));
        Complex::new(sum_re * c - sum_im * s, sum_re * s + sum_im * c)
    };

    // One block is a period of the window's sidelobes, `frame / length` bins; each side extends
    // by blocks until a whole one is under the threshold or the spectrum ends.
    let block = frame.div_ceil(length);
    let centre = (Real::round(position) as usize).min(last_bin);
    let scan = |start: isize, step: isize| -> Vec<Complex<f64>> {
        let mut run = Vec::new();
        let mut m = start;
        loop {
            let mut loudest = 0.0f64;
            let mut taken = 0;
            while taken < block && (0..=last_bin as isize).contains(&m) {
                let value = at(m as usize);
                loudest = loudest.max(value.norm_sqr().sqrt());
                run.push(value);
                m += step;
                taken += 1;
            }
            if taken < block || loudest < threshold * peak {
                return run;
            }
        }
    };
    let mut below = scan(centre as isize - 1, -1);
    let above = scan(centre as isize, 1);
    let mut first_bin = centre - below.len();
    below.reverse();
    below.extend(above);
    let mut run = below;

    let floor = threshold * peak;
    let quiet = |v: &Complex<f64>| v.norm_sqr().sqrt() < floor;
    let trailing = run.iter().rev().take_while(|v| quiet(v)).count();
    run.truncate(run.len() - trailing);
    let leading = run.iter().take_while(|v| quiet(v)).count();
    run.drain(..leading);
    first_bin += leading;

    let scale = 1.0 / frame as f64;
    for v in &mut run {
        *v = v.conj() * scale;
    }
    (first_bin, run)
}

#[cfg(test)]
mod tests;
