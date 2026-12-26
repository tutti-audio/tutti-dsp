use alloc::vec::Vec;
use core::num::NonZeroUsize;

use tutti_dsp_window::Window;
use tutti_spectrum::{Band, Bin, ColumnCount, Complex, GridError, Spectrum, SpectrumMut};
use tutti_units::{Hz, Normalized, PositiveHz, Real};

/// The slack in `Q rate / f_k` before its ceiling, so an atom that is exactly the frame's length
/// is not made one sample too long by rounding.
const LENGTH_SLACK: f64 = 1e-9;

/// The reason a [`Cqt`] cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum CqtError {
    /// The transform has no bins.
    #[error("a constant-Q transform needs at least one bin")]
    NoBands,
    /// A spectrum of fewer than two bins is no frame.
    #[error("a spectrum of {0} bins has no frame behind it")]
    TooFewSpectrumBins(usize),
    /// The frame is too short for the lowest frequency.
    #[error("lowest frequency {lowest} is under {usable}, the lowest the frame is long enough for")]
    LowestBinTooLow {
        /// The lowest frequency asked for.
        lowest: Hz,
        /// The lowest the frame allows, [`CqtConfig::lowest_usable`].
        usable: Hz,
    },
    /// A bin reaches above Nyquist, half the sample rate.
    #[error("bin {band} reaches {upper}, above Nyquist {nyquist}")]
    AboveNyquist {
        /// The first such bin.
        band: usize,
        /// Its top edge, `f_k 2^(1/B)`.
        upper: Hz,
        /// The frequency of the spectrum's last bin.
        nyquist: Hz,
    },
}

/// What a [`Cqt`] is made from: its own bins and the spectrum it reads.
///
/// # Examples
///
/// Seven octaves from 55 Hz, a bin for every semitone:
///
/// ```
/// use std::num::NonZeroUsize;
/// use tutti_dsp_analysis::CqtConfig;
/// use tutti_spectrum::{Band, Bin, ColumnCount};
/// use tutti_units::PositiveHz;
///
/// let config = CqtConfig::new(
///     ColumnCount::<Band>::new(84),
///     NonZeroUsize::new(12).unwrap(),
///     PositiveHz::new(55.0).unwrap(),
///     // Frames of 8192 samples at 44.1 kHz.
///     ColumnCount::<Bin>::new(4097),
///     PositiveHz::new(44_100.0 / 8192.0).unwrap(),
/// );
/// // These frames are too short for anything under about 91 Hz.
/// assert!((config.lowest_usable().get() - 90.6).abs() < 0.1);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CqtConfig {
    /// How many bins the transform has.
    pub bands: ColumnCount<Band>,
    /// The bins in each octave. 12 gives one for each semitone.
    pub bins_per_octave: NonZeroUsize,
    /// The centre frequency of the first bin.
    pub lowest: PositiveHz,
    /// The bins of the spectrum read: `frame / 2 + 1` for a real FFT of `frame` samples.
    pub bins: ColumnCount<Bin>,
    /// The spacing of the spectrum's bins, `sample_rate / frame`.
    pub bin_width: PositiveHz,
    /// How small a part of an atom's spectrum, against its peak, is left out.
    ///
    /// A smaller value is more exact and slower. The default is `1e-4` (-80 dB).
    pub threshold: Normalized,
}

impl CqtConfig {
    /// Creates a config with the default [`threshold`](Self::threshold).
    ///
    /// See [`CqtConfig`](Self#examples) for an example.
    #[must_use]
    pub fn new(
        bands: ColumnCount<Band>,
        bins_per_octave: NonZeroUsize,
        lowest: PositiveHz,
        bins: ColumnCount<Bin>,
        bin_width: PositiveHz,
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

    /// Returns `Q = 1 / (2^(1/B) - 1)`: each bin's frequency over its width, the same for every
    /// bin.
    ///
    /// # Examples
    ///
    /// About 17 at 12 bins an octave. The lowest usable frequency is `Q` spectrum bins:
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use tutti_dsp_analysis::CqtConfig;
    /// use tutti_spectrum::{Band, Bin, ColumnCount};
    /// use tutti_units::PositiveHz;
    ///
    /// let config = CqtConfig::new(
    ///     ColumnCount::<Band>::new(12),
    ///     NonZeroUsize::new(12).unwrap(),
    ///     PositiveHz::new(200.0).unwrap(),
    ///     ColumnCount::<Bin>::new(513),
    ///     PositiveHz::new(10.0).unwrap(),
    /// );
    /// assert!((config.quality() - 16.8).abs() < 0.1);
    /// assert!((config.lowest_usable().get() - 168.2).abs() < 0.1);
    /// ```
    #[must_use]
    pub fn quality(&self) -> f64 {
        quality(self.bins_per_octave)
    }

    /// Returns the lowest frequency these frames are long enough for: `quality() * bin_width`.
    ///
    /// See [`quality`](Self::quality) for an example.
    #[must_use]
    pub fn lowest_usable(&self) -> Hz {
        Hz::new(self.quality() * self.bin_width.get())
    }
}

fn quality(bins_per_octave: NonZeroUsize) -> f64 {
    1.0 / Real::exp_m1(core::f64::consts::LN_2 / bins_per_octave.get() as f64)
}

/// A spectrum whose bins are spaced like notes: the *constant-Q transform*.
///
/// An ordinary spectrum has bins the same number of hertz apart, so low notes are crowded and high
/// ones spread out. This has the same number of bins in every octave, and each is as narrow, for
/// its pitch, as the others.
///
/// Building it allocates; [`process`](Self::process) does not. It reads the spectrum of a frame of
/// `2 (bins - 1)` samples, from 0 Hz to Nyquist, taken **without a window**.
///
/// # Examples
///
/// A tone at a bin's centre lands in that bin. Under a Hann window it reads a quarter of its
/// amplitude:
///
/// ```
/// use std::num::NonZeroUsize;
/// use tutti_dsp_analysis::{Cqt, CqtConfig};
/// use tutti_dsp_window::CosineWindow;
/// use tutti_spectrum::{Band, Bin, ColumnCount, Complex, Spectrum, SpectrumMut};
/// use tutti_units::PositiveHz;
///
/// let (rate, frame) = (8000.0f64, 1024usize);
/// let config = CqtConfig::new(
///     ColumnCount::<Band>::new(24),
///     NonZeroUsize::new(12).unwrap(),
///     PositiveHz::new(200.0).unwrap(),
///     ColumnCount::<Bin>::new(frame / 2 + 1),
///     PositiveHz::new(rate / frame as f64).unwrap(),
/// );
/// let cqt = Cqt::new(config, &CosineWindow::HANN).unwrap();
///
/// // The spectrum of a sine at the centre of bin 12 (400 Hz), by the direct sum.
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
///
/// # The lowest frequency
///
/// Each bin looks at a stretch of audio long enough to hold the same number of waves, so low bins
/// need long stretches. That stretch cannot be longer than the frame.
///
/// So the lowest usable frequency is `Q` spectrum bins (see [`CqtConfig::lowest_usable`]). With
/// frames of 16,384 samples at 44.1 kHz it is 45 Hz at 12 bins an octave, and 92 Hz at 24.
///
/// # What the numbers mean
///
/// A sine of amplitude `A` at a bin's centre reads `A * mean(w) / 2`, where `mean(w)` is the
/// average of the window (a half for Hann). An octave higher it reads the same, `B` bins up.
///
/// Far from a loud tone, a bin still sees some of it through the window's side lobes (see
/// `tutti-dsp-window`).
///
/// A spectrum with a NaN or an infinity gives zero in every bin.
///
/// # Algorithm
///
/// Bin `k` is centred at `f_k = f_min 2^(k / B)` (Brown, "Calculation of a constant Q spectral
/// transform", *J. Acoust. Soc. Am.* 89(1), 1991). It is the inner product of the signal with an
/// *atom*, `a_k[n] = w[n] e^{j 2 pi f_k n / rate} / N_k`, a window of `N_k = ceil(Q rate / f_k)`
/// samples.
///
/// Brown and Puckette (*J. Acoust. Soc. Am.* 92(5), 1992) compute that product from the spectrum:
/// by Parseval's relation `sum_n x[n] conj(a_k[n]) = (1/N) sum_m X[m] conj(A_k[m])`. `A_k` is large
/// only near `f_k`, so [`new`](Self::new) keeps those terms, and a frame costs one multiplication
/// for each.
///
/// The atoms are centred in the frame, so a bin's phase is that of the signal at the centre sample.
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
    /// Builds the transform of `config`, with atoms shaped by `window`.
    ///
    /// See [`Cqt`](Self#examples) for an example.
    ///
    /// # Errors
    ///
    /// - [`CqtError::NoBands`] or [`CqtError::TooFewSpectrumBins`] for a config with nothing in it.
    /// - [`CqtError::LowestBinTooLow`] if the lowest frequency is too low for the frame.
    /// - [`CqtError::AboveNyquist`] if a bin reaches past Nyquist.
    pub fn new(config: CqtConfig, window: &impl Window) -> Result<Self, CqtError> {
        let bands = config.bands.get();
        let octave = config.bins_per_octave.get();
        let width = config.bin_width.get();
        if bands == 0 {
            return Err(CqtError::NoBands);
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
                    lowest: config.lowest.hz(),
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

    /// Returns the config the transform was built from.
    #[must_use]
    pub fn config(&self) -> &CqtConfig {
        &self.config
    }

    /// Returns the number of bins written.
    #[must_use]
    pub fn bands(&self) -> ColumnCount<Band> {
        self.config.bands
    }

    /// Returns the number of bins of the spectrum read.
    #[must_use]
    pub fn bins(&self) -> ColumnCount<Bin> {
        self.config.bins
    }

    /// Returns the centre frequency of a bin, or `None` past the last.
    ///
    /// See [`Cqt`](Self#examples) for an example.
    #[must_use]
    pub fn centre(&self, band: usize) -> Option<Hz> {
        (band < self.lengths.len()).then(|| {
            Hz::new(
                self.config.lowest.get()
                    * Real::exp2(band as f64 / self.config.bins_per_octave.get() as f64),
            )
        })
    }

    /// Returns how many samples a bin looks at, `ceil(Q rate / f_k)`, or `None` past the last.
    ///
    /// # Examples
    ///
    /// A bin an octave up looks at half as long a stretch:
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use tutti_dsp_analysis::{Cqt, CqtConfig};
    /// use tutti_dsp_window::CosineWindow;
    /// use tutti_spectrum::{Band, Bin, ColumnCount};
    /// use tutti_units::PositiveHz;
    ///
    /// let config = CqtConfig::new(
    ///     ColumnCount::<Band>::new(24),
    ///     NonZeroUsize::new(12).unwrap(),
    ///     PositiveHz::new(200.0).unwrap(),
    ///     ColumnCount::<Bin>::new(513),
    ///     PositiveHz::new(7.8125).unwrap(),
    /// );
    /// let cqt = Cqt::new(config, &CosineWindow::HANN)?;
    /// let (low, high) = (cqt.atom_length(0).unwrap(), cqt.atom_length(12).unwrap());
    /// assert!(low.abs_diff(2 * high) <= 1);
    /// # Ok::<(), tutti_dsp_analysis::CqtError>(())
    /// ```
    #[must_use]
    pub fn atom_length(&self, band: usize) -> Option<usize> {
        self.lengths.get(band).copied()
    }

    /// Returns the number of terms [`process`](Self::process) sums, a measure of its cost.
    #[must_use]
    pub fn nonzeros(&self) -> usize {
        self.weights.len()
    }

    /// Writes one complex value for each bin, from the spectrum of a frame taken without a window.
    ///
    /// A spectrum with a value that is not finite gives zero in every bin. This does not allocate.
    /// See [`Cqt`](Self#examples) for an example.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::Width`] if `spectrum` is not [`bins`](Self::bins) wide or `out` not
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
        .map(|i| window.value_at(i as f64 / length as f64) / length as f64)
        .collect();
    // The response at the atom's own frequency is the largest the window gives.
    let peak: f64 = samples.iter().sum::<f64>().abs();
    let first = (frame - length) / 2;
    let last_bin = bins - 1;

    // The atom's spectrum at bin `m`: the window times a phasor that turns by `TAU * (m -
    // position) / frame` a sample, from the atom's first sample in the frame.
    let kernel_value = |m: usize| -> Complex<f64> {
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
                let value = kernel_value(m as usize);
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
