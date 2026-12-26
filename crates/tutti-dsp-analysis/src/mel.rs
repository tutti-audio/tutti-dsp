use alloc::vec::Vec;

use tutti_spectrum::{Band, Bin, ColumnCount, ColumnIndex, GridError, Spectrum, SpectrumMut};
use tutti_units::{Hz, Real};

/// Which formula turns a frequency into *mels*, a scale on which equal steps sound equally far
/// apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum MelScale {
    /// `2595 log10(1 + f / 700)`, as the HTK toolkit has it.
    #[default]
    Htk,
    /// The scale of Slaney's *Auditory Toolbox*: `f / (200/3)` below 1 kHz, which is 15 mel there,
    /// and above it `15 + ln(f / 1000) / (ln(6.4) / 27)`.
    Slaney,
}

/// Slaney's linear region's slope in Hz per mel, `200 / 3`.
const SLANEY_HZ_PER_MEL: f64 = 200.0 / 3.0;
/// Where Slaney's scale turns logarithmic.
const SLANEY_KNEE: f64 = 1000.0;
/// Slaney's logarithmic step, `ln(6.4) / 27` nepers per mel.
const SLANEY_LOG_STEP: f64 = 0.068_751_777_420_949_12;

impl MelScale {
    /// Returns the mel value of a frequency, which is 0 at 0 Hz.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_analysis::MelScale;
    /// use tutti_units::Hz;
    ///
    /// assert!((MelScale::Slaney.mel(Hz::new(1000.0)) - 15.0).abs() < 1e-12);
    /// ```
    #[must_use]
    pub fn mel(self, frequency: Hz) -> f64 {
        let f = frequency.get();
        match self {
            Self::Htk => 2595.0 * Real::log10(1.0 + f / 700.0),
            Self::Slaney if f < SLANEY_KNEE => f / SLANEY_HZ_PER_MEL,
            Self::Slaney => {
                SLANEY_KNEE / SLANEY_HZ_PER_MEL + Real::ln(f / SLANEY_KNEE) / SLANEY_LOG_STEP
            }
        }
    }

    /// Returns the frequency of a mel value, the inverse of [`mel`](Self::mel).
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_analysis::MelScale;
    /// use tutti_units::Hz;
    ///
    /// let f = MelScale::Htk.frequency(MelScale::Htk.mel(Hz::new(440.0)));
    /// assert!((f.get() - 440.0).abs() < 1e-9);
    /// ```
    #[must_use]
    pub fn frequency(self, mel: f64) -> Hz {
        Hz::new(match self {
            Self::Htk => 700.0 * (Real::powf(10.0, mel / 2595.0) - 1.0),
            Self::Slaney if mel < SLANEY_KNEE / SLANEY_HZ_PER_MEL => mel * SLANEY_HZ_PER_MEL,
            Self::Slaney => {
                SLANEY_KNEE * Real::exp(SLANEY_LOG_STEP * (mel - SLANEY_KNEE / SLANEY_HZ_PER_MEL))
            }
        })
    }
}

/// How tall each filter of a [`MelFilterbank`] is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum MelNorm {
    /// Each filter has height 1 at its centre, as in HTK.
    #[default]
    Peak,
    /// Each filter has an area of 1 over frequency, as Slaney's: it is `2 / (upper - lower)` high.
    Area,
    /// Each filter's weights add to 1, so a flat spectrum reads its own level in every band.
    Sum,
}

/// The reason a [`MelFilterbank`] cannot be built.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MelError {
    /// The bank has no bands.
    #[error("a mel filterbank needs at least one band")]
    NoBands,
    /// The bin width is not positive and finite.
    #[error("bin width {0} is not positive and finite")]
    NonPositiveBinWidth(Hz),
    /// `low` is negative, or `high` is not above it.
    #[error("empty mel range: {low} to {high}")]
    EmptyRange {
        /// The lower bound.
        low: Hz,
        /// The upper bound.
        high: Hz,
    },
    /// `high` is above the spectrum's last bin.
    #[error("mel range top {high} is above Nyquist {nyquist}")]
    AboveNyquist {
        /// The upper bound.
        high: Hz,
        /// The frequency of the last bin.
        nyquist: Hz,
    },
    /// A filter is so narrow that no bin falls in it.
    ///
    /// Use longer frames, fewer bands or a wider range.
    #[error("mel band {band} ({lower} to {upper}) holds no bin")]
    EmptyBand {
        /// The lowest such band.
        band: usize,
        /// Its lower edge.
        lower: Hz,
        /// Its upper edge.
        upper: Hz,
    },
}

/// What a [`MelFilterbank`] is made from.
///
/// # Examples
///
/// [`MelConfig::new`] fills in the usual choices, and you change the fields you want:
///
/// ```
/// use tutti_dsp_analysis::{MelConfig, MelFilterbank, MelScale};
/// use tutti_spectrum::{Band, Bin, ColumnCount};
/// use tutti_units::Hz;
///
/// // 26 bands from a spectrum of 513 bins: 1024 samples at 16 kHz.
/// let mut config = MelConfig::new(ColumnCount::<Band>::new(26), ColumnCount::<Bin>::new(513), Hz::new(15.625));
/// config.scale = MelScale::Slaney;
/// let bank = MelFilterbank::try_from(config).unwrap();
/// assert_eq!(bank.bands().get(), 26);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MelConfig {
    /// How many filters.
    pub bands: ColumnCount<Band>,
    /// How many bins the spectrum has.
    pub bins: ColumnCount<Bin>,
    /// The spacing of the bins, `sample_rate / frame_length`.
    pub bin_width: Hz,
    /// The lower edge of the first filter.
    pub low: Hz,
    /// The upper edge of the last filter.
    pub high: Hz,
    /// The scale on which the filters are equally spaced.
    pub scale: MelScale,
    /// How tall each filter is.
    pub norm: MelNorm,
}

impl MelConfig {
    /// Creates a config of `bands` filters over the whole spectrum, with the [`Htk`](MelScale::Htk)
    /// scale and [`Peak`](MelNorm::Peak) filters.
    ///
    /// See [`MelConfig`](Self#examples) for an example.
    #[must_use]
    pub fn new(bands: ColumnCount<Band>, bins: ColumnCount<Bin>, bin_width: Hz) -> Self {
        Self {
            bands,
            bins,
            bin_width,
            low: Hz::ZERO,
            high: Hz::new(bins.get().saturating_sub(1) as f64 * bin_width.get()),
            scale: MelScale::Htk,
            norm: MelNorm::Peak,
        }
    }
}

/// Where one band's weights sit in the bank.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Span {
    first: usize,
    offset: usize,
    len: usize,
}

/// A set of filters that sums a spectrum into a few bands, spaced as we hear pitch.
///
/// A spectrum has hundreds of bins, narrower than the ear cares about at high pitches. This gives a
/// few dozen band energies instead. Build one from a [`MelConfig`] with `try_from`, and call
/// [`process`](Self::process) on each frame.
///
/// The filters are triangles. Filter `i` rises from edge `i` to edge `i + 1` and falls to edge
/// `i + 2`. The `bands + 2` edges are equally spaced in mels from `low` to `high`, so neighbours
/// overlap by half. With [`Peak`](MelNorm::Peak) filters the weights of two neighbours add to 1
/// where they overlap.
///
/// # Examples
///
/// A flat spectrum, with [`Sum`](MelNorm::Sum) filters, gives the same energy in every band:
///
/// ```
/// use tutti_dsp_analysis::{MelConfig, MelFilterbank, MelNorm};
/// use tutti_spectrum::{Band, Bin, ColumnCount, Spectrum, SpectrumMut};
/// use tutti_units::Hz;
///
/// let mut config = MelConfig::new(ColumnCount::<Band>::new(26), ColumnCount::<Bin>::new(513), Hz::new(15.625));
/// config.norm = MelNorm::Sum;
/// let bank = MelFilterbank::try_from(config)?;
///
/// let mut energies = [0.0f64; 26];
/// bank.process(Spectrum::new(&[0.5f64; 513]), SpectrumMut::new(&mut energies))?;
/// // A magnitude of 0.5 is an energy of 0.25.
/// assert!(energies.iter().all(|e| (e - 0.25).abs() < 1e-12));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct MelFilterbank {
    bands: ColumnCount<Band>,
    bins: ColumnCount<Bin>,
    edges: Vec<Hz>,
    spans: Vec<Span>,
    weights: Vec<f64>,
}

impl TryFrom<MelConfig> for MelFilterbank {
    type Error = MelError;

    fn try_from(config: MelConfig) -> Result<Self, MelError> {
        let MelConfig {
            bands,
            bins,
            bin_width,
            low,
            high,
            scale,
            norm,
        } = config;
        if bands.get() == 0 {
            return Err(MelError::NoBands);
        }
        let width = bin_width.get();
        if !(width.is_finite() && width > 0.0) {
            return Err(MelError::NonPositiveBinWidth(bin_width));
        }
        let nyquist = Hz::new(bins.get().saturating_sub(1) as f64 * width);
        if !(low.get() >= 0.0 && high.get() > low.get()) {
            return Err(MelError::EmptyRange { low, high });
        }
        if high.get() > nyquist.get() {
            return Err(MelError::AboveNyquist { high, nyquist });
        }
        let points = bands.get() + 1;
        let (m_low, m_high) = (scale.mel(low), scale.mel(high));
        let mut edges: Vec<Hz> = (0..=points)
            .map(|j| scale.frequency(m_low + (m_high - m_low) * j as f64 / points as f64))
            .collect();
        // The ends are the stated range, not its round trip through the scale.
        edges[0] = low;
        edges[points] = high;

        let mut spans = Vec::with_capacity(bands.get());
        let mut weights = Vec::new();
        for band in 0..bands.get() {
            let (lower, centre, upper) = (
                edges[band].get(),
                edges[band + 1].get(),
                edges[band + 2].get(),
            );
            let first_bin = Real::floor(lower / width) as usize;
            let last_bin = (Real::ceil(upper / width) as usize).min(bins.get() - 1);
            let triangle: Vec<f64> = (first_bin..=last_bin)
                .map(|k| {
                    let f = k as f64 * width;
                    let w = if f <= centre {
                        (f - lower) / (centre - lower)
                    } else {
                        (upper - f) / (upper - centre)
                    };
                    w.max(0.0)
                })
                .collect();
            let Some(start) = triangle.iter().position(|&w| w > 0.0) else {
                return Err(MelError::EmptyBand {
                    band,
                    lower: edges[band],
                    upper: edges[band + 2],
                });
            };
            let end = triangle.iter().rposition(|&w| w > 0.0).unwrap_or(start);
            let kept = &triangle[start..=end];
            let scale_by = match norm {
                MelNorm::Peak => 1.0,
                MelNorm::Area => 2.0 / (upper - lower),
                MelNorm::Sum => 1.0 / kept.iter().sum::<f64>(),
            };
            spans.push(Span {
                first: first_bin + start,
                offset: weights.len(),
                len: kept.len(),
            });
            weights.extend(kept.iter().map(|w| w * scale_by));
        }
        Ok(Self {
            bands,
            bins,
            edges,
            spans,
            weights,
        })
    }
}

impl MelFilterbank {
    /// Returns the number of filters.
    #[must_use]
    pub fn bands(&self) -> ColumnCount<Band> {
        self.bands
    }

    /// Returns the number of bins of the spectrum the bank reads.
    #[must_use]
    pub fn bins(&self) -> ColumnCount<Bin> {
        self.bins
    }

    /// Returns the `bands + 2` edge frequencies, rising.
    ///
    /// Filter `i` has its lower edge at `edges[i]`, its centre at `edges[i + 1]` and its upper edge
    /// at `edges[i + 2]`.
    #[must_use]
    pub fn edges(&self) -> &[Hz] {
        &self.edges
    }

    /// Returns the weights of one filter: the first bin it covers and a weight for each bin from
    /// there.
    ///
    /// Returns `None` for a band past the last. All other bins have weight 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_analysis::{MelConfig, MelFilterbank};
    /// use tutti_spectrum::{Band, Bin, ColumnCount};
    /// use tutti_units::Hz;
    ///
    /// let config = MelConfig::new(ColumnCount::<Band>::new(26), ColumnCount::<Bin>::new(513), Hz::new(15.625));
    /// let bank = MelFilterbank::try_from(config)?;
    /// let (_first_bin, weights) = bank.weights::<f64>(0).unwrap();
    /// assert!(weights.into_iter().all(|w| (0.0..=1.0).contains(&w)));
    /// assert!(bank.weights::<f64>(26).is_none());
    /// # Ok::<(), tutti_dsp_analysis::MelError>(())
    /// ```
    #[must_use]
    pub fn weights<F: Real>(
        &self,
        band: usize,
    ) -> Option<(ColumnIndex<Bin>, impl ExactSizeIterator<Item = F> + '_)> {
        let s = self.spans.get(band)?;
        let run = &self.weights[s.offset..s.offset + s.len];
        Some((
            ColumnIndex::new(s.first),
            run.iter().map(|&w| F::from_design(w)),
        ))
    }

    /// Writes each band's energy to `energies`: the weighted sum of the squared magnitudes.
    ///
    /// This does not allocate. See [`MelFilterbank`](Self#examples) for an example.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::Width`] if `magnitudes` is not [`bins`](Self::bins) wide or `energies`
    /// not [`bands`](Self::bands) wide.
    pub fn process<F: Real>(
        &self,
        magnitudes: Spectrum<'_, F, Bin>,
        mut energies: SpectrumMut<'_, F, Band>,
    ) -> Result<(), GridError> {
        self.check(magnitudes.len().get(), energies.len().get())?;
        for (energy, span) in energies.iter_mut().zip(&self.spans) {
            *energy = F::from_design(self.band_energy(span, magnitudes.as_slice()));
        }
        Ok(())
    }

    /// As [`process`](Self::process) into `f64` energies, unnarrowed: the input of a logarithm.
    pub(crate) fn energies_f64<F: Real>(&self, magnitudes: &[F], energies: &mut [f64]) {
        for (energy, span) in energies.iter_mut().zip(&self.spans) {
            *energy = self.band_energy(span, magnitudes);
        }
    }

    /// Refuses a spectrum or an output of the wrong width.
    pub(crate) fn check(&self, bins: usize, bands: usize) -> Result<(), GridError> {
        if bins != self.bins.get() {
            return Err(GridError::Width {
                axis: "bin",
                expected: self.bins.get(),
                found: bins,
            });
        }
        if bands != self.bands.get() {
            return Err(GridError::Width {
                axis: "band",
                expected: self.bands.get(),
                found: bands,
            });
        }
        Ok(())
    }

    fn band_energy<F: Real>(&self, span: &Span, magnitudes: &[F]) -> f64 {
        let weights = &self.weights[span.offset..span.offset + span.len];
        weights
            .iter()
            .zip(&magnitudes[span.first..])
            .map(|(&w, &m)| {
                let m: f64 = m.into();
                w * m * m
            })
            .sum()
    }
}

#[cfg(test)]
mod tests;
