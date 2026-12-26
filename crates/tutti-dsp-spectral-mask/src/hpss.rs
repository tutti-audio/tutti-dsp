#[cfg(feature = "stft")]
mod runner;
#[cfg(test)]
mod tests;

use alloc::vec;

use tutti_dsp_analysis::median;
use tutti_spectrum::{
    Bin, ColumnCount, ColumnIndex, FrameCount, FrameIndex, Grid, GridError, GridView, GridViewMut,
    Spectrum, SpectrumMut,
};
use tutti_units::{Real, Unit};

#[cfg(feature = "stft")]
pub use runner::{Hpss, Part};

/// The length of a median filter's window: an odd count of values, so the window has a middle.
///
/// ```
/// use tutti_dsp_spectral_mask::KernelLength;
///
/// assert_eq!(KernelLength::new(17).map(KernelLength::get), Some(17));
/// assert_eq!(KernelLength::new(16), None);
/// assert_eq!(KernelLength::new(0), None);
/// assert_eq!(KernelLength::new(17).unwrap().half(), 8);
/// ```
///
/// With the `serde` feature it saves as the number and is read back through [`new`](Self::new),
/// which refuses an even one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Unit)]
#[unit(range(what = "an odd number of values", valid = |raw| raw % 2 == 1))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct KernelLength(usize);

impl KernelLength {
    /// A window of one value: the median filter is the identity.
    pub const ONE: Self = Self(1);

    /// The values either side of the middle one.
    #[must_use]
    pub const fn half(self) -> usize {
        self.0 / 2
    }
}

/// The separation factor `beta` of Driedger, Mueller and Disch, "Extending harmonic-percussive
/// separation of audio signals", *ISMIR* 2014, Sec. 2, for a binary mask: a bin is
/// harmonic when its harmonic-enhanced magnitude exceeds `beta` times the percussive one, and
/// percussive when its percussive magnitude is at least `beta` times the harmonic one. At 1 every
/// bin is one or the other; above 1 a bin that is neither is the residual.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 1.0, max = 1000.0, neutral = 1.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Margin(f64);

impl Margin {
    /// No margin: the harmonic and percussive masks partition the bins.
    pub const NONE: Self = Self::NEUTRAL;
}

/// The power `p` of a soft (Wiener) mask `H^p / (H^p + P^p)`: 2 is the Wiener filter of the
/// magnitudes, 1 the ratio of the magnitudes, and a larger power pushes a mask toward 0 or 1.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.1, max = 16.0, neutral = 2.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct Power(f64);

impl Power {
    /// The Wiener filter of the magnitudes.
    pub const WIENER: Self = Self::NEUTRAL;
}

/// Which [`MaskRule`] makes the masks, without its number: a switch a control can hold beside the
/// margin of the binary mask and the power of the soft one.
///
/// ```
/// use tutti_dsp_spectral_mask::{Margin, MaskKind, MaskRule, Power};
///
/// let rule = MaskKind::Binary.rule(Margin::NONE, Power::WIENER);
/// assert_eq!(rule, MaskRule::Binary(Margin::NONE));
/// assert_eq!(rule.kind(), MaskKind::Binary);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "param", derive(tutti_param::Stepped))]
pub enum MaskKind {
    /// [`MaskRule::Soft`].
    #[default]
    Soft,
    /// [`MaskRule::Binary`].
    Binary,
}

impl MaskKind {
    /// The rule of this kind: the binary mask takes `margin`, the soft one `power`, and the other
    /// number is not read.
    #[must_use]
    pub const fn rule(self, margin: Margin, power: Power) -> MaskRule {
        match self {
            Self::Soft => MaskRule::Soft(power),
            Self::Binary => MaskRule::Binary(margin),
        }
    }
}

/// How the harmonic-enhanced and percussive-enhanced magnitudes become masks.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MaskRule {
    /// Each mask is 0 or 1 (FitzGerald, 2010; with a margin above 1, Driedger et al., 2014, Sec.
    /// 2).
    Binary(Margin),
    /// The masks are `H^p / (H^p + P^p)` and `P^p / (H^p + P^p)`: they sum to 1 at every bin. A
    /// bin with no magnitude in either is split in half.
    Soft(Power),
}

impl MaskRule {
    /// Which rule this is, without its number.
    #[must_use]
    pub const fn kind(self) -> MaskKind {
        match self {
            Self::Soft(_) => MaskKind::Soft,
            Self::Binary(_) => MaskKind::Binary,
        }
    }
}

impl Default for MaskRule {
    /// The soft mask of the Wiener power.
    fn default() -> Self {
        Self::Soft(Power::WIENER)
    }
}

/// `Margin` and `Power` are params in their own number: a write outside the range, or a NaN, is
/// refused. A `KernelLength` is stepped: the step is the values either side of the middle one.
#[cfg(feature = "param")]
mod param {
    use tutti_param::{ByUnit, ParamValue, Stepped};

    use super::{KernelLength, Margin, Power};

    impl ParamValue for Margin {
        type Encoding = ByUnit;
    }

    impl ParamValue for Power {
        type Encoding = ByUnit;
    }

    /// A window of up to `2^21 - 1` values; a longer one is stored as that.
    impl Stepped for KernelLength {
        const COUNT: u32 = 1 << 20;

        fn to_step(self) -> u32 {
            u32::try_from(self.half()).map_or(Self::COUNT - 1, |half| half.min(Self::COUNT - 1))
        }

        fn from_step(index: u32) -> Self {
            // Below `COUNT`, so the odd length fits a `usize` of 32 bits.
            Self(2 * index.min(Self::COUNT - 1) as usize + 1)
        }
    }
}

/// The settings of a separation: the two median windows and the mask rule.
///
/// The default is the setting of FitzGerald's examples (Sec. 3): 17 frames along time, 17 bins
/// along frequency, the Wiener mask with the power 2.
///
/// With the `serde` feature the settings save as their three fields, each read back through its own
/// check: a window that is even and a margin or power outside its range are refused.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HpssConfig {
    /// The window of the median along time, which keeps the harmonic part. The longer it is, the
    /// steadier a sound must be to count as harmonic, and the more lookahead and latency a
    /// processor needs.
    pub time: KernelLength,
    /// The window of the median along frequency, which keeps the percussive part.
    pub frequency: KernelLength,
    /// How the two medians become masks.
    pub rule: MaskRule,
}

impl HpssConfig {
    /// The settings with the given windows and rule.
    #[must_use]
    pub const fn new(time: KernelLength, frequency: KernelLength, rule: MaskRule) -> Self {
        Self {
            time,
            frequency,
            rule,
        }
    }
}

impl Default for HpssConfig {
    fn default() -> Self {
        Self::new(
            KernelLength::new(17).unwrap(),
            KernelLength::new(17).unwrap(),
            MaskRule::Soft(Power::WIENER),
        )
    }
}

/// What the mask functions refuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum MaskError {
    /// Two grids or frames that must have the same shape do not.
    #[error(transparent)]
    Shape(#[from] GridError),
    /// A magnitude is negative or not finite. Nothing is computed then.
    #[error("the magnitude at frame {frame}, bin {bin} is negative or not finite")]
    NotAMagnitude {
        /// The frame of the first such value.
        frame: usize,
        /// Its bin.
        bin: usize,
    },
}

/// The masks of a separation: one value per bin of the spectrogram, 0 to 1.
#[derive(Clone, Debug, PartialEq)]
pub struct Masks<F> {
    /// The share of each bin that is harmonic.
    pub harmonic: Grid<F, Bin>,
    /// The share of each bin that is percussive.
    pub percussive: Grid<F, Bin>,
}

impl<F: Real> Masks<F> {
    /// The share of each bin that is neither: `1 - harmonic - percussive`, which is 0 (up to
    /// rounding) under a soft rule and under a binary one with no [`Margin`].
    #[must_use]
    pub fn residual(&self) -> Grid<F, Bin> {
        let mut residual = self.harmonic.clone();
        for (r, &p) in residual
            .as_mut_slice()
            .iter_mut()
            .zip(self.percussive.as_slice())
        {
            *r = F::from_design(residual_share((*r).into(), p.into()));
        }
        residual
    }
}

/// The share of a bin that is neither harmonic nor percussive.
pub(crate) fn residual_share(harmonic: f64, percussive: f64) -> f64 {
    (1.0 - harmonic - percussive).max(0.0)
}

/// The harmonic and percussive masks of one bin, from the harmonic-enhanced magnitude `h` and the
/// percussive-enhanced `p` (both finite and not negative).
pub(crate) fn mask_pair(h: f64, p: f64, rule: MaskRule) -> (f64, f64) {
    match rule {
        MaskRule::Binary(margin) => {
            let beta = margin.get();
            (f64::from(h > beta * p), f64::from(p >= beta * h))
        }
        MaskRule::Soft(power) => {
            if h == 0.0 && p == 0.0 {
                return (0.5, 0.5);
            }
            // The ratio of the smaller to the larger is at most 1, so its power never overflows.
            let (large, small) = if h >= p { (h, p) } else { (p, h) };
            let ratio = small / large;
            let power = power.get();
            let weight = if power == 2.0 {
                ratio * ratio
            } else {
                Real::powf(ratio, power)
            };
            let (big_share, small_share) = (1.0 / (1.0 + weight), weight / (1.0 + weight));
            if h >= p {
                (big_share, small_share)
            } else {
                (small_share, big_share)
            }
        }
    }
}

/// The masks of one frame, written to `harmonic_mask` and `percussive_mask`. Allocates nothing.
///
/// `harmonic` and `percussive` are the harmonic-enhanced and percussive-enhanced magnitudes of
/// the frame ([`median_along_time`] and [`median_along_frequency`]).
///
/// # Errors
///
/// [`MaskError::Shape`] when the four frames do not have the same bins, and
/// [`MaskError::NotAMagnitude`] (frame 0) for a negative or non-finite magnitude. Nothing is
/// written then.
pub fn mask_frame<F: Real>(
    harmonic: Spectrum<'_, F, Bin>,
    percussive: Spectrum<'_, F, Bin>,
    rule: MaskRule,
    mut harmonic_mask: SpectrumMut<'_, F, Bin>,
    mut percussive_mask: SpectrumMut<'_, F, Bin>,
) -> Result<(), MaskError> {
    let bins = harmonic.len().get();
    for found in [
        percussive.len().get(),
        harmonic_mask.len().get(),
        percussive_mask.len().get(),
    ] {
        if found != bins {
            return Err(GridError::Width {
                axis: "bin",
                expected: bins,
                found,
            }
            .into());
        }
    }
    for (bin, (&h, &p)) in harmonic.iter().zip(percussive.iter()).enumerate() {
        if !is_magnitude(h) || !is_magnitude(p) {
            return Err(MaskError::NotAMagnitude { frame: 0, bin });
        }
    }
    for (((&h, &p), mh), mp) in harmonic
        .iter()
        .zip(percussive.iter())
        .zip(harmonic_mask.as_mut_slice())
        .zip(percussive_mask.as_mut_slice())
    {
        let (h_share, p_share) = mask_pair(h.into(), p.into(), rule);
        *mh = F::from_design(h_share);
        *mp = F::from_design(p_share);
    }
    Ok(())
}

pub(crate) fn is_magnitude<F: Real>(value: F) -> bool {
    value.is_finite() && value >= F::ZERO
}

/// The first value of the grid that is not a magnitude.
fn check_magnitudes<F: Real>(magnitudes: GridView<'_, F, Bin>) -> Result<(), MaskError> {
    let bins = magnitudes.columns().get();
    match magnitudes
        .as_slice()
        .iter()
        .position(|&value| !is_magnitude(value))
    {
        Some(at) => Err(MaskError::NotAMagnitude {
            frame: at / bins,
            bin: at % bins,
        }),
        None => Ok(()),
    }
}

fn check_shape<F: Real>(
    magnitudes: GridView<'_, F, Bin>,
    out: &GridViewMut<'_, F, Bin>,
) -> Result<(), MaskError> {
    if magnitudes.columns() != out.columns() {
        return Err(GridError::Width {
            axis: "bin",
            expected: magnitudes.columns().get(),
            found: out.columns().get(),
        }
        .into());
    }
    if magnitudes.frames() != out.frames() {
        return Err(GridError::Shape {
            len: out.frames().get() * out.columns().get(),
            frames: magnitudes.frames().get(),
            columns: magnitudes.columns().get(),
        }
        .into());
    }
    Ok(())
}

/// The median of `window`, in `F`; the window is reordered. A window of no values reads 0.
pub(crate) fn median_of<F: Real>(window: &mut [F]) -> F {
    F::from_design(median(window).unwrap_or(0.0))
}

#[cfg(feature = "stft")]
/// The bins the processor takes a median over at once.
pub(crate) const COLUMNS: usize = 32;

#[cfg(feature = "stft")]
/// The longest window the processor takes a median of by [`sort_columns`]; a longer one is taken
/// bin by bin.
pub(crate) const SORTED_ROWS: usize = 31;

#[cfg(feature = "stft")]
/// Sorts each column of `rows` into ascending order, by the merge exchange network (Knuth, *The
/// Art of Computer Programming*, vol. 3, 5.2.2, Algorithm M). The comparisons do not depend on the
/// values, so the columns go through them together. The values are not NaN.
pub(crate) fn sort_columns<F: Real>(rows: &mut [[F; COLUMNS]]) {
    let n = rows.len();
    if n < 2 {
        return;
    }
    let top = n.next_power_of_two() / 2;
    let mut p = top;
    while p > 0 {
        let (mut q, mut r, mut d) = (top, 0, p);
        loop {
            for i in (0..n - d).filter(|i| i & p == r) {
                let (low, high) = rows.split_at_mut(i + d);
                for (a, b) in low[i].iter_mut().zip(&mut high[0]) {
                    let (x, y) = (*a, *b);
                    *a = if y < x { y } else { x };
                    *b = if y < x { x } else { y };
                }
            }
            if q == p {
                break;
            }
            (d, q, r) = (q - p, q / 2, p);
        }
        p /= 2;
    }
}

#[cfg(feature = "stft")]
/// The median of each column of `rows` rows of `out.len()` values, into `out`: `row(i)` is the
/// `i`th row. `rows` is odd and at most [`SORTED_ROWS`].
pub(crate) fn median_of_rows<'a, F: Real>(
    rows: usize,
    row: impl Fn(usize) -> &'a [F],
    out: &mut [F],
) {
    let mut block = [[F::ZERO; COLUMNS]; SORTED_ROWS];
    let block = &mut block[..rows];
    for (chunk, out) in out.chunks_mut(COLUMNS).enumerate() {
        let at = chunk * COLUMNS..chunk * COLUMNS + out.len();
        for (i, values) in block.iter_mut().enumerate() {
            values[..out.len()].copy_from_slice(&row(i)[at.clone()]);
        }
        sort_columns(block);
        out.copy_from_slice(&block[rows / 2][..out.len()]);
    }
}

#[cfg(feature = "stft")]
/// [`median_across_bins`] for the processor's frames, which hold no `-0`: the whole windows are
/// sorted many bins at a time, the cut ones at the edges bin by bin.
pub(crate) fn median_across_frame<F: Real>(
    magnitudes: &[F],
    length: KernelLength,
    scratch: &mut [F],
    out: &mut [F],
) {
    let (bins, width, half) = (magnitudes.len(), length.get(), length.half());
    if width > SORTED_ROWS || bins < width {
        median_across_bins(magnitudes, length, scratch, out);
        return;
    }
    median_of_rows(width, |i| &magnitudes[i..], &mut out[half..bins - half]);
    for bin in (0..half).chain(bins - half..bins) {
        let window = &mut scratch[..=(bin + half).min(bins - 1) - bin.saturating_sub(half)];
        window.copy_from_slice(&magnitudes[bin.saturating_sub(half)..][..window.len()]);
        out[bin] = median_of(window);
    }
}

/// The median of each bin over the frames within `length.half()` of its frame, written to `out`:
/// the harmonic-enhanced magnitudes (FitzGerald, 2010). Near the first and last frame the window
/// is the frames there are.
///
/// It allocates the window's scratch, so it is for the control or offline side.
///
/// # Errors
///
/// [`MaskError::Shape`] when `out` is not the shape of `magnitudes`, and
/// [`MaskError::NotAMagnitude`] for a negative or non-finite magnitude, which it names. Nothing is
/// written then.
pub fn median_along_time<F: Real>(
    magnitudes: GridView<'_, F, Bin>,
    length: KernelLength,
    mut out: GridViewMut<'_, F, Bin>,
) -> Result<(), MaskError> {
    check_shape(magnitudes, &out)?;
    check_magnitudes(magnitudes)?;
    let (frames, bins) = (magnitudes.frames().get(), magnitudes.columns().get());
    let mut scratch = vec![F::ZERO; length.get()];
    for frame in 0..frames {
        let first = frame.saturating_sub(length.half());
        let last = (frame + length.half()).min(frames - 1);
        for bin in 0..bins {
            let window = &mut scratch[..=last - first];
            for (slot, f) in window.iter_mut().zip(first..=last) {
                *slot = *magnitudes.at(FrameIndex::new(f), ColumnIndex::new(bin));
            }
            out[(FrameIndex::new(frame), ColumnIndex::new(bin))] = median_of(window);
        }
    }
    Ok(())
}

/// The median of one frame's bins within `length.half()` of each bin, written to `out`. Near the
/// first and last bin the window is the bins there are. `scratch` holds the window and is at
/// least `length.get()` values. Allocates nothing.
pub(crate) fn median_across_bins<F: Real>(
    magnitudes: &[F],
    length: KernelLength,
    scratch: &mut [F],
    out: &mut [F],
) {
    let bins = magnitudes.len();
    for (bin, out) in out.iter_mut().enumerate() {
        let first = bin.saturating_sub(length.half());
        let last = (bin + length.half()).min(bins - 1);
        let window = &mut scratch[..=last - first];
        window.copy_from_slice(&magnitudes[first..=last]);
        *out = median_of(window);
    }
}

/// The median of each frame's bins within `length.half()` of each bin, written to `out`: the
/// percussive-enhanced magnitudes (FitzGerald, 2010). Near the first and last bin the window is
/// the bins there are.
///
/// It allocates the window's scratch, so it is for the control or offline side.
///
/// # Errors
///
/// As [`median_along_time`].
pub fn median_along_frequency<F: Real>(
    magnitudes: GridView<'_, F, Bin>,
    length: KernelLength,
    mut out: GridViewMut<'_, F, Bin>,
) -> Result<(), MaskError> {
    check_shape(magnitudes, &out)?;
    check_magnitudes(magnitudes)?;
    let mut scratch = vec![F::ZERO; length.get()];
    for (row, mut out_row) in magnitudes.rows().zip(out.rows_mut()) {
        median_across_bins(row.as_slice(), length, &mut scratch, out_row.as_mut_slice());
    }
    Ok(())
}

/// The harmonic and percussive masks of a magnitude spectrogram, by median filtering (FitzGerald,
/// 2010), with the separation factor of Driedger, Mueller and Disch (2014): the median along time
/// and along frequency, then `config.rule`. Harmonic plus percussive is the whole of a bin under a
/// soft rule (see [`Masks::residual`] for a binary one with a margin).
///
/// A caller applies a mask by multiplying a complex spectrogram of the same shape by it.
///
/// It allocates the masks and the filters' scratch, so it is for the control or offline side.
///
/// # Errors
///
/// [`MaskError::NotAMagnitude`] for a negative or non-finite magnitude, which it names.
pub fn hpss_masks<F: Real>(
    magnitudes: GridView<'_, F, Bin>,
    config: HpssConfig,
) -> Result<Masks<F>, MaskError> {
    let (frames, columns): (FrameCount, ColumnCount<Bin>) =
        (magnitudes.frames(), magnitudes.columns());
    let mut harmonic = Grid::filled(F::ZERO, frames, columns);
    let mut percussive = Grid::filled(F::ZERO, frames, columns);
    median_along_time(magnitudes, config.time, harmonic.as_view_mut())?;
    median_along_frequency(magnitudes, config.frequency, percussive.as_view_mut())?;
    for (h, p) in harmonic
        .as_mut_slice()
        .iter_mut()
        .zip(percussive.as_mut_slice())
    {
        let (h_share, p_share) = mask_pair((*h).into(), (*p).into(), config.rule);
        *h = F::from_design(h_share);
        *p = F::from_design(p_share);
    }
    Ok(Masks {
        harmonic,
        percussive,
    })
}

// Hashable, as the other errors are.
const _: () = {
    const fn hash<T: core::hash::Hash>() {}
    hash::<MaskError>();
};
