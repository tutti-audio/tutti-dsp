use alloc::vec;
use alloc::vec::Vec;

use tutti_dsp_window::{CosineWindow, KaiserWindow, Window};
use tutti_spectrum::{Bin, ColumnCount, ColumnIndex, FrameCount};
use tutti_units::{Hz, Latency, Normalized, Real, SampleRate, Samples, Unit};

use crate::StftError;

/// The length `M` of an analysis window: at least one sample.
///
/// [`new`](Self::new) refuses zero and never clamps. The transform is `M` points long (no
/// zero-padding), so this is also the FFT size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Unit)]
#[unit(range(what = "a window of at least one sample", valid = |raw| raw.get() > 0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct WindowLength(Samples);

/// The hop size `R` of an STFT, the frames' advance: at least one sample.
///
/// [`new`](Self::new) refuses zero, which would never advance, and never clamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Unit)]
#[unit(range(what = "a hop of at least one sample", valid = |raw| raw.get() > 0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct HopSize(Samples);

/// The overlaps a hop search tries, as [`Window::cola_overlap`] does: powers of two from 1 to 16.
const OVERLAPS: [usize; 5] = [1, 2, 4, 8, 16];

/// The ripple under which a squared window counts as constant-overlap-add: the rounding of the sum,
/// as the `1e-9` that [`Window::cola_overlap`] accepts.
const EXACT_RIPPLE: f64 = 1e-9;

/// The window of an STFT: a [`CosineWindow`] or a [`KaiserWindow`].
///
/// A cosine window is exactly constant-overlap-add at the overlap of its
/// [`cola_overlap`](Window::cola_overlap); a Kaiser window is not exact at any hop, so its overlap
/// is chosen by the ripple it leaves ([`StftGeometry::ripple`], [`StftGeometry::hop_within`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum StftWindow {
    /// A generalized cosine window (Hann, Hamming, Blackman, ...).
    Cosine(CosineWindow),
    /// A Kaiser window.
    Kaiser(KaiserWindow),
}

impl From<CosineWindow> for StftWindow {
    fn from(window: CosineWindow) -> Self {
        Self::Cosine(window)
    }
}

impl From<KaiserWindow> for StftWindow {
    fn from(window: KaiserWindow) -> Self {
        Self::Kaiser(window)
    }
}

impl Window for StftWindow {
    fn value_at(&self, t: f64) -> f64 {
        match self {
            Self::Cosine(window) => window.value_at(t),
            Self::Kaiser(window) => window.value_at(t),
        }
    }

    fn coherent_gain(&self) -> f64 {
        match self {
            Self::Cosine(window) => window.coherent_gain(),
            Self::Kaiser(window) => window.coherent_gain(),
        }
    }

    fn cola_overlap(&self) -> usize {
        match self {
            Self::Cosine(window) => window.cola_overlap(),
            Self::Kaiser(window) => window.cola_overlap(),
        }
    }
}

/// The geometry of a short-time Fourier transform: window length, hop size, window and sample rate,
/// valid together by construction.
///
/// Julius O. Smith, *Spectral Audio Signal Processing*, "Short-Time Fourier Transform" (the window
/// length `M`, the hop size `R`) and "Overlap-Add (OLA) STFT Processing". Whether a transform
/// inverts is a fact about the pair `(length, hop)` and the window, not about one of them: see
/// [`ColaGeometry`].
///
/// The window length and the window are two things: the length sets the frequency resolution (the
/// bin width is `rate / length`), the window sets the skirts around each partial.
///
/// # Examples
///
/// ```
/// use tutti_dsp_stft::{HopSize, StftGeometry, WindowLength};
/// use tutti_units::{Hz, SampleRate, Samples};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(1_024)).unwrap(),
///     HopSize::new(Samples::new(256)).unwrap(),
/// );
/// // Bin 32 is 1.5 kHz, and so is a frequency 32 bins up.
/// assert_eq!(geometry.bin_of(Hz::new(1_500.0)), 32.0);
/// assert!(geometry.is_cola());
/// ```
///
/// # Serde
///
/// With the `serde` feature a geometry saves as its length, hop, rate and window. Every field is
/// checked by its own type and any combination is a geometry ([`new`](Self::new) refuses none), so
/// the geometry derives. A window that is a [`CosineWindow`] of no name cannot be saved.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StftGeometry {
    length: WindowLength,
    hop: HopSize,
    rate: SampleRate,
    window: StftWindow,
}

impl StftGeometry {
    /// A geometry with the Hann window.
    ///
    /// Any length and hop are accepted, a hop wider than the window included: a display transform
    /// may skip the audio between frames. Such a geometry analyses and cannot be inverted, which
    /// is why the inverse goes through [`ColaGeometry`].
    #[must_use]
    pub const fn new(rate: SampleRate, length: WindowLength, hop: HopSize) -> Self {
        Self {
            length,
            hop,
            rate,
            window: StftWindow::Cosine(CosineWindow::HANN),
        }
    }

    /// The same geometry with the window `window`, a [`CosineWindow`] or a [`KaiserWindow`].
    ///
    /// Not re-checked: a geometry that is constant-overlap-add for one window may not be for
    /// another (Blackman needs an overlap of 8 where Hann needs 4). Convert to [`ColaGeometry`]
    /// when the result must invert.
    #[must_use]
    pub fn with_window(mut self, window: impl Into<StftWindow>) -> Self {
        self.window = window.into();
        self
    }

    /// The window length `M`, which is also the FFT size.
    #[must_use]
    pub const fn length(self) -> Samples {
        self.length.get()
    }

    /// The hop size `R`.
    #[must_use]
    pub const fn hop(self) -> Samples {
        self.hop.get()
    }

    /// The sample rate, which sets what a bin is worth in [`Hz`].
    #[must_use]
    pub const fn sample_rate(self) -> SampleRate {
        self.rate
    }

    /// The window.
    #[must_use]
    pub const fn window(self) -> StftWindow {
        self.window
    }

    /// Whether the squared window sums to a constant at this hop: the hop divides the length and
    /// the overlap `length / hop` reaches the window's [`cola_overlap`](Window::cola_overlap)
    /// (after Smith, "Weighted Overlap Add": with the analysis and the synthesis window the same,
    /// the condition is on the squared window).
    ///
    /// A Kaiser window has no overlap of its own: it is constant to rounding (a
    /// [`ripple`](Self::ripple) under `1e-9`) at a hop that divides the length, or not at all.
    #[must_use]
    pub fn is_cola(self) -> bool {
        let (length, hop) = (self.length().get(), self.hop().get());
        if !length.is_multiple_of(hop) {
            return false;
        }
        match self.window {
            StftWindow::Cosine(window) => length / hop >= window.cola_overlap(),
            StftWindow::Kaiser(_) => self.ripple().get() < EXACT_RIPPLE,
        }
    }

    /// The ripple of the squared window overlap-added at this hop: `(max - min) / max` of
    /// `S(n) = sum_m w^2(n - m R)` over one hop `R` of the steady state, in `[0, 1]`. Zero is
    /// constant-overlap-add; one is a sum that reaches zero (a hop wider than the window leaves
    /// gaps).
    ///
    /// Smith, *Spectral Audio Signal Processing*, "Overlap-Add (OLA) STFT Processing" and
    /// "Weighted Overlap Add": a window `w` applied to analyse and to synthesise adds up under the
    /// squared window, and a window that is not exactly constant-overlap-add leaves this ripple on
    /// the gain of a spectral effect (an identity hook still returns the input, since the
    /// transform divides each output frame by the squared window summed over the frames that
    /// cover it).
    ///
    /// Allocates a hop of sums: a control-side call.
    #[must_use]
    pub fn ripple(self) -> Normalized {
        let (length, hop) = (self.length().get(), self.hop().get());
        // Past the window the sum is zero between frames.
        if hop > length {
            return Normalized::clamped(1.0);
        }
        let mut sums = vec![0.0f64; hop];
        for (i, w) in self.window.coefficients(length).into_iter().enumerate() {
            sums[i % hop] += w * w;
        }
        let (min, max) = sums
            .iter()
            .fold((f64::MAX, f64::MIN), |(lo, hi), &s| (lo.min(s), hi.max(s)));
        // A window of zeros, or a NaN weight, is not flat: the whole range.
        Normalized::new((max - min) / max).unwrap_or(Normalized::clamped(1.0))
    }

    /// The widest hop whose [`ripple`](Self::ripple) is at most `bound`, among the hops that
    /// divide the length at an overlap of 1, 2, 4, 8 or 16 (the overlaps
    /// [`cola_overlap`](Window::cola_overlap) tries), or `None` when none of them is flat enough.
    ///
    /// The hop of the geometry is not read. A cosine window answers at its
    /// [`cola_overlap`](Window::cola_overlap) for any bound under `1e-9`; a Kaiser window, which
    /// no hop makes exact, answers at the overlap its shape needs for the bound, which grows as the
    /// bound shrinks and as `beta` grows. Convert the geometry at that hop with
    /// [`ColaGeometry::within`].
    ///
    /// Allocates: a control-side call.
    #[must_use]
    pub fn hop_within(self, bound: Normalized) -> Option<HopSize> {
        let length = self.length().get();
        OVERLAPS
            .into_iter()
            .filter(|overlap| length.is_multiple_of(*overlap))
            .filter_map(|overlap| HopSize::new(Samples::new(length / overlap)))
            .find(|&hop| {
                let at_hop = Self { hop, ..self };
                at_hop.ripple().get() <= bound.get()
            })
    }

    /// The bins of a frame, `floor(length / 2) + 1` for the transform of a real signal (Nyquist
    /// included).
    #[must_use]
    pub fn bins(self) -> ColumnCount<Bin> {
        ColumnCount::of_real_dft(self.length())
    }

    /// The frequency of the centre of bin `bin`, `bin * rate / length`.
    #[must_use]
    pub fn bin_frequency(self, bin: ColumnIndex<Bin>) -> Hz {
        self.frequency_of(bin.get() as f64)
    }

    /// The bin `frequency` falls on, `frequency * length / rate`, fractional: a whole number is
    /// the centre of a bin, and a partial between two bins lands between their numbers (the
    /// interpolated bin of a spectral peak, Smith "Sinusoidal Peak Interpolation").
    #[must_use]
    pub fn bin_of(self, frequency: Hz) -> f64 {
        frequency.get() * self.length().get() as f64 / self.rate.get()
    }

    /// The frequency of a fractional bin, the inverse of [`bin_of`](Self::bin_of).
    #[must_use]
    pub fn frequency_of(self, bin: f64) -> Hz {
        Hz::new(bin * self.rate.get() / self.length().get() as f64)
    }

    /// The whole frames that fit over `len` samples: one per hop from the first full window, or
    /// none when `len` is shorter than the window.
    #[must_use]
    pub fn frames_for(self, len: Samples) -> FrameCount {
        FrameCount::fitting(len, self.length(), self.hop())
    }

    /// The samples a synthesis of `frames` frames spans, `(frames - 1) * hop + length`, or none
    /// for no frames.
    #[must_use]
    pub fn output_len(self, frames: FrameCount) -> Samples {
        match frames.get() {
            0 => Samples::new(0),
            n => Samples::new((n - 1) * self.hop().get() + self.length().get()),
        }
    }

    /// The delay of an analysis followed by a synthesis: one whole window, since a frame cannot
    /// be analysed before its window has arrived.
    ///
    /// # Panics
    ///
    /// If the window is longer than a [`Latency`] holds, `2^32 - 1` frames, a length whose
    /// transform no memory fits.
    #[must_use]
    pub fn latency(self) -> Latency {
        Latency::new(self.length())
            .expect("a window is far under 2^32 frames, as its FFT must fit in memory")
    }

    /// The window's `length` coefficients, each crossed once into `F`.
    ///
    /// Allocates: a control-side call.
    #[must_use]
    pub fn window_coefficients<F: Real>(self) -> Vec<F> {
        self.window
            .coefficients(self.length().get())
            .into_iter()
            .map(F::from_design)
            .collect()
    }

    /// The gain the window and the transform leave on a sinusoid: the window's coherent gain times
    /// the length, the magnitude of a DC input of amplitude one.
    ///
    /// A real sinusoid of amplitude `A` on a bin centre has magnitude `A / 2` times this (after
    /// Smith, *Spectral Audio Signal Processing*, "Spectrum Analysis of Sinusoids"), so dividing by
    /// it puts every window and length on one scale.
    #[must_use]
    pub fn magnitude_gain(self) -> f64 {
        self.window.coherent_gain() * self.length().get() as f64
    }
}

/// A geometry an inverse transform accepts: the squared window is constant-overlap-add, or flat
/// to a stated ripple.
///
/// After Smith, "Weighted Overlap Add" and "PSF and Weighted Overlap Add" (a window `w` applied
/// twice, to analyse and to synthesise, adds up to a constant when the squared window does): the
/// window `w` at hop `R` satisfies `sum_m w^2(n - mR) = constant` when the hop divides the length
/// and the overlap `length / hop` reaches the window's [`cola_overlap`](Window::cola_overlap). Then
/// the overlap-add of frames that were windowed twice, once to analyse and once to synthesise, is
/// the input. `ColaGeometry::try_from(geometry)` checks it, and [`StftGeometry::from`] gives the
/// geometry back.
///
/// # Errors
///
/// [`StftError::HopExceedsWindow`] when the frames do not overlap, and
/// [`StftError::NotConstantOverlapAdd`] when the hop does not divide the length at the overlap
/// the window needs (a cosine window). A Kaiser window is not exactly constant-overlap-add at any
/// hop: the conversion accepts it only when the ripple is at rounding, and
/// [`within`](Self::within) takes a ripple bound instead.
///
/// # Examples
///
/// ```
/// use tutti_dsp_stft::{ColaGeometry, HopSize, StftGeometry, WindowLength};
/// use tutti_units::{SampleRate, Samples};
///
/// let geometry = |hop| {
///     StftGeometry::new(
///         SampleRate::new(48_000.0).unwrap(),
///         WindowLength::new(Samples::new(1_024)).unwrap(),
///         HopSize::new(Samples::new(hop)).unwrap(),
///     )
/// };
/// assert!(ColaGeometry::try_from(geometry(256)).is_ok());
/// // A Hann window needs an overlap of 4: a hop of 512 ripples.
/// assert!(ColaGeometry::try_from(geometry(512)).is_err());
/// ```
///
/// # Serde
///
/// With the `serde` feature a geometry saves as the [`StftGeometry`] and the ripple bound it keeps:
/// its [`ripple`](StftGeometry::ripple), not below `1e-9`, the width of an exact overlap. It is
/// read back through [`within`](Self::within) with that bound, so a hop that does not divide the
/// length or exceeds it, or a ripple above the bound, is refused with the error of `within`. Saving
/// allocates a hop of sums, as the ripple does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColaGeometry(StftGeometry);

impl TryFrom<StftGeometry> for ColaGeometry {
    type Error = StftError;

    fn try_from(geometry: StftGeometry) -> Result<Self, StftError> {
        match geometry.window {
            StftWindow::Cosine(window) => {
                let (length, hop) = (geometry.length(), geometry.hop());
                if hop > length {
                    return Err(StftError::HopExceedsWindow { length, hop });
                }
                if !geometry.is_cola() {
                    return Err(StftError::NotConstantOverlapAdd {
                        length,
                        hop,
                        window,
                        overlap: window.cola_overlap(),
                    });
                }
                Ok(Self(geometry))
            }
            StftWindow::Kaiser(_) => Self::within(geometry, Normalized::clamped(EXACT_RIPPLE)),
        }
    }
}

impl ColaGeometry {
    /// A geometry whose squared window overlap-adds to a [`ripple`](StftGeometry::ripple) of at
    /// most `bound`, for a window that is not exactly constant-overlap-add (a Kaiser window) or
    /// one whose ripple the caller may allow.
    ///
    /// The hop divides the length, as the transform's synthesis needs. A transform over such a
    /// geometry still returns its input under an identity hook, since each output frame is divided
    /// by the squared window summed over its frames; the ripple is the variation of a spectral
    /// effect's gain across a hop. [`StftGeometry::hop_within`] finds the widest hop for a bound.
    /// Allocates: a control-side call.
    ///
    /// # Errors
    ///
    /// [`StftError::HopExceedsWindow`] when the frames do not overlap,
    /// [`StftError::HopDoesNotDivideWindow`] when the hop does not divide the length, and
    /// [`StftError::RippleAboveBound`] when the ripple exceeds `bound`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_stft::{ColaGeometry, HopSize, StftGeometry, WindowLength};
    /// use tutti_dsp_window::{KaiserBeta, KaiserWindow};
    /// use tutti_units::{Normalized, SampleRate, Samples};
    ///
    /// let kaiser = KaiserWindow::new(KaiserBeta::new(8.0).unwrap());
    /// let geometry = StftGeometry::new(
    ///     SampleRate::new(48_000.0).unwrap(),
    ///     WindowLength::new(Samples::new(1_024)).unwrap(),
    ///     HopSize::new(Samples::new(512)).unwrap(),
    /// )
    /// .with_window(kaiser);
    /// // No hop makes a Kaiser window exact; one is flat to a bound.
    /// let bound = Normalized::new(1e-3).unwrap();
    /// let hop = geometry.hop_within(bound).unwrap();
    /// let flat = StftGeometry::new(geometry.sample_rate(), WindowLength::new(geometry.length()).unwrap(), hop)
    ///     .with_window(kaiser);
    /// assert!(ColaGeometry::within(flat, bound).is_ok());
    /// ```
    pub fn within(geometry: StftGeometry, bound: Normalized) -> Result<Self, StftError> {
        let (length, hop) = (geometry.length(), geometry.hop());
        if hop > length {
            return Err(StftError::HopExceedsWindow { length, hop });
        }
        if !length.get().is_multiple_of(hop.get()) {
            return Err(StftError::HopDoesNotDivideWindow { length, hop });
        }
        let ripple = geometry.ripple();
        if ripple.get() > bound.get() {
            return Err(StftError::RippleAboveBound {
                length,
                hop,
                ripple,
                bound,
            });
        }
        Ok(Self(geometry))
    }

    /// The geometry: the window length, the hop, the window and the sample rate.
    #[must_use]
    pub const fn geometry(self) -> StftGeometry {
        self.0
    }

    /// The window length, in [`Samples`].
    #[must_use]
    pub const fn length(self) -> Samples {
        self.0.length()
    }

    /// The hop, in [`Samples`]: a divisor of the length.
    #[must_use]
    pub const fn hop(self) -> Samples {
        self.0.hop()
    }
}

/// The saved form of a [`ColaGeometry`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "ColaGeometry")]
struct ColaGeometryForm {
    geometry: StftGeometry,
    ripple_bound: Normalized,
}

#[cfg(feature = "serde")]
impl serde::Serialize for ColaGeometry {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let ripple = self.0.ripple().get().max(EXACT_RIPPLE);
        ColaGeometryForm {
            geometry: self.0,
            ripple_bound: Normalized::clamped(ripple),
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ColaGeometry {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let ColaGeometryForm {
            geometry,
            ripple_bound,
        } = ColaGeometryForm::deserialize(deserializer)?;
        Self::within(geometry, ripple_bound).map_err(serde::de::Error::custom)
    }
}

impl AsRef<StftGeometry> for ColaGeometry {
    fn as_ref(&self) -> &StftGeometry {
        &self.0
    }
}

impl From<ColaGeometry> for StftGeometry {
    fn from(cola: ColaGeometry) -> Self {
        cola.0
    }
}

#[cfg(test)]
mod tests;
