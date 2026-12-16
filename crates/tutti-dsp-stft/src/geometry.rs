//! The geometry of a short-time Fourier transform: window length, hop size, window and rate.

use tutti_dsp_window::{CosineWindow, Window};
use tutti_spectrum::{Bin, ColumnCount, ColumnIndex, FrameCount};
use tutti_units::{Hz, Latency, Real, SampleRate, Samples, Unit};

use crate::StftError;

/// The length `M` of an analysis window: at least one sample.
///
/// [`new`](Self::new) refuses zero and never clamps. The transform is `M` points long (no
/// zero-padding), so this is also the FFT size.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(what = "a window of at least one sample", valid = |raw| raw.get() > 0))]
pub struct WindowLength(Samples);

/// The hop size `R` of an STFT, the frames' advance: at least one sample.
///
/// [`new`](Self::new) refuses zero, which would never advance, and never clamps.
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(what = "a hop of at least one sample", valid = |raw| raw.get() > 0))]
pub struct HopSize(Samples);

/// Window length, hop size, window and sample rate of an STFT, valid together by construction.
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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StftGeometry {
    length: WindowLength,
    hop: HopSize,
    rate: SampleRate,
    window: CosineWindow,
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
            window: CosineWindow::HANN,
        }
    }

    /// The same geometry with the window `window`.
    ///
    /// Not re-checked: a geometry that is constant-overlap-add for one window may not be for
    /// another (Blackman needs an overlap of 8 where Hann needs 4). Convert to [`ColaGeometry`]
    /// when the result must invert.
    #[must_use]
    pub const fn with_window(mut self, window: CosineWindow) -> Self {
        self.window = window;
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
    pub const fn window(self) -> CosineWindow {
        self.window
    }

    /// Whether the squared window sums to a constant at this hop: the hop divides the length and
    /// the overlap `length / hop` reaches the window's
    /// [`cola_overlap`](Window::cola_overlap) (after Smith, "Weighted Overlap Add": with the analysis
    /// and the synthesis window the same, the condition is on the squared window).
    #[must_use]
    pub fn is_cola(self) -> bool {
        let (length, hop) = (self.length().get(), self.hop().get());
        length.is_multiple_of(hop) && length / hop >= self.window.cola_overlap()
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
    #[must_use]
    pub fn latency(self) -> Latency {
        Latency::new(self.length())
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
    /// Smith, *Spectral Audio Signal Processing*, "Spectrum Analysis of Sinusoids"), so dividing by it puts every window and length on one
    /// scale.
    #[must_use]
    pub fn magnitude_gain(self) -> f64 {
        self.window.coherent_gain() * self.length().get() as f64
    }
}

/// A geometry an inverse transform accepts: the squared window is constant-overlap-add.
///
/// After Smith, "Weighted Overlap Add" and "PSF and Weighted Overlap Add" (a window `w` applied
/// twice, to analyse and to synthesise, adds up to a constant when the squared window does): the
/// window `w` at hop `R` satisfies `sum_m w^2(n - mR) = constant` when the hop divides the length and the overlap `length / hop`
/// reaches the window's [`cola_overlap`](Window::cola_overlap). Then the overlap-add of frames
/// that were windowed twice, once to analyse and once to synthesise, is the input.
/// `ColaGeometry::try_from(geometry)` checks it, and [`StftGeometry::from`] gives the geometry
/// back.
///
/// # Errors
///
/// [`StftError::HopExceedsWindow`] when the frames do not overlap, and
/// [`StftError::NotConstantOverlapAdd`] when the hop does not divide the length at the overlap
/// the window needs.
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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColaGeometry(StftGeometry);

impl TryFrom<StftGeometry> for ColaGeometry {
    type Error = StftError;

    fn try_from(geometry: StftGeometry) -> Result<Self, StftError> {
        let (length, hop) = (geometry.length(), geometry.hop());
        if hop > length {
            return Err(StftError::HopExceedsWindow { length, hop });
        }
        if !geometry.is_cola() {
            return Err(StftError::NotConstantOverlapAdd {
                length,
                hop,
                window: geometry.window,
                overlap: geometry.window.cola_overlap(),
            });
        }
        Ok(Self(geometry))
    }
}

impl ColaGeometry {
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
