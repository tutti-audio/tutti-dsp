use alloc::vec;
use alloc::vec::Vec;

use tutti_dsp_window::{CosineWindow, KaiserWindow, Window};
use tutti_spectrum::{Bin, ColumnCount, ColumnIndex, FrameCount};
use tutti_units::{Hz, Latency, Normalized, Real, SampleRate, Samples, Unit};

use crate::StftError;

/// The length of one frame, in samples: at least one.
///
/// The transform of a frame is exactly this long, so it is also the FFT size. A longer window tells
/// close frequencies apart, and places them less precisely in time.
///
/// [`new`](Self::new) returns `None` for zero.
///
/// # Examples
///
/// ```
/// use tutti_dsp_stft::WindowLength;
/// use tutti_units::Samples;
///
/// assert!(WindowLength::new(Samples::new(1_024)).is_some());
/// assert!(WindowLength::new(Samples::new(0)).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Unit)]
#[unit(range(what = "a window of at least one sample", valid = |raw| raw.get() > 0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct WindowLength(Samples);

/// The hop: how many samples later each frame starts than the one before, at least one.
///
/// A hop shorter than the window makes frames overlap. [`new`](Self::new) returns `None` for zero,
/// which would never advance.
///
/// # Examples
///
/// ```
/// use tutti_dsp_stft::HopSize;
/// use tutti_units::Samples;
///
/// assert!(HopSize::new(Samples::new(256)).is_some());
/// assert!(HopSize::new(Samples::new(0)).is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Unit)]
#[unit(range(what = "a hop of at least one sample", valid = |raw| raw.get() > 0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct HopSize(Samples);

/// The overlaps a hop search tries, as [`Window::cola_overlap`] does: powers of two from 1 to 16.
const OVERLAPS: [usize; 5] = [1, 2, 4, 8, 16];

/// The ripple under which a squared window counts as constant-overlap-add: the rounding of the sum,
/// as the `1e-9` that [`Window::cola_overlap`] accepts.
const EXACT_RIPPLE: f64 = 1e-9;

/// The curve each frame is multiplied by before its transform.
///
/// A frame cut straight out of a signal has sharp ends, which show up as frequencies the signal
/// does not have. A window fades both ends to reduce this.
///
/// The two kinds differ in how their overlapping copies add up. A cosine window adds up exactly at
/// the overlap of its [`cola_overlap`](Window::cola_overlap). A Kaiser window never does, so its
/// hop is chosen by the [`ripple`](StftGeometry::ripple) left ([`StftGeometry::hop_within`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum StftWindow {
    /// A cosine window, such as Hann, Hamming or Blackman.
    Cosine(CosineWindow),
    /// A Kaiser window, whose `beta` trades a sharper peak for lower leakage.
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

/// The window length, hop, window shape and sample rate of a short-time Fourier transform.
///
/// Start here to turn a frequency into a bin number and back, or to size buffers. A bin is one of
/// the evenly spaced frequencies a frame is measured at, `rate / length` apart.
///
/// A geometry may have any length and hop. Turning the frames back into a signal needs more of
/// them, which [`ColaGeometry`] checks.
///
/// # Examples
///
/// At 48 kHz with a 1024-sample window, a bin is 46.875 Hz wide, so a 1.5 kHz sine is on bin 32:
///
/// ```
/// use tutti_dsp_stft::{HopSize, StftGeometry, StftWindow, WindowLength};
/// use tutti_dsp_window::CosineWindow;
/// use tutti_spectrum::{ColumnIndex, FrameCount};
/// use tutti_units::{Hz, Latency, SampleRate, Samples};
///
/// let geometry = StftGeometry::new(
///     SampleRate::new(48_000.0).unwrap(),
///     WindowLength::new(Samples::new(1_024)).unwrap(),
///     HopSize::new(Samples::new(256)).unwrap(),
/// );
/// assert_eq!(geometry.length(), Samples::new(1_024));
/// assert_eq!(geometry.hop(), Samples::new(256));
/// assert_eq!(geometry.sample_rate().get(), 48_000.0);
/// assert_eq!(geometry.window(), StftWindow::Cosine(CosineWindow::HANN));
/// // A frame is only ready once its last sample is in: one window of delay.
/// assert_eq!(Some(geometry.latency()), Latency::new(Samples::new(1_024)));
///
/// assert_eq!(geometry.bins().get(), 513);
/// assert_eq!(geometry.bin_of(Hz::new(1_500.0)), 32.0);
/// assert_eq!(geometry.bin_frequency(ColumnIndex::new(32)), Hz::new(1_500.0));
/// assert_eq!(geometry.frequency_of(32.5), Hz::new(1_523.4375));
///
/// // 4096 samples make 13 whole frames, and 13 frames span 4096 samples.
/// assert_eq!(geometry.frames_for(Samples::new(4_096)), FrameCount::new(13));
/// assert_eq!(geometry.output_len(FrameCount::new(13)), Samples::new(4_096));
///
/// // A Hann window passes half a constant, so a full-scale constant reads 512.
/// assert_eq!(geometry.magnitude_gain(), 512.0);
/// assert!(geometry.is_cola());
/// ```
///
/// # Serialization
///
/// With the `serde` feature a geometry saves its length, hop, rate and window, and any combination
/// loads. A cosine window that is none of the named ones cannot be saved.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StftGeometry {
    length: WindowLength,
    hop: HopSize,
    rate: SampleRate,
    window: StftWindow,
}

impl StftGeometry {
    /// Creates a geometry with the Hann window.
    ///
    /// Any length and hop are accepted, including a hop wider than the window: a display may skip
    /// audio between frames. Such a geometry can analyse but [`ColaGeometry`] refuses it.
    ///
    /// See [`StftGeometry`] for an example.
    #[must_use]
    pub const fn new(rate: SampleRate, length: WindowLength, hop: HopSize) -> Self {
        Self {
            length,
            hop,
            rate,
            window: StftWindow::Cosine(CosineWindow::HANN),
        }
    }

    /// Returns the geometry with another window.
    ///
    /// The overlap needed depends on the window, so this can change whether
    /// [`is_cola`](Self::is_cola) is true.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_stft::{HopSize, StftGeometry, WindowLength};
    /// use tutti_dsp_window::CosineWindow;
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let hann = StftGeometry::new(
    ///     SampleRate::new(48_000.0).unwrap(),
    ///     WindowLength::new(Samples::new(1_024)).unwrap(),
    ///     HopSize::new(Samples::new(256)).unwrap(),
    /// );
    /// assert!(hann.is_cola());
    /// // Blackman needs an overlap of 8, and this hop gives 4.
    /// assert!(!hann.with_window(CosineWindow::BLACKMAN).is_cola());
    /// ```
    #[must_use]
    pub fn with_window(mut self, window: impl Into<StftWindow>) -> Self {
        self.window = window.into();
        self
    }

    /// Returns the window length, which is also the FFT size.
    ///
    /// See [`StftGeometry`] for an example.
    #[must_use]
    pub const fn length(self) -> Samples {
        self.length.get()
    }

    /// Returns the hop.
    ///
    /// See [`StftGeometry`] for an example.
    #[must_use]
    pub const fn hop(self) -> Samples {
        self.hop.get()
    }

    /// Returns the sample rate, which sets how many hertz a bin is worth.
    ///
    /// See [`StftGeometry`] for an example.
    #[must_use]
    pub const fn sample_rate(self) -> SampleRate {
        self.rate
    }

    /// Returns the window.
    ///
    /// See [`StftGeometry`] for an example.
    #[must_use]
    pub const fn window(self) -> StftWindow {
        self.window
    }

    /// Returns whether the overlapping windows add up to a constant at this hop.
    ///
    /// This is "constant overlap-add", COLA. It holds when the hop divides the length and the
    /// overlap `length / hop` reaches the window's [`cola_overlap`](Window::cola_overlap). The sum
    /// is of the squared window, since the window is applied both before the transform and after
    /// it.
    ///
    /// A Kaiser window has no such overlap. It passes only where its [`ripple`](Self::ripple) is
    /// under `1e-9` at a hop that divides the length.
    ///
    /// See [`StftGeometry`] for an example.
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

    /// Returns how far the overlapping squared windows are from adding up to a constant.
    ///
    /// The figure is `(max - min) / max` of the sum over one hop, from 0 to 1. Zero means an exact
    /// sum. One means the sum reaches zero somewhere, as when the hop is wider than the window.
    ///
    /// `Stft` still returns its input unchanged when nothing edits the bins. The ripple is
    /// how much the gain of an edit varies across a hop.
    ///
    /// It allocates, so call it outside the audio thread. See [`hop_within`](Self::hop_within) for
    /// an example that uses it.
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

    /// Finds the widest hop whose [`ripple`](Self::ripple) is at most `bound`.
    ///
    /// The hops tried divide the length into 1, 2, 4, 8 or 16. `None` means none of them is flat
    /// enough. The geometry's own hop is not read. It allocates, so call it outside the audio
    /// thread.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_stft::{HopSize, StftGeometry, WindowLength};
    /// use tutti_dsp_window::{KaiserBeta, KaiserWindow};
    /// use tutti_units::{Normalized, SampleRate, Samples};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::new(48_000.0).unwrap(),
    ///     WindowLength::new(Samples::new(1_024)).unwrap(),
    ///     HopSize::new(Samples::new(1_024)).unwrap(),
    /// )
    /// .with_window(KaiserWindow::new(KaiserBeta::new(8.0).unwrap()));
    ///
    /// let hop = geometry.hop_within(Normalized::new(1e-3).unwrap()).unwrap();
    /// assert_eq!(hop.get(), Samples::new(128));
    /// ```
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

    /// Returns the number of bins in one frame, `length / 2 + 1`.
    ///
    /// They run from 0 Hz to half the sample rate, the highest frequency sampled audio can carry.
    ///
    /// See [`StftGeometry`] for an example.
    #[must_use]
    pub fn bins(self) -> ColumnCount<Bin> {
        ColumnCount::of_real_dft(self.length())
    }

    /// Returns the frequency at the centre of `bin`, `bin * rate / length`.
    ///
    /// See [`StftGeometry`] for an example.
    #[must_use]
    pub fn bin_frequency(self, bin: ColumnIndex<Bin>) -> Hz {
        self.frequency_of(bin.get() as f64)
    }

    /// Returns the bin a frequency falls on, as a fraction.
    ///
    /// A whole number is the centre of a bin. A tone between two bins gives a number between
    /// theirs.
    ///
    /// See [`StftGeometry`] for an example.
    #[must_use]
    pub fn bin_of(self, frequency: Hz) -> f64 {
        frequency.get() * self.length().get() as f64 / self.rate.get()
    }

    /// Returns the frequency of a fractional bin, the inverse of [`bin_of`](Self::bin_of).
    ///
    /// See [`StftGeometry`] for an example.
    #[must_use]
    pub fn frequency_of(self, bin: f64) -> Hz {
        Hz::new(bin * self.rate.get() / self.length().get() as f64)
    }

    /// Returns how many whole frames fit in `len` samples.
    ///
    /// It is 0 when `len` is shorter than the window. See [`StftGeometry`] for an example.
    #[must_use]
    pub fn frames_for(self, len: Samples) -> FrameCount {
        FrameCount::fitting(len, self.length(), self.hop())
    }

    /// Returns how many samples `frames` overlapping frames span, `(frames - 1) * hop + length`.
    ///
    /// No frames span nothing. See [`StftGeometry`] for an example.
    #[must_use]
    pub fn output_len(self, frames: FrameCount) -> Samples {
        match frames.get() {
            0 => Samples::new(0),
            n => Samples::new((n - 1) * self.hop().get() + self.length().get()),
        }
    }

    /// Returns the delay of turning a signal into frames and back: one window.
    ///
    /// A frame cannot be transformed before its last sample arrives. See [`StftGeometry`] for an
    /// example.
    ///
    /// # Panics
    ///
    /// Panics if the window is longer than `u32::MAX` samples, far past what an FFT can allocate.
    #[must_use]
    pub fn latency(self) -> Latency {
        Latency::new(self.length())
            .expect("a window is far under 2^32 frames, as its FFT must fit in memory")
    }

    /// Returns the window as `length` multipliers.
    ///
    /// It allocates, so call it outside the audio thread.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_stft::{HopSize, StftGeometry, WindowLength};
    /// use tutti_units::{SampleRate, Samples};
    ///
    /// let geometry = StftGeometry::new(
    ///     SampleRate::new(48_000.0).unwrap(),
    ///     WindowLength::new(Samples::new(1_024)).unwrap(),
    ///     HopSize::new(Samples::new(256)).unwrap(),
    /// );
    /// let hann = geometry.window_coefficients::<f64>();
    /// assert_eq!(hann.len(), 1_024);
    /// // A Hann window starts at zero and peaks in the middle.
    /// assert_eq!((hann[0], hann[512]), (0.0, 1.0));
    /// ```
    #[must_use]
    pub fn window_coefficients<F: Real>(self) -> Vec<F> {
        self.window
            .coefficients(self.length().get())
            .into_iter()
            .map(F::from_design)
            .collect()
    }

    /// Returns the bin size a constant signal of 1 reads: the window's average times the length.
    ///
    /// A sine of amplitude `A` on a bin centre reads `A / 2` times this. Divide by it to compare
    /// readings from different windows. See [`StftGeometry`] for an example.
    #[must_use]
    pub fn magnitude_gain(self) -> f64 {
        self.window.coherent_gain() * self.length().get() as f64
    }
}

/// A [`StftGeometry`] whose frames can be turned back into the signal.
///
/// The streaming types take this rather than a `StftGeometry`. After the inverse transform, each
/// frame is windowed again and added to its neighbours. That returns the signal when the squared
/// windows add up to a constant, or nearly so.
///
/// Build one with `try_from` for an exact sum, or with [`within`](Self::within) to allow a small
/// ripple.
///
/// # Errors
///
/// `try_from` returns [`StftError::HopExceedsWindow`] when the frames do not overlap. It returns
/// [`StftError::NotConstantOverlapAdd`] when a cosine window does not add up at this hop. A Kaiser
/// window is accepted only where its ripple is at rounding, and otherwise refused as
/// [`within`](Self::within) refuses it.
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
/// let cola = ColaGeometry::try_from(geometry(256))?;
/// assert_eq!(cola.geometry(), geometry(256));
/// assert_eq!((cola.length(), cola.hop()), (Samples::new(1_024), Samples::new(256)));
/// // A Hann window needs an overlap of 4: a hop of 512 ripples.
/// assert!(ColaGeometry::try_from(geometry(512)).is_err());
/// # Ok::<(), tutti_dsp_stft::StftError>(())
/// ```
///
/// # Serialization
///
/// With the `serde` feature it saves the [`StftGeometry`] and a ripple bound: its own ripple, or
/// `1e-9` if smaller. Loading checks them as [`within`](Self::within) does and reports its error.
/// Saving allocates.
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
    /// Accepts a geometry whose [`ripple`](StftGeometry::ripple) is at most `bound`.
    ///
    /// Use it for a Kaiser window, or when a small ripple is acceptable. The signal still comes
    /// back unchanged when no bin is edited. It allocates, so call it outside the audio thread.
    ///
    /// # Errors
    ///
    /// Returns [`StftError::HopExceedsWindow`] when the frames do not overlap,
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

    /// Returns the underlying geometry.
    ///
    /// See [`ColaGeometry`] for an example.
    #[must_use]
    pub const fn geometry(self) -> StftGeometry {
        self.0
    }

    /// Returns the window length.
    ///
    /// See [`ColaGeometry`] for an example.
    #[must_use]
    pub const fn length(self) -> Samples {
        self.0.length()
    }

    /// Returns the hop, which divides the length.
    ///
    /// See [`ColaGeometry`] for an example.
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
