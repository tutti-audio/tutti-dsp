use alloc::vec;
use alloc::vec::Vec;

use tutti_spectrum::{Bin, ColumnCount, Complex, FrameCount, GridError, Spectrum, magnitude};
use tutti_units::Real;

use crate::hpss::{MaskError, is_magnitude};

/// How loud the noise is in each bin: a fingerprint of the noise to remove.
///
/// Record a stretch where only the noise can be heard, and average it with a [`NoiseAverager`].
///
/// The sizes are on the scale of the frames they are compared with, so use the same window and
/// length for both. A profile of zeros means no noise, and every gain is then 1.
///
/// With the `serde` feature it saves as a list of numbers, and loading refuses a negative or
/// non-finite one.
#[derive(Clone, Debug, PartialEq)]
pub struct NoiseProfile<F> {
    magnitudes: Vec<F>,
}

impl<F: Real> NoiseProfile<F> {
    /// Creates a profile of no noise over `bins` bins. It allocates.
    ///
    /// See [`from_magnitudes`](Self::from_magnitudes) for an example.
    #[must_use]
    pub fn silent(bins: ColumnCount<Bin>) -> Self {
        Self {
            magnitudes: vec![F::ZERO; bins.get()],
        }
    }

    /// Creates a profile with the given size in each bin. It allocates.
    ///
    /// # Errors
    ///
    /// Returns [`MaskError::NotAMagnitude`] (frame 0) for a negative or non-finite value.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_spectral_mask::NoiseProfile;
    /// use tutti_spectrum::{Bin, ColumnCount, Spectrum};
    ///
    /// let measured = NoiseProfile::from_magnitudes(Spectrum::new(&[1.0f64, 2.0]))?;
    /// let mut current = NoiseProfile::silent(ColumnCount::<Bin>::new(2));
    /// current.copy_from(&measured)?;
    /// assert_eq!(current.as_spectrum().as_slice(), [1.0, 2.0]);
    /// assert!(NoiseProfile::from_magnitudes(Spectrum::new(&[-1.0f64])).is_err());
    /// # Ok::<(), tutti_dsp_spectral_mask::MaskError>(())
    /// ```
    pub fn from_magnitudes(magnitudes: Spectrum<'_, F, Bin>) -> Result<Self, MaskError> {
        if let Some(bin) = magnitudes.iter().position(|&v| !is_magnitude(v)) {
            return Err(MaskError::NotAMagnitude { frame: 0, bin });
        }
        Ok(Self {
            magnitudes: magnitudes.as_slice().to_vec(),
        })
    }

    /// Returns the noise size in each bin.
    #[must_use]
    pub fn as_spectrum(&self) -> Spectrum<'_, F, Bin> {
        Spectrum::new(&self.magnitudes)
    }

    /// Returns the number of bins.
    #[must_use]
    pub fn bins(&self) -> ColumnCount<Bin> {
        ColumnCount::new(self.magnitudes.len())
    }

    /// The magnitudes, for a source that writes them each frame.
    pub(super) fn magnitudes_mut(&mut self) -> &mut [F] {
        &mut self.magnitudes
    }

    /// Copies `other` into this profile. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`MaskError::Shape`] when the bin counts differ. Nothing is copied then.
    ///
    /// See [`from_magnitudes`](Self::from_magnitudes) for an example.
    pub fn copy_from(&mut self, other: &Self) -> Result<(), MaskError> {
        if other.magnitudes.len() != self.magnitudes.len() {
            return Err(GridError::Width {
                axis: "bin",
                expected: self.magnitudes.len(),
                found: other.magnitudes.len(),
            }
            .into());
        }
        self.magnitudes.copy_from_slice(&other.magnitudes);
        Ok(())
    }
}

#[cfg(feature = "serde")]
impl<F: Real + serde::Serialize> serde::Serialize for NoiseProfile<F> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.magnitudes.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, F: Real + serde::Deserialize<'de>> serde::Deserialize<'de> for NoiseProfile<F> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let magnitudes = Vec::<F>::deserialize(deserializer)?;
        Self::from_magnitudes(Spectrum::new(&magnitudes)).map_err(serde::de::Error::custom)
    }
}

/// Averages frames of noise into a [`NoiseProfile`].
///
/// It allocates in [`new`](Self::new) and never after.
///
/// # Examples
///
/// ```
/// use tutti_dsp_spectral_mask::NoiseAverager;
/// use tutti_spectrum::{Bin, ColumnCount, Spectrum};
///
/// let mut averager = NoiseAverager::<f64>::new(ColumnCount::<Bin>::new(2));
/// averager.add(Spectrum::new(&[1.0, 4.0])).unwrap();
/// averager.add(Spectrum::new(&[3.0, 0.0])).unwrap();
/// let profile = averager.to_profile();
/// assert_eq!(profile.as_spectrum().as_slice(), [2.0, 2.0]);
/// ```
#[derive(Clone, Debug)]
pub struct NoiseAverager<F> {
    sums: Vec<f64>,
    frames: usize,
    marker: core::marker::PhantomData<F>,
}

impl<F: Real> NoiseAverager<F> {
    /// Creates an averager for frames of `bins` bins. It allocates.
    ///
    /// See [`NoiseAverager`] for an example.
    #[must_use]
    pub fn new(bins: ColumnCount<Bin>) -> Self {
        Self {
            sums: vec![0.0; bins.get()],
            frames: 0,
            marker: core::marker::PhantomData,
        }
    }

    /// Returns the number of frames added.
    #[must_use]
    pub fn frames(&self) -> FrameCount {
        FrameCount::new(self.frames)
    }

    /// Forgets every frame.
    pub fn reset(&mut self) {
        self.sums.fill(0.0);
        self.frames = 0;
    }

    /// Adds one frame of noise sizes. It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`MaskError::Shape`] when the bin count differs, and [`MaskError::NotAMagnitude`]
    /// (frame 0) for a negative or non-finite value, or one that would take its bin's sum out of
    /// range. Nothing is added then.
    ///
    /// See [`NoiseAverager`] for an example.
    pub fn add(&mut self, magnitudes: Spectrum<'_, F, Bin>) -> Result<(), MaskError> {
        if magnitudes.len().get() != self.sums.len() {
            return Err(GridError::Width {
                axis: "bin",
                expected: self.sums.len(),
                found: magnitudes.len().get(),
            }
            .into());
        }
        if let Some(bin) = self
            .sums
            .iter()
            .zip(magnitudes.iter())
            .position(|(&sum, &v)| !(is_magnitude(v) && (sum + v.into()).is_finite()))
        {
            return Err(MaskError::NotAMagnitude { frame: 0, bin });
        }
        for (sum, &m) in self.sums.iter_mut().zip(magnitudes.iter()) {
            *sum += m.into();
        }
        self.frames += 1;
        Ok(())
    }

    /// Adds one frame straight from a transform, taking the size of each complex bin.
    ///
    /// It allocates nothing.
    ///
    /// # Errors
    ///
    /// Returns [`MaskError::Shape`] when the bin count differs, and [`MaskError::NotAMagnitude`]
    /// for a non-finite bin, one whose size is not finite in `F`, or one that would take its
    /// bin's sum out of range. Nothing is added then.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_spectral_mask::NoiseAverager;
    /// use tutti_spectrum::{Bin, ColumnCount, Complex, Spectrum};
    ///
    /// let mut averager = NoiseAverager::<f64>::new(ColumnCount::<Bin>::new(1));
    /// averager.add_spectrum(Spectrum::new(&[Complex::new(3.0, 4.0)]))?;
    /// assert_eq!(averager.to_profile().as_spectrum().as_slice(), [5.0]);
    /// # Ok::<(), tutti_dsp_spectral_mask::MaskError>(())
    /// ```
    pub fn add_spectrum(&mut self, bins: Spectrum<'_, Complex<F>, Bin>) -> Result<(), MaskError> {
        if bins.len().get() != self.sums.len() {
            return Err(GridError::Width {
                axis: "bin",
                expected: self.sums.len(),
                found: bins.len().get(),
            }
            .into());
        }
        // A non-finite part gives a non-finite size.
        if let Some(bin) = self.sums.iter().zip(bins.iter()).position(|(&sum, &c)| {
            let size = magnitude(c);
            // `F::MAX` is the largest size `F` holds, and `from_design` would cut to it.
            !(size <= F::MAX.into() && (sum + size).is_finite())
        }) {
            return Err(MaskError::NotAMagnitude { frame: 0, bin });
        }
        for (sum, &c) in self.sums.iter_mut().zip(bins.iter()) {
            *sum += magnitude(c);
        }
        self.frames += 1;
        Ok(())
    }

    /// Writes the average into `profile`. It allocates nothing.
    ///
    /// With no frames added, the profile is all zeros.
    ///
    /// # Errors
    ///
    /// Returns [`MaskError::Shape`] when the bin counts differ.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_spectral_mask::{NoiseAverager, NoiseProfile};
    /// use tutti_spectrum::{Bin, ColumnCount, Spectrum};
    ///
    /// let bins = ColumnCount::<Bin>::new(1);
    /// let mut averager = NoiseAverager::<f64>::new(bins);
    /// let mut profile = NoiseProfile::silent(bins);
    /// averager.add(Spectrum::new(&[2.0]))?;
    /// averager.write_profile(&mut profile)?;
    /// assert_eq!(profile.as_spectrum().as_slice(), [2.0]);
    /// # Ok::<(), tutti_dsp_spectral_mask::MaskError>(())
    /// ```
    pub fn write_profile(&self, profile: &mut NoiseProfile<F>) -> Result<(), MaskError> {
        if profile.magnitudes.len() != self.sums.len() {
            return Err(GridError::Width {
                axis: "bin",
                expected: self.sums.len(),
                found: profile.magnitudes.len(),
            }
            .into());
        }
        let count = self.frames.max(1) as f64;
        for (m, &sum) in profile.magnitudes.iter_mut().zip(&self.sums) {
            *m = F::from_design(sum / count);
        }
        Ok(())
    }

    /// Returns the average as a new profile. It allocates.
    #[must_use]
    pub fn to_profile(&self) -> NoiseProfile<F> {
        let mut profile = NoiseProfile::silent(ColumnCount::new(self.sums.len()));
        // The profile has the averager's bins, so it cannot refuse.
        let _ = self.write_profile(&mut profile);
        profile
    }
}
