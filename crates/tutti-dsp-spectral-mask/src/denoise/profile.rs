//! The noise profile: the average magnitude of each bin over frames of noise.

use alloc::vec;
use alloc::vec::Vec;

use tutti_spectrum::{Bin, ColumnCount, Complex, FrameCount, GridError, Spectrum, magnitude};
use tutti_units::Real;

use crate::hpss::{MaskError, is_magnitude};

/// The magnitude of the noise in each bin: what a [`GainRule`](super::GainRule) takes the noisy
/// frame's magnitude against.
///
/// It is on the scale of the frames it is compared with: the magnitude of the bins of the same
/// transform (the same window and length), so a profile captured with one geometry is not for
/// another. A profile of zeros is no noise, and every gain is 1.
///
/// With the `serde` feature a profile saves as the list of its magnitudes and is read back through
/// [`from_magnitudes`](Self::from_magnitudes), which refuses a negative or non-finite one.
#[derive(Clone, Debug, PartialEq)]
pub struct NoiseProfile<F> {
    magnitudes: Vec<F>,
}

impl<F: Real> NoiseProfile<F> {
    /// A profile of no noise over `bins` bins. It allocates.
    #[must_use]
    pub fn silent(bins: ColumnCount<Bin>) -> Self {
        Self {
            magnitudes: vec![F::ZERO; bins.get()],
        }
    }

    /// The profile with the magnitude `magnitudes` in each bin. It allocates.
    ///
    /// # Errors
    ///
    /// [`MaskError::NotAMagnitude`] (frame 0) for a negative or non-finite value.
    pub fn from_magnitudes(magnitudes: Spectrum<'_, F, Bin>) -> Result<Self, MaskError> {
        if let Some(bin) = magnitudes.iter().position(|&v| !is_magnitude(v)) {
            return Err(MaskError::NotAMagnitude { frame: 0, bin });
        }
        Ok(Self {
            magnitudes: magnitudes.as_slice().to_vec(),
        })
    }

    /// The magnitude of each bin.
    #[must_use]
    pub fn as_spectrum(&self) -> Spectrum<'_, F, Bin> {
        Spectrum::new(&self.magnitudes)
    }

    /// The bins of the profile.
    #[must_use]
    pub fn bins(&self) -> ColumnCount<Bin> {
        ColumnCount::new(self.magnitudes.len())
    }

    /// The magnitudes, for a source that writes them each frame.
    pub(super) fn magnitudes_mut(&mut self) -> &mut [F] {
        &mut self.magnitudes
    }

    /// Copies `other` over this profile; it has the same bins. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`MaskError::Shape`] when `other` has a different number of bins. Nothing is copied then.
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

/// The average magnitude of each bin over the frames of noise it is given: it collects a
/// [`NoiseProfile`]. It allocates in [`new`](Self::new) and never after.
///
/// ```
/// use tutti_dsp_spectral_mask::NoiseAverager;
/// use tutti_spectrum::{Bin, ColumnCount, Spectrum};
///
/// let mut averager = NoiseAverager::<f64>::new(ColumnCount::<Bin>::new(2));
/// averager.add(Spectrum::new(&[1.0, 4.0])).unwrap();
/// averager.add(Spectrum::new(&[3.0, 0.0])).unwrap();
/// let profile = averager.profile();
/// assert_eq!(profile.as_spectrum().as_slice(), [2.0, 2.0]);
/// ```
#[derive(Clone, Debug)]
pub struct NoiseAverager<F> {
    sums: Vec<f64>,
    frames: usize,
    marker: core::marker::PhantomData<F>,
}

impl<F: Real> NoiseAverager<F> {
    /// An averager of frames of `bins` bins, with no frames yet. It allocates.
    #[must_use]
    pub fn new(bins: ColumnCount<Bin>) -> Self {
        Self {
            sums: vec![0.0; bins.get()],
            frames: 0,
            marker: core::marker::PhantomData,
        }
    }

    /// The frames added so far.
    #[must_use]
    pub fn frames(&self) -> FrameCount {
        FrameCount::new(self.frames)
    }

    /// Forgets every frame.
    pub fn reset(&mut self) {
        self.sums.fill(0.0);
        self.frames = 0;
    }

    /// Adds a frame of noise magnitudes. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`MaskError::Shape`] when the frame has a different number of bins, and
    /// [`MaskError::NotAMagnitude`] (frame 0) for a negative or non-finite value. Nothing is added
    /// then.
    pub fn add(&mut self, magnitudes: Spectrum<'_, F, Bin>) -> Result<(), MaskError> {
        if magnitudes.len().get() != self.sums.len() {
            return Err(GridError::Width {
                axis: "bin",
                expected: self.sums.len(),
                found: magnitudes.len().get(),
            }
            .into());
        }
        if let Some(bin) = magnitudes.iter().position(|&v| !is_magnitude(v)) {
            return Err(MaskError::NotAMagnitude { frame: 0, bin });
        }
        for (sum, &m) in self.sums.iter_mut().zip(magnitudes.iter()) {
            *sum += m.into();
        }
        self.frames += 1;
        Ok(())
    }

    /// Adds the magnitudes of a frame of a transform. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`MaskError::Shape`] when the frame has a different number of bins, and
    /// [`MaskError::NotAMagnitude`] for a non-finite bin. Nothing is added then.
    pub fn add_spectrum(&mut self, bins: Spectrum<'_, Complex<F>, Bin>) -> Result<(), MaskError> {
        if bins.len().get() != self.sums.len() {
            return Err(GridError::Width {
                axis: "bin",
                expected: self.sums.len(),
                found: bins.len().get(),
            }
            .into());
        }
        if let Some(bin) = bins
            .iter()
            .position(|c| !(c.re.is_finite() && c.im.is_finite()))
        {
            return Err(MaskError::NotAMagnitude { frame: 0, bin });
        }
        for (sum, &c) in self.sums.iter_mut().zip(bins.iter()) {
            *sum += magnitude(c);
        }
        self.frames += 1;
        Ok(())
    }

    /// Writes the average to `profile`, which has the same bins; a profile of no frames is
    /// silent. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`MaskError::Shape`] when `profile` has a different number of bins.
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

    /// The average as a new profile. It allocates.
    #[must_use]
    pub fn profile(&self) -> NoiseProfile<F> {
        let mut profile = NoiseProfile::silent(ColumnCount::new(self.sums.len()));
        // The profile has the averager's bins, so it cannot refuse.
        let _ = self.write_profile(&mut profile);
        profile
    }
}
