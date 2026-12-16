//! Mel-frequency cepstral coefficients of one magnitude spectrum.
//!
//! The mel energies of the spectrum ([`MelFilterbank::process`]), their natural logarithm, then the
//! orthonormal [`Dct2`], keeping the first coefficients (Davis and Mermelstein, 1980).
//!
//! # The log floor
//!
//! An energy under `1e-12` of the mean band energy counts as that much (-120 dB, the relative
//! floor of [`spectral_flatness`](crate::spectral_flatness)), so an empty band does not send the
//! logarithm to minus infinity, and the floor follows the level: a quiet frame reads the same as a
//! loud one. A silent spectrum, or one with a NaN or infinite magnitude, has no shape and reads
//! all zero.
//!
//! # Properties
//!
//! Scaling the magnitudes by `g` adds `ln(g^2)` to every log energy, which the DCT puts in
//! coefficient 0 alone (`sqrt(N) ln(g^2)` for `N` bands) and leaves the others unchanged, so
//! coefficients 1.. do not depend on level. A bank whose weights are
//! [`Sum`](crate::MelNorm::Sum)-normalised turns a flat spectrum of magnitude `a` into `N` equal
//! energies `a^2`, so its coefficients 1.. are exactly zero.

use alloc::vec;
use alloc::vec::Vec;

use tutti_spectrum::{Bin, Coefficient, ColumnCount, GridError, Spectrum, SpectrumMut};
use tutti_units::Real;

use crate::spectral::RELATIVE_POWER_FLOOR;
use crate::{Dct2, Dct2Error, MelFilterbank};

/// Computes mel-frequency cepstral coefficients (MFCCs), a compact description of the shape of a
/// spectrum.
///
/// For each magnitude spectrum it applies a [`MelFilterbank`], takes the natural logarithm of each
/// band's energy and applies the orthonormal [`Dct2`], keeping the first coefficients (after Davis
/// and Mermelstein, 1980). Coefficient 0 follows the overall level and the others do not, as the
/// module text says; a silent spectrum gives all zeros.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analysis::{MelConfig, MelFilterbank, MelNorm, Mfcc};
/// use tutti_spectrum::{Band, Bin, Coefficient, ColumnCount, Spectrum, SpectrumMut};
/// use tutti_units::Hz;
///
/// let mut config = MelConfig::new(
///     ColumnCount::<Band>::new(26),
///     ColumnCount::<Bin>::new(513),
///     Hz::new(15.625),
/// );
/// config.norm = MelNorm::Sum;
/// let mut mfcc = Mfcc::new(
///     MelFilterbank::try_from(config).unwrap(),
///     ColumnCount::<Coefficient>::new(13),
/// )
/// .unwrap();
///
/// // A flat spectrum puts the same energy in every band, so only coefficient 0 is not zero.
/// let magnitudes = [0.5f64; 513];
/// let mut out = [0.0f64; 13];
/// mfcc.process(Spectrum::new(&magnitudes), SpectrumMut::new(&mut out)).unwrap();
/// assert!(out[0] != 0.0);
/// assert!(out[1..].iter().all(|c| c.abs() < 1e-9));
/// ```
#[derive(Debug, Clone)]
pub struct Mfcc {
    bank: MelFilterbank,
    dct: Dct2,
    /// Scratch: the band energies of the frame in hand, which no reading of the type depends on.
    energies: Vec<f64>,
}

impl PartialEq for Mfcc {
    fn eq(&self, other: &Self) -> bool {
        self.bank == other.bank && self.dct == other.dct
    }
}

impl Mfcc {
    /// The coefficients of `bank`'s bands, keeping the first `coefficients`.
    ///
    /// # Errors
    ///
    /// [`Dct2Error::NoOutputs`] for no coefficients, and [`Dct2Error::TooManyOutputs`] when
    /// `coefficients` is more than the bank has bands.
    pub fn new(
        bank: MelFilterbank,
        coefficients: ColumnCount<Coefficient>,
    ) -> Result<Self, Dct2Error> {
        let bands = bank.bands();
        Ok(Self {
            dct: Dct2::new(bands, coefficients)?,
            energies: vec![0.0; bands.get()],
            bank,
        })
    }

    /// The filterbank.
    #[must_use]
    pub fn bank(&self) -> &MelFilterbank {
        &self.bank
    }

    /// The coefficients written per spectrum.
    #[must_use]
    pub fn coefficients(&self) -> ColumnCount<Coefficient> {
        self.dct.outputs()
    }

    /// Writes the coefficients of `magnitudes` into `output`, all zero for a spectrum with no
    /// shape. The sums run in `f64` and are narrowed once. Allocates nothing.
    ///
    /// # Errors
    ///
    /// [`GridError::Width`] when `magnitudes` is not as wide as the bank's [`bins`] or `output`
    /// is not [`coefficients`](Self::coefficients) wide.
    ///
    /// [`bins`]: MelFilterbank::bins
    pub fn process<F: Real>(
        &mut self,
        magnitudes: Spectrum<'_, F, Bin>,
        mut output: SpectrumMut<'_, F, Coefficient>,
    ) -> Result<(), GridError> {
        self.bank
            .check(magnitudes.len().get(), self.bank.bands().get())?;
        self.dct
            .check(self.bank.bands().get(), output.len().get())?;
        self.bank
            .energies_f64(magnitudes.as_slice(), &mut self.energies);
        let mean = self.energies.iter().sum::<f64>() / self.energies.len() as f64;
        if !mean.is_finite() || mean <= 0.0 {
            output.fill(F::ZERO);
            return Ok(());
        }
        let floor = mean * RELATIVE_POWER_FLOOR;
        for e in &mut self.energies {
            *e = Real::ln(e.max(floor));
        }
        self.dct.apply(&self.energies, output.as_mut_slice());
        Ok(())
    }
}

#[cfg(test)]
mod tests;
