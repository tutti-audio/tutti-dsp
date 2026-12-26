use alloc::vec;
use alloc::vec::Vec;

use tutti_spectrum::{Bin, Coefficient, ColumnCount, GridError, Spectrum, SpectrumMut};
use tutti_units::Real;

use crate::spectral::RELATIVE_POWER_FLOOR;
use crate::{Dct2, Dct2Error, MelFilterbank};

/// Sums up the colour of a sound in a few numbers: *mel-frequency cepstral coefficients* (MFCCs).
///
/// They are much used to compare sounds, to recognise instruments or speech. For each spectrum this
/// applies a [`MelFilterbank`], takes the logarithm of each band's energy and applies a [`Dct2`]
/// (after Davis and Mermelstein, 1980).
///
/// Coefficient 0 follows the loudness. The others describe the shape and do not change with level.
///
/// # Examples
///
/// A flat spectrum has no shape, so only coefficient 0 is not zero:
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
/// let bank = MelFilterbank::try_from(config).unwrap();
/// let mut mfcc = Mfcc::new(bank, ColumnCount::<Coefficient>::new(13)).unwrap();
///
/// let magnitudes = [0.5f64; 513];
/// let mut out = [0.0f64; 13];
/// mfcc.process(Spectrum::new(&magnitudes), SpectrumMut::new(&mut out)).unwrap();
/// assert!(out[0] != 0.0);
/// assert!(out[1..].iter().all(|c| c.abs() < 1e-9));
/// ```
///
/// # Silence and very quiet bands
///
/// A band below `1e-12` of the mean band energy counts as that much (-120 dB), so its logarithm
/// stays finite. The floor moves with the level, so a quiet frame reads like a loud one.
///
/// A silent spectrum, or one with a NaN or an infinity, gives all zeros.
///
/// # Level
///
/// Multiplying the magnitudes by `g` adds `ln(g^2)` to every log energy. That changes coefficient 0
/// alone, by `sqrt(N) ln(g^2)` for `N` bands.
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
    /// Creates an MFCC of the bands of `bank`, keeping the first `coefficients`.
    ///
    /// See [`Mfcc`](Self#examples) for an example.
    ///
    /// # Errors
    ///
    /// [`Dct2Error::NoOutputs`] for no coefficients, and [`Dct2Error::TooManyOutputs`] for more
    /// than the bank has bands.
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

    /// Returns the filterbank.
    #[must_use]
    pub fn bank(&self) -> &MelFilterbank {
        &self.bank
    }

    /// Returns how many coefficients are written for each spectrum.
    #[must_use]
    pub fn coefficients(&self) -> ColumnCount<Coefficient> {
        self.dct.outputs()
    }

    /// Writes the coefficients of `magnitudes` to `output`.
    ///
    /// This does not allocate. See [`Mfcc`](Self#examples) for an example.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::Width`] if `magnitudes` is not as wide as the bank's [`bins`] or
    /// `output` is not [`coefficients`](Self::coefficients) wide.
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
