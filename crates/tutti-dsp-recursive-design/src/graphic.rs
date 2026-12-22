use core::f64::consts::LN_2;

use tutti_dsp_section::{DesignError, SecondOrder, clamp_cutoff, clamp_gain, prewarp};
use tutti_units::{Db, Hz, Q, Real, SampleRate};

use crate::Sos;
use crate::stage::Stage;

/// The ISO 266 preferred third-octave centres, 20 Hz to 20 kHz.
const THIRD_OCTAVE: [Hz; 31] = [
    Hz::new(20.0),
    Hz::new(25.0),
    Hz::new(31.5),
    Hz::new(40.0),
    Hz::new(50.0),
    Hz::new(63.0),
    Hz::new(80.0),
    Hz::new(100.0),
    Hz::new(125.0),
    Hz::new(160.0),
    Hz::new(200.0),
    Hz::new(250.0),
    Hz::new(315.0),
    Hz::new(400.0),
    Hz::new(500.0),
    Hz::new(630.0),
    Hz::new(800.0),
    Hz::new(1_000.0),
    Hz::new(1_250.0),
    Hz::new(1_600.0),
    Hz::new(2_000.0),
    Hz::new(2_500.0),
    Hz::new(3_150.0),
    Hz::new(4_000.0),
    Hz::new(5_000.0),
    Hz::new(6_300.0),
    Hz::new(8_000.0),
    Hz::new(10_000.0),
    Hz::new(12_500.0),
    Hz::new(16_000.0),
    Hz::new(20_000.0),
];

/// The ISO 266 preferred octave centres, 31.5 Hz to 16 kHz.
const OCTAVE: [Hz; 10] = [
    Hz::new(31.5),
    Hz::new(63.0),
    Hz::new(125.0),
    Hz::new(250.0),
    Hz::new(500.0),
    Hz::new(1_000.0),
    Hz::new(2_000.0),
    Hz::new(4_000.0),
    Hz::new(8_000.0),
    Hz::new(16_000.0),
];

/// The band spacing of a graphic equalizer: the ISO 266 octave or third-octave centres. A graphic
/// equalizer is a cascade of peaking bells (the Audio EQ Cookbook's,
/// [`SecondOrder::peaking`](tutti_dsp_section::SecondOrder::peaking)), one for each band, a gain
/// each; the bank is designed whole so that its sections are one [`Sos`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::GraphicBands;
/// use tutti_units::{Db, SampleRate};
///
/// // Ten octave bands, the 1 kHz band up 6 dB.
/// let mut gains = [Db::new(0.0); 10];
/// gains[5] = Db::new(6.0);
/// let bank = GraphicBands::Octave.design(&gains, SampleRate::HZ_48000).unwrap();
/// assert_eq!(bank.len(), 10);
/// // A gain for every band, and no more.
/// assert!(GraphicBands::Octave.design(&gains[..9], SampleRate::HZ_48000).is_err());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum GraphicBands {
    /// Ten bands, 31.5 Hz to 16 kHz, an octave apart.
    Octave,
    /// Thirty-one bands, 20 Hz to 20 kHz, a third of an octave apart.
    ThirdOctave,
}

impl GraphicBands {
    /// The nominal centre of each band, lowest first.
    #[must_use]
    pub const fn centres(self) -> &'static [Hz] {
        match self {
            Self::Octave => &OCTAVE,
            Self::ThirdOctave => &THIRD_OCTAVE,
        }
    }

    /// The number of bands.
    #[must_use]
    pub const fn count(self) -> usize {
        self.centres().len()
    }

    /// The quality factor of every band: `Q = 1 / (2 sinh(ln(2) / 2 * BW))` of a bandwidth `BW` of
    /// one band's spacing in octaves (1 or 1/3), the analog form of the Audio EQ Cookbook's
    /// bandwidth-to-`Q` relation (without its `w0 / sin w0` factor).
    #[must_use]
    pub fn q(self) -> Q {
        let octaves = match self {
            Self::Octave => 1.0,
            Self::ThirdOctave => 1.0 / 3.0,
        };
        Q::clamped(1.0 / (2.0 * Real::sinh(LN_2 / 2.0 * octaves)))
    }

    /// Designs the bank at `rate`: one peaking bell per band, band `i` with `gains[i]`, lowest
    /// band first. A band whose centre is not below Nyquist is the identity, so the section count
    /// is the band count at every rate.
    ///
    /// # Errors
    ///
    /// [`DesignError::Count`] if `gains` is not [`count`](Self::count) long,
    /// [`DesignError::Gain`] for a gain that is not finite or is beyond
    /// [`MAX_GAIN`](tutti_dsp_section::MAX_GAIN) either way, and [`DesignError::Unstable`] if a
    /// band designs a section that is not stable.
    pub fn design(self, gains: &[Db], rate: SampleRate) -> Result<Sos, DesignError> {
        if gains.len() != self.count() {
            return Err(DesignError::Count {
                expected: self.count(),
                got: gains.len(),
            });
        }
        let q = self.q();
        let mut sos = Sos::new(rate);
        for (&centre, &gain) in self.centres().iter().zip(gains) {
            let stage = if prewarp(centre, rate).is_ok() {
                let direct = SecondOrder::<f64>::peaking(centre, q, gain, rate)?;
                Stage::from_direct(direct).ok_or(DesignError::Unstable)?
            } else {
                Stage::IDENTITY
            };
            sos.push(stage);
        }
        Ok(sos)
    }

    /// As [`design`](Self::design) with every gain moved into
    /// [`MAX_GAIN`](tutti_dsp_section::MAX_GAIN) either way (a NaN is 0 dB) and every centre below
    /// Nyquist into [`cutoff_range`](tutti_dsp_section::cutoff_range), so no bank is refused. A
    /// band without a gain in `gains` (a slice shorter than [`count`](Self::count)) is at 0 dB, and a
    /// gain past the last band is not read. Inside the ranges it is the cascade `design` returns,
    /// bit for bit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_recursive_design::GraphicBands;
    /// use tutti_units::{Db, SampleRate};
    ///
    /// let rate = SampleRate::HZ_48000;
    /// // Nine gains for ten bands: the tenth is flat.
    /// let bank = GraphicBands::Octave.design_clamped(&[Db::new(6.0); 9], rate);
    /// assert_eq!(bank.len(), 10);
    /// assert!(GraphicBands::Octave.design(&[Db::new(6.0); 9], rate).is_err());
    /// ```
    #[must_use]
    pub fn design_clamped(self, gains: &[Db], rate: SampleRate) -> Sos {
        let q = self.q();
        let mut sos = Sos::new(rate);
        for (i, &centre) in self.centres().iter().enumerate() {
            let gain = clamp_gain(gains.get(i).copied().unwrap_or(Db::new(0.0)));
            // A centre at or above Nyquist is the identity, as in `design`; one in `0.499` of the
            // rate up to Nyquist is designed at the band's top edge.
            let stage = if prewarp(centre, rate).is_ok() {
                SecondOrder::<f64>::peaking(clamp_cutoff(centre, rate), q, gain, rate)
                    .ok()
                    .and_then(Stage::from_direct)
            } else {
                None
            };
            sos.push(stage.unwrap_or(Stage::IDENTITY));
        }
        sos
    }
}

#[cfg(test)]
mod tests;
