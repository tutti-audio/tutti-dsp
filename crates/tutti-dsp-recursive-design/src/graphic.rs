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

/// The bands of a graphic equalizer: one gain per slider.
///
/// The centres are the standard ones of ISO 266, an octave or a third of an octave apart. Each band
/// is a bell filter (the Audio EQ Cookbook's,
/// [`SecondOrder::peaking`](tutti_dsp_section::SecondOrder::peaking)), and [`design`](Self::design)
/// makes them all as one [`Sos`].
///
/// # Examples
///
/// Ten sliders, with the 1 kHz one up 6 dB:
///
/// ```
/// use tutti_dsp_recursive_design::GraphicBands;
/// use tutti_units::{Db, SampleRate};
///
/// let mut gains = [Db::new(0.0); 10];
/// gains[5] = Db::new(6.0);
/// assert_eq!(GraphicBands::Octave.centres()[5].get(), 1_000.0);
/// let bank = GraphicBands::Octave.design(&gains, SampleRate::HZ_48000).unwrap();
/// assert_eq!(bank.len(), 10);
/// assert_eq!(GraphicBands::Octave.count(), 10);
/// assert_eq!(GraphicBands::ThirdOctave.count(), 31);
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
    /// Returns the nominal centre of each band, lowest first. See [`GraphicBands`] for an example.
    #[must_use]
    pub const fn centres(self) -> &'static [Hz] {
        match self {
            Self::Octave => &OCTAVE,
            Self::ThirdOctave => &THIRD_OCTAVE,
        }
    }

    /// Returns the number of bands.
    ///
    /// See [`GraphicBands`] for an example.
    #[must_use]
    pub const fn count(self) -> usize {
        self.centres().len()
    }

    /// Returns the quality factor of every band, as wide as the spacing.
    ///
    /// It is `Q = 1 / (2 sinh(ln 2 × BW / 2))` for a bandwidth `BW` of 1 or 1/3 octaves.
    ///
    /// # Examples
    ///
    /// An octave-wide bell has a quality factor of the square root of 2:
    ///
    /// ```
    /// use tutti_dsp_recursive_design::GraphicBands;
    ///
    /// let q = GraphicBands::Octave.q().get();
    /// assert!((q - std::f64::consts::SQRT_2).abs() < 1e-12);
    /// // A narrower band has a higher one.
    /// assert!(GraphicBands::ThirdOctave.q().get() > q);
    /// ```
    #[must_use]
    pub fn q(self) -> Q {
        let octaves = match self {
            Self::Octave => 1.0,
            Self::ThirdOctave => 1.0 / 3.0,
        };
        Q::clamped(1.0 / (2.0 * Real::sinh(LN_2 / 2.0 * octaves)))
    }

    /// Designs one bell per band at `rate`, band `i` with `gains[i]`, lowest first.
    ///
    /// A band centred at or above the Nyquist frequency changes nothing, so the number of sections
    /// is the number of bands at every rate.
    ///
    /// # Errors
    ///
    /// Returns [`DesignError::Count`] if `gains` is not [`count`](Self::count) long,
    /// [`DesignError::Gain`] for a gain that is not finite or beyond
    /// [`MAX_GAIN`](tutti_dsp_section::MAX_GAIN) on a band below Nyquist, and
    /// [`DesignError::Unstable`] if a band is not stable.
    ///
    /// See [`GraphicBands`] for an example.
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
                let direct = SecondOrder::peaking(centre, q, gain, rate)?;
                Stage::from_direct(direct).ok_or(DesignError::Unstable)?
            } else {
                Stage::IDENTITY
            };
            sos.push(stage);
        }
        Ok(sos)
    }

    /// Designs the bank, adjusting what is out of range instead of failing.
    ///
    /// Gains are moved into [`MAX_GAIN`](tutti_dsp_section::MAX_GAIN) (a NaN is 0 dB) and centres
    /// into [`cutoff_range`](tutti_dsp_section::cutoff_range). A band without a gain is at 0 dB,
    /// and gains past the last band are not read. Inside the ranges the result is bit for bit that
    /// of [`design`](Self::design).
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
                SecondOrder::peaking(clamp_cutoff(centre, rate), q, gain, rate)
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
