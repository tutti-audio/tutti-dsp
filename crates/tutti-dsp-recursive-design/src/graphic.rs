use core::f64::consts::LN_2;

use tutti_dsp_section::{DesignError, SecondOrder};
use tutti_units::{Db, Hz, Q, SampleRate};

use crate::Sos;
use crate::stage::Stage;
use tutti_dsp_section::prewarp;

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
/// equalizer is a cascade of peaking bells (the Audio EQ Cookbook's, `SecondOrder::peaking`), one
/// for each band, a gain each; the bank is designed whole so that its sections are one [`Sos`].
///
/// # Examples
///
/// ```
/// use tutti_dsp_recursive_design::GraphicBands;
/// use tutti_units::{Db, SampleRate};
///
/// // Ten octave bands, the 1 kHz band up 6 dB.
/// let mut gains = [Db::new(0.0); GraphicBands::MAX_COUNT];
/// gains[5] = Db::new(6.0);
/// let bank = GraphicBands::Octave.design(&gains, SampleRate::HZ_48000).unwrap();
/// assert_eq!(bank.len(), 10);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GraphicBands {
    /// Ten bands, 31.5 Hz to 16 kHz, an octave apart.
    Octave,
    /// Thirty-one bands, 20 Hz to 20 kHz, a third of an octave apart.
    ThirdOctave,
}

impl GraphicBands {
    /// The most bands of any spacing: the third-octave ones.
    pub const MAX_COUNT: usize = THIRD_OCTAVE.len();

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
    /// one band's spacing in octaves (1 or 1/3), the Audio EQ Cookbook's bandwidth-to-`Q` relation.
    #[must_use]
    pub fn q(self) -> Q {
        let octaves = match self {
            Self::Octave => 1.0,
            Self::ThirdOctave => 1.0 / 3.0,
        };
        Q::clamped(1.0 / (2.0 * libm::sinh(LN_2 / 2.0 * octaves)))
    }

    /// Designs the bank at `rate`: one peaking bell per band, band `i` with `gains[i]` (the gains
    /// past [`count`](Self::count) are not read). A band whose centre is not below Nyquist is a
    /// wire, so the section count is the band count at every rate.
    ///
    /// # Errors
    ///
    /// [`DesignError::Gain`] for a gain that is read and is not finite or is beyond `MAX_GAIN`
    /// either way.
    pub fn design(
        self,
        gains: &[Db; Self::MAX_COUNT],
        rate: SampleRate,
    ) -> Result<Sos, DesignError> {
        let q = self.q();
        let mut sos = Sos::new(rate);
        for (&centre, &gain) in self.centres().iter().zip(gains) {
            let stage = if prewarp(centre, rate).is_ok() {
                let direct = SecondOrder::<f64>::peaking(centre, q, gain, rate)?;
                Stage::of_direct(direct).ok_or(DesignError::Gain(gain))?
            } else {
                Stage::WIRE
            };
            sos.push(stage);
        }
        Ok(sos)
    }
}

#[cfg(test)]
mod tests;
