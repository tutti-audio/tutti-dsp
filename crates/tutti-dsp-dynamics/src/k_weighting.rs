//! [`KWeighting`], the pre-filter of ITU-R BS.1770 loudness.

use num_complex::Complex64;
use tutti_buffers::Float;
use tutti_dsp_interpolation::Lerp;
use tutti_dsp_section::{DesignError, Series, Svf, SvfCoefficients, SvfParts, prewarp};
use tutti_units::{Db, Hz, Q, Real, SampleRate};

/// The K-weighting of ITU-R BS.1770-5 (Annex 1): the pre-filter that models the head, a high shelf
/// of about +4 dB above 2 kHz, followed by the standard's RLB weighting, a second-order high-pass
/// near 38 Hz. Loudness is the mean square of a signal through it.
///
/// BS.1770 publishes the coefficients at 48 kHz only (Tables 1 and 2) and asks other rates for "the
/// same frequency response". They are the bilinear transform, with the frequency prewarped at the
/// corner, of two analog prototypes in `p = s / wc`:
///
/// ```text
///   shelf      H1(p) = (Vh p^2 + (Vb / Q) p + 1) / (p^2 + p / Q + 1)    Vh = 10^(G / 20)
///   high-pass  H2(p) = p^2 / (p^2 + p / Q + 1)
/// ```
///
/// so a design from the corners, qualities and gain below gives them at any rate, and at 48 kHz it
/// reproduces the published coefficients (the response to 1e-12). The shelf is 0 dB at DC and `G` dB
/// well above its corner; `Vb = Vh^0.4996667741545416` sets its slope. It is **not** the Cookbook's
/// shelf, whose `Vb` is `Vh^0.5`: the two differ by 0.0046 dB at most, and the published figures are
/// used as they are. The form and the exponent are after Brecht De Man's "Evaluation of
/// Implementations of the EBU R128 Loudness Measurement" (AES 145th Convention, 2018), whose
/// prototypes reproduce the published 48 kHz coefficients at any rate; the standard's tables, not the
/// paper, are the oracle of the tests.
///
/// The high-pass is the published `b = (1, -2, 1)` over the normalized denominator, which is the
/// prototype times `a0 = 1 + K / Q + K^2` (`K = tan(pi f / fs)`), the exact figure BS.1770 prints
/// at 48 kHz: its gain well above the corner is `a0`, 0.043 dB. Another rate keeps that gain (the
/// `a0` of 48 kHz) so that its response is the published filter's.
///
/// Each stage is a state-variable section ([`Svf::from_parts`] over [`SvfParts`], with the
/// prewarped gain of [`prewarp`]), so the 38 Hz corner is well conditioned even in `f32`;
/// [`sections`](Self::sections) is the two in series for a [`Filter`](tutti_dsp_section::Filter) or
/// a meter to run.
///
/// # Examples
///
/// ```
/// use tutti_dsp_dynamics::KWeighting;
/// use tutti_units::{Hz, SampleRate};
///
/// let k = KWeighting::new(SampleRate::HZ_48000).unwrap();
/// // The weighting's gain at 997 Hz is the 0.691 dB the standard's constant takes out.
/// assert!((k.gain(Hz::new(997.0)).get() - 0.691).abs() < 1e-3);
/// ```
///
/// With the `serde` feature the filter saves as its sample rate, which is all its design takes, and is
/// read back through [`new`](Self::new), so a rate at which the filter cannot be designed is refused.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(into = "KWeightingForm", try_from = "KWeightingForm")
)]
pub struct KWeighting {
    rate: SampleRate,
    shelf: SvfParts,
    high_pass: SvfParts,
}

/// The state-variable filter of `parts`: its `g` and `k` are finite and above 0 by construction and
/// its mix is finite.
fn svf<F: Real>(parts: SvfParts) -> Svf<F> {
    Svf::from_parts(parts).expect("the K-weighting's parts are valid")
}

impl KWeighting {
    /// The shelf's corner: 1681.974450955533 Hz.
    pub const SHELF_CORNER: Hz = Hz::new(1_681.974_450_955_533);
    /// The shelf's quality: 0.7071752369554196.
    pub const SHELF_Q: Q = match Q::new(0.707_175_236_955_419_6) {
        Some(q) => q,
        None => panic!("the shelf's quality is a quality"),
    };
    /// The shelf's gain above its corner: 3.999843853973347 dB.
    pub const SHELF_GAIN: Db = Db::new(3.999_843_853_973_347);
    /// The high-pass's corner: 38.13547087602444 Hz.
    pub const HIGH_PASS_CORNER: Hz = Hz::new(38.135_470_876_024_44);
    /// The high-pass's quality: 0.5003270373238773.
    pub const HIGH_PASS_Q: Q = match Q::new(0.500_327_037_323_877_3) {
        Some(q) => q,
        None => panic!("the high-pass's quality is a quality"),
    };

    /// The exponent of `Vh` that gives the shelf's `Vb`.
    const SHELF_SLOPE: f64 = 0.499_666_774_154_541_6;

    /// The two stages at `rate`.
    ///
    /// # Errors
    ///
    /// [`DesignError::Cutoff`] for a rate whose Nyquist is at or under the shelf's corner (rates
    /// under 3.4 kHz).
    pub fn new(rate: SampleRate) -> Result<Self, DesignError> {
        let shelf_q = Self::SHELF_Q.get();
        let vh = Self::SHELF_GAIN.to_amplitude().get();
        let vb = vh.powf(Self::SHELF_SLOPE);
        let g = prewarp(Self::SHELF_CORNER, rate)?;
        let shelf = SvfParts {
            g,
            k: 1.0 / shelf_q,
            m0: vh,
            m1: (vb - vh) / shelf_q,
            m2: 1.0 - vh,
        };
        let q = Self::HIGH_PASS_Q.get();
        let g = prewarp(Self::HIGH_PASS_CORNER, rate)?;
        // The gain above the corner is the 48 kHz figure at every rate: the standard asks of
        // another rate the response of the published filter, and a rate's own `a0` would move it
        // by 0.02 dB at 96 kHz.
        let g48 = prewarp(Self::HIGH_PASS_CORNER, SampleRate::HZ_48000)?;
        let a0 = 1.0 + g48 / q + g48 * g48;
        let high_pass = SvfParts {
            g,
            k: 1.0 / q,
            m0: a0,
            m1: -a0 / q,
            m2: -a0,
        };
        Ok(Self {
            rate,
            shelf,
            high_pass,
        })
    }

    /// The rate the design is for.
    #[must_use]
    pub const fn rate(&self) -> SampleRate {
        self.rate
    }

    /// The shelf then the high-pass, two sections in series to run with a
    /// [`Filter`](tutti_dsp_section::Filter), in the float `F`.
    #[must_use]
    pub fn sections<F: Float + Lerp>(&self) -> Series<SvfCoefficients<F>, 2> {
        let mut series = Series::new();
        for parts in [self.shelf, self.high_pass] {
            let pushed = series.push(svf::<F>(parts).into());
            debug_assert!(pushed.is_ok(), "two sections fit a series of two");
        }
        series
    }

    /// The response `H(e^jw)` at `frequency`: the product of the two stages.
    #[must_use]
    pub fn response(&self, frequency: Hz) -> Complex64 {
        let stage = |parts: SvfParts| svf::<f64>(parts).response(frequency, self.rate);
        stage(self.shelf) * stage(self.high_pass)
    }

    /// The gain at `frequency`, in dB.
    #[must_use]
    pub fn gain(&self, frequency: Hz) -> Db {
        let z = self.response(frequency);
        Db::from_power(z.norm_sqr())
    }
}

/// The saved form of [`KWeighting`]: the argument of [`KWeighting::new`].
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename = "KWeighting")]
struct KWeightingForm {
    rate: SampleRate,
}

#[cfg(feature = "serde")]
impl From<KWeighting> for KWeightingForm {
    fn from(weighting: KWeighting) -> Self {
        Self {
            rate: weighting.rate,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<KWeightingForm> for KWeighting {
    type Error = DesignError;

    fn try_from(form: KWeightingForm) -> Result<Self, DesignError> {
        Self::new(form.rate)
    }
}

#[cfg(test)]
mod tests;
