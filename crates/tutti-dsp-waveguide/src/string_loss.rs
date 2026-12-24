use core::f64::consts::TAU;

use tutti_dsp_delay_line::loop_gain;
use tutti_dsp_section::FirstOrder;
use tutti_units::{PerTripDecay, Real, SampleRate, Seconds};

use crate::clarinet::pole_phase_delay;

/// What a [`WaveguideString`](crate::WaveguideString) loses at its ends.
///
/// # Examples
///
/// A string whose lowest modes fall 60 dB in 4 s and whose modes near 4 kHz in half a second, at
/// any sample rate:
///
/// ```
/// use tutti_dsp_waveguide::{StringLoss, WaveguideControls};
/// use tutti_units::Seconds;
///
/// let controls = WaveguideControls {
///     decay: Some(Seconds::new(4.0)),
///     loss: StringLoss::OnePole { high_decay: Some(Seconds::new(0.5)) },
///     ..WaveguideControls::DEFAULT
/// };
/// assert_ne!(controls.loss, StringLoss::Average);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StringLoss {
    /// The two-point average `(1 + z^-1) / 2` at each end, with the decay's gain split between the
    /// ends: the loss of Karplus and Strong. What it takes from a partial is set by the partial's
    /// frequency in the loop's own frames, so a string run at a higher rate keeps its highs longer.
    #[default]
    Average,
    /// Ends that reflect flat but for one one-pole low-pass at the bridge,
    /// `gain (1 - b) / (1 - b z^-1)`, fitted to two decay times (T60, the time to fall 60 dB): the
    /// controls' `decay` at 0 Hz and `high_decay` at 4 kHz, or at a quarter of the sample rate
    /// where that is lower. The two times hold at any sample rate.
    OnePole {
        /// The T60 at 4 kHz. `None`, or a time longer than `decay`, is taken as `decay`: a flat
        /// loss. A value that is not finite and above zero, or so short that the pole would pass
        /// its limit, gives the strongest low-pass there is: a pole of 0.9, or less on a loop too
        /// short to carry its delay.
        high_decay: Option<Seconds>,
    },
}

/// The reference frequency of [`StringLoss::OnePole::high_decay`], in Hz.
const HIGH_REFERENCE: f64 = 4_000.0;

/// The largest pole of the one-pole loss.
const MOST_POLE: f64 = 0.9;

/// The frames of a loop its other parts take: the loss filter's delay is kept under the period less
/// these.
const KEPT_FRAMES: f64 = 6.0;

/// The two ends' averages together hold a delay of one frame.
pub(crate) const ENDS_DELAY: f64 = 1.0;

/// The loss of a loop as it is designed for one period.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum LossDesign {
    Average,
    /// The pole `b` of the one-pole, in `[0, 1)`.
    Pole(f64),
}

impl LossDesign {
    /// The design of `loss` for a loop of `period` frames at `rate` that keeps `rho` of itself a
    /// trip at 0 Hz.
    pub(crate) fn new(
        loss: StringLoss,
        decay: Option<Seconds>,
        rho: PerTripDecay,
        period: f64,
        rate: SampleRate,
    ) -> Self {
        let StringLoss::OnePole { high_decay } = loss else {
            return Self::Average;
        };
        let high = loop_gain(Seconds::new(period / rate.get()), high_decay.or(decay));
        // The pole's gain at the reference, over the whole gain at 0 Hz.
        let h = if rho.get() > 0.0 {
            (high.get() / rho.get()).min(1.0)
        } else {
            1.0
        };
        let w = TAU * HIGH_REFERENCE.min(0.25 * rate.get()) / rate.get();
        // `b` solves `|(1 - b) / (1 - b e^-jw)| = h`, written so that `h = 1` gives 0 with no
        // cancellation.
        let drop = (1.0 - h) * (1.0 + h);
        let near = 1.0 - h * h * <f64 as Real>::cos(w);
        let b = drop / (near + <f64 as Real>::sqrt((near - drop) * (near + drop)).max(0.0));
        let room = (period - KEPT_FRAMES).max(0.0);
        Self::Pole(b.min(MOST_POLE).min(room / (room + 1.0)).max(0.0))
    }

    /// The phase delay of the loop's loss filters at `w` radians a frame.
    pub(crate) fn phase_delay(self, w: f64) -> f64 {
        match self {
            Self::Average => ENDS_DELAY,
            Self::Pole(b) => pole_phase_delay(-b, w),
        }
    }

    /// The filters at the nut and at the bridge, and the gains of the two ends, for a trip that
    /// keeps `rho`.
    pub(crate) fn ends<F: Real>(self, rho: PerTripDecay) -> Ends<F> {
        match self {
            Self::Average => {
                let gain = F::from_design(<f64 as Real>::sqrt(rho.get()));
                Ends {
                    nut: crate::tuning::two_point_average(),
                    bridge: crate::tuning::two_point_average(),
                    nut_gain: gain,
                    bridge_gain: gain,
                }
            }
            Self::Pole(b) => Ends {
                nut: FirstOrder::IDENTITY,
                bridge: FirstOrder {
                    b0: F::from_design(1.0 - b),
                    b1: F::ZERO,
                    a1: F::from_design(-b),
                },
                nut_gain: F::ONE,
                bridge_gain: F::from_design(rho.get()),
            },
        }
    }
}

/// The two ends of a string: a filter and a gain each.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ends<F> {
    pub(crate) nut: FirstOrder<F>,
    pub(crate) bridge: FirstOrder<F>,
    pub(crate) nut_gain: F,
    pub(crate) bridge_gain: F,
}
