use tutti_units::{Amplitude, Db, Hz, Real, SampleRate, Samples, Tail, Unit};

use crate::conical_bore::{ApexRatio, ConeControls, ConicalBore, RadiationLoss};
use crate::since::Since;
use crate::tuning::{HighestPitch, LowestPitch};

/// The opening of a double reed at rest times the bore's wave impedance, `zeta`, in the units of
/// the closing pressure: how much flow the reed passes. From 0.05 to 0.4.
///
/// ```
/// use tutti_dsp_waveguide::ReedAperture;
///
/// assert_eq!(ReedAperture::new(0.3).map(ReedAperture::get), Some(0.3));
/// assert_eq!(ReedAperture::new(0.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.05, max = 0.4, neutral = 0.3))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct ReedAperture(f64);

/// A reed aperture is a param in its own number: a write outside the range, or a NaN, is refused.
#[cfg(feature = "param")]
impl tutti_param::ParamValue for ReedAperture {
    type Encoding = tutti_param::ByUnit;
}

/// The pressure the reed's downstream channel gives back, `psi = Cp (S0 / Sc)^2`: the recovery
/// coefficient `Cp` of the channel's conical part times the square of the reed's opening at rest `S0`
/// over the channel's cross-section `Sc` where the cone starts (Almeida, Vergez and Caussé 2007).
/// From -1 to 0.9; below 0 the channel loses pressure instead.
///
/// The paper's oboe reed, with `Cp` 0.8, `Sc` 4 mm² and an opening `S0` of 3 to 3.4 mm², has a
/// `psi` of 0.45 to 0.58.
///
/// ```
/// use tutti_dsp_waveguide::PressureRecovery;
///
/// assert_eq!(PressureRecovery::new(0.5).map(PressureRecovery::get), Some(0.5));
/// assert_eq!(PressureRecovery::new(1.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = -1.0, max = 0.9, neutral = 0.5))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct PressureRecovery(f64);

/// A pressure recovery is a param in its own number: a write outside the range, or a NaN, is
/// refused.
#[cfg(feature = "param")]
impl tutti_param::ParamValue for PressureRecovery {
    type Encoding = tutti_param::ByUnit;
}

/// The steps of the root of the flow. Newton's method, kept inside its bracket by bisection, is at
/// the root of `f32` and `f64` well within them.
const STEPS: usize = 24;

/// The quasi-static flow of a double reed: the flow it passes as a function of the pressure drop
/// from the mouth to the bore, the pressure in units of the closing pressure `pM` of the reed
/// (Almeida, Vergez and Caussé, "Quasi-static non-linear characteristics of double-reed
/// instruments", JASA 121, 2007).
///
/// The reed's opening follows the drop `x` from the mouth to the narrowest part of the reed's
/// channel, `S = S0 (1 - x)`, and Bernoulli's law gives the flow there, `q = zeta (1 - x) sqrt(x)`.
/// The conical part of the channel after it gives a part of the flow's dynamic pressure back, so
/// the drop from the mouth to the bore is less than that to the narrowest part:
///
/// ```text
/// q(x)    = zeta (1 - x) sqrt(x)
/// drop(x) = x - psi x (1 - x)^2
/// ```
///
/// `zeta` the [`ReedAperture`] and `psi` the [`PressureRecovery`]. The characteristic is the pair
/// `(drop(x), q(x))`; it is single valued for every `psi` below 1, as the paper's measurements are.
/// The flow is largest at `x = 1 / 3`, a drop of `(1 - 4 psi / 9) / 3`: at the default `psi` of 0.5
/// that is 0.26, near the quarter to a fifth of `pM` at which the paper measures it, where the same
/// flow with no channel after it (`psi` 0) is largest at a third. A drop of 1 or more shuts the reed. Under suction (a drop below 0) the reed stays at its
/// opening at rest and passes `-zeta sqrt(-drop)`, and the channel gives nothing back.
///
/// ```
/// use tutti_dsp_waveguide::DoubleReedFlow;
///
/// let reed = DoubleReedFlow::DEFAULT;
/// assert_eq!(reed.flow(1.0f64), 0.0);
/// // At the drop of the largest flow, `zeta (2 / 3) sqrt(1 / 3)`.
/// let most = 0.3 * 2.0 / 3.0 * (1.0f64 / 3.0).sqrt();
/// assert!((reed.flow((1.0 - 2.0 / 9.0) / 3.0) - most).abs() < 1e-6);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DoubleReedFlow {
    aperture: ReedAperture,
    recovery: PressureRecovery,
}

impl DoubleReedFlow {
    /// An aperture of 0.3 and the paper's recovery, 0.5.
    pub const DEFAULT: Self = Self::new(ReedAperture::NEUTRAL, PressureRecovery::NEUTRAL);

    /// The characteristic with the aperture `aperture` and the recovery `recovery`.
    #[must_use]
    pub const fn new(aperture: ReedAperture, recovery: PressureRecovery) -> Self {
        Self { aperture, recovery }
    }

    /// Returns the flow at the pressure drop `drop` from the mouth to the bore.
    #[inline]
    #[must_use]
    pub fn flow<F: Real>(&self, drop: F) -> F {
        self.flow_against(drop, F::ZERO)
    }

    /// The flow where the bore takes a part of the drive: the `f` with `drop = drive - z f` and
    /// `f = flow(drop)`, for `z` from 0 to 1.
    ///
    /// In `s = sqrt(x)` the equation is `drop(s^2) + z q(s^2) - drive = 0`, which rises with `s` for
    /// every `z zeta` below `1 - 1 / 3`, so there is one root from 0 to 1 for a drive from 0 to 1.
    #[inline]
    fn flow_against<F: Real>(&self, drive: F, z: F) -> F {
        let zeta = F::from_design(self.aperture.get());
        let a = zeta * z;
        if drive >= F::ONE {
            return F::ZERO;
        }
        if drive <= F::ZERO {
            // `s^2 + a s = -drive`, its root written without the cancellation.
            let root = (a * a - F::lit(4.0) * drive).sqrt();
            if root + a == F::ZERO {
                return F::ZERO;
            }
            return -zeta * (-F::lit(2.0) * drive / (a + root));
        }
        let psi = F::from_design(self.recovery.get());
        let (mut low, mut high) = (F::ZERO, F::ONE);
        let mut s = drive.sqrt();
        for _ in 0..STEPS {
            let x = s * s;
            let open = F::ONE - x;
            let value = x * (F::ONE - psi * open * open) + a * s * open - drive;
            if value > F::ZERO {
                high = s;
            } else {
                low = s;
            }
            let slope = F::lit(2.0) * s * (F::ONE - psi * open * open)
                + F::lit(4.0) * psi * s * x * open
                + a * (F::ONE - F::lit(3.0) * x);
            let next = s - value / slope;
            if next == s {
                break;
            }
            s = if next > low && next < high {
                next
            } else {
                F::lit(0.5) * (low + high)
            };
        }
        zeta * s * (F::ONE - s * s)
    }
}

impl Default for DoubleReedFlow {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The controls of a [`DoubleReed`], taken once per block: the pitch, the reed and the bore.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DoubleReedControls {
    /// The pitch, which sets the bore's length, as [`ConeControls::frequency`].
    pub frequency: Hz,
    /// The reed.
    pub reed: DoubleReedFlow,
    /// The bore's taper.
    pub apex: ApexRatio,
    /// What the open end radiates.
    pub loss: RadiationLoss,
}

impl DoubleReedControls {
    /// 440 Hz, [`DoubleReedFlow::DEFAULT`], an apex ratio of 0.3 and a radiation loss of 0.03.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(440.0),
        reed: DoubleReedFlow::DEFAULT,
        apex: ApexRatio::NEUTRAL,
        loss: RadiationLoss::NEUTRAL,
    };

    fn cone(&self) -> ConeControls {
        ConeControls {
            frequency: self.frequency,
            apex: self.apex,
            loss: self.loss,
        }
    }
}

impl Default for DoubleReedControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A double-reed instrument over the float `F`: a [`DoubleReedFlow`] on a [`ConicalBore`], as an
/// oboe or a bassoon is.
///
/// Each frame the reed's flow meets the bore: `f = flow(pm - p)` with `p = open + z f`, `pm` the
/// mouth pressure in units of the reed's closing pressure, and `open` and `z` what the bore gives
/// ([`ConicalBore::tick`]). The root is found in a bounded number of steps. The reed is
/// quasi-static: it has no resonance of its own.
///
/// While it is blown the instrument has no tail. Once the pressure is 0 the reed only takes energy,
/// and [`tail`](Self::tail) says how long the bore rings.
///
/// A NaN or an infinity in the pressure enters the bore and is carried round it until
/// [`process`](Self::process) resets it after the block that wrote it; a caller of
/// [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block. Only
/// [`new`](Self::new) allocates.
///
/// # What it plays
///
/// The figures are at 48 kHz with the default reed and bore unless they say otherwise, and `pm` is
/// the mouth pressure.
///
/// - **Pitch.** Within 3.5 cents of [`frequency`](DoubleReedControls::frequency), or of the
///   harmonic of it the reed takes, from 58 Hz to 2 kHz at 44.1, 48 and 96 kHz, for a `pm` from
///   0.36 to 1.5, an apex ratio from 0.3 to 0.45, an aperture from 0.1 to 0.3, a recovery from -1
///   to 0.9 and every radiation loss. An apex under 0.3 or an aperture over 0.3 pulls further, up
///   to 12 cents. The bound is that of the bore's two fitted resonances; no factor is fitted to
///   the reed, and nothing is oversampled.
/// - **Threshold.** Silent at a `pm` of 0.3 from 220 Hz up. It speaks from about 0.36 at 220 and
///   440 Hz and 0.4 at 880 Hz, a narrower aperture or a recovery under 0 needs more, and a `pm`
///   of 1 or more holds the reed shut against a still bore.
/// - **Harmonics.** All of them: at a `pm` of 0.45 to 0.55 the second is over half the first from
///   110 to 440 Hz, where a [`Clarinet`](crate::Clarinet)'s is under a twentieth.
/// - **Brightness.** It brightens as the blow rises from the threshold to about 0.45, and darkens
///   again as a harder blow keeps the reed shut for more of each period.
/// - **Register.** The second register is the octave, where a cylinder's is the twelfth. At an
///   apex ratio of 0.2 and 220 Hz, a `pm` of 0.45 sounds the first and 0.7 the octave.
///
/// # Examples
///
/// An oboe's A and a bassoon's low B flat are settings of one instrument:
///
/// ```
/// use tutti_dsp_waveguide::{
///     ApexRatio, DoubleReed, DoubleReedControls, DoubleReedFlow, HighestPitch, LowestPitch,
///     PressureRecovery, RadiationLoss, ReedAperture,
/// };
/// use tutti_units::{Hz, SampleRate};
///
/// let oboe = DoubleReedControls {
///     frequency: Hz::new(440.0),
///     reed: DoubleReedFlow::DEFAULT,
///     apex: ApexRatio::new(0.3).unwrap(),
///     loss: RadiationLoss::new(0.03).unwrap(),
/// };
/// let bassoon = DoubleReedControls {
///     frequency: Hz::new(58.27),
///     reed: DoubleReedFlow::new(
///         ReedAperture::new(0.35).unwrap(),
///         PressureRecovery::new(0.5).unwrap(),
///     ),
///     apex: ApexRatio::new(0.4).unwrap(),
///     loss: RadiationLoss::new(0.015).unwrap(),
/// };
/// let highest = HighestPitch::new(Hz::new(1_500.0)).unwrap();
/// for controls in [oboe, bassoon] {
///     let mut reed = DoubleReed::<f32>::new(LowestPitch::DEFAULT, highest, SampleRate::HZ_48000);
///     reed.retarget(&controls);
///     let mut block = vec![0.6f32; 48_000];
///     reed.process(&mut block);
///     assert!(block.iter().all(|y| y.is_finite()) && block[40_000..].iter().any(|&y| y.abs() > 0.01));
/// }
/// ```
#[derive(Clone, Debug)]
pub struct DoubleReed<F: Real> {
    pub(crate) bore: ConicalBore<F>,
    reed: DoubleReedFlow,
    /// Whether the mouth pressure of the last frame was not 0.
    blowing: bool,
    since: Since,
}

impl<F: Real> DoubleReed<F> {
    /// Creates a silent instrument at [`DoubleReedControls::DEFAULT`] whose pitch goes from
    /// `lowest` to `highest` at `rate`. Allocates the bore, so call it when setting up and not from
    /// a real-time audio callback.
    #[must_use]
    pub fn new(lowest: LowestPitch, highest: HighestPitch, rate: SampleRate) -> Self {
        let mut reed = Self {
            bore: ConicalBore::new(lowest, highest, rate),
            reed: DoubleReedFlow::DEFAULT,
            blowing: false,
            since: Since::default(),
        };
        reed.retarget(&DoubleReedControls::DEFAULT);
        reed
    }

    /// Takes `controls` at once; the bore's contents are kept, so a change that moves the pitch by
    /// more than a fraction of a semitone at once is not click-free.
    pub fn retarget(&mut self, controls: &DoubleReedControls) {
        let at_rest = self.bore.is_at_rest();
        let before = self.bore.bound();
        self.reed = controls.reed;
        self.bore.retarget(&controls.cone());
        self.since.design(at_rest, self.bore.bound() != before);
    }

    /// Returns [`Tail::Unknown`] while the instrument is blown (the last frame's mouth pressure was
    /// not 0), and otherwise the [`ConicalBore::tail`] of its bore: how long it rings until nothing
    /// it can still output is above `floor` of the largest mouth pressure it took, for the controls
    /// last taken, and what an earlier bore left is counted as there. The result may be longer than
    /// the true ring-out but never shorter.
    ///
    /// ```
    /// use tutti_dsp_waveguide::{DoubleReed, HighestPitch, LowestPitch};
    /// use tutti_units::{Db, Hz, SampleRate, Tail};
    ///
    /// let highest = HighestPitch::new(Hz::new(1_500.0)).unwrap();
    /// let mut reed = DoubleReed::<f32>::new(LowestPitch::DEFAULT, highest, SampleRate::HZ_48000);
    /// reed.tick(0.6);
    /// assert_eq!(reed.tail(Db::new(-60.0)), Tail::Unknown);
    /// reed.tick(0.0);
    /// assert!(matches!(reed.tail(Db::new(-60.0)), Tail::Finite(_)));
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.blowing {
            Tail::Unknown
        } else {
            self.since.tail(
                floor,
                |floor| self.bore.design_tail(floor),
                |level| self.bore.tail_now(level),
            )
        }
    }

    /// Returns how long the sound the reed holds now rings while it is not blown, until nothing it
    /// can still output is above `level`, an absolute linear amplitude of the output (1.0 is
    /// the output value 1, whatever was put in): its bore's
    /// [`tail_now`](ConicalBore::tail_now), since with no mouth pressure the reed's flow is never
    /// against the pressure across it. [`Tail::Unknown`] while blown.
    ///
    /// `level` is not the `floor` of [`tail`](Self::tail), which is in decibels under the peak of
    /// the input: their types keep the two apart.
    #[must_use]
    pub fn tail_now(&self, level: Amplitude) -> Tail {
        if self.blowing {
            Tail::Unknown
        } else {
            self.bore.tail_now(level)
        }
    }

    /// Whether every state the next frame reads is exactly 0, as [`ConicalBore::is_at_rest`]. No
    /// pressure then gives exactly 0 out for ever, and [`advance`](Self::advance) is the same as
    /// running it, bit for bit.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.bore.is_at_rest()
    }

    /// Moves the instrument on by `frames` frames of no pressure without running them. Call it for
    /// a stretch that is skipped while the instrument [is at rest](Self::is_at_rest): there is then
    /// nothing to move, and the work is none.
    pub fn advance(&mut self, frames: Samples) {
        if frames.get() > 0 {
            self.blowing = false;
        }
    }

    /// Silences the bore. The controls are kept.
    pub fn reset(&mut self) {
        self.blowing = false;
        self.since.forget();
        self.bore.reset();
    }

    /// Returns whether the bore holds only finite values; asked at the end of a block, a `false` is
    /// answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.bore.is_finite()
    }

    /// Processes one frame: `pressure` is the mouth pressure, and the return value is the pressure
    /// radiated from the open end.
    #[inline]
    pub fn tick(&mut self, pressure: F) -> F {
        self.since.input(pressure.into());
        if !self.blowing && pressure != F::ZERO {
            self.since.excite();
        }
        self.blowing = pressure != F::ZERO;
        let reed = &self.reed;
        self.bore
            .tick(|open, z| open + z * reed.flow_against(pressure - open, z))
    }

    /// Runs the mouth pressures in `block` through the instrument in place, and resets it if a NaN
    /// or an infinity reached the bore: the block that wrote it is passed on, and the next one
    /// starts from silence.
    pub fn process(&mut self, block: &mut [F]) {
        for p in &mut *block {
            *p = self.tick(*p);
        }
        if !self.is_finite() {
            self.reset();
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod acoustic_tests;
