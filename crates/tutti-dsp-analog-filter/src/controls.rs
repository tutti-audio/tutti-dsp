use tutti_units::{Drive, Hz, Resonance};

/// Which response a ladder has: low-pass or high-pass, at 12 or 24 dB per octave.
///
/// All four share one circuit and differ only in which signals are mixed into the output
/// (Zavalishin, chapter 5).
///
/// Switching between them costs nothing.
///
/// # Algorithm
///
/// With `L = 1 / (1 + s)` for one stage and `u` the input of the first, the four outputs are
/// `L^2 u`, `L^4 u`, `(1 - L)^2 u` and `(1 - L)^4 u`.
///
/// See [`LadderControls`] for an example.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LadderType {
    /// A low-pass falling 12 dB per octave.
    LP12,
    /// A low-pass falling 24 dB per octave: the classic sound.
    LP24,
    /// A high-pass falling 12 dB per octave toward the lows.
    HP12,
    /// A high-pass falling 24 dB per octave toward the lows.
    HP24,
}

/// Where a ladder rounds off loud signals.
///
/// *Saturation* squeezes a loud signal toward a limit (here with a `tanh` curve), which adds warmth
/// and distortion. All three choices sound the same for quiet signals. There is no default.
///
/// # Examples
///
/// A loud constant is squeezed by `PerStage` and not by `Linear`:
///
/// ```
/// use tutti_dsp_analog_filter::{LadderCoefficients, LadderControls, LadderState, LadderType};
/// use tutti_dsp_analog_filter::LadderSaturation;
/// use tutti_units::{Drive, Hz, Resonance, SampleRate};
///
/// let mut controls = LadderControls {
///     ladder_type: LadderType::LP24,
///     cutoff: Hz::new(1_000.0),
///     resonance: Resonance::new(0.5).unwrap(),
///     drive: Drive::UNITY,
///     saturation: LadderSaturation::Linear,
/// };
/// let rate = SampleRate::HZ_48000;
/// let clean = LadderCoefficients::<f64>::new(&controls, rate)?;
/// controls.saturation = LadderSaturation::PerStage;
/// let warm = LadderCoefficients::<f64>::new(&controls, rate)?;
///
/// let (mut a, mut b) = (LadderState::default(), LadderState::default());
/// let (mut y_clean, mut y_warm) = (0.0, 0.0);
/// for _ in 0..4_000 {
///     y_clean = clean.tick(&mut a, 8.0);
///     y_warm = warm.tick(&mut b, 8.0);
/// }
/// // Clean: a third of the input. Warm: a `tanh` at every stage cannot pass more than 1.
/// assert!((y_clean - 8.0 / 3.0).abs() < 1e-9);
/// assert!(y_warm.abs() < 1.0);
/// # Ok::<(), tutti_dsp_section::DesignError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LadderSaturation {
    /// No saturation: a clean filter.
    ///
    /// At a resonance of 1 it rings forever. The other two models behave like this one for quiet
    /// signals.
    Linear,
    /// One `tanh` on the signal entering the loop. The four stages stay clean.
    ///
    /// At resonance 0, a constant comes out as one `tanh` of itself.
    Input,
    /// A `tanh` at every stage, the richest and the most expensive.
    ///
    /// At resonance 0, a constant comes out as `tanh` applied four times.
    ///
    /// It is solved with [`NEWTON_CAP`](tutti_dsp_nonlinear::NEWTON_CAP) steps per sample. The
    /// bench `benches/ladder.rs` measures its cost against [`Input`](Self::Input).
    PerStage,
}

/// The settings of a Moog ladder.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analog_filter::{LadderControls, LadderSaturation, LadderType};
/// use tutti_units::{Drive, Hz, Resonance};
///
/// let controls = LadderControls {
///     ladder_type: LadderType::LP24,
///     cutoff: Hz::new(800.0),
///     resonance: Resonance::new(0.7).unwrap(),
///     drive: Drive::UNITY,
///     saturation: LadderSaturation::PerStage,
/// };
/// assert_eq!(controls.ladder_type, LadderType::LP24);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LadderControls {
    /// Low-pass or high-pass, and how steep.
    pub ladder_type: LadderType,
    /// The cutoff frequency. It must be above 0 Hz and below half the sample rate.
    pub cutoff: Hz,
    /// How much is fed back, from 0 to 1. At 1 the filter rings on its own at the cutoff.
    ///
    /// The loop gain is `k = 4 * resonance`. This is not a [`Q`](tutti_units::Q).
    pub resonance: Resonance,
    /// A multiplier of the input. More drive pushes harder into the saturation.
    pub drive: Drive,
    /// Where the filter saturates.
    pub saturation: LadderSaturation,
}
