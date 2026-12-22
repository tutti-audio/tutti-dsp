use tutti_units::{Drive, Hz, Resonance};

/// Which output of the four-stage ladder is used, which sets the response (low-pass or high-pass)
/// and its slope (12 or 24 dB per octave); after Zavalishin, *The Art of VA Filter Design*,
/// chapter 5.
///
/// All four run the same four stages and the same feedback and differ only in which signals are
/// mixed, so the type costs nothing to switch. With `L = 1 / (1 + s)` the stage of the analog
/// prototype and `u` the input of the first stage, the taps are `L^2 u` (12 dB low-pass), `L^4 u`
/// (24 dB low-pass, the classic response), `(1 - L)^2 u` (12 dB high-pass) and `(1 - L)^4 u` (24 dB
/// high-pass); the high-pass taps are the binomial mixes `u - 2 y1 + y2` and `u - 4 y1 + 6 y2 - 4
/// y3 + y4` of the stage outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LadderType {
    /// The second stage's output: a low-pass at 12 dB per octave.
    LP12,
    /// The fourth stage's output: a low-pass at 24 dB per octave.
    LP24,
    /// The binomial mix `u - 2 y1 + y2`: a high-pass at 12 dB per octave.
    HP12,
    /// The binomial mix `u - 4 y1 + 6 y2 - 4 y3 + y4`: a high-pass at 24 dB per octave.
    HP24,
}

/// Where a ladder's `tanh` saturators sit: the three models of its zero-delay loop.
///
/// All three close the loop within the frame and have the same response for a signal small against
/// the saturator's knee, the analog ladder `1 / ((1 + s)^4 + k)` under the bilinear transform
/// prewarped at the cutoff; they differ in what a loud signal does and in what a frame costs. There
/// is no default: each configuration states its own.
///
/// # Examples
///
/// ```
/// use tutti_dsp_analog_filter::LadderSaturation;
///
/// # use tutti_dsp_analog_filter::{LadderCoefficients, LadderControls, LadderState, LadderType};
/// # use tutti_units::{Drive, Hz, Resonance, SampleRate};
/// let rate = SampleRate::HZ_48000;
/// let mut controls = LadderControls {
///     ladder_type: LadderType::LP24,
///     cutoff: Hz::new(1_000.0),
///     resonance: Resonance::new(0.5).unwrap(),
///     drive: Drive::UNITY,
///     saturation: LadderSaturation::Linear,
/// };
/// let linear = LadderCoefficients::<f64>::new(&controls, rate).unwrap();
/// controls.saturation = LadderSaturation::PerStage;
/// let saturated = LadderCoefficients::<f64>::new(&controls, rate).unwrap();
/// // A loud constant is compressed by the per-stage model and not by the linear one: the linear
/// // loop converges to `8 / (1 + k)` and a `tanh` at every stage cannot pass more than 1.
/// let (mut a, mut b) = (LadderState::default(), LadderState::default());
/// let (mut y_linear, mut y_saturated) = (0.0, 0.0);
/// for _ in 0..4_000 {
///     y_linear = linear.tick(&mut a, 8.0);
///     y_saturated = saturated.tick(&mut b, 8.0);
/// }
/// assert!((y_linear - 8.0 / 3.0).abs() < 1e-9);
/// assert!(y_saturated.abs() < 1.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LadderSaturation {
    /// No saturator: the loop is solved in closed form and the four stages are linear. At resonance
    /// 1 the poles are on the unit circle and the output does not decay; the filter is the exact
    /// image of the analog ladder, the reference the other two reduce to for small signals.
    Linear,
    /// One saturator, on the loop's input: the loop is solved in closed form as for
    /// [`Linear`](Self::Linear) and its solution goes through one `tanh`, leaving the stages linear.
    /// A constant input at resonance 0 converges to `tanh` applied once.
    Input,
    /// A saturator at each stage's input and in the loop: the implicit loop equation is solved by a
    /// capped Newton iteration ([`NEWTON_CAP`](tutti_dsp_nonlinear::NEWTON_CAP) steps from the
    /// closed-form solution of the linear loop). A constant input at resonance 0 converges to `tanh`
    /// applied four times. About an order of magnitude more than [`Input`](Self::Input) a frame.
    PerStage,
}

/// What a ladder is asked to be and to do: its tap, cutoff, resonance, the gain into the loop and
/// where it saturates.
///
/// The tap is a [`LadderType`] and the saturation a [`LadderSaturation`].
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
    /// The tap taken as the output.
    pub ladder_type: LadderType,
    /// The cutoff: where the analog prototype's stages have their corner. It must be above 0 Hz and
    /// below the Nyquist frequency.
    pub cutoff: Hz,
    /// The loop gain as a fraction of `4`: `k = 4 resonance`. At 1 the analog ladder oscillates by
    /// itself at the cutoff. This is not a [`Q`](tutti_units::Q).
    pub resonance: Resonance,
    /// The gain into the loop, a multiplier of the input.
    pub drive: Drive,
    /// Where the `tanh` saturators sit.
    pub saturation: LadderSaturation,
}
