//! [`LadderType`], [`LadderSaturation`] and [`LadderControls`]: what a ladder is asked to be.

use tutti_units::{Drive, Hz, Resonance};

/// Which tap of the four-stage ladder is the output, and so the response and slope the filter
/// presents (Zavalishin, *The Art of VA Filter Design*, chapter 5, "Ladder filter").
///
/// All four run the same four stages and the same feedback and differ only in which signals are
/// mixed, so the type costs nothing to switch. With `L = 1 / (1 + s)` the stage of the analog
/// prototype and `u` the input of the first stage, the taps are `L^2 u` (12 dB low-pass), `L^4 u`
/// (24 dB low-pass, the classic response), `(1 - L)^2 u` (12 dB high-pass) and `(1 - L)^4 u` (24 dB
/// high-pass); the high-pass taps are the binomial mixes `u - 2 y1 + y2` and `u - 4 y1 + 6 y2 - 4
/// y3 + y4` of the stage outputs.
///
/// There is no default: the tap is what the filter is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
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
/// use tutti_dsp_ladder::LadderSaturation;
///
/// // The cheap model for a voice engine, the full one for a filter node.
/// let _ = (LadderSaturation::Input, LadderSaturation::PerStage);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LadderSaturation {
    /// No saturator: the loop is solved in closed form and the four stages are linear. At resonance
    /// 1 the poles are on the unit circle and the output does not decay; the filter is the exact
    /// image of the analog ladder, the reference the other two reduce to for small signals.
    Linear,
    /// One saturator, on the loop's input: the loop is solved in closed form as for
    /// [`Linear`](Self::Linear) and its solution goes through one `tanh`, leaving the stages linear.
    /// A constant input at resonance 0 settles to `tanh` applied once.
    Input,
    /// A saturator at each stage's input and in the loop: the implicit loop equation is solved by a
    /// capped Newton iteration ([`NEWTON_CAP`](tutti_dsp_nonlinear::NEWTON_CAP) steps from the
    /// closed-form solution of the linear loop). A constant input at resonance 0 settles to `tanh`
    /// applied four times. About an order of magnitude more than [`Input`](Self::Input) a frame.
    PerStage,
}

/// What a ladder is asked to do: its tap, cutoff, resonance, the gain into the loop and where it
/// saturates.
///
/// # Examples
///
/// ```
/// use tutti_dsp_ladder::{LadderControls, LadderSaturation, LadderType};
/// use tutti_units::{Drive, Hz, Resonance};
///
/// let controls = LadderControls {
///     ty: LadderType::LP24,
///     cutoff: Hz::new(800.0),
///     resonance: Resonance::new(0.7).unwrap(),
///     drive: Drive::UNITY,
///     saturation: LadderSaturation::PerStage,
/// };
/// assert_eq!(controls.ty, LadderType::LP24);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LadderControls {
    /// The tap taken as the output.
    pub ty: LadderType,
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
