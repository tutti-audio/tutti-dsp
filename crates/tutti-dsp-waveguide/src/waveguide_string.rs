//! [`WaveguideString`]: a string as two traveling waves between two reflecting ends.

use core::num::NonZeroUsize;

use tutti_dsp_delay_line::{
    AllPassForm, DelayFilter, DelayLine, InterpolationMode, echo_train_spread,
};
use tutti_dsp_section::{FirstOrder, FirstOrderState};
use tutti_units::{
    AllPassCoefficient, Bipolar, Hz, Normalized, PerTripDecay, ReadPosition, Real, SampleRate,
    Samples, Seconds, Tail,
};

use crate::tuning::{LowestPitch, StringTuning, loop_gain, period, two_point_average};

/// The controls of a [`WaveguideString`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveguideControls {
    /// The pitch, held between the string's lowest and `fs / 8`. One that is not finite and above
    /// zero reads as the lowest.
    pub frequency: Hz,
    /// The time the round trip's gain takes to fall 60 dB, the end filters' loss apart (T60). One
    /// that is not above zero is a string that does not ring.
    pub decay: Seconds,
    /// Where the input enters, a fraction of the string from the nut, rounded to a whole frame of
    /// the rail and held inside it.
    pub excitation: Normalized,
    /// Where the output is read, a fraction of the string from the nut, rounded and held as the
    /// excitation is.
    pub pickup: Normalized,
}

impl WaveguideControls {
    /// A string at 220 Hz that rings for 2 s, excited a fifth of the way along and read a third of
    /// the way along.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(220.0),
        decay: Seconds::new(2.0),
        excitation: Normalized::new(0.2).unwrap(),
        pickup: Normalized::new(0.33).unwrap(),
    };
}

impl Default for WaveguideControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The two ends' averages together hold a delay of one frame.
const ENDS_DELAY: f64 = 1.0;

/// A string as two traveling waves between a nut and a bridge, over the float `F` (Julius O.
/// Smith, *Physical Audio Signal Processing*, "Digital Waveguide Models": the traveling-wave
/// solution of the ideal string, "Rigid Terminations", "Lossy Digital Waveguides" with the loss
/// lumped at the ends).
///
/// Two rails of `M` frames carry the waves, one from the nut to the bridge and one back. Each end
/// reflects with an inversion (a rigid termination), the gain `sqrt(rho)` and the two-point average
/// `(1 + z^-1) / 2` (a delay of half a frame and the magnitude `cos(w / 2)`), and the nut holds the
/// all-pass that supplies the fraction of a frame of the tuning ([`StringTuning`]). A round trip is
/// `P = 2 M + 1 + d` frames, `d` the all-pass's phase delay at the fundamental, so the string sounds
/// `fs / P`, and its modes near `j fs / P` for whole `j` (the all-pass is tuned at the
/// fundamental and its delay falls a little with frequency); the gains of the two ends multiply to
/// `rho`, the round trip's gain that falls 60 dB in the decay time.
///
/// The input is injected at the excitation position, half into each rail
/// ([`DelayLine::add`]), and the output is the sum of the two waves at the pickup position (the
/// displacement of the string is the sum of its traveling waves). A mode `j` has the shape
/// `sin(j pi x)` along the string of length 1, so an excitation or a pickup at a node of it
/// leaves the mode out of the output, to within the end filters' loss: the average makes the
/// ends reflect a little less than a node's perfect cancellation needs.
///
/// A NaN or an infinity that enters a rail is carried round the string until
/// [`process`](Self::process) resets it after the block that wrote it; a caller of
/// [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block.
///
/// Everything is allocated in [`new`](Self::new); nothing after it allocates.
///
/// # Examples
///
/// A string of 500 Hz at 49 kHz has a round trip of 98 frames, rails of 48, and an all-pass that
/// is one frame of delay: the pickup repeats at the round trip, each time through the two ends'
/// averages, `h[n] = rho (h[n - 99] + 2 h[n - 100] + h[n - 101]) / 4`:
///
/// ```
/// use tutti_dsp_waveguide::{LowestPitch, WaveguideControls, WaveguideString};
/// use tutti_units::{Hz, SampleRate, Seconds};
///
/// let rate = SampleRate::new(49_000.0).unwrap();
/// let mut string = WaveguideString::<f64>::new(LowestPitch::DEFAULT, rate);
/// string.retarget(&WaveguideControls {
///     frequency: Hz::new(500.0),
///     decay: Seconds::new(0.5),
///     ..WaveguideControls::DEFAULT
/// });
/// let mut h = vec![0.0; 400];
/// h[0] = 1.0;
/// string.process(&mut h);
/// let rho = string.loop_gain().get();
/// let n = 250;
/// let want = rho * (h[n - 99] + 2.0 * h[n - 100] + h[n - 101]) / 4.0;
/// assert!((h[n] - want).abs() < 1e-15);
/// ```
#[derive(Clone, Debug)]
pub struct WaveguideString<F> {
    rate: SampleRate,
    lowest: LowestPitch,
    /// The wave from the nut to the bridge, and the one back.
    right: DelayLine<F>,
    left: DelayLine<F>,
    bridge_loss: FirstOrder<F>,
    bridge_state: FirstOrderState<F>,
    nut_loss: FirstOrder<F>,
    nut_state: FirstOrderState<F>,
    allpass: DelayFilter<F>,
    tuning: StringTuning,
    rail: usize,
    /// The rail's length as a read position, the argument of the loop tap.
    tap: ReadPosition,
    /// The excitation and the pickup, in whole frames from the nut.
    excite_at: usize,
    pick_at: usize,
    period: f64,
    rho: PerTripDecay,
    /// One end's gain, `sqrt(rho)`.
    end: F,
}

impl<F: Real> WaveguideString<F> {
    /// Two rails per string: the whole delay of a loop is a multiple of this.
    const RAILS: usize = 2;

    /// A silent string at [`WaveguideControls::DEFAULT`] whose pitch goes down to `lowest` at
    /// `rate`. Allocates two delay lines, each half as long as the loop of the lowest pitch: build
    /// it on the control side. A `lowest` above `fs / 8` leaves one pitch, the highest.
    #[must_use]
    pub fn new(lowest: LowestPitch, rate: SampleRate) -> Self {
        let longest = period(Hz::ZERO, lowest, rate, Self::RAILS);
        let tuning = StringTuning::design(longest, ENDS_DELAY, Self::RAILS);
        let rail = tuning.whole().get() / Self::RAILS;
        let mut string = Self {
            rate,
            lowest,
            right: DelayLine::new(Samples::new(rail)),
            left: DelayLine::new(Samples::new(rail)),
            bridge_loss: two_point_average(),
            bridge_state: FirstOrderState::default(),
            nut_loss: two_point_average(),
            nut_state: FirstOrderState::default(),
            allpass: DelayFilter::allpass(
                AllPassForm::Lattice,
                NonZeroUsize::MIN,
                AllPassCoefficient::NEUTRAL,
            ),
            tuning,
            rail,
            tap: ReadPosition::from_samples(Samples::new(rail)),
            excite_at: 1,
            pick_at: 1,
            period: longest,
            rho: PerTripDecay::SILENT,
            end: F::ZERO,
        };
        string.retarget(&WaveguideControls::DEFAULT);
        string
    }

    /// The loop's split at the controls last taken: its whole delay (twice the rail) and the
    /// all-pass.
    #[must_use]
    pub fn tuning(&self) -> StringTuning {
        self.tuning
    }

    /// The round trip's gain `rho` at the controls last taken, the fraction one round trip keeps
    /// before the ends' averages.
    #[must_use]
    pub fn loop_gain(&self) -> PerTripDecay {
        self.rho
    }

    /// The excitation and the pickup, in whole frames from the nut, at the controls last taken.
    #[must_use]
    pub fn taps(&self) -> (Samples, Samples) {
        (Samples::new(self.excite_at), Samples::new(self.pick_at))
    }

    /// Takes `controls`; the waves are kept. No allocation.
    ///
    /// The tuning jumps with the call (the rails' length changes and the all-pass coefficient
    /// steps), so a retune is not click-free in itself. Retuned at control rate (every 16 to 64
    /// frames) with a small step the jumps are not heard: a bend of 0.2 semitone at 220 Hz is as
    /// smooth as the unbent string, and one of a semitone in half a second at 1 kHz is a few small
    /// ticks, one where the whole delay crosses a frame. A voice that glides or bends ramps the
    /// frequency itself and calls this once per control tick (a few `sin`, `exp` and `sqrt`, no
    /// allocation).
    pub fn retarget(&mut self, controls: &WaveguideControls) {
        let (period, rho) = self.loop_of(controls);
        self.period = period;
        self.tuning = StringTuning::design(self.period, ENDS_DELAY, Self::RAILS);
        self.rail = self.tuning.whole().get() / Self::RAILS;
        self.tap = ReadPosition::from_samples(Samples::new(self.rail));
        self.allpass
            .retarget(Bipolar::clamped(self.tuning.coefficient().get()));
        let rail = self.rail;
        let at = |x: Normalized| {
            // `x` is in 0..=1, so the product is below `rail`'s range and the cast cannot wrap.
            let frames = <f64 as Real>::round(x.get() * rail as f64) as usize;
            frames.clamp(1, rail - 1)
        };
        self.excite_at = at(controls.excitation);
        self.pick_at = at(controls.pickup);
        self.rho = rho;
        self.end = F::from_design(<f64 as Real>::sqrt(rho.get()));
    }

    /// The round trip's period in frames and its gain `rho` at `controls`, for this string's lowest
    /// pitch and rate.
    fn loop_of(&self, controls: &WaveguideControls) -> (f64, PerTripDecay) {
        let period = period(controls.frequency, self.lowest, self.rate, Self::RAILS);
        let rho = loop_gain(Seconds::new(period / self.rate.get()), controls.decay);
        (period, rho)
    }

    /// Silences the waves. The tuning, the decay and the positions are kept. No allocation.
    pub fn reset(&mut self) {
        self.right.reset();
        self.left.reset();
        self.bridge_state = FirstOrderState::default();
        self.nut_state = FirstOrderState::default();
        self.allpass.reset();
    }

    /// Whether the rails hold only finite frames; asked at the end of a block, a `false` is
    /// answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.right.is_finite() && self.left.is_finite()
    }

    /// One frame in, one out.
    #[inline]
    pub fn tick(&mut self, x: F) -> F {
        let nearest = InterpolationMode::Nearest;
        // Each wave reaches the end of its rail `M` frames after it entered.
        let at_bridge = self.bridge_loss.tick(
            &mut self.bridge_state,
            self.right.loop_tap(self.tap, nearest),
        );
        let at_nut = self
            .nut_loss
            .tick(&mut self.nut_state, self.left.loop_tap(self.tap, nearest));
        let into_left = -(self.end * at_bridge);
        let into_right = self.allpass.tick(-(self.end * at_nut));
        self.right.push(into_right);
        self.left.push(into_left);
        // The frame just pushed is position 0 of its rail: the nut's on the right rail, the
        // bridge's (position `M`) on the left.
        let injected = x * F::lit(0.5);
        self.right.add(Samples::new(self.excite_at), injected);
        self.left
            .add(Samples::new(self.rail - self.excite_at), injected);
        self.right.read_whole(Samples::new(self.pick_at))
            + self.left.read_whole(Samples::new(self.rail - self.pick_at))
    }

    /// Runs `block` through the string in place, and resets the string if a NaN or an infinity
    /// reached its rails: the block that wrote it is passed on, and the next one starts from
    /// silence. No allocation.
    pub fn process(&mut self, block: &mut [F]) {
        for x in &mut *block {
            *x = self.tick(*x);
        }
        if !self.is_finite() {
            self.reset();
        }
    }

    /// How long the string rings after its input stops, until it is
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) down, erring long, for the controls last taken:
    /// the first round trip and the trips to the floor at the round trip's gain `rho` (the ends'
    /// averages only shorten it), each as long as the period and the two frames the all-pass
    /// spreads an echo over.
    #[must_use]
    pub fn tail(&self) -> Tail {
        Tail::Finite(echo_train_spread(self.period, 2, self.rho.get()))
    }

    /// The [`tail`](Self::tail) the string would have at `controls`, without taking them: the
    /// string is not touched, so a caller that asks for controls not yet applied does not retune
    /// it. It is the `tail()` after `retarget(controls)`; the positions do not enter it.
    #[must_use]
    pub fn tail_at(&self, controls: &WaveguideControls) -> Tail {
        let (period, rho) = self.loop_of(controls);
        Tail::Finite(echo_train_spread(period, 2, rho.get()))
    }
}

#[cfg(test)]
mod tests;
