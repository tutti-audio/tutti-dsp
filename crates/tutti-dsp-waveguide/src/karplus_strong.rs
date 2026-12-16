//! [`KarplusStrong`]: a plucked string as a delay loop with a two-point-average loss filter.

use core::num::NonZeroUsize;

use tutti_dsp_delay_line::{AllPassForm, DelayFilter, DelayLine, InterpolationMode};
use tutti_dsp_lti::TAIL_FLOOR;
use tutti_dsp_section::{FirstOrder, FirstOrderState, ring};
use tutti_units::{
    AllPassCoefficient, Bipolar, Hz, PerTripDecay, ReadPosition, Real, SampleRate, Samples,
    Seconds, Tail,
};

use crate::tuning::{
    AVERAGE_DELAY, LowestPitch, StringTuning, loop_gain, period, two_point_average,
};

/// The controls of a [`KarplusStrong`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KarplusStrongControls {
    /// The pitch, held between the string's lowest and `fs / 6`. One that is not finite and above
    /// zero reads as the lowest.
    pub frequency: Hz,
    /// The time the loop gain `rho` takes to fall 60 dB, the loss filter apart (T60). One that is
    /// not above zero is a loop that does not ring.
    pub decay: Seconds,
}

impl KarplusStrongControls {
    /// A string at 220 Hz that rings for 2 s.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(220.0),
        decay: Seconds::new(2.0),
    };
}

impl Default for KarplusStrongControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A plucked string over the float `F`: the Karplus-Strong loop
/// `y[n] = x[n] + rho A(z) L(z) y[n - N]` (Karplus and Strong, "Digital Synthesis of
/// Plucked-String and Drum Timbres", 1983; Jaffe and Smith, "Extensions of the Karplus-Strong
/// Plucked-String Algorithm", 1983; Julius O. Smith, *Physical Audio Signal Processing*,
/// "Karplus-Strong Algorithm").
///
/// `x` is the excitation, summed into the loop (a burst of noise is the plucked string of the
/// original, which filled the delay with it), and `y` is the output. The loop is a delay line of
/// `N` whole frames, the loss filter `L(z) = (1 + z^-1) / 2` (the two-point average, magnitude
/// `cos(w / 2)` and a delay of half a frame at every frequency), a first-order all-pass `A(z)`
/// that supplies the fraction of a frame ([`StringTuning`]) and the gain `rho`. The loop is
/// `P = N + 1/2 + d` frames long, `d` the all-pass's phase delay at the fundamental, so the string
/// sounds `fs / P` exactly. Each period the fundamental keeps `rho cos(w0 / 2)`, and harmonic `k`
/// keeps `rho cos(pi k f0 / fs)`: the upper partials die sooner and the tone darkens as it rings.
/// The resonance of harmonic `k` has the height `1 / (1 - rho cos(pi k f0 / fs))` when the loop is
/// a whole number of periods at it, as the fundamental always is.
///
/// A control that moves the pitch tunes the loop at once: the line's length jumps and its content
/// is kept, so a sweep is not click-free. A NaN or an infinity that enters the loop is carried
/// round it until [`process`](Self::process) resets the string after the block that wrote it; a
/// caller of [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block.
///
/// Everything is allocated in [`new`](Self::new); nothing after it allocates.
///
/// # Examples
///
/// A string of 1 kHz at 48 kHz plucked by an impulse has a loop of 48 frames: `N = 46` frames of
/// line, half a frame of average and an all-pass of one and a half, since `48 = 46 + 1/2 + 3/2`.
/// Nothing sounds before the first echo, which the average spreads over frames 46 and 47:
///
/// ```
/// use tutti_dsp_waveguide::{KarplusStrong, KarplusStrongControls, LowestPitch};
/// use tutti_units::{Hz, SampleRate, Seconds};
///
/// let mut string = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
/// string.retarget(&KarplusStrongControls { frequency: Hz::new(1_000.0), decay: Seconds::new(1.0) });
/// let mut y = vec![0.0; 200];
/// y[0] = 1.0;
/// string.process(&mut y);
/// assert_eq!(y[0], 1.0);
/// assert!(y[1..46].iter().all(|&v| v == 0.0));
/// assert!(y[46..50].iter().any(|&v| v > 0.1));
/// ```
#[derive(Clone, Debug)]
pub struct KarplusStrong<F> {
    rate: SampleRate,
    lowest: LowestPitch,
    line: DelayLine<F>,
    loss: FirstOrder<F>,
    loss_state: FirstOrderState<F>,
    allpass: DelayFilter<F>,
    tuning: StringTuning,
    /// The loop's whole delay as a read position, the argument of the loop tap.
    tap: ReadPosition,
    period: f64,
    rho: PerTripDecay,
    gain: F,
}

impl<F: Real> KarplusStrong<F> {
    /// The shortest period: a string holds at most `fs / 6`.
    const SHORTEST_STEP: usize = 1;

    /// A silent string at [`KarplusStrongControls::DEFAULT`] whose pitch goes down to `lowest` at
    /// `rate`. Allocates a delay line as long as the loop of the lowest pitch: build it on the
    /// control side. A `lowest` above `fs / 6` leaves one pitch, the highest.
    #[must_use]
    pub fn new(lowest: LowestPitch, rate: SampleRate) -> Self {
        let longest = period(Hz::ZERO, lowest, rate, Self::SHORTEST_STEP);
        let capacity = StringTuning::design(longest, AVERAGE_DELAY, Self::SHORTEST_STEP).whole();
        let mut string = Self {
            rate,
            lowest,
            line: DelayLine::new(Samples::new(capacity.get())),
            loss: two_point_average(),
            loss_state: FirstOrderState::default(),
            allpass: DelayFilter::allpass(
                AllPassForm::Lattice,
                NonZeroUsize::MIN,
                AllPassCoefficient::NEUTRAL,
            ),
            tuning: StringTuning::design(longest, AVERAGE_DELAY, Self::SHORTEST_STEP),
            tap: ReadPosition::from_samples(Samples::new(1)),
            period: longest,
            rho: PerTripDecay::SILENT,
            gain: F::ZERO,
        };
        string.retarget(&KarplusStrongControls::DEFAULT);
        string
    }

    /// The loop's split at the controls last taken: its whole delay and the all-pass.
    #[must_use]
    pub fn tuning(&self) -> StringTuning {
        self.tuning
    }

    /// The loop gain `rho` at the controls last taken, the fraction one trip keeps before the
    /// loss filter.
    #[must_use]
    pub fn loop_gain(&self) -> PerTripDecay {
        self.rho
    }

    /// Takes `controls`; the loop's content is kept. No allocation.
    ///
    /// The tuning jumps with the call: the line's length changes and the all-pass coefficient steps,
    /// so a retune is not click-free in itself. Retuned at control rate (every 16 to 64 frames) with
    /// a small step the jumps are not heard: a bend of 0.2 semitone at 220 Hz is as smooth as the
    /// unbent string, and one of a semitone in half a second at 1 kHz is a few small ticks, one
    /// where the whole delay crosses a frame. A voice that glides or bends ramps the frequency
    /// itself and calls this once per control tick (a few `sin`, `exp` and `sqrt`, no allocation); a
    /// change of the read position per frame is `ModulatedDelay`'s
    /// job and a different type.
    pub fn retarget(&mut self, controls: &KarplusStrongControls) {
        let (period, rho) = self.loop_of(controls);
        self.period = period;
        self.tuning = StringTuning::design(self.period, AVERAGE_DELAY, Self::SHORTEST_STEP);
        self.allpass
            .retarget(Bipolar::clamped(self.tuning.coefficient().get()));
        self.tap = ReadPosition::from_samples(Samples::new(self.tuning.whole().get()));
        self.rho = rho;
        self.gain = F::from_design(rho.get());
    }

    /// The loop's period in frames and its gain `rho` at `controls`, for this string's lowest pitch
    /// and rate.
    fn loop_of(&self, controls: &KarplusStrongControls) -> (f64, PerTripDecay) {
        let period = period(
            controls.frequency,
            self.lowest,
            self.rate,
            Self::SHORTEST_STEP,
        );
        let rho = loop_gain(Seconds::new(period / self.rate.get()), controls.decay);
        (period, rho)
    }

    /// Silences the loop. The tuning and the decay are kept. No allocation.
    pub fn reset(&mut self) {
        self.line.reset();
        self.loss_state = FirstOrderState::default();
        self.allpass.reset();
    }

    /// Whether the loop holds only finite frames; asked at the end of a block, a `false` is
    /// answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.line.is_finite()
    }

    /// One frame in, one out.
    #[inline]
    pub fn tick(&mut self, x: F) -> F {
        // The frame `N` steps before the one pushed now.
        let old = self.line.loop_tap(self.tap, InterpolationMode::Nearest);
        let average = self.loss.tick(&mut self.loss_state, old);
        let y = x + self.gain * self.allpass.tick(average);
        self.line.push(y);
        y
    }

    /// Runs `block` through the string in place, and resets the string if a NaN or an infinity
    /// reached its loop: the block that wrote it is passed on, and the next one starts from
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
    /// [`TAIL_FLOOR`] down, erring long, for the controls last taken: the first trip and the
    /// trips to the floor at the loop gain `rho` (the loss filter only shortens it), each as long
    /// as the period and the two frames the all-pass spreads an echo over.
    #[must_use]
    pub fn tail(&self) -> Tail {
        Tail::Finite(ring_out(self.rho, self.period))
    }

    /// The [`tail`](Self::tail) the string would have at `controls`, without taking them: the loop
    /// is not touched, so a caller that asks for controls not yet applied (the ones in flight, or
    /// the next target) does not retune the string. It is the `tail()` after `retarget(controls)`.
    #[must_use]
    pub fn tail_at(&self, controls: &KarplusStrongControls) -> Tail {
        let (period, rho) = self.loop_of(controls);
        Tail::Finite(ring_out(rho, period))
    }
}

/// The frames a loop of `period` frames rings to the tail floor at `rho` a trip.
pub(crate) fn ring_out(rho: PerTripDecay, period: f64) -> Samples {
    let trips = ring(rho.get(), TAIL_FLOOR).to_samples_ceil().get() as f64;
    // `as` saturates, so a gain too close to 1 gives the longest count and not a wrapped one.
    Samples::new(<f64 as Real>::ceil((1.0 + trips) * (period + 2.0)) as usize)
}

#[cfg(test)]
mod tests;
