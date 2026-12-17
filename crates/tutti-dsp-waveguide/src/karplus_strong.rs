//! [`KarplusStrong`]: a plucked string as a delay loop with a two-point-average loss filter.

use core::f64::consts::TAU;
use core::num::NonZeroUsize;

use tutti_dsp_delay_line::{
    AllPassFilter, AllPassForm, DelayLine, InterpolationMode, echo_train_spread, loop_gain,
};
use tutti_dsp_section::{FirstOrder, FirstOrderState};
use tutti_units::{
    AllPassCoefficient, Hz, PerTripDecay, ReadPosition, Real, SampleRate, Samples, Seconds, Tail,
};

use crate::dynamics::DynamicsBandwidth;
use crate::stiffness::{self, Dispersion, Inharmonicity};
use crate::stretch::DecayStretch;
use crate::tuning::{LowestPitch, StringTuning, period};

/// The pitch and decay time of a [`KarplusStrong`] string.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KarplusStrongControls {
    /// The pitch, limited to between the string's lowest and `fs / 6` (`fs` is the sample rate); a
    /// frequency outside that moves to the nearest limit, and one that is not finite and above zero
    /// is taken as the lowest.
    pub frequency: Hz,
    /// The time for the ring to fall by 60 dB (the T60 decay time), not counting the extra damping of
    /// the loss filter. A value that is not above zero gives a string that does not ring.
    pub decay: Seconds,
    /// The weight of the loss filter, which sets how fast the upper partials die against the
    /// fundamental ([`DecayStretch`]).
    pub stretch: DecayStretch,
    /// The bandwidth of the low-pass the excitation passes before it enters the loop, which sets how
    /// bright the pluck is ([`DynamicsBandwidth`]).
    pub dynamics: DynamicsBandwidth,
    /// The stiffness of the string: how far its partials stretch above the harmonics
    /// ([`Inharmonicity`]).
    pub inharmonicity: Inharmonicity,
}

impl KarplusStrongControls {
    /// A string at 220 Hz that rings for 2 s.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(220.0),
        decay: Seconds::new(2.0),
        stretch: DecayStretch::AVERAGE,
        dynamics: DynamicsBandwidth::UNLIMITED,
        inharmonicity: Inharmonicity::NONE,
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
/// "The Karplus-Strong Algorithm").
///
/// `x` is the excitation, passed through the dynamics low-pass ([`DynamicsBandwidth`]) and summed
/// into the loop (a burst of noise is the plucked string of the
/// original, which filled the delay with it), and `y` is the output. The loop is a delay line of
/// `N` whole frames, the loss filter `L(z) = (1 - S) + S z^-1` ([`DecayStretch`]; at the default
/// `S = 1/2` the two-point average `(1 + z^-1) / 2`, magnitude `cos(w / 2)` and a delay of half a
/// frame at every frequency), a first-order all-pass `A(z)` that supplies the fraction of a frame
/// ([`StringTuning`]) and the gain `rho`. A string with an [`Inharmonicity`] holds a cascade of
/// first-order all-passes in the loop as well, whose phase delay `s` falls with frequency, so the
/// upper partials sound sharp. The loop is `P = N + l + s + d` frames long, `l` the loss filter's
/// phase delay, `s` the cascade's (zero with no stiffness) and `d` the all-pass's, all at the
/// fundamental, so the string sounds `fs / P` exactly. Each period the fundamental keeps `rho |L(w0)|`, and harmonic `k` keeps
/// `rho |L(k w0)|` (`rho cos(pi k f0 / fs)` for the average): the upper partials die sooner and
/// the tone darkens as it rings. The resonance of harmonic `k` has the height
/// `1 / (1 - rho |L(k w0)|)` when the loop is a whole number of periods at it, as the fundamental
/// always is.
///
/// A control that moves the pitch tunes the loop at once: the line's length jumps and its content
/// is kept, so a sweep is not click-free. A NaN or an infinity that enters the loop is carried
/// round it until [`process`](Self::process) resets the string after the block that wrote it; a
/// caller of [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block.
///
/// Only [`new`](Self::new) allocates; every other method is allocation-free.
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
/// string.retarget(&KarplusStrongControls { frequency: Hz::new(1_000.0), decay: Seconds::new(1.0), ..KarplusStrongControls::DEFAULT });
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
    stretch: DecayStretch,
    dynamics: FirstOrder<F>,
    dynamics_state: FirstOrderState<F>,
    loss_state: FirstOrderState<F>,
    dispersion: Dispersion<F>,
    /// The frames the dispersion adds to the ring of one trip.
    spread: usize,
    allpass: AllPassFilter<F>,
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

    /// Creates a silent string at [`KarplusStrongControls::DEFAULT`] whose pitch goes down to
    /// `lowest` at `rate`. Allocates a delay line as long as the loop of the lowest pitch, so call it
    /// when setting up and not from a real-time audio callback. A `lowest` above `fs / 6` leaves one
    /// pitch, the highest.
    #[must_use]
    pub fn new(lowest: LowestPitch, rate: SampleRate) -> Self {
        let longest = period(Hz::ZERO, lowest, rate, Self::SHORTEST_STEP);
        // The longest whole delay is that of a loss filter with no delay.
        let capacity = StringTuning::design(longest, 0.0, Self::SHORTEST_STEP, 0.0).whole();
        let mut string = Self {
            rate,
            lowest,
            line: DelayLine::new(Samples::new(capacity.get())),
            loss: DecayStretch::AVERAGE.filter(),
            stretch: DecayStretch::AVERAGE,
            dynamics: FirstOrder::IDENTITY,
            dynamics_state: FirstOrderState::default(),
            loss_state: FirstOrderState::default(),
            dispersion: Dispersion::new(),
            spread: 2,
            allpass: AllPassFilter::new(
                AllPassForm::Lattice,
                NonZeroUsize::MIN,
                AllPassCoefficient::NEUTRAL,
            ),
            tuning: StringTuning::design(
                longest,
                DecayStretch::AVERAGE.phase_delay(TAU / longest),
                Self::SHORTEST_STEP,
                0.0,
            ),
            tap: ReadPosition::from_samples(Samples::new(1)),
            period: longest,
            rho: PerTripDecay::SILENT,
            gain: F::ZERO,
        };
        string.retarget(&KarplusStrongControls::DEFAULT);
        string
    }

    /// Returns the loop's split at the controls last taken: its whole delay and the all-pass.
    #[must_use]
    pub fn tuning(&self) -> StringTuning {
        self.tuning
    }

    /// Returns the loop gain `rho` at the controls last taken, the fraction one trip keeps before
    /// the loss filter.
    #[must_use]
    pub fn loop_gain(&self) -> PerTripDecay {
        self.rho
    }

    /// Takes `controls`; the loop's content is kept.
    ///
    /// To glide, ramp the frequency and call this every 16 to 64 frames. The tuning jumps with each
    /// call: the line's length changes and the all-pass coefficient steps, so a retune is not
    /// click-free in itself, but with a small step the jumps are not heard: a bend of 0.2 semitone at
    /// 220 Hz is as smooth as the unbent string, and one of a semitone in half a second at 1 kHz is a
    /// few small ticks, one where the whole delay crosses a frame. Each call costs a few `sin`, `exp`
    /// and `sqrt`. For a per-frame change of delay (vibrato), use
    /// `tutti_dsp_time_varying_delay::ModulatedDelay`.
    pub fn retarget(&mut self, controls: &KarplusStrongControls) {
        let (period, rho) = self.loop_of(controls);
        let design = Self::design(period, controls);
        self.period = period;
        self.dynamics = controls.dynamics.filter(self.rate);
        self.stretch = controls.stretch;
        self.loss = self.stretch.filter();
        self.dispersion.retarget(design.fit.map(|f| f.coefficient));
        self.spread = design.spread();
        self.tuning = design.tuning;
        self.allpass.retarget(self.tuning.coefficient());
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

    /// The split of a loop of `period` frames at `controls`: the dispersion all-pass, then the
    /// whole delay and the tuning all-pass that take up what the loss filter and the dispersion
    /// leave.
    fn design(period: f64, controls: &KarplusStrongControls) -> Design {
        let w1 = TAU / period;
        let stretch = controls.stretch;
        let fit = stiffness::fit(controls.inharmonicity, period, Self::SHORTEST_STEP, |w| {
            stretch.phase_delay(w)
        });
        let tuning = StringTuning::design(
            period,
            stretch.phase_delay(w1),
            Self::SHORTEST_STEP,
            fit.map_or(0.0, |f| f.delay),
        );
        Design { tuning, fit }
    }

    /// Silences the loop. The tuning and the decay are kept.
    pub fn reset(&mut self) {
        self.line.reset();
        self.loss_state = FirstOrderState::default();
        self.dispersion.reset();
        self.dynamics_state = FirstOrderState::default();
        self.allpass.reset();
    }

    /// Returns whether the loop holds only finite frames; asked at the end of a block, a `false` is
    /// answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.line.is_finite()
            && self.dynamics_state.get().is_finite()
            && self.dispersion.is_finite()
    }

    /// Processes one frame: `x` is the excitation, which passes the dynamics low-pass and is added
    /// into the loop, and the return value is the string's output.
    #[inline]
    pub fn tick(&mut self, x: F) -> F {
        let x = self.dynamics.tick(&mut self.dynamics_state, x);
        // The frame `N` steps before the one pushed now.
        let old = self.line.loop_tap(self.tap, InterpolationMode::Nearest);
        let average = self.loss.tick(&mut self.loss_state, old);
        let y = x + self.gain * self.allpass.tick(self.dispersion.tick(average));
        self.line.push(y);
        y
    }

    /// Runs `block` through the string in place, and resets the string if a NaN or an infinity
    /// reached its loop: the block that wrote it is passed on, and the next one starts from
    /// silence.
    pub fn process(&mut self, block: &mut [F]) {
        for x in &mut *block {
            *x = self.tick(*x);
        }
        if !self.is_finite() {
            self.reset();
        }
    }

    /// Returns how long the string rings after its input stops, until it is
    /// [`TAIL_FLOOR`](tutti_dsp_lti::TAIL_FLOOR) down, for the controls last taken. The result may be
    /// longer than the true ring-out but never shorter.
    ///
    /// The figure is the first trip and the trips to the floor at the loop gain `rho`, each as long as
    /// the period and the two frames the all-pass spreads an echo over. The loss filter is the
    /// two-point average, an FIR of a fixed half frame inside those two frames, so it only shortens
    /// the ring.
    #[must_use]
    pub fn tail(&self) -> Tail {
        Tail::Finite(echo_train_spread(self.period, self.spread, self.rho.get()))
    }

    /// Returns what [`tail`](Self::tail) would return after [`retarget`](Self::retarget) with
    /// `controls`, without changing the string.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_waveguide::{KarplusStrong, KarplusStrongControls, LowestPitch};
    /// use tutti_units::{Hz, SampleRate, Seconds};
    ///
    /// let mut s = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    /// let long = KarplusStrongControls { frequency: Hz::new(220.0), decay: Seconds::new(5.0), ..KarplusStrongControls::DEFAULT };
    /// let asked = s.tail_at(&long);
    /// s.retarget(&long);
    /// assert_eq!(s.tail(), asked);
    /// ```
    #[must_use]
    pub fn tail_at(&self, controls: &KarplusStrongControls) -> Tail {
        let (period, rho) = self.loop_of(controls);
        let spread = Self::design(period, controls).spread();
        Tail::Finite(echo_train_spread(period, spread, rho.get()))
    }
}

/// A loop's split: the tuning, and the dispersion all-pass that went into it.
struct Design {
    tuning: StringTuning,
    fit: Option<stiffness::Fit>,
}

impl Design {
    /// The frames an echo spreads over in one trip: the tuning all-pass's two, and the dispersion's.
    fn spread(&self) -> usize {
        2 + self.fit.map_or(0, |f| f.spread)
    }
}

#[cfg(test)]
mod tests;
