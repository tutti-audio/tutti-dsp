use crate::since::Since;
use core::cell::Cell;
use core::f64::consts::TAU;
use core::num::NonZeroUsize;

use tutti_dsp_delay_line::{AllPassFilter, AllPassForm, DelayLine, InterpolationMode, loop_gain};
use tutti_dsp_section::{FirstOrder, FirstOrderState};
use tutti_units::{
    AllPassCoefficient, Amplitude, Db, Hz, PerTripDecay, ReadPosition, Real, SampleRate, Samples,
    Seconds, Tail,
};

use crate::dynamics::DynamicsBandwidth;
use crate::glide::Glide;
use crate::guitar_strings::GuitarStrings;
use crate::loop_bound::{Entry, Fraction, LoopBound};
use crate::stiffness::{self, Dispersion, Inharmonicity, SECTIONS};
use crate::stored::{self, Chain, Read, Section, Stage, Stored};
use crate::string_loss::{LossDesign, StringLoss, allpass_group_delay};
use crate::tuning::{LowestPitch, StringTuning, period};

/// The pitch and decay time of a [`KarplusStrong`] string.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KarplusStrongControls {
    /// The pitch, limited to between the string's lowest and `fs / 6` (`fs` is the sample rate); a
    /// frequency outside that moves to the nearest limit, and one that is not finite and above zero
    /// is taken as the lowest.
    pub frequency: Hz,
    /// The time for the ring to fall by 60 dB (the T60 decay time): at the fundamental with
    /// [`StringLoss::Guitar`] or [`StringLoss::Fitted`], at 0 Hz with [`StringLoss::OnePole`], and
    /// with [`StringLoss::Average`] not counting what that filter takes; or `None` for no limit: the ring never falls. A value that is not finite and
    /// above zero gives a string that does not ring. With the `serde` feature a `None` saves as
    /// `null`; a missing field is an error, not `None`.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub decay: Option<Seconds>,
    /// What the string loses beside its decay, which sets how fast the upper partials die against
    /// the fundamental: a nylon guitar string's losses by default.
    pub loss: StringLoss,
    /// The bandwidth of the low-pass the excitation passes before it enters the loop, which sets how
    /// bright the pluck is ([`DynamicsBandwidth`]), or `None` for no limit: the excitation enters
    /// the loop unfiltered. With the `serde` feature a `None` saves as `null`; a missing field is
    /// an error, not `None`.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub dynamics: Option<DynamicsBandwidth>,
    /// The stiffness of the string: how far its partials stretch above the harmonics
    /// ([`Inharmonicity`]).
    pub inharmonicity: Inharmonicity,
}

impl KarplusStrongControls {
    /// A string at 220 Hz that rings for 2 s.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(220.0),
        decay: Some(Seconds::new(2.0)),
        loss: StringLoss::Guitar(GuitarStrings::Nylon),
        dynamics: None,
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
/// `N` whole frames, the loss filter `L(z)` ([`StringLoss`]), a first-order all-pass `A(z)` that
/// supplies the fraction of a frame ([`StringTuning`]) and the gain `rho`. A string with an
/// [`Inharmonicity`] holds a cascade of first-order all-passes in the loop as well, whose phase
/// delay `s` falls with frequency, so the upper partials sound sharp. The loop is
/// `P = N + l + s + d` frames long, `l` the loss filter's phase delay, `s` the cascade's (zero with
/// no stiffness) and `d` the all-pass's, all at the fundamental, so the string sounds `fs / P`
/// exactly. Each trip harmonic `k` keeps `rho |L(k w0)|`, so the upper partials die sooner and the
/// tone darkens as it rings.
///
/// The filter of the 1983 algorithm is [`StringLoss::Average`], `(1 - S) + S z^-1`: at `S = 1/2`
/// the two-point average, magnitude `cos(w / 2)` and a delay of half a frame at every frequency.
/// The default is instead the one-pole of a guitar string ([`StringLoss::Guitar`]), whose decay is
/// the same at any sample rate. The resonance of harmonic `k` has the height
/// `1 / (1 - rho |L(k w0)|)` when the loop is a whole number of periods at it, as the fundamental
/// always is.
///
/// [`retarget`](Self::retarget) tunes the loop at once: the line's length jumps and its content is
/// kept, so a sweep made of such calls is not click-free; [`retarget_in`](Self::retarget_in) moves
/// the period in a straight line and keeps the loop's memory across each change of the whole delay. A NaN or an infinity that enters the loop is carried
/// round it until [`process`](Self::process) resets the string after the block that wrote it; a
/// caller of [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block.
///
/// Only [`new`](Self::new) allocates; every other method is allocation-free.
///
/// # Examples
///
/// A string of 1 kHz at 48 kHz with the two-point average, plucked by an impulse, has a loop of 48
/// frames: `N = 46` frames of
/// line, half a frame of average and an all-pass of one and a half, since `48 = 46 + 1/2 + 3/2`.
/// Nothing sounds before the first echo, which the average spreads over frames 46 and 47:
///
/// ```
/// use tutti_dsp_waveguide::{
///     DecayStretch, KarplusStrong, KarplusStrongControls, LowestPitch, StringLoss,
/// };
/// use tutti_units::{Hz, SampleRate, Seconds};
///
/// let mut string = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
/// string.retarget(&KarplusStrongControls {
///     frequency: Hz::new(1_000.0),
///     decay: Some(Seconds::new(1.0)),
///     loss: StringLoss::Average(DecayStretch::AVERAGE),
///     ..KarplusStrongControls::DEFAULT
/// });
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
    /// The loss as designed for the period.
    design: LossDesign,
    dynamics: FirstOrder<F>,
    dynamics_state: FirstOrderState<F>,
    loss_state: FirstOrderState<F>,
    dispersion: Dispersion<F>,
    allpass: AllPassFilter<F>,
    tuning: StringTuning,
    /// The loop's whole delay as a read position, the argument of the loop tap.
    tap: ReadPosition,
    period: f64,
    rho: PerTripDecay,
    gain: F,
    /// The controls last taken: a glide designs for them at each period on its way.
    controls: KarplusStrongControls,
    glide: Glide,
    /// The loop as the tail bound reads it, at the period now.
    bound: LoopBound,
    /// The floor and the answer of the last [`tail`](Self::tail), for the loops as they are.
    tail: Cell<Option<(Db, Tail)>>,
    since: Since,
    /// The circle of the stored-energy figure.
    circle: Cell<Option<f64>>,
}

/// The frames of the line a glide runs the loss filter and the all-passes over again where it
/// changes the whole delay: their memory of the signal has fallen under 1e-4 by then.
const PRIME: usize = 96;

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
            loss: FirstOrder::IDENTITY,
            design: LossDesign::Pole(0.0),
            dynamics: FirstOrder::IDENTITY,
            dynamics_state: FirstOrderState::default(),
            loss_state: FirstOrderState::default(),
            dispersion: Dispersion::new(),
            allpass: AllPassFilter::new(
                AllPassForm::Lattice,
                NonZeroUsize::MIN,
                AllPassCoefficient::NEUTRAL,
            ),
            tuning: StringTuning::design(longest, 0.0, Self::SHORTEST_STEP, 0.0),
            tap: ReadPosition::from_samples(Samples::new(1)),
            period: longest,
            rho: PerTripDecay::SILENT,
            gain: F::ZERO,
            controls: KarplusStrongControls::DEFAULT,
            glide: Glide::new(longest),
            bound: LoopBound::SILENT,
            tail: Cell::new(None),
            since: Since::default(),
            circle: Cell::new(None),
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
    /// the loss filter: with [`StringLoss::Guitar`] or [`StringLoss::Fitted`], the gain of the
    /// designed filter at 0 Hz.
    #[must_use]
    pub fn loop_gain(&self) -> PerTripDecay {
        self.rho
    }

    /// Takes `controls` at once; the loop's content is kept, and a glide on its way stops.
    ///
    /// The tuning jumps with the call: the line's length changes and the all-pass coefficient steps,
    /// so a retune that moves the pitch by more than a fraction of a semitone is not click-free in
    /// itself; [`retarget_in`](Self::retarget_in) moves it in small steps. Each call costs a few
    /// `sin`, `exp` and `sqrt`, some 40 ns with [`StringLoss::Average`]; a designed loss, the
    /// default, makes that some 0.3 µs, five to nine times as much, and an [`Inharmonicity`] adds a
    /// fit of a few hundred `atan2`.
    /// For a per-frame change of delay (vibrato), use
    /// `tutti_dsp_time_varying_delay::ModulatedDelay`.
    pub fn retarget(&mut self, controls: &KarplusStrongControls) {
        let period = self.period_of(controls);
        self.glide.jump(period);
        self.take(controls, period);
    }

    /// Takes `controls`, with the pitch reaching `controls.frequency` after `frames`: the loop's
    /// period moves in a straight line from where it is, and the loop is redesigned every 16 frames
    /// for the period it has reached, so the whole delay steps by a frame only where the period has
    /// crossed one and the all-pass coefficient follows in between. The decay, the loss, the
    /// dynamics and the inharmonicity take effect at once. A glide on its way is left from where it
    /// is, and `frames` of zero is [`retarget`](Self::retarget).
    ///
    /// The redesigns are what a gliding frame costs: with a designed loss some 25 ns, against 5 of
    /// a still string.
    ///
    /// The loop's content is kept. A line that is rewritten at a whole-frame crossing reads a
    /// neighbouring frame of the ring, so the output has no step larger than the signal's own
    /// slope. [`tail`](Self::tail) is [`Tail::Unknown`] until the glide has reached its target.
    pub fn retarget_in(&mut self, controls: &KarplusStrongControls, frames: Samples) {
        let target = self.period_of(controls);
        let from = self.period;
        self.glide.start(from, target, frames);
        self.take(controls, from);
        if !self.glide.is_moving() {
            self.take(controls, target);
        }
    }

    /// Designs the loop for `controls` at `period` frames, and remembers the controls for the glide.
    fn take(&mut self, controls: &KarplusStrongControls, period: f64) {
        self.controls = *controls;
        self.apply(controls, period);
    }

    /// Sets the loop to `controls` at `period` frames.
    fn apply(&mut self, controls: &KarplusStrongControls, period: f64) {
        let design = Self::design(period, controls, self.rate);
        self.period = period;
        self.dynamics = DynamicsBandwidth::filter(controls.dynamics, self.rate);
        // A filter of another kind has another memory.
        if matches!(design.loss, LossDesign::Average(_))
            != matches!(self.design, LossDesign::Average(_))
        {
            self.loss_state = FirstOrderState::default();
        }
        self.design = design.loss;
        self.loss = match design.loss {
            LossDesign::Average(stretch) => stretch.filter(),
            LossDesign::Pole(b) => FirstOrder {
                b0: F::from_design(1.0 - b),
                b1: F::ZERO,
                a1: F::from_design(-b),
            },
        };
        self.dispersion.retarget(design.fit.map(|f| f.coefficient));
        let bound = self.bound_of(controls, &design);
        let differs = bound != self.bound;
        let at_rest = self.is_at_rest();
        self.since.design(at_rest, differs);
        self.bound = bound;
        self.tail.set(None);
        self.circle.set(None);
        self.tuning = design.tuning;
        self.allpass.retarget(self.tuning.coefficient());
        self.tap = ReadPosition::from_samples(Samples::new(self.tuning.whole().get()));
        self.rho = design.rho;
        self.gain = F::from_design(design.rho.get());
    }

    /// The loop's period in frames at `controls`, for this string's lowest pitch and rate.
    fn period_of(&self, controls: &KarplusStrongControls) -> f64 {
        period(
            controls.frequency,
            self.lowest,
            self.rate,
            Self::SHORTEST_STEP,
        )
    }

    /// The loop of `period` frames at `controls` and `rate`: the loss filter and its gain, the
    /// dispersion all-pass, then the whole delay and the tuning all-pass that take up what they
    /// leave.
    fn design(period: f64, controls: &KarplusStrongControls, rate: SampleRate) -> Design {
        let rho = loop_gain(Seconds::new(period / rate.get()), controls.decay);
        let Some(targets) = controls.loss.targets(controls.decay, period, rate) else {
            let loss = LossDesign::new(controls.loss, controls.decay, rho, period, rate);
            return Self::split(period, controls.inharmonicity, loss, rho);
        };
        // The filter's gains depend on the loop's group delay, and the all-passes of the loop on
        // the filter's phase delay. The second is small, so this converges at once.
        let mut design = Self::split(period, controls.inharmonicity, LossDesign::Pole(0.0), rho);
        for _ in 0..2 {
            let (loss, rho) = targets.design(period, rate, |w| design.group_delay(w));
            design = Self::split(period, controls.inharmonicity, loss, rho);
        }
        design
    }

    /// The split of a loop of `period` frames with the loss `loss` and the gain `rho`.
    fn split(
        period: f64,
        inharmonicity: Inharmonicity,
        loss: LossDesign,
        rho: PerTripDecay,
    ) -> Design {
        // One filter a trip, where a waveguide string has one at each end.
        let delay = |w: f64| match loss {
            LossDesign::Average(stretch) => stretch.phase_delay(w),
            LossDesign::Pole(_) => loss.phase_delay(w),
        };
        let fit = stiffness::fit(inharmonicity, period, Self::SHORTEST_STEP, delay);
        let tuning = StringTuning::design(
            period,
            delay(TAU / period),
            Self::SHORTEST_STEP,
            fit.map_or(0.0, |f| f.delay),
        );
        Design {
            tuning,
            fit,
            loss,
            rho,
        }
    }

    /// Moves the string on by `frames` frames without running them: a glide on its way is where
    /// `frames` frames of silent input through [`process`](Self::process) would leave it, bit for bit
    /// (the loop is designed for the period it reaches, and the states, which are at rest, are not
    /// touched). A string at a fixed pitch has nothing that runs free of the signal, so this does
    /// nothing for it. Call it for a stretch that was skipped while the string
    /// [is at rest](Self::is_at_rest).
    pub fn advance(&mut self, frames: Samples) {
        if let Some(period) = self.glide.advance(frames.get()) {
            let controls = self.controls;
            self.apply(&controls, period);
        }
    }

    /// Whether every state the next frame reads is exactly 0: the line, the dynamics low-pass, the loss
    /// filter, the dispersion cascade (a bypassed one too) and the tuning all-pass. Silent input then
    /// gives exactly 0 out for ever at the controls the string has, and [`advance`](Self::advance) is the
    /// same as running the silence, bit for bit. The line stores a word under
    /// [`negligible()`](tutti_dsp_section::negligible) as 0 and counts its consecutive exact-zero writes
    /// ([`DelayLine::is_at_rest`]); the low-pass and the cascade fall toward 0 and end at exactly 0 under
    /// flush-to-zero, so under it (the renderer's) a ring comes to rest. A string that decays by
    /// `None` never does. The work is a comparison a state, and nothing of a buffer is read.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_waveguide::{KarplusStrong, LowestPitch};
    /// use tutti_units::SampleRate;
    ///
    /// let mut string = KarplusStrong::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    /// assert!(string.is_at_rest());
    /// string.tick(1.0);
    /// assert!(!string.is_at_rest());
    /// string.reset();
    /// assert!(string.is_at_rest());
    /// ```
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.line.is_at_rest()
            && self.dynamics_state == FirstOrderState::default()
            && self.loss_state == FirstOrderState::default()
            && self.dispersion.is_at_rest()
            && self.allpass.is_at_rest()
    }

    /// Silences the loop. The tuning and the decay are kept.
    pub fn reset(&mut self) {
        self.since.forget();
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
        if let Some(period) = self.glide.tick() {
            self.step_glide(period);
        }
        self.since.input(x.into());
        let x = self.dynamics.tick(&mut self.dynamics_state, x);
        // The frame `N` steps before the one pushed now.
        let old = self.line.loop_tap(self.tap, InterpolationMode::Nearest);
        let y = x + self.gain * self.chain(old);
        self.line.push(y);
        y
    }

    /// One frame of the loop past the line: the loss filter, the dispersion all-pass and the
    /// tuning all-pass.
    #[inline]
    fn chain(&mut self, frame: F) -> F {
        let kept = self.loss.tick(&mut self.loss_state, frame);
        self.allpass.tick(self.dispersion.tick(kept))
    }

    /// Redesigns the loop for `period` on a glide. Where the whole delay changes, the loss filter
    /// and the all-passes are run again over the frames of the line before the one read next, so
    /// their memory is that of the new design on the same signal and the output does not step.
    fn step_glide(&mut self, period: f64) {
        let controls = self.controls;
        let before = self.tuning.whole();
        self.apply(&controls, period);
        let after = self.tuning.whole().get();
        if after != before.get() {
            self.loss_state = FirstOrderState::default();
            self.dispersion.reset();
            self.allpass.reset();
            for back in (1..=PRIME).rev() {
                let frame = self.line.loop_tap(
                    ReadPosition::from_samples(Samples::new(after + back)),
                    InterpolationMode::Nearest,
                );
                self.chain(frame);
            }
        }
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

    /// Returns how long the string rings after its input stops, until nothing it can still output
    /// is above `floor` of the input's peak, for the controls last taken, whatever the input. The
    /// result may be longer than the true ring-out but never shorter.
    ///
    /// An input of one sign adds every echo of the loop, and the echoes past the `n`th sum to
    /// `rho^n / (1 - rho)`, so the figure is not the trips to the floor of `rho` alone. It is the
    /// frame past which the sum of the response's magnitudes is at the floor, bounded through the
    /// supremum of the response on a circle of radius `1 / s` just inside the unit circle: the loop
    /// filter's smear (the average, the tuning all-pass, the dispersion all-passes) and the dynamics
    /// low-pass in front of the loop are in that supremum, section by section, and `s` is searched
    /// for the shortest figure (the lemma and its proof are in the `loop_bound` module). The tests
    /// hold it to at most 3 times the shortest tail that covers the worst input, at -60 and -120 dB
    /// across the decay, the loss filter's weight, the stiffness and the dynamics bandwidth.
    ///
    /// On a glide ([`retarget_in`](Self::retarget_in) before the pitch has reached its target) the
    /// loop changes in time, the loop's memory is rebuilt where its whole delay changes, and the lemma
    /// is for a loop that does not: the answer is [`Tail::Unknown`] until the target is reached, and
    /// then the figure of the loop at the target. A tail asked at a fixed pitch is kept until the loop
    /// changes.
    ///
    /// A state made before the loop last changed, under a longer decay or a lower loss, can ring past
    /// that figure. After such a change, and until the string is silent at a later one or is
    /// [reset](Self::reset), the figure is the longer of the loop's and of
    /// [`tail_now`](Self::tail_now)'s, both at half the floor. That figure reads every stored
    /// frame at the first ask after a change, 0.1 to 2 µs, which for a loop changed every block is
    /// as much as a short block costs; it is then kept, and does not shorten as the state rings out.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.glide.is_moving() {
            return Tail::Unknown;
        }
        self.since.tail(
            floor,
            |floor| self.design_tail(floor),
            |level| self.tail_now(level),
        )
    }

    /// The figure of the loop in force to `floor`, kept for the next ask.
    fn design_tail(&self, floor: Db) -> Tail {
        if let Some((at, tail)) = self.tail.get()
            && at == floor
        {
            return tail;
        }
        let tail = self.bound.tail(floor);
        self.tail.set(Some((floor, tail)));
        tail
    }

    /// Returns how long the sound the string holds now rings with no further input, until nothing it
    /// can still output is above `level`, an absolute linear amplitude of the output (1.0 is
    /// the output value 1, whatever was put in).
    /// Where [`tail`](Self::tail) is the longest ring of any input of peak 1, and
    /// [`tail_at`](Self::tail_at) that of other controls, this is the one of the string as it is:
    /// [`Tail::None`] once it can no longer reach `level`, and shorter as it rings down. The result
    /// may be longer than the true ring-out but never shorter.
    ///
    /// The figure takes the frames of the loop, the filters' states and the dynamics low-pass's,
    /// with the weighted energy of the `stored` module's proof: what the low-pass still gives, `v
    /// r^m` for its state `v` and pole `r`, enters a loop of gain product `q < 1`, which adds
    /// `q^2 v^2 / ((1 - q) (1 - r^2 s^2))` to the storage, since `(e + y)^2 <= e^2 / (1 - q) + y^2 /
    /// q`. It reads every stored frame once, a period, so ask it once a block and not once a frame.
    /// [`Tail::Unknown`] while a glide is on its way.
    ///
    /// `level` is not the `floor` of [`tail`](Self::tail), which is in decibels under the peak of
    /// the input: their types keep the two apart.
    #[must_use]
    pub fn tail_now(&self, level: Amplitude) -> Tail {
        if self.glide.is_moving() {
            return Tail::Unknown;
        }
        self.stored().tail(level)
    }

    /// What the string holds, for [`tail_now`](Self::tail_now).
    pub(crate) fn stored(&self) -> Stored {
        let mut chain = Chain::new();
        let line = chain.push(Stage::Line {
            line: &self.line,
            from: 0,
            len: self.tuning.whole().get(),
        });
        chain.push(Stage::One(
            Section::of(&self.loss),
            self.loss_state.get().into(),
        ));
        if let Some(stage) = self.dispersion.stage() {
            chain.push(stage);
        }
        let g = self.tuning.coefficient().get();
        let word: f64 = self
            .allpass
            .read(
                ReadPosition::from_samples(Samples::new(0)),
                InterpolationMode::Nearest,
            )
            .into();
        chain.push(Stage::One(Section::lattice(g), (1.0 - g * g) * word));
        chain.push(Stage::Gain(self.gain.into()));
        // The output is the frame pushed last.
        chain.read(
            0,
            Read::Word {
                stage: line,
                age: 0,
            },
            1.0,
        );
        let chains = [chain];
        let r: f64 = -Into::<f64>::into(self.dynamics.a1);
        let s = self.circle.get().unwrap_or_else(|| {
            let s = stored::circle(&chains, r.abs());
            self.circle.set(Some(s));
            s
        });
        let v: f64 = self.dynamics_state.get().into();
        let front = if v == 0.0 {
            0.0
        } else {
            let q = <f64 as Real>::exp(stored::ln_gain(&chains[0], s.max(1.0)));
            let left = (1.0 - q) * (1.0 - r * r * s * s);
            if left > 0.0 {
                q * q * v * v / left
            } else {
                f64::INFINITY
            }
        };
        stored::bound(&chains, s, front, 1.0)
    }

    /// Returns what [`tail`](Self::tail) would return after [`retarget`](Self::retarget) with
    /// `controls`, without changing the string.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_lti::TAIL_FLOOR;
    /// use tutti_dsp_waveguide::{KarplusStrong, KarplusStrongControls, LowestPitch};
    /// use tutti_units::{Hz, SampleRate, Seconds};
    ///
    /// let mut s = KarplusStrong::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    /// let long = KarplusStrongControls { frequency: Hz::new(220.0), decay: Some(Seconds::new(5.0)), ..KarplusStrongControls::DEFAULT };
    /// let asked = s.tail_at(&long, TAIL_FLOOR);
    /// s.retarget(&long);
    /// assert_eq!(s.tail(TAIL_FLOOR), asked);
    /// ```
    #[must_use]
    pub fn tail_at(&self, controls: &KarplusStrongControls, floor: Db) -> Tail {
        self.bound_at(controls).tail(floor)
    }

    /// The loop of `controls` as the tail bound reads it.
    pub(crate) fn bound_at(&self, controls: &KarplusStrongControls) -> LoopBound {
        let period = self.period_of(controls);
        self.bound_of(controls, &Self::design(period, controls, self.rate))
    }

    /// The loop of `design` at `controls`.
    fn bound_of(&self, controls: &KarplusStrongControls, design: &Design) -> LoopBound {
        let (loss, ends, pole) = match design.loss {
            LossDesign::Average(stretch) => (stretch.get(), 1, 0.0),
            LossDesign::Pole(b) => (0.0, 0, b),
        };
        LoopBound {
            entry: Entry::Loop,
            whole: design.tuning.whole().get(),
            gain: design.rho.get(),
            loss,
            ends,
            pole,
            tuning: Fraction::AllPass(design.tuning.coefficient().get().abs()),
            dispersion: design.fit.map(|f| f.coefficient),
            front: DynamicsBandwidth::pole(controls.dynamics, self.rate),
        }
    }
}

/// A loop's split: its loss and gain, the dispersion all-pass and the tuning.
struct Design {
    tuning: StringTuning,
    fit: Option<stiffness::Fit>,
    loss: LossDesign,
    /// The gain a trip keeps before the loss filter.
    rho: PerTripDecay,
}

impl Design {
    /// The group delay of the loop at `w`, in frames: the whole delay and that of every filter.
    /// Only a designed one-pole asks it.
    fn group_delay(&self, w: f64) -> f64 {
        let dispersion = self.fit.map_or(0.0, |fit| {
            SECTIONS as f64 * allpass_group_delay(fit.coefficient, w)
        });
        self.tuning.whole().get() as f64
            + dispersion
            + allpass_group_delay(self.tuning.coefficient().get(), w)
            + self.loss.group_delay(w)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod acoustic_tests;
