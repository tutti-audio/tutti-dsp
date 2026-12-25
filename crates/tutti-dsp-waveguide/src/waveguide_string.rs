use crate::since::Since;
use core::cell::Cell;
use core::f64::consts::TAU;
use core::num::NonZeroUsize;

use tutti_dsp_delay_line::{AllPassFilter, AllPassForm, DelayLine, InterpolationMode, loop_gain};
use tutti_dsp_section::{FirstOrder, FirstOrderState};
use tutti_units::{
    AllPassCoefficient, Amplitude, Db, Hz, Normalized, PerTripDecay, ReadPosition, Real,
    SampleRate, Samples, Seconds, Tail,
};

use crate::bowed_loss::{Kernel, most_reach};
use crate::glide::Glide;
use crate::guitar_strings::GuitarStrings;
use crate::loop_bound::{Entry, Fraction, LoopBound};
use crate::stiffness::{self, Dispersion, Inharmonicity, SECTIONS};
use crate::stored::{self, Chain, Read, Section, Stage, Stored};
use crate::stretch::DecayStretch;
use crate::string_loss::{ENDS_DELAY, LossDesign, StringLoss, allpass_group_delay};
use crate::tuning::{
    BowedTuning, Interpolator, LowestPitch, StringTuning, period, two_point_average,
};

/// The pitch, decay time, positions, stiffness and loss of a [`WaveguideString`]. Positions run along the string
/// from the nut (0), the end where the string is fixed, to the bridge (1), the end that carries its
/// vibration to the body.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WaveguideControls {
    /// The pitch, limited to between the string's lowest and `fs / 8` (`fs` is the sample rate); a
    /// frequency outside that moves to the nearest limit, and one that is not finite and above zero
    /// is taken as the lowest.
    pub frequency: Hz,
    /// The time for the ring to fall by 60 dB (the T60 decay time): at the fundamental with
    /// [`StringLoss::Guitar`] or [`StringLoss::Fitted`], at 0 Hz with [`StringLoss::OnePole`], and
    /// with [`StringLoss::Average`] not counting what the ends' averages take; `None` for no
    /// limit: the ring never falls. A value that is not finite and
    /// above zero gives a string that does not ring. With the `serde` feature a `None` saves as
    /// `null`; a missing field is an error, not `None`.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub decay: Option<Seconds>,
    /// Where the input enters, a fraction of the string from the nut (0 is the nut, 1 the bridge),
    /// rounded to a whole frame of the rail and clamped inside it.
    pub excitation: Normalized,
    /// Where the output is read, a fraction of the string from the nut, rounded and clamped as the
    /// excitation is.
    pub pickup: Normalized,
    /// The stiffness of the string, [`Inharmonicity::NONE`] for an ideal one: its partial `n`
    /// sounds at `n f0 sqrt(1 + B n^2)`, by a dispersion all-pass at the nut, as
    /// [`Inharmonicity`] says. The all-pass takes a part of the loop from the rails, so the taps
    /// are whole frames of shorter rails.
    pub inharmonicity: Inharmonicity,
    /// What the string loses beside its decay: a nylon guitar string's losses by default.
    pub loss: StringLoss,
}

impl WaveguideControls {
    /// A string at 220 Hz that rings for 2 s, excited a fifth of the way along and read a third of
    /// the way along, with no stiffness and the losses of a nylon guitar string.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(220.0),
        decay: Some(Seconds::new(2.0)),
        excitation: Normalized::new(0.2).unwrap(),
        pickup: Normalized::new(0.33).unwrap(),
        inharmonicity: Inharmonicity::NONE,
        loss: StringLoss::Guitar(GuitarStrings::Nylon),
    };
}

impl Default for WaveguideControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Where a [`WaveguideString`]'s input enters and where its output is read, in whole frames from
/// the nut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StringTaps {
    /// The frames from the nut to the point the input is injected at.
    pub excitation: Samples,
    /// The frames from the nut to the point the output is read at.
    pub pickup: Samples,
}

/// The frames of the rails a glide runs the ends' averages and the all-pass over again where it
/// changes the rails' length: their memory of the waves has fallen under 1e-4 by then.
const PRIME: usize = 96;

/// A string as two traveling waves between a nut and a bridge, over the float `F` (Julius O.
/// Smith, *Physical Audio Signal Processing*, "Digital Waveguide Models": the traveling-wave
/// solution of the ideal string, with the loss lumped at the ends).
///
/// Two rails of `M` frames carry the waves, one from the nut to the bridge and one back. With no
/// stiffness and [`StringLoss::Average`] at `S = 1/2` each end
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
/// leaves the mode out of the output, to within the end filters' loss: they make the ends
/// reflect a little less than a vibration node's perfect cancellation needs.
///
/// A NaN or an infinity that enters a rail is carried round the string until
/// [`process`](Self::process) resets it after the block that wrote it; a caller of
/// [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block.
///
/// # Stiffness, loss and the bridge
///
/// [`inharmonicity`](WaveguideControls::inharmonicity) adds the dispersion all-pass of a stiff
/// string at the nut, and [`loss`](WaveguideControls::loss) can replace the two averages with one
/// low-pass at the bridge whose decay times hold at any sample rate. The default is no stiffness and
/// the low-pass of a nylon guitar string ([`StringLoss::Guitar`]).
///
/// The bridge is a fixed end of the string's own, or the caller's: [`bridge_wave`](Self::bridge_wave)
/// gives the wave that reaches it in a frame and [`tick_reflected`](Self::tick_reflected) takes the
/// wave it sends back, so several strings can meet at one bridge.
///
/// Only [`new`](Self::new) allocates; every other method is allocation-free.
///
/// # Examples
///
/// A string of 500 Hz at 49 kHz with the two-point averages has a round trip of 98 frames, rails of 48, and an all-pass that
/// is one frame of delay: the pickup repeats at the round trip, each time through the two ends'
/// averages, `h[n] = rho (h[n - 97] + 2 h[n - 98] + h[n - 99]) / 4`:
///
/// ```
/// use tutti_dsp_waveguide::{
///     DecayStretch, LowestPitch, StringLoss, WaveguideControls, WaveguideString,
/// };
/// use tutti_units::{Hz, SampleRate, Seconds};
///
/// let rate = SampleRate::new(49_000.0).unwrap();
/// let mut string = WaveguideString::<f64>::new(LowestPitch::DEFAULT, rate);
/// string.retarget(&WaveguideControls {
///     frequency: Hz::new(500.0),
///     decay: Some(Seconds::new(0.5)),
///     loss: StringLoss::Average(DecayStretch::AVERAGE),
///     ..WaveguideControls::DEFAULT
/// });
/// let mut h = vec![0.0; 400];
/// h[0] = 1.0;
/// string.process(&mut h);
/// let rho = string.loop_gain().get();
/// for n in 99..h.len() {
///     let want = rho * (h[n - 97] + 2.0 * h[n - 98] + h[n - 99]) / 4.0;
///     assert!((h[n] - want).abs() < 1e-15);
/// }
/// assert!(h[300..].iter().any(|&v| v.abs() > 1e-4));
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
    allpass: AllPassFilter<F>,
    /// The dispersion all-pass of a stiff string, at the nut; bypassed for an ideal one.
    dispersion: Dispersion<F>,
    /// The loss as designed for the period.
    loss: LossDesign,
    tuning: StringTuning,
    /// The bridge side of a struck string's tuning, which tunes each side of the strike on its
    /// own; `None` for every other.
    struck: Option<Struck<F>>,
    /// What only a bowed string has; `None` for every other.
    bowing: Option<Bowing<F>>,
    rail: usize,
    /// The rail's length as a read position, the argument of the loop tap.
    tap: ReadPosition,
    /// The excitation and the pickup, in whole frames from the nut.
    excite_at: usize,
    pick_at: usize,
    period: f64,
    rho: PerTripDecay,
    /// The gains of the two ends, whose product is `rho`.
    nut_gain: F,
    bridge_gain: F,
    /// The controls last taken: a glide designs for them at each period on its way.
    controls: WaveguideControls,
    glide: Glide,
    /// The loop as the tail bound reads it, at the period now.
    bound: LoopBound,
    /// The floor and the answer of the last [`tail`](Self::tail), for the loops as they are.
    tail: Cell<Option<(Db, Tail)>>,
    since: Since,
    /// The circle of the stored-energy figure.
    circle: Cell<Option<f64>>,
}

impl<F: Real> WaveguideString<F> {
    /// Two rails per string: the whole delay of a loop is a multiple of this.
    const RAILS: usize = 2;
    /// The fewest frames of a side of a struck string: a whole delay of 2 and an all-pass of 1.
    pub(crate) const SHORTEST_SIDE: f64 = 3.0;

    /// Creates a silent string at [`WaveguideControls::DEFAULT`] whose pitch goes down to `lowest` at
    /// `rate`. Allocates two delay lines, each half as long as the loop of the lowest pitch, so call
    /// it when setting up and not from a real-time audio callback. A `lowest` above `fs / 8` leaves
    /// one pitch, the highest.
    #[must_use]
    pub fn new(lowest: LowestPitch, rate: SampleRate) -> Self {
        Self::with(lowest, rate, None)
    }

    /// The string of a bow: the fraction of a frame of its tuning is a linear interpolator
    /// ([`BowedTuning`]) and not an all-pass.
    pub(crate) fn bowed(lowest: LowestPitch, rate: SampleRate) -> Self {
        Self::with(lowest, rate, Some(Bowing::SILENT))
    }

    /// The string of a [`StruckString`](crate::StruckString): its excitation position is where
    /// the hammer strikes, at that very fraction of the sounding length, since each side of it is
    /// tuned on its own. It takes [`StringLoss::Fitted`] or [`StringLoss::OnePole`] and has no
    /// pickup of use.
    pub(crate) fn struck(lowest: LowestPitch, rate: SampleRate) -> Self {
        let mut string = Self::with(lowest, rate, None);
        // The two sides' all-passes leave up to two frames more of a loop to the rails.
        let rail = Samples::new(string.right.capacity().get() + 2);
        string.right = DelayLine::new(rail);
        string.left = DelayLine::new(rail);
        string.struck = Some(Struck {
            allpass: AllPassFilter::new(
                AllPassForm::Lattice,
                NonZeroUsize::MIN,
                AllPassCoefficient::NEUTRAL,
            ),
            dispersion: Dispersion::new(),
            coefficient: 0.0,
        });
        string.retarget(&WaveguideControls {
            loss: StringLoss::OnePole { high_decay: None },
            ..WaveguideControls::DEFAULT
        });
        string
    }

    fn with(lowest: LowestPitch, rate: SampleRate, bowing: Option<Bowing<F>>) -> Self {
        let longest = period(Hz::ZERO, lowest, rate, Self::RAILS);
        let tuning = StringTuning::design(longest, ENDS_DELAY, Self::RAILS, 0.0);
        // The interpolator's rails are up to a frame longer than the all-pass's, and a bowed
        // string's kernels read past the end of a rail.
        let (rail, past) = match bowing {
            None => (tuning.whole().get() / Self::RAILS, 0),
            Some(_) => {
                let rail = BowedTuning::design(longest, 0.0).whole().get() / Self::RAILS;
                (rail, most_reach(rail, rate.get(), rate.get() / longest))
            }
        };
        let mut string = Self {
            rate,
            lowest,
            right: DelayLine::new(Samples::new(rail + past)),
            left: DelayLine::new(Samples::new(rail + past)),
            bridge_loss: two_point_average(),
            bridge_state: FirstOrderState::default(),
            nut_loss: two_point_average(),
            nut_state: FirstOrderState::default(),
            allpass: AllPassFilter::new(
                AllPassForm::Lattice,
                NonZeroUsize::MIN,
                AllPassCoefficient::NEUTRAL,
            ),
            dispersion: Dispersion::new(),
            loss: LossDesign::Average(DecayStretch::AVERAGE),
            tuning,
            struck: None,
            bowing,
            rail,
            tap: ReadPosition::from_samples(Samples::new(rail)),
            excite_at: 1,
            pick_at: 1,
            period: longest,
            rho: PerTripDecay::SILENT,
            nut_gain: F::ZERO,
            bridge_gain: F::ZERO,
            controls: WaveguideControls::DEFAULT,
            glide: Glide::new(longest),
            bound: LoopBound::SILENT,
            tail: Cell::new(None),
            since: Since::default(),
            circle: Cell::new(None),
        };
        string.retarget(&WaveguideControls::DEFAULT);
        string
    }

    /// Returns the loop's split at the controls last taken: its whole delay (twice the rail) and the
    /// all-pass.
    #[must_use]
    pub fn tuning(&self) -> StringTuning {
        self.tuning
    }

    /// The split of a bowed string's loop at the period it has.
    pub(crate) fn bowed_tuning(&self) -> BowedTuning {
        BowedTuning::design(self.period, 0.0)
    }

    /// Sets the `D` of a bowed string's loss, in seconds, for the next retarget.
    pub(crate) fn set_bow_loss(&mut self, d: f64) {
        if let Some(bowing) = &mut self.bowing {
            bowing.loss = d;
        }
    }

    /// Returns the round trip's gain `rho` at the controls last taken, the fraction one round trip
    /// keeps before the ends' averages: with [`StringLoss::Fitted`], the gain of the fitted
    /// filter at 0 Hz.
    #[must_use]
    pub fn loop_gain(&self) -> PerTripDecay {
        self.rho
    }

    /// Returns where the input enters and where the output is read, each as a number of whole frames
    /// from the nut, after rounding to the string's grid, at the controls last taken.
    #[must_use]
    pub fn taps(&self) -> StringTaps {
        StringTaps {
            excitation: Samples::new(self.excite_at),
            pickup: Samples::new(self.pick_at),
        }
    }

    /// Takes `controls` at once; the waves are kept, and a glide on its way stops. The tuning jumps
    /// with the call, as for [`KarplusStrong::retarget`](crate::KarplusStrong::retarget): the rails'
    /// length changes as well as the all-pass coefficient, so a retune that moves the pitch by more
    /// than a fraction of a semitone is not click-free in itself;
    /// [`retarget_in`](Self::retarget_in) moves it in small steps.
    pub fn retarget(&mut self, controls: &WaveguideControls) {
        let (period, _) = self.loop_of(controls);
        self.glide.jump(period);
        self.take(controls, period);
    }

    /// Takes `controls`, with the pitch reaching `controls.frequency` after `frames`, as
    /// [`KarplusStrong::retarget_in`](crate::KarplusStrong::retarget_in) does for the loop of a
    /// plucked string: the round trip's period moves in a straight line and the rails are redesigned
    /// every 16 frames. The decay and the positions take effect at once (and a position moves to a
    /// neighbouring frame of the rail as the rail's length changes). [`tail`](Self::tail) is
    /// [`Tail::Unknown`] until the glide has reached its target.
    pub fn retarget_in(&mut self, controls: &WaveguideControls, frames: Samples) {
        let (target, _) = self.loop_of(controls);
        let from = self.period;
        self.glide.start(from, target, frames);
        self.take(controls, from);
        if !self.glide.is_moving() {
            self.take(controls, target);
        }
    }

    /// Designs the string for `controls` at `period` frames, and remembers the controls for the glide.
    fn take(&mut self, controls: &WaveguideControls, period: f64) {
        self.controls = *controls;
        self.apply(controls, period);
    }

    /// Sets the string to `controls` at `period` frames.
    fn apply(&mut self, controls: &WaveguideControls, period: f64) {
        let rho = loop_gain(Seconds::new(period / self.rate.get()), controls.decay);
        self.period = period;
        let design = self.design(controls, rho, period);
        let rho = design.rho;
        if let Some(tuning) = design.tuning {
            self.tuning = tuning;
            self.allpass.retarget(tuning.coefficient());
        }
        let coefficient = design.fit.map(|fit| fit.coefficient);
        self.dispersion.retarget(coefficient);
        if let (Some(struck), Some(split)) = (&mut self.struck, design.split) {
            struck.allpass.retarget(split.bridge);
            struck.coefficient = split.bridge.get();
            struck.dispersion.share(SECTIONS - split.nut_sections);
            struck.dispersion.retarget(coefficient);
            self.dispersion.share(split.nut_sections);
        }
        // A filter of another kind has another memory.
        if matches!(design.loss, LossDesign::Average(_))
            != matches!(self.loss, LossDesign::Average(_))
        {
            self.bridge_state = FirstOrderState::default();
            self.nut_state = FirstOrderState::default();
        }
        self.loss = design.loss;
        let ends = design.loss.ends(rho);
        self.nut_loss = ends.nut;
        self.bridge_loss = ends.bridge;
        self.nut_gain = ends.nut_gain;
        self.bridge_gain = ends.bridge_gain;
        self.rail = design.whole / Self::RAILS;
        self.tap = ReadPosition::from_samples(Samples::new(self.rail));
        let rail = self.rail;
        let frames_at = |x: Normalized| {
            // `x` is in 0..=1, so the product is below `rail`'s range and the cast cannot wrap.
            let frames = <f64 as Real>::round(x.get() * rail as f64) as usize;
            frames.clamp(1, rail - 1)
        };
        self.excite_at = design
            .split
            .map_or_else(|| frames_at(controls.excitation), |split| split.excite_at);
        self.pick_at = frames_at(controls.pickup);
        if let Some(bowing) = &mut self.bowing {
            bowing.design(period, self.rate, self.excite_at, rail);
        }
        self.rho = rho;
        let bound = Self::bound_of(rho, &design);
        let at_rest = self.is_at_rest();
        self.since.design(at_rest, bound != self.bound);
        self.bound = bound;
        self.tail.set(None);
        self.circle.set(None);
    }

    /// The split of a loop of `period` frames at `controls`: the loss, the dispersion all-pass,
    /// then the whole delay and the tuning stage that take up what they leave.
    fn design(&self, controls: &WaveguideControls, rho: PerTripDecay, period: f64) -> Design {
        let Some(targets) = controls.loss.targets(controls.decay, period, self.rate) else {
            let loss = LossDesign::new(controls.loss, controls.decay, rho, period, self.rate);
            return self.split(controls, period, loss, rho);
        };
        // The filter's gains depend on the loop's group delay, and the all-passes of the loop on
        // the filter's phase delay. The second is small, so this converges at once.
        let mut design = self.split(controls, period, LossDesign::Pole(0.0), rho);
        for _ in 0..2 {
            let (loss, rho) = targets.design(period, self.rate, |w| design.group_delay(w));
            design = self.split(controls, period, loss, rho);
        }
        design
    }

    /// The split of a loop of `period` frames with the loss `loss` and the gain `rho`.
    fn split(
        &self,
        controls: &WaveguideControls,
        period: f64,
        loss: LossDesign,
        rho: PerTripDecay,
    ) -> Design {
        if self.bowing.is_some() {
            let t = BowedTuning::design(period, 0.0);
            let fraction = Fraction::Linear {
                weight: t.weight().get(),
                frames: usize::from(t.carries_a_frame()),
            };
            return Design {
                loss,
                rho,
                fit: None,
                split: None,
                tuning: None,
                whole: t.whole().get(),
                fraction,
            };
        }
        let fit = stiffness::fit(controls.inharmonicity, period, Self::RAILS, |w| {
            loss.phase_delay(w)
        });
        if self.struck.is_some() {
            return Self::struck_design(controls.excitation, period, loss, rho, fit);
        }
        let t = StringTuning::design_within(
            period,
            loss.phase_delay(TAU / period),
            Self::RAILS,
            fit.map_or(0.0, |fit| fit.delay),
            Self::RAILS * self.right.capacity().get(),
        );
        Design {
            loss,
            rho,
            fit,
            split: None,
            tuning: Some(t),
            whole: t.whole().get(),
            fraction: Fraction::AllPass(t.coefficient().get().abs()),
        }
    }

    /// The split of a struck string's loop: `strike` of it from the nut to the hammer and back, the
    /// rest from there to the bridge and back, each a whole even delay, its share of the
    /// dispersion cascade and an all-pass of its own.
    fn struck_design(
        strike: Normalized,
        period: f64,
        loss: LossDesign,
        rho: PerTripDecay,
        fit: Option<stiffness::Fit>,
    ) -> Design {
        let w = TAU / period;
        let pole = loss.phase_delay(w);
        let section = fit.map_or(0.0, |fit| fit.delay / SECTIONS as f64);
        // A side holds a frame each way and its all-pass's one: a shorter one moves the strike.
        let side = Self::SHORTEST_SIDE;
        let nut = (strike.get() * period).clamp(side, (period - pole - side).max(side));
        let mut sections =
            (<f64 as Real>::round(strike.get() * SECTIONS as f64) as usize).min(SECTIONS);
        // A side too short for its share of the cascade gives it to the other.
        while sections > 0 && nut - (sections as f64) * section < side {
            sections -= 1;
        }
        while sections < SECTIONS
            && period - nut - pole - ((SECTIONS - sections) as f64) * section < side
        {
            sections += 1;
        }
        let nut_tuning =
            StringTuning::design_at(nut, w, 0.0, Self::RAILS, sections as f64 * section);
        let bridge_tuning = StringTuning::design_at(
            period - nut,
            w,
            pole,
            Self::RAILS,
            (SECTIONS - sections) as f64 * section,
        );
        Design {
            loss,
            rho,
            fit,
            split: Some(Split {
                bridge_allpass: bridge_tuning.coefficient().get(),
                excite_at: nut_tuning.whole().get() / Self::RAILS,
                bridge: bridge_tuning.coefficient(),
                nut_sections: sections,
            }),
            tuning: Some(nut_tuning),
            whole: nut_tuning.whole().get() + bridge_tuning.whole().get(),
            fraction: Fraction::TwoAllPasses(
                nut_tuning.coefficient().get().abs(),
                bridge_tuning.coefficient().get().abs(),
            ),
        }
    }

    /// The period in frames the string takes for `controls`.
    pub(crate) fn period_of(&self, controls: &WaveguideControls) -> f64 {
        self.loop_of(controls).0
    }

    /// The round trip's period in frames and its gain `rho` at `controls`, for this string's lowest
    /// pitch and rate.
    fn loop_of(&self, controls: &WaveguideControls) -> (f64, PerTripDecay) {
        let period = period(controls.frequency, self.lowest, self.rate, Self::RAILS);
        let rho = loop_gain(Seconds::new(period / self.rate.get()), controls.decay);
        (period, rho)
    }

    /// Moves the string on by `frames` frames without running them: a glide on its way is where
    /// `frames` frames of silent input through [`process`](Self::process) would leave it, bit for bit
    /// (the string is designed for the period it reaches, and the states, which are at rest, are not
    /// touched). A string at a fixed pitch has nothing that runs free of the signal, so this does
    /// nothing for it. Call it for a stretch that was skipped while the string
    /// [is at rest](Self::is_at_rest).
    pub fn advance(&mut self, frames: Samples) {
        if let Some(period) = self.glide.advance(frames.get()) {
            let controls = self.controls;
            self.apply(&controls, period);
        }
    }

    /// Whether every state the next frame reads is exactly 0: the two rails, the two ends' loss
    /// filters, the dispersion cascade of a stiff string (a bypassed one too) and the tuning
    /// all-pass. Silent input then gives exactly 0 out for ever at the controls the
    /// string has, and [`advance`](Self::advance) is the same as running the silence, bit for bit. A
    /// rail stores a word under [`negligible()`](tutti_dsp_section::negligible) as 0 and counts its
    /// consecutive exact-zero writes ([`DelayLine::is_at_rest`]), so under flush-to-zero (the
    /// renderer's) a ring comes to rest; a string that decays by `None` never does. The work is a
    /// comparison a state, and nothing of a buffer is read.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_waveguide::{LowestPitch, WaveguideString};
    /// use tutti_units::SampleRate;
    ///
    /// let mut string = WaveguideString::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    /// assert!(string.is_at_rest());
    /// string.tick(1.0);
    /// assert!(!string.is_at_rest());
    /// string.reset();
    /// assert!(string.is_at_rest());
    /// ```
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.right.is_at_rest()
            && self.left.is_at_rest()
            && self.bridge_state == FirstOrderState::default()
            && self.nut_state == FirstOrderState::default()
            && self.allpass.is_at_rest()
            && self.dispersion.is_at_rest()
            && self
                .struck
                .as_ref()
                .is_none_or(|s| s.allpass.is_at_rest() && s.dispersion.is_at_rest())
            && self
                .bowing
                .as_ref()
                .is_none_or(|b| b.interpolator.is_at_rest())
    }

    /// Silences the waves. The tuning, the decay and the positions are kept.
    pub fn reset(&mut self) {
        self.since.forget();
        self.right.reset();
        self.left.reset();
        self.bridge_state = FirstOrderState::default();
        self.nut_state = FirstOrderState::default();
        self.reset_fraction();
    }

    /// Clears the memory of the tuning stage.
    fn reset_fraction(&mut self) {
        self.allpass.reset();
        self.dispersion.reset();
        if let Some(struck) = &mut self.struck {
            struck.allpass.reset();
            struck.dispersion.reset();
        }
        if let Some(bowing) = &mut self.bowing {
            bowing.interpolator.reset();
        }
    }

    /// Runs one frame through the tuning stage.
    #[inline]
    fn fraction(&mut self, x: F) -> F {
        match &mut self.bowing {
            Some(bowing) => bowing.interpolator.tick(x),
            None => self.allpass.tick(self.dispersion.tick(x)),
        }
    }

    /// Returns whether the rails hold only finite frames; asked at the end of a block, a `false` is
    /// answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.right.is_finite() && self.left.is_finite()
    }

    /// Processes one frame: `x` is the excitation injected at the excitation position, and the
    /// return value is the string's output at the pickup.
    #[inline]
    pub fn tick(&mut self, x: F) -> F {
        self.tick_with(|_| x)
    }

    /// Processes one frame whose excitation is a function of the string: `drive` takes the sum of
    /// the two waves that reach the excitation position this frame (the string's velocity there
    /// before the excitation acts) and returns the excitation, injected as in [`tick`](Self::tick).
    #[inline]
    pub(crate) fn tick_with(&mut self, drive: impl FnOnce(F) -> F) -> F {
        let at_bridge = self.bridge_wave();
        self.advance_rails(-at_bridge);
        let arriving = self.at_excitation();
        self.inject(drive(arriving));
        self.read_pickup()
    }

    /// As [`tick_with`](Self::tick_with), returning the wave that reaches the bridge and not the
    /// pickup: for a rigid bridge it is the force on it over twice the string's impedance.
    #[inline]
    pub(crate) fn tick_to_bridge(&mut self, drive: impl FnOnce(F) -> F) -> F {
        let at_bridge = self.bridge_wave();
        self.advance_rails(-at_bridge);
        let arriving = self.at_excitation();
        self.inject(drive(arriving));
        at_bridge
    }

    /// Starts a frame at the bridge end: the wave that reaches it, after that end's losses. A rigid
    /// bridge sends back its negation, and the wave that goes back is given to
    /// [`tick_reflected`](Self::tick_reflected).
    ///
    /// Call it once a frame, then `tick_reflected` once; each call moves a glide and the end's
    /// filter on by a frame. [`tick`](Self::tick) is
    /// `tick_reflected(-bridge_wave(), x)`, bit for bit.
    ///
    /// A bridge that gives back more than it is given makes the string grow, and no
    /// [`tail`](Self::tail) of this string holds for one: the figure is for its own rigid end.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_waveguide::{LowestPitch, WaveguideString};
    /// use tutti_units::SampleRate;
    ///
    /// let mut own = WaveguideString::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    /// let mut joined = own.clone();
    /// for n in 0..1_000 {
    ///     let x = f64::from(n == 0);
    ///     let arriving = joined.bridge_wave();
    ///     assert_eq!(joined.tick_reflected(-arriving, x), own.tick(x));
    /// }
    /// ```
    #[inline]
    #[must_use]
    pub fn bridge_wave(&mut self) -> F {
        if let Some(period) = self.glide.tick() {
            self.step_glide(period);
        }
        // Each wave reaches the end of its rail `M` frames after it entered.
        let wave = self.arriving(&self.right, BRIDGE, self.tap, 0);
        self.bridge_gain * self.bridge_loss.tick(&mut self.bridge_state, wave)
    }

    /// Ends the frame that [`bridge_wave`](Self::bridge_wave) started: `reflected` is the wave the
    /// bridge sends back into the string and `x` the excitation, injected as in
    /// [`tick`](Self::tick). Returns the string's output at the pickup.
    #[inline]
    pub fn tick_reflected(&mut self, reflected: F, x: F) -> F {
        // The caller's reflection may be of any kind, so what it gives back is not bounded ahead.
        self.since.excite();
        self.advance_rails(reflected);
        self.inject(x);
        self.read_pickup()
    }

    /// Moves both rails on by a frame: `reflected` enters at the bridge, and the nut sends back what
    /// reaches it.
    #[inline]
    pub(crate) fn advance_rails(&mut self, reflected: F) {
        let reflected = match &mut self.struck {
            Some(struck) => struck.allpass.tick(struck.dispersion.tick(reflected)),
            None => reflected,
        };
        let wave = self.arriving(&self.left, NUT, self.tap, 0);
        let at_nut = self.nut_loss.tick(&mut self.nut_state, wave);
        let into_right = self.fraction(-(self.nut_gain * at_nut));
        self.right.push(into_right);
        self.left.push(reflected);
    }

    /// The sum of the two waves at the excitation position.
    #[inline]
    pub(crate) fn at_excitation(&self) -> F {
        // The frame just pushed is position 0 of its rail: the nut's on the right rail, the
        // bridge's (position `M`) on the left.
        self.right.read_whole(Samples::new(self.excite_at))
            + self
                .left
                .read_whole(Samples::new(self.rail - self.excite_at))
    }

    /// Adds `x`, half into each rail, at the excitation position.
    #[inline]
    pub(crate) fn inject(&mut self, x: F) {
        self.since.input(x.into());
        let injected = x * F::lit(0.5);
        self.right.add(Samples::new(self.excite_at), injected);
        self.left
            .add(Samples::new(self.rail - self.excite_at), injected);
    }

    /// The sum of the two waves at the pickup.
    #[inline]
    fn read_pickup(&self) -> F {
        self.right.read_whole(Samples::new(self.pick_at))
            + self.left.read_whole(Samples::new(self.rail - self.pick_at))
    }

    /// Redesigns the string for `period` on a glide. Where the rails' length changes, the ends'
    /// averages and the all-pass are run again over the frames of the rails before the ones read
    /// next, so their memory is that of the new design on the same waves and the output does not
    /// step.
    fn step_glide(&mut self, period: f64) {
        let controls = self.controls;
        let before = self.rail;
        self.apply(&controls, period);
        if self.rail != before {
            self.bridge_state = FirstOrderState::default();
            self.nut_state = FirstOrderState::default();
            self.reset_fraction();
            for back in (1..=PRIME).rev() {
                let at = ReadPosition::from_samples(Samples::new(self.rail + back));
                // The bridge's end filter runs on the wave as it lies on the rail: a bowed
                // string's is the identity and has no memory to prime.
                let _ = self.bridge_loss.tick(
                    &mut self.bridge_state,
                    self.right.loop_tap(at, InterpolationMode::Nearest),
                );
                let wave = self.arriving(&self.left, NUT, at, back);
                let at_nut = self.nut_loss.tick(&mut self.nut_state, wave);
                let _ = self.fraction(-(self.nut_gain * at_nut));
            }
        }
    }

    /// The wave that reaches the end `end` of `line`, `back` frames before the newest to reach
    /// it, `at` the read position of a loop `back` frames longer than the rail: a bowed string
    /// takes it through that end's kernel.
    #[inline]
    fn arriving(&self, line: &DelayLine<F>, end: usize, at: ReadPosition, back: usize) -> F {
        match &self.bowing {
            Some(bowing) => bowing.kernels[end].read(line, self.rail - 1 + back),
            None => line.loop_tap(at, InterpolationMode::Nearest),
        }
    }

    /// Runs `block` through the string in place, and resets the string if a NaN or an infinity
    /// reached its rails: the block that wrote it is passed on, and the next one starts from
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
    /// An input of one sign adds every echo of the round trip, so the figure bounds the sum of the
    /// response past it, through the supremum of the round trip on a circle just inside the unit
    /// circle (the ends' averages or the one-pole, the dispersion all-passes and the tuning
    /// all-pass), as the `loop_bound` module's lemma states.
    /// The input reaches the pickup by at most four half-gain paths of no more than a round trip. The
    /// tests hold the figure to at most 3 times the shortest tail that covers the worst input, at -60
    /// and -120 dB, at the pickups where the two waves do not nearly cancel.
    ///
    /// On a glide ([`retarget_in`](Self::retarget_in) before the pitch has reached its target) the
    /// loop changes in time, the ends' memory is rebuilt where the rails' length changes, and the lemma
    /// is for a loop that does not: the answer is [`Tail::Unknown`] until the target is reached, and
    /// then the figure of the loop at the target. A tail asked at a fixed pitch is kept until the loop
    /// changes.
    ///
    /// A state made before the loop last changed, under a lower loss or another reflection, can ring
    /// past that figure. After such a change, and until the string is silent at a later one or is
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
    /// The figure takes the frames on the two rails, the filters' states and the rigid bridge of
    /// [`tick`](Self::tick), with the weighted energy of the `stored` module's proof. It reads every
    /// stored frame once, some two periods, so ask it once a block and not once a frame.
    /// [`Tail::Unknown`] while a glide is on its way.
    ///
    /// ```
    /// use tutti_dsp_waveguide::{LowestPitch, WaveguideString};
    /// use tutti_units::{Db, SampleRate, Tail};
    ///
    /// let mut s = WaveguideString::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    /// let floor = Db::new(-60.0);
    /// let level = floor.to_amplitude();
    /// assert_eq!(s.tail_now(level), Tail::None);
    /// s.tick(1.0);
    /// let ring = s.tail_now(level).samples().unwrap();
    /// assert!(ring < s.tail(floor).samples().unwrap());
    /// ```
    ///
    /// The `floor` of [`tail`](Self::tail) is not a level for this:
    ///
    /// ```compile_fail
    /// use tutti_dsp_waveguide::{LowestPitch, WaveguideString};
    /// use tutti_units::{Db, SampleRate};
    ///
    /// let s = WaveguideString::<f64>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    /// let _ = s.tail_now(Db::new(-60.0));
    /// ```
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

    /// What the loop holds, for [`tail_now`](Self::tail_now).
    pub(crate) fn stored(&self) -> Stored {
        let chains = [self.chain()];
        let s = self.circle.get().unwrap_or_else(|| {
            let s = stored::circle(&chains, 0.0);
            self.circle.set(Some(s));
            s
        });
        stored::bound(&chains, s, 0.0, 1.0)
    }

    /// Whether a glide is on its way, under which no figure holds.
    pub(crate) fn is_gliding(&self) -> bool {
        self.glide.is_moving()
    }

    /// The largest wave on a bowed string's lines, in what its next frames read, and in its
    /// tuning stage; NaN where a wave is one.
    pub(crate) fn largest_wave(&self) -> f64 {
        let mut largest = 0.0_f64;
        let mut count = |wave: F| {
            let wave: f64 = wave.into();
            if wave.abs() > largest || wave.is_nan() {
                largest = wave.abs();
            }
        };
        for at in 0..=self.rail + self.reach() {
            count(self.right.read_whole(Samples::new(at)));
            count(self.left.read_whole(Samples::new(at)));
        }
        if let Some(bowing) = &self.bowing {
            count(bowing.interpolator.past(0));
            count(bowing.interpolator.past(1));
        }
        largest
    }

    /// The frames of the rails' length, the bow's from the nut, and the kernels' reach, the
    /// larger of the two.
    pub(crate) fn lengths(&self) -> (usize, usize, usize) {
        (self.rail, self.excite_at, self.reach())
    }

    /// The frames a bowed string's kernels read past an end, the larger of the two.
    fn reach(&self) -> usize {
        self.bowing
            .as_ref()
            .map_or(0, |b| b.kernels[NUT].reach().max(b.kernels[BRIDGE].reach()))
    }

    /// The word the line of the tuning all-pass of coefficient `g` holds, as its section.
    fn all_pass_stage<'a>(filter: &AllPassFilter<F>, g: f64) -> Stage<'a, F> {
        let word: f64 = filter
            .read(
                ReadPosition::from_samples(Samples::new(0)),
                InterpolationMode::Nearest,
            )
            .into();
        Stage::One(Section::lattice(g), (1.0 - g * g) * word)
    }

    /// What a wave passes from the nut's end of the left rail to the start of the right one.
    fn push_nut(&self, chain: &mut Chain<'_, F>) {
        // The one-pole's nut is rigid: its filter is the identity and holds nothing.
        if matches!(self.loss, LossDesign::Average(_)) {
            let state = self.nut_state.get().into();
            chain.push(Stage::One(Section::of(&self.nut_loss), state));
        }
        chain.push(Stage::Gain(self.nut_gain.into()));
        if let Some(stage) = self.dispersion.stage() {
            chain.push(stage);
        }
        let g = self.tuning.coefficient().get();
        chain.push(Self::all_pass_stage(&self.allpass, g));
    }

    /// What a wave passes at the bridge: the loss filter, whose place is returned, and the gain.
    fn push_bridge(&self, chain: &mut Chain<'_, F>) -> usize {
        let state = self.bridge_state.get().into();
        let at = chain.push(Stage::One(Section::of(&self.bridge_loss), state));
        chain.push(Stage::Gain(self.bridge_gain.into()));
        at
    }

    /// A struck string's filters between the bridge and the left rail.
    fn push_struck(&self, chain: &mut Chain<'_, F>) {
        if let Some(struck) = &self.struck {
            if let Some(stage) = struck.dispersion.stage() {
                chain.push(stage);
            }
            chain.push(Self::all_pass_stage(&struck.allpass, struck.coefficient));
        }
    }

    /// The loop from the bridge round to the bridge, as a chain that reads the pickup.
    fn chain(&self) -> Chain<'_, F> {
        let mut chain = Chain::new();
        self.push_struck(&mut chain);
        let left = chain.push(Stage::Line {
            line: &self.left,
            from: 0,
            len: self.rail,
        });
        self.push_nut(&mut chain);
        let right = chain.push(Stage::Line {
            line: &self.right,
            from: 0,
            len: self.rail,
        });
        self.push_bridge(&mut chain);
        chain.read(
            0,
            Read::Word {
                stage: right,
                age: self.pick_at,
            },
            1.0,
        );
        chain.read(
            1,
            Read::Word {
                stage: left,
                age: self.rail - self.pick_at,
            },
            1.0,
        );
        chain
    }

    /// The chain of a struck string at its bridge, from the junction round to it, and the output it
    /// reads: the wave that reaches the bridge next.
    pub(crate) fn bridge_chain(&self) -> Chain<'_, F> {
        let mut chain = Chain::new();
        self.push_struck(&mut chain);
        chain.push(Stage::Line {
            line: &self.left,
            from: 0,
            len: self.rail,
        });
        self.push_nut(&mut chain);
        let right = chain.push(Stage::Line {
            line: &self.right,
            from: 0,
            len: self.rail,
        });
        let filter = self.push_bridge(&mut chain);
        let gain: f64 = self.bridge_gain.into();
        // The bridge's wave is `gain (d x + v)`, `x` the oldest word of the right rail.
        chain.read(
            0,
            Read::Word {
                stage: right,
                age: self.rail - 1,
            },
            gain * Into::<f64>::into(self.bridge_loss.b0),
        );
        chain.read(1, Read::State { stage: filter }, gain);
        chain
    }

    /// What the string has taken since it was last silent.
    pub(crate) fn since(&self) -> &Since {
        &self.since
    }

    /// Drops the figure kept from the string as it was: a bow has moved on it.
    pub(crate) fn excite(&mut self) {
        self.since.excite();
    }

    /// Returns what [`tail`](Self::tail) would return after [`retarget`](Self::retarget) with
    /// `controls`, without changing the string. The positions do not enter it.
    #[must_use]
    pub fn tail_at(&self, controls: &WaveguideControls, floor: Db) -> Tail {
        self.bound_at(controls).tail(floor)
    }

    /// The round trip of `controls` as the tail bound reads it.
    pub(crate) fn bound_at(&self, controls: &WaveguideControls) -> LoopBound {
        let (period, rho) = self.loop_of(controls);
        let design = self.design(controls, rho, period);
        Self::bound_of(design.rho, &design)
    }

    /// The round trip of `design` with the gain `rho`: the ends' averages or the one-pole, the
    /// dispersion cascade and one tuning stage.
    fn bound_of(rho: PerTripDecay, design: &Design) -> LoopBound {
        let (loss, ends, pole) = match design.loss {
            LossDesign::Average(stretch) => (stretch.get(), 2, 0.0),
            LossDesign::Pole(b) => (0.0, 0, b),
        };
        LoopBound {
            entry: Entry::Rails,
            whole: design.whole,
            gain: rho.get(),
            loss,
            ends,
            pole,
            tuning: design.fraction,
            dispersion: design.fit.map(|fit| fit.coefficient),
            front: 0.0,
        }
    }
}

/// What a struck string has at its bridge end besides the loss.
#[derive(Clone, Debug)]
struct Struck<F> {
    allpass: AllPassFilter<F>,
    dispersion: Dispersion<F>,
    /// The coefficient of the all-pass.
    coefficient: f64,
}

/// Where a struck string's loop is cut.
#[derive(Clone, Copy, Debug)]
struct Split {
    /// The frames of the rails from the nut to the strike.
    excite_at: usize,
    /// The coefficient of the bridge side's all-pass.
    bridge: AllPassCoefficient,
    /// The dispersion sections on the nut side.
    nut_sections: usize,
    /// The coefficient of the bridge side's all-pass as a number.
    bridge_allpass: f64,
}

/// The places of the two ends in [`Bowing::kernels`].
const NUT: usize = 0;
const BRIDGE: usize = 1;

/// What only a bowed string has.
#[derive(Clone, Copy, Debug)]
struct Bowing<F> {
    /// The stage of its fraction of a frame, which takes the all-pass's place.
    interpolator: Interpolator<F>,
    /// The `D` of its loss, seconds.
    loss: f64,
    /// The kernels of that loss, at the nut and at the bridge.
    kernels: [Kernel<F>; 2],
}

impl<F: Real> Bowing<F> {
    const SILENT: Self = Self {
        interpolator: Interpolator::SILENT,
        loss: 0.0,
        kernels: [Kernel::IDENTITY; 2],
    };

    /// Sets the interpolator and the kernels for a loop of `period` frames at `rate`, bowed
    /// `bow` frames from the nut of rails of `rail`.
    fn design(&mut self, period: f64, rate: SampleRate, bow: usize, rail: usize) {
        let tuning = BowedTuning::design(period, 0.0);
        self.interpolator.weight = F::from_design(tuning.weight().get());
        self.interpolator.frames = usize::from(tuning.carries_a_frame());
        // A kernel of variance `2 D / f0` seconds squared a period, shared by length.
        let variance = 2.0 * self.loss * rate.get() * period;
        let share = |side: usize| Kernel::new(variance * side as f64 / rail as f64, side);
        self.kernels = [share(bow), share(rail - bow)];
    }
}

/// A loop's split: its loss, its dispersion all-pass and its tuning.
struct Design {
    loss: LossDesign,
    /// The gain a trip keeps at 0 Hz.
    rho: PerTripDecay,
    fit: Option<stiffness::Fit>,
    split: Option<Split>,
    /// The all-pass split; `None` for a bowed string, whose interpolator has its own.
    tuning: Option<StringTuning>,
    whole: usize,
    fraction: Fraction,
}

impl Design {
    /// The group delay of the loop of an all-pass string at `w`, in frames: the whole delay and
    /// that of every filter.
    fn group_delay(&self, w: f64) -> f64 {
        let dispersion = self.fit.map_or(0.0, |fit| {
            SECTIONS as f64 * allpass_group_delay(fit.coefficient, w)
        });
        let tuning = self
            .tuning
            .map_or(0.0, |t| allpass_group_delay(t.coefficient().get(), w));
        let bridge = self
            .split
            .map_or(0.0, |s| allpass_group_delay(s.bridge_allpass, w));
        let whole = self.whole as f64;
        whole + dispersion + tuning + bridge + self.loss.group_delay(w)
    }
}

#[cfg(test)]
pub(crate) mod tests;
