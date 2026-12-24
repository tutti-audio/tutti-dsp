use core::cell::Cell;
use core::num::NonZeroUsize;

use tutti_dsp_delay_line::{AllPassFilter, AllPassForm, DelayLine, InterpolationMode, loop_gain};
use tutti_dsp_section::{FirstOrder, FirstOrderState};
use tutti_units::{
    AllPassCoefficient, Db, Hz, Normalized, PerTripDecay, ReadPosition, Real, SampleRate, Samples,
    Seconds, Tail,
};

use crate::glide::Glide;
use crate::loop_bound::{Entry, Fraction, LoopBound};
use crate::still_bow::StillBow;
use crate::tuning::{BowedTuning, LowestPitch, StringTuning, period, two_point_average};

/// The pitch, decay time and positions of a [`WaveguideString`]. Positions run along the string
/// from the nut (0), the end where the string is fixed, to the bridge (1), the end that carries its
/// vibration to the body.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WaveguideControls {
    /// The pitch, limited to between the string's lowest and `fs / 8` (`fs` is the sample rate); a
    /// frequency outside that moves to the nearest limit, and one that is not finite and above zero
    /// is taken as the lowest.
    pub frequency: Hz,
    /// The time for the ring to fall by 60 dB (the T60 decay time), not counting the extra damping of
    /// the end filters, or `None` for no limit: the ring never falls. A value that is not finite and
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
}

impl WaveguideControls {
    /// A string at 220 Hz that rings for 2 s, excited a fifth of the way along and read a third of
    /// the way along.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(220.0),
        decay: Some(Seconds::new(2.0)),
        excitation: Normalized::new(0.2).unwrap(),
        pickup: Normalized::new(0.33).unwrap(),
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

/// The two ends' averages together hold a delay of one frame.
const ENDS_DELAY: f64 = 1.0;

/// A string as two traveling waves between a nut and a bridge, over the float `F` (Julius O.
/// Smith, *Physical Audio Signal Processing*, "Digital Waveguide Models": the traveling-wave
/// solution of the ideal string, with the loss lumped at the ends).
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
/// ends reflect a little less than a vibration node's perfect cancellation needs.
///
/// A NaN or an infinity that enters a rail is carried round the string until
/// [`process`](Self::process) resets it after the block that wrote it; a caller of
/// [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block.
///
/// Only [`new`](Self::new) allocates; every other method is allocation-free.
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
///     decay: Some(Seconds::new(0.5)),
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
    allpass: AllPassFilter<F>,
    tuning: StringTuning,
    /// The stage of a bowed string's fraction of a frame, which takes the all-pass's place; `None`
    /// for a plucked one.
    interpolator: Option<Interpolator<F>>,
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
    /// The controls last taken: a glide designs for them at each period on its way.
    controls: WaveguideControls,
    glide: Glide,
    /// The loop as the tail bound reads it, at the period now.
    bound: LoopBound,
    /// The floor and the answer of the last [`tail`](Self::tail), for the loops as they are.
    tail: Cell<Option<(Db, Tail)>>,
    /// The same for [`still_bow_tail`](Self::still_bow_tail).
    still_tail: Cell<Option<(Db, Tail)>>,
}

impl<F: Real> WaveguideString<F> {
    /// Two rails per string: the whole delay of a loop is a multiple of this.
    const RAILS: usize = 2;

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
        Self::with(lowest, rate, Some(Interpolator::SILENT))
    }

    fn with(lowest: LowestPitch, rate: SampleRate, interpolator: Option<Interpolator<F>>) -> Self {
        let longest = period(Hz::ZERO, lowest, rate, Self::RAILS);
        let tuning = StringTuning::design(longest, ENDS_DELAY, Self::RAILS, 0.0);
        // The interpolator's rails are up to a frame longer than the all-pass's.
        let rail = match interpolator {
            None => tuning.whole().get(),
            Some(_) => BowedTuning::design(longest, ENDS_DELAY).whole().get(),
        } / Self::RAILS;
        let mut string = Self {
            rate,
            lowest,
            right: DelayLine::new(Samples::new(rail)),
            left: DelayLine::new(Samples::new(rail)),
            bridge_loss: two_point_average(),
            bridge_state: FirstOrderState::default(),
            nut_loss: two_point_average(),
            nut_state: FirstOrderState::default(),
            allpass: AllPassFilter::new(
                AllPassForm::Lattice,
                NonZeroUsize::MIN,
                AllPassCoefficient::NEUTRAL,
            ),
            tuning,
            interpolator,
            rail,
            tap: ReadPosition::from_samples(Samples::new(rail)),
            excite_at: 1,
            pick_at: 1,
            period: longest,
            rho: PerTripDecay::SILENT,
            end: F::ZERO,
            controls: WaveguideControls::DEFAULT,
            glide: Glide::new(longest),
            bound: LoopBound::SILENT,
            tail: Cell::new(None),
            still_tail: Cell::new(None),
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
        BowedTuning::design(self.period, ENDS_DELAY)
    }

    /// Returns the round trip's gain `rho` at the controls last taken, the fraction one round trip
    /// keeps before the ends' averages.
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
        let (whole, fraction) = self.design(period);
        if let Some(interpolator) = &mut self.interpolator {
            let tuning = BowedTuning::design(period, ENDS_DELAY);
            interpolator.weight = F::from_design(tuning.weight().get());
            interpolator.frames = usize::from(tuning.carries_a_frame());
        } else {
            self.tuning = StringTuning::design(period, ENDS_DELAY, Self::RAILS, 0.0);
            self.allpass.retarget(self.tuning.coefficient());
        }
        self.rail = whole / Self::RAILS;
        self.tap = ReadPosition::from_samples(Samples::new(self.rail));
        let rail = self.rail;
        let frames_at = |x: Normalized| {
            // `x` is in 0..=1, so the product is below `rail`'s range and the cast cannot wrap.
            let frames = <f64 as Real>::round(x.get() * rail as f64) as usize;
            frames.clamp(1, rail - 1)
        };
        self.excite_at = frames_at(controls.excitation);
        self.pick_at = frames_at(controls.pickup);
        self.rho = rho;
        self.bound = Self::bound_of(rho, whole, fraction);
        self.tail.set(None);
        self.still_tail.set(None);
        self.end = F::from_design(<f64 as Real>::sqrt(rho.get()));
    }

    /// The whole delay of the loop at `period` frames and the stage of its fraction, as the bounds
    /// read it.
    fn design(&self, period: f64) -> (usize, Fraction) {
        if self.interpolator.is_some() {
            let t = BowedTuning::design(period, ENDS_DELAY);
            let fraction = Fraction::Linear {
                weight: t.weight().get(),
                frames: usize::from(t.carries_a_frame()),
            };
            (t.whole().get(), fraction)
        } else {
            let t = StringTuning::design(period, ENDS_DELAY, Self::RAILS, 0.0);
            let fraction = Fraction::AllPass(t.coefficient().get().abs());
            (t.whole().get(), fraction)
        }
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

    /// Whether every state the next frame reads is exactly 0: the two rails, the two ends' averages
    /// and the tuning all-pass. Silent input then gives exactly 0 out for ever at the controls the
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
            && self
                .interpolator
                .as_ref()
                .is_none_or(Interpolator::is_at_rest)
    }

    /// Silences the waves. The tuning, the decay and the positions are kept.
    pub fn reset(&mut self) {
        self.right.reset();
        self.left.reset();
        self.bridge_state = FirstOrderState::default();
        self.nut_state = FirstOrderState::default();
        self.reset_fraction();
    }

    /// Clears the memory of the tuning stage.
    fn reset_fraction(&mut self) {
        self.allpass.reset();
        if let Some(interpolator) = &mut self.interpolator {
            interpolator.reset();
        }
    }

    /// Runs one frame through the tuning stage.
    #[inline]
    fn fraction(&mut self, x: F) -> F {
        match &mut self.interpolator {
            Some(interpolator) => interpolator.tick(x),
            None => self.allpass.tick(x),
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
        if let Some(period) = self.glide.tick() {
            self.step_glide(period);
        }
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
        let into_right = self.fraction(-(self.end * at_nut));
        self.right.push(into_right);
        self.left.push(into_left);
        // The frame just pushed is position 0 of its rail: the nut's on the right rail, the
        // bridge's (position `M`) on the left.
        let arriving = self.right.read_whole(Samples::new(self.excite_at))
            + self
                .left
                .read_whole(Samples::new(self.rail - self.excite_at));
        let injected = drive(arriving) * F::lit(0.5);
        self.right.add(Samples::new(self.excite_at), injected);
        self.left
            .add(Samples::new(self.rail - self.excite_at), injected);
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
            let nearest = InterpolationMode::Nearest;
            for back in (1..=PRIME).rev() {
                let at = ReadPosition::from_samples(Samples::new(self.rail + back));
                let _ = self
                    .bridge_loss
                    .tick(&mut self.bridge_state, self.right.loop_tap(at, nearest));
                let at_nut = self
                    .nut_loss
                    .tick(&mut self.nut_state, self.left.loop_tap(at, nearest));
                let _ = self.fraction(-(self.end * at_nut));
            }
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
    /// circle (the two ends' averages and the all-pass), as the `loop_bound` module's lemma states.
    /// The input reaches the pickup by at most four half-gain paths of no more than a round trip. The
    /// tests hold the figure to at most 3 times the shortest tail that covers the worst input, at -60
    /// and -120 dB, at the pickups where the two waves do not nearly cancel.
    ///
    /// On a glide ([`retarget_in`](Self::retarget_in) before the pitch has reached its target) the
    /// loop changes in time, the ends' memory is rebuilt where the rails' length changes, and the lemma
    /// is for a loop that does not: the answer is [`Tail::Unknown`] until the target is reached, and
    /// then the figure of the loop at the target. A tail asked at a fixed pitch is kept until the loop
    /// changes.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.glide.is_moving() {
            return Tail::Unknown;
        }
        if let Some((at, tail)) = self.tail.get()
            && at == floor
        {
            return tail;
        }
        let tail = self.bound.tail(floor);
        self.tail.set(Some((floor, tail)));
        tail
    }

    /// The tail of this string under a bow at the excitation position that presses and does not
    /// move, as [`StillBow`] bounds it; `Unknown` on a glide.
    pub(crate) fn still_bow_tail(&self, floor: Db) -> Tail {
        if self.glide.is_moving() {
            return Tail::Unknown;
        }
        if let Some((at, tail)) = self.still_tail.get()
            && at == floor
        {
            return tail;
        }
        let tail = StillBow {
            rail: self.rail,
            bow: self.excite_at,
            gain: self.rho.get(),
            tuning: self.design(self.period).1,
        }
        .tail(floor);
        self.still_tail.set(Some((floor, tail)));
        tail
    }

    /// Returns what [`tail`](Self::tail) would return after [`retarget`](Self::retarget) with
    /// `controls`, without changing the string. The positions do not enter it.
    #[must_use]
    pub fn tail_at(&self, controls: &WaveguideControls, floor: Db) -> Tail {
        self.bound_at(controls).tail(floor)
    }

    /// The round trip of `controls` as the tail bound reads it.
    fn bound_at(&self, controls: &WaveguideControls) -> LoopBound {
        let (period, rho) = self.loop_of(controls);
        let (whole, fraction) = self.design(period);
        Self::bound_of(rho, whole, fraction)
    }

    /// The round trip of `whole` frames of rail with the gain `rho`: two ends' averages and one
    /// tuning stage.
    fn bound_of(rho: PerTripDecay, whole: usize, fraction: Fraction) -> LoopBound {
        LoopBound {
            entry: Entry::Rails,
            whole,
            gain: rho.get(),
            loss: 0.5,
            ends: 2,
            tuning: fraction,
            dispersion: None,
            front: 0.0,
        }
    }
}

/// The linear interpolator `z^-k ((1 - a) + a z^-1)` of a bowed string's tuning ([`BowedTuning`]).
#[derive(Clone, Copy, Debug)]
struct Interpolator<F> {
    /// The weight `a`.
    weight: F,
    /// The whole frames `k`, 0 or 1.
    frames: usize,
    /// The last two inputs, the newer first.
    past: [F; 2],
}

impl<F: Real> Interpolator<F> {
    const SILENT: Self = Self {
        weight: F::ZERO,
        frames: 0,
        past: [F::ZERO; 2],
    };

    #[inline]
    fn tick(&mut self, x: F) -> F {
        let at = [x, self.past[0], self.past[1]];
        let (newer, older) = (at[self.frames], at[self.frames + 1]);
        self.past = [x, self.past[0]];
        newer + self.weight * (older - newer)
    }

    fn reset(&mut self) {
        self.past = [F::ZERO; 2];
    }

    fn is_at_rest(&self) -> bool {
        self.past == [F::ZERO; 2]
    }
}

#[cfg(test)]
mod tests;
