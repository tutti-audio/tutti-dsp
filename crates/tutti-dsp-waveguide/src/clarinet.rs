use crate::since::Since;
use core::cell::Cell;
use core::num::NonZeroUsize;

use tutti_dsp_delay_line::{AllPassFilter, AllPassForm, DelayLine, InterpolationMode};
use tutti_dsp_section::{FirstOrder, FirstOrderState};
use tutti_units::{
    AllPassCoefficient, Amplitude, Db, Hz, ReadPosition, Real, SampleRate, Samples, Tail, Unit,
};

use crate::shut_bore::{ShutBore, StateCircle};
use crate::stored::{self, Chain, Read, Section, Stage, Stored};
use crate::tuning::{LowestPitch, StringTuning, period};

/// The corner `hc` of a [`ReedTable`]: the smallest pressure difference at which the reed is shut,
/// from -0.99 to 1.
///
/// ```
/// use tutti_dsp_waveguide::ReedClosure;
///
/// assert_eq!(ReedClosure::new(0.2).map(ReedClosure::get), Some(0.2));
/// assert_eq!(ReedClosure::new(-1.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = -0.99, max = 1.0, neutral = 0.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct ReedClosure(f64);

/// The slope `m` of a [`ReedTable`] below its corner: from 0 to 1000.
///
/// ```
/// use tutti_dsp_waveguide::ReedSlope;
///
/// assert_eq!(ReedSlope::new(1.0).map(ReedSlope::get), Some(1.0));
/// assert_eq!(ReedSlope::new(-1.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 1000.0, neutral = 1.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct ReedSlope(f64);

/// The pole `a` of the bore's reflection filter `H(z) = (1 + a) / (1 + a z^-1)`: from -0.99 (a dark
/// bore that loses its upper harmonics) to 0 (a bore that loses nothing).
///
/// The filter has a gain of 1 at DC and falls with frequency, so a pole nearer -1 gives the bore a
/// duller, shorter ring. PASP ("Clarinet Synthesis Implementation Details") uses `a = -0.642` in the
/// SynthBuilder clarinet.
///
/// ```
/// use tutti_dsp_waveguide::ReflectionPole;
///
/// assert_eq!(ReflectionPole::new(-0.642).map(ReflectionPole::get), Some(-0.642));
/// assert_eq!(ReflectionPole::new(0.1), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = -0.99, max = 0.0, neutral = -0.642))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct ReflectionPole(f64);

/// A reflection pole is a param in its own number: a write outside the range, or a NaN, is refused.
#[cfg(feature = "param")]
impl tutti_param::ParamValue for ReflectionPole {
    type Encoding = tutti_param::ByUnit;
}

/// The reed table `rho(h)` of a clarinet: the reflection coefficient the reed gives the wave
/// returning down the bore, as a function of `h = Pm / 2 - Pb+`, half the mouth pressure less the
/// pressure wave arriving at the mouthpiece.
///
/// It is the piecewise-linear table of PASP ("Computational Methods", Fig. 9.42, "qualitatively
/// chosen"):
///
/// ```text
/// rho(h) = 1 - m (hc - h)       for h < hc  (and 0 where that is negative)
/// rho(h) = 1                    for h >= hc
/// ```
///
/// `hc` is the [`ReedClosure`] and `m` the [`ReedSlope`]. The page draws it with `m = 1 / (hc + 1)`,
/// which [`from_closure`](Self::from_closure) takes: the table then falls to 0 at `h = -1`. The
/// reed shuts for `h >= hc` and the mouthpiece reflects like a closed end; as it opens the
/// reflection falls. The table lies in `[0, 1]`. A larger `hc` is a stiffer reed or a harder bite
/// (the embouchure of the page: an offset in the table's address).
///
/// # Examples
///
/// ```
/// use tutti_dsp_waveguide::{ReedClosure, ReedSlope, ReedTable};
///
/// let table = ReedTable::new(ReedClosure::new(0.5).unwrap(), ReedSlope::new(0.5).unwrap());
/// assert_eq!(table.reflection(0.75f64), 1.0);
/// assert_eq!(table.reflection(-0.5f64), 0.5);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReedTable {
    closure: ReedClosure,
    slope: ReedSlope,
}

impl ReedTable {
    /// The table of the page's figure at the corner 0.5: `hc = 0.5`, `m = 2/3`.
    pub const DEFAULT: Self = Self::new(
        ReedClosure::new(0.5).unwrap(),
        ReedSlope::new(1.0 / 1.5).unwrap(),
    );

    /// The table with the corner `closure` and the slope `slope` below it.
    #[must_use]
    pub const fn new(closure: ReedClosure, slope: ReedSlope) -> Self {
        Self { closure, slope }
    }

    /// The table with the corner `closure` and the slope `1 / (closure + 1)` of the page's figure.
    #[must_use]
    pub fn from_closure(closure: ReedClosure) -> Self {
        let slope = ReedSlope::new(1.0 / (closure.get() + 1.0)).unwrap_or(ReedSlope::NEUTRAL);
        Self { closure, slope }
    }

    /// Returns the reflection coefficient at `h`.
    #[inline]
    #[must_use]
    pub fn reflection<F: Real>(&self, h: F) -> F {
        let hc = F::from_design(self.closure.get());
        if h >= hc {
            F::ONE
        } else {
            (F::ONE - F::from_design(self.slope.get()) * (hc - h)).max(F::ZERO)
        }
    }
}

impl Default for ReedTable {
    /// The table of the page's figure at the corner 0.5: `hc = 0.5`, `m = 2/3`, which a steady
    /// mouth pressure from about 0.5 to 1 sets sounding.
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The controls of a [`Clarinet`], taken once per block: the pitch, the reed and the bore's loss.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClarinetControls {
    /// The pitch: the loop's round trip is half a period, since the open end inverts the wave. A
    /// pitch outside the bore's lowest and `fs / 6` moves to the nearest limit, and one that is not
    /// finite and above zero is taken as the lowest.
    pub frequency: Hz,
    /// The reed table: the embouchure.
    pub reed: ReedTable,
    /// The pole of the bore's reflection filter.
    pub reflection: ReflectionPole,
}

impl ClarinetControls {
    /// A clarinet at 220 Hz with the default reed and the reflection pole of the page.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(220.0),
        reed: ReedTable::DEFAULT,
        reflection: ReflectionPole::NEUTRAL,
    };
}

impl Default for ClarinetControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The phase delay, in frames, of the reflection filter `(1 + a) / (1 + a z^-1)` at the angular
/// frequency `w` in `(0, pi)`: `atan2(-a sin w, 1 + a cos w) / w`.
pub(crate) fn pole_phase_delay(a: f64, w: f64) -> f64 {
    <f64 as Real>::atan2(-a * <f64 as Real>::sin(w), 1.0 + a * <f64 as Real>::cos(w)) / w
}

/// The gain of the reflection filter at `w`: `(1 + a) / sqrt(1 + 2 a cos w + a^2)`.
pub(crate) fn pole_gain(a: f64, w: f64) -> f64 {
    (1.0 + a) / <f64 as Real>::sqrt(1.0 + 2.0 * a * <f64 as Real>::cos(w) + a * a)
}

/// A clarinet over the float `F`: a cylindrical bore with a single reed (Julius O. Smith, *Physical
/// Audio Signal Processing*, "Single-Reed Instruments").
///
/// The bore is one delay line (the page's two lines, commuted into one) of the loop's trip down and
/// back, a first-order all-pass for the fraction of a frame of the tuning ([`StringTuning`]) and
/// the reflection filter `(1 + a) / (1 + a z^-1)` of the open end, which also inverts the wave.
/// The wave `Pb-` the reed sends into the bore returns as `Pb+ = -Hr Pb-` after `D` frames, and at
/// the mouthpiece the reed table gives
///
/// ```text
/// h   = Pm / 2 - Pb+
/// Pb- = Pm / 2 - rho(h) h
/// ```
///
/// (PASP, "Computational Methods"). The table of [`ReedTable`] lies in `[0, 1]`, so the reed
/// is passive: `Pb-` is a blend of `Pb+` and `Pm / 2` with weights `rho` and `1 - rho`. The
/// reflection filter and the all-pass never gain in energy, so the mouth is the bore's one source.
/// The output is the pressure at the open end, the wave arriving there plus the one it reflects: the
/// complement of the reflection filter, `1 - Hr`, a highpass, as the page's transmission filter is.
///
/// The loop inverts, so the trip is half a period: the bore of `D` frames sounds `fs / (2 D)` and
/// only the odd harmonics resonate (a bore closed at the reed and open at the end). `D` is the whole
/// delay, the delay of the all-pass and the phase delay of the reflection filter, all at the
/// fundamental. The mouth pressure is in the units of the table, whose useful range of
/// `h = Pm / 2 - Pb+` is `[-1, 1]`.
///
/// While it is blown the clarinet has no tail: what it gives depends on the pressure to come. Once
/// the pressure is 0 the bore decays, and [`tail`](Self::tail) says how long for any reed; a bore
/// that has rung out [is at rest](Self::is_at_rest).
///
/// A NaN or an infinity in the pressure enters the bore and is carried round it until
/// [`process`](Self::process) resets it after the block that wrote it; a caller of
/// [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block. Only
/// [`new`](Self::new) allocates.
///
/// # Examples
///
/// A clarinet at 220 Hz blown at a steady pressure:
///
/// ```
/// use tutti_dsp_waveguide::{Clarinet, ClarinetControls, LowestPitch};
/// use tutti_units::SampleRate;
///
/// let mut clarinet = Clarinet::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
/// clarinet.retarget(&ClarinetControls::DEFAULT);
/// let mut block = vec![0.7f32; 4_800];
/// clarinet.process(&mut block);
/// assert!(block.iter().all(|y| y.is_finite()) && block[4_000..].iter().any(|&y| y != 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct Clarinet<F> {
    rate: SampleRate,
    lowest: LowestPitch,
    line: DelayLine<F>,
    allpass: AllPassFilter<F>,
    reflect: FirstOrder<F>,
    reflect_state: FirstOrderState<F>,
    tuning: StringTuning,
    tap: ReadPosition,
    /// The loop's trip in frames at the fundamental, half the period.
    trip: f64,
    reed: ReedTable,
    /// The bore's gain per trip at the fundamental, `|Hr|`.
    trip_gain: f64,
    /// The trip as the tail bound reads it.
    bound: ShutBore,
    /// Whether the mouth pressure of the last frame was not 0.
    blowing: bool,
    /// The floor and the answer of the last [`tail`](Self::tail), for the bore as it is.
    tail: Cell<Option<(Db, Tail)>>,
    since: Since,
    /// The circle of the figure from the state.
    circle: Cell<Option<Option<StateCircle>>>,
}

impl<F: Real> Clarinet<F> {
    /// Creates a silent clarinet at [`ClarinetControls::DEFAULT`] whose pitch goes down to `lowest`
    /// at `rate`. Allocates the bore, a line of half the loop of the lowest pitch, so call it when
    /// setting up and not from a real-time audio callback.
    #[must_use]
    pub fn new(lowest: LowestPitch, rate: SampleRate) -> Self {
        let longest = lowest.longest_period(rate).get();
        // `longest` is at most `MAX_CAPACITY`, so the cast cannot wrap.
        // The trip is half the period; the whole delay is under it, and two frames cover the all-pass.
        let capacity = <f64 as Real>::ceil(longest / 2.0) as usize + 2;
        let mut clarinet = Self {
            rate,
            lowest,
            line: DelayLine::new(Samples::new(capacity)),
            allpass: AllPassFilter::new(
                AllPassForm::Lattice,
                NonZeroUsize::MIN,
                AllPassCoefficient::NEUTRAL,
            ),
            reflect: FirstOrder::IDENTITY,
            reflect_state: FirstOrderState::default(),
            tuning: StringTuning::design_at(3.0, core::f64::consts::PI / 3.0, 0.0, 1, 0.0),
            tap: ReadPosition::from_samples(Samples::new(1)),
            trip: 3.0,
            reed: ReedTable::default(),
            trip_gain: 0.0,
            bound: ShutBore {
                whole: 1,
                tuning: 0.0,
                pole: 0.0,
            },
            blowing: false,
            tail: Cell::new(None),
            since: Since::default(),
            circle: Cell::new(None),
        };
        clarinet.retarget(&ClarinetControls::DEFAULT);
        clarinet
    }

    /// Returns the loop's split at the controls last taken: the whole delay of the bore and the
    /// all-pass. The reflection filter's delay is the rest of the trip.
    #[must_use]
    pub fn tuning(&self) -> StringTuning {
        self.tuning
    }

    /// Returns the bore's gain per trip at the fundamental, the magnitude of the reflection filter
    /// there: the fraction of the fundamental that comes back each trip when the reed is shut.
    #[must_use]
    pub fn trip_gain(&self) -> f64 {
        self.trip_gain
    }

    /// Takes `controls` at once; the bore's contents are kept, so a retune that moves the pitch by
    /// more than a fraction of a semitone is not click-free.
    pub fn retarget(&mut self, controls: &ClarinetControls) {
        let a = controls.reflection.get();
        let period = period(controls.frequency, self.lowest, self.rate, 1);
        let w = core::f64::consts::TAU / period;
        self.trip = period / 2.0;
        self.tuning = StringTuning::design_at(self.trip, w, pole_phase_delay(a, w), 1, 0.0);
        self.tap = ReadPosition::from_samples(Samples::new(self.tuning.whole().get()));
        self.allpass.retarget(self.tuning.coefficient());
        self.reflect = FirstOrder {
            b0: F::from_design(1.0 + a),
            b1: F::ZERO,
            a1: F::from_design(a),
        };
        self.reed = controls.reed;
        self.trip_gain = pole_gain(a, w);
        let bound = ShutBore {
            whole: self.tuning.whole().get(),
            tuning: self.tuning.coefficient().get().abs(),
            pole: -a,
        };
        let at_rest = self.is_at_rest();
        self.since.design(at_rest, bound != self.bound);
        self.bound = bound;
        self.tail.set(None);
        self.circle.set(None);
    }

    /// Returns [`Tail::Unknown`] while the clarinet is blown (the last frame's mouth pressure was not
    /// 0), and otherwise how long the bore rings, until nothing it can still output is above `floor`
    /// of the largest mouth pressure it took, for the controls last taken. The result may be longer
    /// than the true ring-out but never shorter.
    ///
    /// The frames count from the first of no pressure. With no pressure the reed is a reflection
    /// from 0 to 1 that changes with the wave, the reflection filter is the bore's one sure loss,
    /// and the figure bounds every such reflection (the `shut_bore` module has the proof), so it
    /// holds for every [`ReedTable`] and every pressure that came before. That makes it long. Even
    /// against a reed that stays shut while the bore rings, as one with a closure at or below 0 does
    /// for a quiet ring, it is some 3 to 20 times the ring that a blow at the pitch leaves, the more
    /// the nearer the floor is to the blow. An open reed damps far faster than any figure for all
    /// reeds can say (the default loses two thirds of a quiet ring each trip), and
    /// [`is_at_rest`](Self::is_at_rest) tells when the bore has in fact rung out. A reflection pole
    /// of 0 loses nothing: the tail is [`Tail::Unbounded`].
    ///
    /// A tail asked again of the same bore and floor is kept, not worked out.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_waveguide::{Clarinet, LowestPitch};
    /// use tutti_units::{Db, SampleRate, Tail};
    ///
    /// let mut clarinet = Clarinet::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    /// clarinet.tick(0.8);
    /// assert_eq!(clarinet.tail(Db::new(-60.0)), Tail::Unknown);
    /// clarinet.tick(0.0);
    /// assert!(matches!(clarinet.tail(Db::new(-60.0)), Tail::Finite(_)));
    /// ```
    ///
    /// A state made before the loop last changed, under a lower loss or another reflection, can ring
    /// past that figure. After such a change, and until the bore is silent at a later one or is
    /// [reset](Self::reset), the figure is the longer of the loop's and of
    /// [`tail_now`](Self::tail_now)'s, both at half the floor. That figure reads every stored
    /// frame at the first ask after a change, 0.1 to 2 µs, which for a loop changed every block is
    /// as much as a short block costs; it is then kept, and does not shorten as the state rings out.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.blowing {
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

    /// Returns how long the sound the clarinet holds now rings while it is not blown, until
    /// nothing it can still output is above `level`, an absolute linear amplitude of the output (1.0 is
    /// the output value 1, whatever was put in).
    /// [`tail`](Self::tail) is the longest ring after any blow of a mouth pressure of 1; this is
    /// the one of the bore as it is, [`Tail::None`] once it can no longer reach `level`. Never
    /// shorter than the true ring-out. [`Tail::Unknown`] while blown.
    ///
    /// With no mouth pressure the reed gives back at most the wave that reaches it, so the energy
    /// of the frames in the bore, the all-pass and the reflection filter never grows, and the output
    /// is never past what that energy allows: the reading is [`Tail::None`] from there. Until
    /// then it is the circle criterion of the `shut_bore` module with the past taken from the same
    /// state, which falls as slowly as [`tail`](Self::tail) does and so says a long time, however
    /// soon the bore is in fact quiet. It reads every stored frame three times, so ask it once a
    /// block.
    ///
    /// `level` is not the `floor` of [`tail`](Self::tail), which is in decibels under the peak of
    /// the input: their types keep the two apart.
    #[must_use]
    pub fn tail_now(&self, level: Amplitude) -> Tail {
        if self.blowing {
            return Tail::Unknown;
        }
        self.stored().tail(level)
    }

    /// What the bore holds, for [`tail_now`](Self::tail_now): the figure of the `shut_bore` module
    /// on its circle, and the energy bound on the unit circle, which holds for good.
    pub(crate) fn stored(&self) -> Stored {
        let circle = self.circle.get().unwrap_or_else(|| {
            let circle = self.bound.state_circle();
            self.circle.set(Some(circle));
            circle
        });
        let g = self.tuning.coefficient().get();
        let word: f64 = self
            .allpass
            .read(
                ReadPosition::from_samples(Samples::new(0)),
                InterpolationMode::Nearest,
            )
            .into();
        let state = (1.0 - g * g) * word;
        let reflect = Section::of(&self.reflect);
        let v: f64 = self.reflect_state.get().into();
        let len = self.tuning.whole().get();
        // The chain of the trip from the line to a last filter and its state.
        let trip = |last: Section, state_of_last: f64| {
            let mut chain = Chain::new();
            let line = chain.push(Stage::Line {
                line: &self.line,
                from: 0,
                len,
            });
            let allpass = chain.push(Stage::One(Section::lattice(g), state));
            let filter = chain.push(Stage::One(last, state_of_last));
            (chain, line, allpass, filter)
        };
        // The output is `(1 - d) a - v` for the reflection filter, `a` the all-pass's output.
        let through = 1.0 - reflect.d;
        let (mut chain, line, allpass, filter) = trip(reflect, v);
        chain.read(
            0,
            Read::Word {
                stage: line,
                age: len - 1,
            },
            -g * through,
        );
        chain.read(1, Read::State { stage: allpass }, through);
        chain.read(2, Read::State { stage: filter }, 1.0);
        let ever = stored::bound(&[chain], 1.0, 0.0, 1.0).most;
        let Some(circle) = circle else {
            return Stored {
                most: f64::INFINITY,
                circle: 1.0,
                ever,
            };
        };
        // `1 - H`, whose state is that of `H` with the sign turned.
        let opposite = Section {
            a: reflect.a,
            b: -reflect.b,
            d: through,
        };
        let storage = |last, v| stored::measure(&[trip(last, v).0], circle.s).0;
        let (out, back) = (storage(opposite, -v), storage(reflect, v));
        Stored {
            most: <f64 as Real>::sqrt(out) + circle.out * <f64 as Real>::sqrt(back) / circle.margin,
            circle: circle.s,
            ever,
        }
    }

    /// Whether every state the next frame reads is exactly 0: the bore, the tuning all-pass and the
    /// reflection filter. No pressure then gives exactly 0 out for ever at the controls the clarinet
    /// has, and [`advance`](Self::advance) is the same as running it, bit for bit. The bore stores a
    /// word under [`negligible()`](tutti_dsp_section::negligible) as 0, so under flush-to-zero (the
    /// renderer's) a ring comes to rest; a bore that loses nothing need not. The work is a
    /// comparison a state, and nothing of a buffer is read.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.line.is_at_rest()
            && self.reflect_state == FirstOrderState::default()
            && self.allpass.is_at_rest()
    }

    /// Moves the clarinet on by `frames` frames of no pressure without running them. Call it for a
    /// stretch that is skipped while the bore [is at rest](Self::is_at_rest): the clarinet has
    /// nothing that runs free of the signal (no glide and no ramp), so there is nothing to move, and
    /// the work is none.
    pub fn advance(&mut self, frames: Samples) {
        if frames.get() > 0 {
            self.blowing = false;
        }
    }

    /// Silences the bore. The tuning, the reed and the reflection are kept.
    pub fn reset(&mut self) {
        self.blowing = false;
        self.since.forget();
        self.line.reset();
        self.allpass.reset();
        self.reflect_state = FirstOrderState::default();
    }

    /// Returns whether the bore holds only finite frames; asked at the end of a block, a `false` is
    /// answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.line.is_finite()
    }

    /// Runs the wave back from the open end: returns the wave `a` that arrives there and the wave
    /// `Pb+` that comes back to the reed.
    #[inline]
    fn arrive(&mut self) -> (F, F) {
        let a = self
            .allpass
            .tick(self.line.loop_tap(self.tap, InterpolationMode::Nearest));
        let back = -self.reflect.tick(&mut self.reflect_state, a);
        (a, back)
    }

    /// Processes one frame: `pressure` is the mouth pressure, and the return value is the pressure
    /// at the open end.
    #[inline]
    pub fn tick(&mut self, pressure: F) -> F {
        self.since.input(pressure.into());
        if !self.blowing && pressure != F::ZERO {
            self.since.excite();
        }
        let (arriving, back) = self.arrive();
        let half = pressure * F::lit(0.5);
        let h = half - back;
        self.blowing = pressure != F::ZERO;
        self.line.push(half - self.reed.reflection(h) * h);
        arriving + back
    }

    /// Runs the mouth pressures in `block` through the clarinet in place, and resets it if a NaN or
    /// an infinity reached the bore: the block that wrote it is passed on, and the next one starts
    /// from silence.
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
