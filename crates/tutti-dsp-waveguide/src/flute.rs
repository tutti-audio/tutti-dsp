use crate::since::Since;
use core::cell::Cell;
use core::f64::consts::TAU;

use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
use tutti_dsp_noise::{Noise, NoiseColour};
use tutti_dsp_section::{FirstOrder, FirstOrderState};
use tutti_units::{
    Amplitude, Db, Hz, Normalized, ReadPosition, Real, SampleRate, SampleSpan, Samples, Tail, Unit,
};

use crate::clarinet::{ReflectionPole, pole_phase_delay};
use crate::loop_bound::{largest_circle, shortest_tail};
use crate::stored::{self, Chain, Read, Section, Stage, Stored};
use crate::tuning::{Interpolator, LowestPitch, linear_weight, period};

/// The delay of the air jet as a fraction of the period of the pitch: from 0.05 to 1.
///
/// The jet takes time to cross the mouth hole, and that time against the period chooses the
/// register. At 0.5, half a period, the jet feeds the fundamental in phase; at 0.25 it feeds the
/// octave in phase and the flute overblows to it.
///
/// ```
/// use tutti_dsp_waveguide::JetRatio;
///
/// assert_eq!(JetRatio::new(0.5).map(JetRatio::get), Some(0.5));
/// assert_eq!(JetRatio::new(0.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.05, max = 1.0, neutral = 0.5))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct JetRatio(f64);

/// A jet ratio is a param in its own number: a write outside the range, or a NaN, is refused.
#[cfg(feature = "param")]
impl tutti_param::ParamValue for JetRatio {
    type Encoding = tutti_param::ByUnit;
}

/// The controls of a [`Flute`], taken once per block: the pitch, the jet, the bore's loss and the
/// noise of the breath.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FluteControls {
    /// The pitch: the bore's round trip is one period. A pitch outside the bore's lowest and
    /// `fs / 8` moves to the nearest limit, and one that is not finite and above zero is taken as
    /// the lowest.
    pub frequency: Hz,
    /// The jet's delay, a fraction of the period.
    pub jet: JetRatio,
    /// The pole of the bore's reflection filter, as [`ClarinetControls::reflection`](crate::ClarinetControls::reflection). A pole of 0
    /// radiates nothing: the output is what the reflection does not send back.
    pub reflection: ReflectionPole,
    /// The turbulence of the breath: seeded white noise in `[-1, 1)`, this fraction of the mouth
    /// pressure, added to it.
    pub noise: Normalized,
}

impl FluteControls {
    /// A flute at 440 Hz with the jet at half a period, a reflection pole of -0.5 and no noise.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(440.0),
        jet: JetRatio::NEUTRAL,
        reflection: ReflectionPole::new(-0.5).unwrap(),
        noise: Normalized::new(0.0).unwrap(),
    };
}

impl Default for FluteControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The gain a trip round the bore keeps at DC, `c`: what the two open ends reflect.
const BORE_GAIN: f64 = 0.95;
/// The most the jet sends into the bore for a mouth pressure of 1, `beta`.
const JET_GAIN: f64 = 0.2;
/// How far the wave coming back up the bore deflects the jet, `k`.
const SENSITIVITY: f64 = 4.0;
/// The jet's offset from the edge it blows against, `delta`: an offset of 0 leaves a flute with no
/// noise silent for ever, since nothing then moves the bore.
const OFFSET: f64 = 0.2;
/// The seed of the breath's noise.
const SEED: u64 = 1;

/// The passive bore as the tail bound reads it: `L(u) = c u^M I(u) H(u)`, `I` the interpolator
/// `(1 - a) + a u` and `H = (1 - r) / (1 - r u)` the reflection filter, `r = -pole`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct OpenBore {
    whole: usize,
    weight: f64,
    reflect: f64,
    /// The turbulence's fraction of the pressure.
    noise: f64,
}

impl OpenBore {
    /// The tail to `floor`, a ratio of the largest mouth pressure, by the lemma of `loop_bound`.
    ///
    /// The jet puts at most `beta (1 + noise)` of that pressure into the bore a frame, and nothing
    /// once the pressure is 0, so the bore is linear and the response from the jet's output to the
    /// flute's is `u^M I (1 - H) / (1 - L)`, with `1 - H = r (1 - u) / (1 - r u)`. The supremum of
    /// `(1 - H) / (1 - L)` on the circle is taken as one ([`through`](Self::through)): the slowest
    /// part of the ring is near DC, which the highpass `1 - H` all but removes.
    fn tail(&self, floor: Db) -> Tail {
        let level = floor.to_amplitude().get();
        if level <= 0.0 {
            return Tail::Unbounded;
        }
        let r = self.reflect;
        if r <= 0.0 {
            // Nothing is radiated.
            return Tail::Finite(Samples::new(0));
        }
        let ln_floor = <f64 as Real>::ln(level);
        let ln_bore = |s: f64| {
            self.whole as f64 * <f64 as Real>::ln(s)
                + <f64 as Real>::ln((1.0 - self.weight) + self.weight * s)
        };
        let ln_loop = |s: f64| {
            <f64 as Real>::ln(BORE_GAIN) + ln_bore(s) + <f64 as Real>::ln((1.0 - r) / (1.0 - r * s))
        };
        let reach = largest_circle(1.0 / r, |s| ln_loop(s) < 0.0);
        shortest_tail(reach, |s| {
            let ln_q = ln_loop(s);
            if ln_q.is_nan() || ln_q >= 0.0 {
                return f64::INFINITY;
            }
            let gain = BORE_GAIN * <f64 as Real>::exp(ln_bore(s));
            let ln_m = <f64 as Real>::ln(JET_GAIN * (1.0 + self.noise) * self.through(s, gain))
                + ln_bore(s);
            let ln_s = <f64 as Real>::ln(s);
            let ln_gap = <f64 as Real>::ln(-<f64 as Real>::exp_m1(-2.0 * ln_s));
            (ln_m - ln_floor - 0.5 * ln_gap) / ln_s - 1.0
        })
    }
}

impl OpenBore {
    /// The most `r |1 - u| / (|1 - r u| - gain (1 - r))` is on `|u| = s`, a bound on
    /// `|1 - H| / (1 - |L|)` there: `gain` is `c s^M I(s)`, at least `c |u^M I(u)|`, and `|L|` is
    /// at most `gain (1 - r) / |1 - r u|`.
    ///
    /// With `d = |1 - r u|`, which falls as the cosine `x` of the angle rises, the derivative in `x`
    /// has the sign of `gain d - (1 - r s^2)`: the one greatest value is where
    /// `d = (1 - r s^2) / gain`, or the end of the range of `d` nearest it.
    fn through(&self, s: f64, gain: f64) -> f64 {
        let r = self.reflect;
        let d = ((1.0 - r * s * s) / gain).clamp(1.0 - r * s, 1.0 + r * s);
        let x = (1.0 + r * r * s * s - d * d) / (2.0 * r * s);
        let zero = (1.0 - 2.0 * s * x + s * s).max(0.0);
        r * <f64 as Real>::sqrt(zero) / (d - gain * (1.0 - r))
    }
}

/// A flute over the float `F`: an open bore driven by an air jet, the jet-drive waveguide.
///
/// The bore is one delay loop of one period: whole frames of delay, a linear interpolator for the
/// fraction and the reflection filter `(1 + a) / (1 + a z^-1)` of its ends, times a gain of 0.95.
/// Both ends are open, so the loop does not invert and every harmonic resonates. At the mouth the
/// wave `r` that comes back deflects the jet; the jet takes its delay `tau` to reach the edge, where
/// it splits, in the bore or out of it, by a sigmoid of its deflection:
///
/// ```text
/// d(n) = offset - 4 r(n)
/// w(n) = 0.2 p(n) (1 + noise(n)) tanh(d(n - tau)) + r(n)
/// ```
///
/// with `p` the mouth pressure, `w` the wave sent into the bore and `offset` the jet's 0.2 from the
/// edge. The output is the wave arriving at the far end less what reflects there, the highpass
/// `1 - H`, as for the [`Clarinet`](crate::Clarinet). The delay lines of a flute, jet and bore, are
/// the structure of the STK `Flute` class, which credits Karjalainen, Smith and Waryznyk, and Cook,
/// for it (<https://ccrma.stanford.edu/software/stk/classstk_1_1Flute.html>); the `tanh`, the
/// constants and the tuning are this crate's. PASP ("Flutes, Recorders, and Pipe Organs") gives no
/// model of its own, only references.
///
/// # Pitch and register
///
/// The bore is `fs / f0` frames at the fundamental, the phase delay of the filter counted. The jet
/// is a second path round the loop, and at a ratio of 0.5 it is in step with the bore: at 48 kHz,
/// with the default reflection, a note that sounds is within 2 cents of the tuned one from 55 Hz to
/// 4186 Hz at pressures from 0.3 to 1, and within 3 cents at 1.5 (2.4 near 4 kHz). At 0.25 the jet
/// is in step with the octave and the flute overblows to it, within 2 cents from 220 to 1760 Hz of
/// octave. Any other ratio pulls the pitch, as a player's lip does: at a pressure of 0.7 and a
/// ratio of 0.45 it is 6 to 23 cents sharp, at 0.4 it is 12 to 47, over 55 Hz to 4186 Hz.
///
/// At the ratio 0.5 the loop is weak at the even harmonics, so the tone is mostly odd ones.
///
/// The bore's loss grows with the pitch and the jet's gain with the pressure: at a pressure of 0.3
/// the notes above about 3 kHz (at 48 kHz) do not sound, and at 0.5 and over they sound to 4186 Hz.
///
/// While it is blown the flute has no tail: what it gives depends on the pressure to come. Once the
/// pressure is 0 the jet is gone and the bore is linear, and [`tail`](Self::tail) says how long it
/// rings.
///
/// A NaN or an infinity in the pressure enters the bore and is carried round it until
/// [`process`](Self::process) resets it after the block that wrote it; a caller of
/// [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block. Only
/// [`new`](Self::new) allocates.
///
/// # Examples
///
/// A flute at 440 Hz blown at a steady pressure:
///
/// ```
/// use tutti_dsp_waveguide::{Flute, FluteControls, LowestPitch};
/// use tutti_units::SampleRate;
///
/// let mut flute = Flute::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
/// flute.retarget(&FluteControls::DEFAULT);
/// let mut block = vec![0.7f32; 4_800];
/// flute.process(&mut block);
/// assert!(block.iter().all(|y| y.is_finite()) && block[4_000..].iter().any(|&y| y != 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct Flute<F: Real> {
    rate: SampleRate,
    lowest: LowestPitch,
    /// The bore and the jet's deflection, less its offset.
    bore: DelayLine<F>,
    jet: DelayLine<F>,
    interpolator: Interpolator<F>,
    reflect: FirstOrder<F>,
    reflect_state: FirstOrderState<F>,
    breath: Noise<F>,
    noise: F,
    tap: ReadPosition,
    jet_tap: ReadPosition,
    bound: OpenBore,
    /// Whether the mouth pressure of the last frame was not 0.
    blowing: bool,
    /// The floor and the answer of the last [`tail`](Self::tail), for the bore as it is.
    tail: Cell<Option<(Db, Tail)>>,
    since: Since,
    /// The circle of the stored-energy figure.
    circle: Cell<Option<f64>>,
}

impl<F: Real> Flute<F> {
    /// Creates a silent flute at [`FluteControls::DEFAULT`] whose pitch goes down to `lowest` at
    /// `rate`. Allocates the bore and the jet, each a line of the loop of the lowest pitch, so call
    /// it when setting up and not from a real-time audio callback.
    #[must_use]
    pub fn new(lowest: LowestPitch, rate: SampleRate) -> Self {
        let longest = lowest.longest_period(rate).get();
        // `longest` is at most `MAX_CAPACITY`, so the cast cannot wrap; a period is at least 8.
        let capacity = <f64 as Real>::ceil(longest.max(8.0)) as usize + 2;
        let mut flute = Self {
            rate,
            lowest,
            bore: DelayLine::new(Samples::new(capacity)),
            jet: DelayLine::new(Samples::new(capacity)),
            interpolator: Interpolator::SILENT,
            reflect: FirstOrder::IDENTITY,
            reflect_state: FirstOrderState::default(),
            breath: Noise::new(NoiseColour::White, SEED),
            noise: F::ZERO,
            tap: ReadPosition::from_samples(Samples::new(1)),
            jet_tap: ReadPosition::from_samples(Samples::new(1)),
            bound: OpenBore {
                whole: 1,
                weight: 0.0,
                reflect: 0.0,
                noise: 0.0,
            },
            blowing: false,
            tail: Cell::new(None),
            since: Since::default(),
            circle: Cell::new(None),
        };
        flute.retarget(&FluteControls::DEFAULT);
        flute
    }

    /// Takes `controls` at once; the bore's and the jet's contents are kept, so a retune that moves
    /// the pitch by more than a fraction of a semitone is not click-free.
    pub fn retarget(&mut self, controls: &FluteControls) {
        let a = controls.reflection.get();
        let period = period(controls.frequency, self.lowest, self.rate, 2);
        let w = TAU / period;
        // The filter's delay is under a quarter of the period, so at least 4 frames are left.
        let rest = period - pole_phase_delay(a, w);
        let whole = <f64 as Real>::floor(rest);
        let weight = linear_weight(rest - whole, w);
        let whole = whole as usize;
        self.tap = ReadPosition::from_samples(Samples::new(whole));
        self.jet_tap = ReadPosition::from_span(SampleSpan::clamped(controls.jet.get() * period));
        self.interpolator.weight = F::from_design(weight);
        self.reflect = FirstOrder {
            b0: F::from_design(1.0 + a),
            b1: F::ZERO,
            a1: F::from_design(a),
        };
        self.noise = F::from_design(controls.noise.get());
        let bound = OpenBore {
            whole,
            weight,
            reflect: -a,
            noise: controls.noise.get(),
        };
        let at_rest = self.is_at_rest();
        self.since.design(at_rest, bound != self.bound);
        self.bound = bound;
        self.tail.set(None);
        self.circle.set(None);
    }

    /// Returns [`Tail::Unknown`] while the flute is blown (the last frame's mouth pressure was not
    /// 0), and otherwise how long the bore rings, until nothing it can still output is above `floor`
    /// of the largest mouth pressure it took, for the controls last taken. The result may be longer
    /// than the true ring-out but never shorter.
    ///
    /// The frames count from the first of no pressure. At -120 dB the figure is 2 to 4 times the ring
    /// a blow leaves. At -60 dB it is up to some 10 times, and far more for a dark reflection pole
    /// near -1, since the highpass at the far end radiates little of what is slowest to die:
    /// [`is_at_rest`](Self::is_at_rest) tells when the bore has in fact rung out. A tail asked again of the same bore and
    /// floor is kept, not worked out.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_waveguide::{Flute, LowestPitch};
    /// use tutti_units::{Db, SampleRate, Tail};
    ///
    /// let mut flute = Flute::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    /// flute.tick(0.8);
    /// assert_eq!(flute.tail(Db::new(-60.0)), Tail::Unknown);
    /// flute.tick(0.0);
    /// assert!(matches!(flute.tail(Db::new(-60.0)), Tail::Finite(_)));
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

    /// Returns how long the sound the flute holds now rings while it is not blown, until nothing it
    /// can still output is above `level`, an absolute linear amplitude of the output (1.0 is
    /// the output value 1, whatever was put in). [`tail`](Self::tail)
    /// is the longest ring after any blow; this is the one of the bore as it is, [`Tail::None`]
    /// once it can no longer reach `level`. Never shorter than the true ring-out.
    /// [`Tail::Unknown`] while blown.
    ///
    /// With no breath the jet is off and the loop is linear. The figure takes the frames in the
    /// bore, the interpolator and the reflection filter, with the weighted energy of the `stored`
    /// module's proof; the jet's line is written and not read. It reads every stored frame once, a
    /// period, so ask it once a block.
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

    /// What the loop holds, for [`tail_now`](Self::tail_now).
    pub(crate) fn stored(&self) -> Stored {
        let mut chain = Chain::new();
        let whole = self.bound.whole;
        let bore = chain.push(Stage::Line {
            line: &self.bore,
            from: 0,
            len: whole,
        });
        let interpolator = self.interpolator.stages(&mut chain);
        let reflect = chain.push(Stage::One(
            Section::of(&self.reflect),
            self.reflect_state.get().into(),
        ));
        chain.push(Stage::Gain(BORE_GAIN));
        // The output is `(1 - d) x - v` for the reflection filter, `x` the interpolated wave.
        let through = 1.0 - Into::<f64>::into(self.reflect.b0);
        let a: f64 = self.interpolator.weight.into();
        chain.read(
            0,
            Read::Word {
                stage: bore,
                age: whole - 1,
            },
            through * (1.0 - a),
        );
        chain.read(
            1,
            Read::State {
                stage: interpolator,
            },
            through,
        );
        chain.read(2, Read::State { stage: reflect }, 1.0);
        let chains = [chain];
        let s = self.circle.get().unwrap_or_else(|| {
            let s = stored::circle(&chains, 0.0);
            self.circle.set(Some(s));
            s
        });
        stored::bound(&chains, s, 0.0, 1.0)
    }

    /// Whether every state the next frame reads is exactly 0: the bore, the jet, the interpolator
    /// and the reflection filter. No pressure then gives exactly 0 out for ever at the controls the
    /// flute has, and [`advance`](Self::advance) is the same as running it, bit for bit (no noise
    /// is drawn while the pressure is 0). The lines store a word under
    /// [`negligible()`](tutti_dsp_section::negligible) as 0, so under flush-to-zero (the renderer's)
    /// a ring comes to rest.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.bore.is_at_rest()
            && self.jet.is_at_rest()
            && self.interpolator.is_at_rest()
            && self.reflect_state == FirstOrderState::default()
    }

    /// Moves the flute on by `frames` frames of no pressure without running them. Call it for a
    /// stretch that is skipped while the flute [is at rest](Self::is_at_rest): there is then
    /// nothing to move, and the work is none.
    pub fn advance(&mut self, frames: Samples) {
        if frames.get() > 0 {
            self.blowing = false;
        }
    }

    /// Silences the bore and the jet. The controls are kept, and so is the breath's place in its
    /// noise ([`restart`](Self::restart) goes back to its start). Frames of no pressure draw no
    /// noise, so a flute reset while [at rest](Self::is_at_rest) gives, bit for bit, what it would
    /// have given without the reset.
    pub fn reset(&mut self) {
        self.blowing = false;
        self.since.forget();
        self.bore.reset();
        self.jet.reset();
        self.interpolator.reset();
        self.reflect_state = FirstOrderState::default();
    }

    /// Starts the breath's noise again from its first sample. The bore and the jet keep their
    /// contents: [`reset`](Self::reset) silences them, and a flute that has had both gives what a
    /// new one at these controls gives.
    pub fn restart(&mut self) {
        self.breath.restart();
    }

    /// Returns whether the bore and the jet hold only finite frames; asked at the end of a block, a
    /// `false` is answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.bore.is_finite() && self.jet.is_finite()
    }

    /// Processes one frame: `pressure` is the mouth pressure, and the return value is the pressure
    /// radiated from the far end.
    #[inline]
    pub fn tick(&mut self, pressure: F) -> F {
        self.since.input(pressure.into());
        if !self.blowing && pressure != F::ZERO {
            self.since.excite();
        }
        let arriving = self
            .interpolator
            .tick(self.bore.loop_tap(self.tap, InterpolationMode::Nearest));
        let reflected = self.reflect.tick(&mut self.reflect_state, arriving);
        let back = F::from_design(BORE_GAIN) * reflected;
        self.jet.push(-(F::from_design(SENSITIVITY) * back));
        self.blowing = pressure != F::ZERO;
        let sent = if self.blowing {
            let deflection = self.jet.read(self.jet_tap, InterpolationMode::Linear);
            let breath = pressure * (F::ONE + self.noise * self.breath.tick());
            F::from_design(JET_GAIN) * breath * (deflection + F::from_design(OFFSET)).tanh() + back
        } else {
            back
        };
        self.bore.push(sent);
        arriving - reflected
    }

    /// Runs the mouth pressures in `block` through the flute in place, and resets and restarts it
    /// if a NaN or an infinity reached the bore: the block that wrote it is passed on, and the next
    /// one starts from silence with the noise of a first breath.
    pub fn process(&mut self, block: &mut [F]) {
        for p in &mut *block {
            *p = self.tick(*p);
        }
        if !self.is_finite() {
            self.reset();
            self.restart();
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod acoustic_tests;
