use core::cell::Cell;
use core::f64::consts::TAU;

use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
use tutti_dsp_section::{FirstOrder, FirstOrderState, Svf, SvfCoefficients, SvfState, negligible};
use tutti_units::{Db, Hz, Q, ReadPosition, Real, SampleRate, Samples, Tail, Unit};

use crate::clarinet::{ReflectionPole, pole_phase_delay};
use crate::loop_bound::{largest_circle, shortest_tail};
use crate::tuning::{Interpolator, LowestPitch, linear_weight, period};

/// The damping of the lips, the reciprocal `1 / Q` of the quality factor of their resonance: from
/// 0.02 (a sharp resonance, `Q` 50) to 0.2 (a loose one, `Q` 5).
///
/// More damping raises the mouth pressure a note needs to speak and lets the lips pull the pitch
/// further (see [`Brass`], "Pitch and register").
///
/// ```
/// use tutti_dsp_waveguide::LipDamping;
///
/// assert_eq!(LipDamping::new(0.05).map(LipDamping::get), Some(0.05));
/// assert_eq!(LipDamping::new(0.0), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.02, max = 0.2, neutral = 0.05))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct LipDamping(f64);

/// A lip damping is a param in its own number: a write outside the range, or a NaN, is refused.
#[cfg(feature = "param")]
impl tutti_param::ParamValue for LipDamping {
    type Encoding = tutti_param::ByUnit;
}

/// The resonance of the lips over the note they are set for: an outward-striking valve sounds above
/// its own resonance.
const LIP_UNDER_NOTE: f64 = 0.92;

/// The controls of a [`Brass`], taken once per block: the length of the bore, the tension and the
/// damping of the lips, and the bell.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BrassControls {
    /// The bore's length, set by the slide or the valves, as the fundamental of its harmonic
    /// series: the bore's round trip is one period of it. A pitch outside the bore's lowest and
    /// `fs / 8` moves to the nearest limit, and one that is not finite and above zero is taken as
    /// the lowest.
    pub frequency: Hz,
    /// The resonance frequency of the lips, which their tension sets and which picks the harmonic
    /// of the series that sounds: [`lip_for`](Self::lip_for) gives it for a note. It is limited to
    /// the bore's lowest pitch and `fs / 8`, and one that is not finite and above zero is taken as
    /// the lowest.
    pub lip: Hz,
    /// The damping of the lips.
    pub damping: LipDamping,
    /// The pole of the bell's reflection filter, as
    /// [`ClarinetControls::reflection`](crate::ClarinetControls::reflection): the low frequencies
    /// go back down the bore and the high ones are radiated. A pole of 0 radiates nothing.
    pub reflection: ReflectionPole,
}

impl BrassControls {
    /// A B-flat trumpet's open bore (a series on 116.5 Hz) with the lips set for its fourth
    /// harmonic, 466 Hz, a lip damping of 0.05 and a bell pole of -0.5.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(116.5),
        lip: Self::lip_for(Hz::new(466.0)),
        damping: LipDamping::NEUTRAL,
        reflection: ReflectionPole::new(-0.5).unwrap(),
    };

    /// The lip resonance that sounds `note`, a harmonic of the bore's fundamental: 0.92 of it,
    /// since the lips sound above their resonance.
    ///
    /// ```
    /// use tutti_dsp_waveguide::BrassControls;
    /// use tutti_units::Hz;
    ///
    /// assert_eq!(BrassControls::lip_for(Hz::new(500.0)), Hz::new(460.0));
    /// ```
    #[must_use]
    pub const fn lip_for(note: Hz) -> Hz {
        Hz::new(note.get() * LIP_UNDER_NOTE)
    }
}

impl Default for BrassControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The gain a trip round the bore keeps in the middle of the band: what the two ends reflect.
const BORE_GAIN: f64 = 0.95;
/// The opening of the lips at rest, `y0`, in the units of the mouth pressure that moves them as far.
const REST_OPENING: f64 = 0.3;
/// The flow an opening of 1 passes under a pressure of 1, times the bore's wave impedance, `zeta`.
const EMBOUCHURE: f64 = 0.3;
/// The corner of the bore's DC blocker as a fraction of the fundamental: its period over this.
const BLOCKER_UNDER: f64 = 50.0;
/// The two pulls the bore's length is corrected for, as measured on this model.
///
/// The valve's phase at the note is the same for every harmonic `n` of the lips set for it, and the
/// bore holds `n` periods of the note, so the lips pull the pitch sharp by
/// `PULL d^2 / (n + PULL_ORDER + PULL_DAMPING d^2)` of itself, `d` the lip damping.
const PULL: f64 = 2.07;
const PULL_ORDER: f64 = 0.26;
const PULL_DAMPING: f64 = 1.96;
/// A note that is not a sine locks to the bore's resonances at all its partials. The bell's delay
/// falls with frequency, so the resonance at the `m`th partial is not quite at `m` times the note's,
/// and draws the note with the weight `PARTIAL_WEIGHT m^-PARTIAL_ROLL_OFF`, up to `PARTIALS`.
const PARTIAL_WEIGHT: f64 = 0.0121;
const PARTIAL_ROLL_OFF: f64 = 0.21;
const PARTIALS: u32 = 32;

/// The frames a bore of `period` frames is lengthened by so that harmonic `n`, at `w` radians a
/// frame, sounds in tune: against the pull of lips of damping `d` and of a bell of pole `a`.
fn pull(period: f64, n: f64, w: f64, a: f64, d: f64) -> f64 {
    let lips = period * PULL * d * d / (n + PULL_ORDER + PULL_DAMPING * d * d);
    let delay = pole_phase_delay(a, w);
    let dispersion: f64 = (2..=PARTIALS)
        .map(f64::from)
        .take_while(|m| m * w < core::f64::consts::PI)
        .map(|m| {
            let weight = PARTIAL_WEIGHT * <f64 as Real>::powf(m, -PARTIAL_ROLL_OFF);
            weight * (delay - pole_phase_delay(a, m * w))
        })
        .sum();
    lips + dispersion
}

/// The passive bore as the tail bound reads it: `L(u) = g u^M I(u) H(u) D(u)`, `I` the
/// interpolator `(1 - a) + a u`, `H = (1 - r) / (1 - r u)` the bell's filter, `r = -pole`, and
/// `D = ((1 + c) / 2) (1 - u) / (1 - c u)` the DC blocker.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ClosedBore {
    whole: usize,
    weight: f64,
    reflect: f64,
    block: f64,
}

impl ClosedBore {
    /// The tail to `floor`, a ratio of the largest mouth pressure.
    ///
    /// The junction at the lips sends `p+ = p- + theta (pm - 2 p-)` into the bore, `theta` in
    /// `[0, 1]` (the Bernoulli flow never passes more than the pressure across the lips drives), so
    /// `p+ = rho p- + theta pm` with `|rho| <= 1`, whatever the lips do. Weighted by `s^n`, `s > 1`,
    /// a gain that changes from frame to frame is still at most 1, and the loop's gain is the
    /// supremum `q` of `|L|` on `|u| = s`. Where `q < 1` (small gain) the weighted `p+` is at most
    /// `pm / ((1 - q) sqrt(1 - s^-2))` in the sum of squares up to any frame, since the mouth
    /// pressure stops at the frame the tail counts from. The output is `(1 - H) u^M I` of `p+`, so
    /// `k` frames on it is at most `M s^-k pm / ((1 - q) sqrt(1 - s^-2))`, `M` the supremum of
    /// that filter.
    fn tail(&self, floor: Db) -> Tail {
        let level = floor.to_amplitude().get();
        if level <= 0.0 {
            return Tail::Unbounded;
        }
        let (r, c) = (self.reflect, self.block);
        if r <= 0.0 {
            // Nothing is radiated.
            return Tail::Finite(Samples::new(0));
        }
        let ln_floor = <f64 as Real>::ln(level);
        // The supremum of `|1 - u| / |1 - p u|` on `|u| = s`, at one end of the circle or the other.
        let highpass = |p: f64, s: f64| ((1.0 + s) / (1.0 + p * s)).max((s - 1.0) / (1.0 - p * s));
        let ln_bore = |s: f64| {
            self.whole as f64 * <f64 as Real>::ln(s)
                + <f64 as Real>::ln((1.0 - self.weight) + self.weight * s)
        };
        let ln_loop = |s: f64| {
            ln_bore(s)
                + <f64 as Real>::ln(
                    BORE_GAIN * (1.0 - r) / (1.0 - r * s) * 0.5 * (1.0 + c) * highpass(c, s),
                )
        };
        let reach = largest_circle(1.0 / r.max(c), |s| ln_loop(s) < 0.0);
        shortest_tail(reach, |s| {
            let ln_q = ln_loop(s);
            if ln_q.is_nan() || ln_q >= 0.0 {
                return f64::INFINITY;
            }
            let ln_m = <f64 as Real>::ln(r * highpass(r, s)) + ln_bore(s);
            let ln_s = <f64 as Real>::ln(s);
            let ln_gap = <f64 as Real>::ln(-<f64 as Real>::exp_m1(-2.0 * ln_s));
            let ln_rest = <f64 as Real>::ln(-<f64 as Real>::exp_m1(ln_q));
            (ln_m - ln_floor - ln_rest - 0.5 * ln_gap) / ln_s
        })
    }
}

/// A brass instrument over the float `F`: a lip-reed valve on a bore, as a digital waveguide.
///
/// The lips are a mass on a spring with damping, pushed open by the mouth pressure and shut by the
/// pressure in the mouthpiece: an outward-striking pressure-controlled valve (Fletcher,
/// "Autonomous vibration of simple pressure-controlled valves in gas flows", 1993; Adachi and
/// Sato, "Trumpet sound simulation using a two-dimensional lip vibration model", 1996, whose lips
/// this takes in one dimension). The flow through the opening follows Bernoulli's law, and meets the
/// two traveling waves of the bore at the mouthpiece:
///
/// ```text
/// y'' + w d y' + w^2 (y - y0) = w^2 (pm - p)          the lips
/// u = zeta y sign(pm - p) sqrt(|pm - p|),  y >= 0     the flow, times the wave impedance
/// p = p+ + p-,  u = p+ - p-                           the bore at the mouthpiece
/// ```
///
/// with `y` the opening, `y0` 0.3 at rest, `w` the lip resonance, `d` the damping, `zeta` 0.3, `pm`
/// the mouth pressure and `p` the mouthpiece's. The flow is solved in closed form each frame, from
/// the opening the lips had the frame before; the lips are a `tutti_dsp_section` state-variable
/// low-pass. The bore is one delay loop: whole frames of delay, a linear interpolator for the
/// fraction, the bell's low-pass reflection `(1 + a) / (1 + a z^-1)`, a DC blocker at a fiftieth of
/// the fundamental (an open bell holds no steady pressure) and a gain of 0.95. The loop does not
/// invert and its length is one period of [`frequency`](BrassControls::frequency), so its
/// resonances are the whole harmonic series a brass instrument's bell and mouthpiece make of its
/// bore. The output is what the bell radiates: the wave arriving at it less the part it reflects,
/// the highpass `1 - H`. A bore driven by a lip filter is the structure of the STK `Brass` class,
/// after Cook (<https://ccrma.stanford.edu/software/stk/classstk_1_1Brass.html>); the valve, the
/// flow, the constants and the tuning are this crate's.
///
/// The model's bore is linear. A real brass instrument also steepens its waves along the bore at high
/// pressure, which this leaves out; its brightening with pressure is the valve's alone.
///
/// # Pitch and register
///
/// The lips' tension picks the harmonic and the bore's length the pitch: harmonic `n` of a bore at
/// `f0` sounds `n f0`. The lips and the bell each pull a bore of exactly that length sharp, by an
/// amount that depends on the harmonic, the damping and the bell, so the bore is made longer to
/// match, for the harmonic nearest the lips' note (`lip / (0.92 f0)`). Lips moved from one harmonic
/// towards the next move the bore's length with them by a few cents where that nearest one changes.
///
/// With the lips set by [`lip_for`](BrassControls::lip_for) for harmonics 1 to 8 of a bore from 55
/// to 466 Hz, up to 2 kHz, with the default damping and a bell pole from -0.8 to 0, the note is
/// within 3.5 cents of the harmonic at mouth pressures from 0.2 to 4, at 44.1, 48 and 96 kHz. The
/// pressure itself moves it under 3.5 cents. A bell darker than -0.8 is outside that bound. A looser
/// lip pulls further than the bore makes up: within 9 cents at a damping of 0.1 and 45 at 0.2,
/// where the fundamental of a 55 Hz bore under a loud blow is over 30 sharp.
///
/// The note is there half a second after the pressure starts for a bore from 116.5 Hz up, and two
/// seconds after for a lower one.
///
/// Lips set by `lip_for` for a bore up to 233 Hz sound harmonics up to the twelfth. Higher up the neighbours are so close
/// that they may sound the one below, as the fourteenth of a 116.5 Hz bore does. Lips set off the
/// note by a little lip it sharp or flat; far off it they lock to another harmonic.
///
/// A note needs a mouth pressure to speak: at the default damping the instrument is silent at 0.04
/// and speaks at 0.12, and at a damping of 0.2 it is silent at 0.08 and speaks at 0.2. Under more
/// pressure the lips swing further and the upper partials rise against the lower ones, as brass
/// spectra do (Risset and Mathews, "Analysis of musical-instrument tones", 1969): for harmonics 1
/// to 4 of a 116.5 Hz bore the spectral centroid of the output at a pressure of 4 is at least 1.4
/// times that at 0.2.
///
/// While it is blown the instrument has no tail: what it gives depends on the pressure to come.
/// Once the pressure is 0 the lips pass no energy in, and [`tail`](Self::tail) says how long it
/// rings.
///
/// A NaN or an infinity in the pressure enters the bore and is carried round it until
/// [`process`](Self::process) resets it after the block that wrote it; a caller of
/// [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block. Only
/// [`new`](Self::new) allocates.
///
/// # Examples
///
/// The fourth harmonic of a B-flat bore, blown at a steady pressure:
///
/// ```
/// use tutti_dsp_waveguide::{Brass, BrassControls, LowestPitch};
/// use tutti_units::SampleRate;
///
/// let mut horn = Brass::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
/// horn.retarget(&BrassControls::DEFAULT);
/// let mut block = vec![0.5f32; 4_800];
/// horn.process(&mut block);
/// assert!(block.iter().all(|y| y.is_finite()) && block[4_000..].iter().any(|&y| y != 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct Brass<F: Real> {
    rate: SampleRate,
    lowest: LowestPitch,
    bore: DelayLine<F>,
    interpolator: Interpolator<F>,
    reflect: FirstOrder<F>,
    reflect_state: FirstOrderState<F>,
    /// The DC blocker's pole and gain, its last input and its last output.
    pole: F,
    gain: F,
    last: F,
    blocked: F,
    lips: SvfCoefficients<F>,
    lip_state: SvfState<F>,
    /// The lips' displacement from rest at the last frame.
    lift: F,
    tap: ReadPosition,
    bound: ClosedBore,
    /// Whether the mouth pressure of the last frame was not 0.
    blowing: bool,
    /// The floor and the answer of the last [`tail`](Self::tail), for the bore as it is.
    tail: Cell<Option<(Db, Tail)>>,
}

impl<F: Real> Brass<F> {
    /// Creates a silent instrument at [`BrassControls::DEFAULT`] whose bore goes down to `lowest`
    /// at `rate`. Allocates the bore, a line of the loop of the lowest pitch, so call it when
    /// setting up and not from a real-time audio callback.
    #[must_use]
    pub fn new(lowest: LowestPitch, rate: SampleRate) -> Self {
        let longest = lowest.longest_period(rate).get();
        // `longest` is at most `MAX_CAPACITY`, so the cast cannot wrap; a period is at least 8.
        // The blocker's lead and the pull the line makes up are each under a twentieth of a period, so
        // a tenth more holds the line.
        let capacity = <f64 as Real>::ceil(longest.max(8.0) * 1.1) as usize + 2;
        let mut brass = Self {
            rate,
            lowest,
            bore: DelayLine::new(Samples::new(capacity)),
            interpolator: Interpolator::SILENT,
            reflect: FirstOrder::IDENTITY,
            reflect_state: FirstOrderState::default(),
            pole: F::ZERO,
            gain: F::ZERO,
            last: F::ZERO,
            blocked: F::ZERO,
            lips: SvfCoefficients::IDENTITY,
            lip_state: SvfState::default(),
            lift: F::ZERO,
            tap: ReadPosition::from_samples(Samples::new(1)),
            bound: ClosedBore {
                whole: 1,
                weight: 0.0,
                reflect: 0.0,
                block: 0.0,
            },
            blowing: false,
            tail: Cell::new(None),
        };
        brass.retarget(&BrassControls::DEFAULT);
        brass
    }

    /// Takes `controls` at once; the bore's contents and the lips' motion are kept, so a slide that
    /// moves the pitch by more than a fraction of a semitone at once is not click-free.
    pub fn retarget(&mut self, controls: &BrassControls) {
        let a = controls.reflection.get();
        let period = period(controls.frequency, self.lowest, self.rate, 2);
        let w = TAU / period;
        let pole = <f64 as Real>::exp(-w / BLOCKER_UNDER);
        let nyquist_eighth = self.rate.get() / 8.0;
        let lip = controls.lip.get();
        let lowest = self.rate.get() / self.lowest.longest_period(self.rate).get();
        let lip = if lip.is_finite() && lip > 0.0 {
            lip.clamp(lowest.min(nyquist_eighth), nyquist_eighth)
        } else {
            lowest
        };
        // The harmonic these lips are set for, and its radians a frame: every delay of the loop is
        // taken there, where the note is.
        let n = <f64 as Real>::round(lip * period / (LIP_UNDER_NOTE * self.rate.get())).max(1.0);
        let wn = w * n;
        // The phase by which the blocker leads at the note, which the line makes up.
        let lead = <f64 as Real>::atan2(<f64 as Real>::sin(wn), 1.0 - <f64 as Real>::cos(wn))
            - <f64 as Real>::atan2(
                pole * <f64 as Real>::sin(wn),
                1.0 - pole * <f64 as Real>::cos(wn),
            );
        // The bell's delay is under a quarter of the note's period, so at least 4 frames are left.
        let rest = period - pole_phase_delay(a, wn)
            + lead / wn
            + pull(period, n, wn, a, controls.damping.get());
        let whole = <f64 as Real>::floor(rest);
        let weight = linear_weight(rest - whole, wn);
        let whole = whole as usize;
        self.tap = ReadPosition::from_samples(Samples::new(whole));
        self.interpolator.weight = F::from_design(weight);
        self.reflect = FirstOrder {
            b0: F::from_design(1.0 + a),
            b1: F::ZERO,
            a1: F::from_design(a),
        };
        self.pole = F::from_design(pole);
        self.gain = F::from_design(0.5 * (1.0 + pole));
        let q = Q::clamped(1.0 / controls.damping.get());
        self.lips = Svf::lowpass_clamped(Hz::new(lip), q, self.rate).into();
        self.bound = ClosedBore {
            whole,
            weight,
            reflect: -a,
            block: pole,
        };
        self.tail.set(None);
    }

    /// Returns [`Tail::Unknown`] while the instrument is blown (the last frame's mouth pressure was
    /// not 0), and otherwise how long the bore rings, until nothing it can still output is above
    /// `floor` of the largest mouth pressure it took, for the controls last taken. The result may
    /// be longer than the true ring-out but never shorter.
    ///
    /// The frames count from the first of no pressure. The bound takes the lips as giving back
    /// everything that reaches them and the bell's whole band as radiated. Open lips absorb, and
    /// the bell radiates little of what is slowest to die, so after a steady blow at a pressure of
    /// 1 it is 7 to 35 times the ring that is left above -60 or -120 dB
    /// ([`is_at_rest`](Self::is_at_rest) tells when the bore has in fact rung out). A bore whose
    /// lips stay shut rings past a third of it. A tail asked again of the same bore and floor is
    /// kept, not worked out.
    ///
    /// # Examples
    ///
    /// ```
    /// use tutti_dsp_waveguide::{Brass, LowestPitch};
    /// use tutti_units::{Db, SampleRate, Tail};
    ///
    /// let mut horn = Brass::<f32>::new(LowestPitch::DEFAULT, SampleRate::HZ_48000);
    /// horn.tick(0.5);
    /// assert_eq!(horn.tail(Db::new(-60.0)), Tail::Unknown);
    /// horn.tick(0.0);
    /// assert!(matches!(horn.tail(Db::new(-60.0)), Tail::Finite(_)));
    /// ```
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.blowing {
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

    /// Whether every state the next frame reads is exactly 0: the bore, the interpolator, the bell
    /// filter, the DC blocker and the lips' motion. No pressure then gives exactly 0 out for ever at
    /// the controls the instrument has, and [`advance`](Self::advance) is the same as running it,
    /// bit for bit. Under flush-to-zero (the renderer's) a ring comes to rest.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.bore.is_at_rest()
            && self.interpolator.is_at_rest()
            && self.reflect_state == FirstOrderState::default()
            && self.last == F::ZERO
            && self.blocked == F::ZERO
            && self.lip_state == SvfState::default()
            && self.lift == F::ZERO
    }

    /// Moves the instrument on by `frames` frames of no pressure without running them. Call it for
    /// a stretch that is skipped while the instrument [is at rest](Self::is_at_rest): there is then
    /// nothing to move, and the work is none.
    pub fn advance(&mut self, frames: Samples) {
        if frames.get() > 0 {
            self.blowing = false;
        }
    }

    /// Silences the bore and stills the lips. The controls are kept.
    pub fn reset(&mut self) {
        self.blowing = false;
        self.bore.reset();
        self.interpolator.reset();
        self.reflect_state = FirstOrderState::default();
        self.last = F::ZERO;
        self.blocked = F::ZERO;
        self.lip_state = SvfState::default();
        self.lift = F::ZERO;
    }

    /// Returns whether the bore and the lips hold only finite values; asked at the end of a block,
    /// a `false` is answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.bore.is_finite() && self.blocked.is_finite() && self.lift.is_finite()
    }

    /// Processes one frame: `pressure` is the mouth pressure, and the return value is the pressure
    /// radiated from the bell.
    #[inline]
    pub fn tick(&mut self, pressure: F) -> F {
        let arriving = self
            .interpolator
            .tick(self.bore.loop_tap(self.tap, InterpolationMode::Nearest));
        let reflected = self.reflect.tick(&mut self.reflect_state, arriving);
        let blocked = self.gain * (reflected - self.last) + self.pole * self.blocked;
        self.last = reflected;
        // Under the level with no input the ring of the blocker has ended.
        self.blocked = if blocked.abs() < negligible::<F>() {
            F::ZERO
        } else {
            blocked
        };
        let back = F::from_design(BORE_GAIN) * self.blocked;
        self.blowing = pressure != F::ZERO;
        // The pressure across the lips with no flow, and the flow `x` it drives through the
        // opening: the root of `x = k sign(d - x) sqrt(|d - x|)`, never more than `d`.
        let drive = pressure - back - back;
        let opening = F::from_design(REST_OPENING) + self.lift;
        let k = F::from_design(EMBOUCHURE) * opening.max(F::ZERO);
        let root = (k * k + F::lit(4.0) * drive.abs()).sqrt();
        let flow = F::lit(0.5) * k * (root - k);
        let flow = if drive < F::ZERO { -flow } else { flow };
        self.bore.push(back + flow);
        self.lift = self.lips.tick(&mut self.lip_state, drive - flow);
        arriving - reflected
    }

    /// Runs the mouth pressures in `block` through the instrument in place, and resets it if a NaN
    /// or an infinity reached the bore: the block that wrote it is passed on, and the next one
    /// starts from silence.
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
