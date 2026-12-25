use crate::since::Since;
use core::cell::Cell;
use core::f64::consts::TAU;

use tutti_buffers::Float;
use tutti_dsp_delay_line::{DelayLine, InterpolationMode};
use tutti_dsp_fir::OversamplingFactor;
use tutti_dsp_section::{FirstOrder, FirstOrderState, Svf, SvfCoefficients, SvfState, negligible};
use tutti_units::{
    Amplitude, Db, Hz, Latency, Q, ReadPosition, Real, SampleRate, Samples, Tail, Unit,
};

use crate::clarinet::{ReflectionPole, pole_phase_delay};
use crate::decimator::Decimator;
use crate::loop_bound::{largest_circle, shortest_tail};
use crate::stored::{self, Chain, Read, Section, Stage, Stored};
use crate::tuning::{HighestPitch, Interpolator, LowestPitch, linear_weight, period};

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
    /// series: the bore's round trip is one period of it. A pitch outside the range the instrument
    /// was built for, and `fs / 8` (`fs` is the sample rate), moves to the nearest limit, and one
    /// that is not finite and above zero is taken as the lowest.
    pub frequency: Hz,
    /// The resonance frequency of the lips, which their tension sets and which picks the harmonic
    /// of the series that sounds: [`lip_for`](Self::lip_for) gives it for a note. It is limited to
    /// the range the instrument was built for and `fs / 8`, and one that is not finite and above
    /// zero is taken as the lowest.
    pub lip: Hz,
    /// The damping of the lips.
    pub damping: LipDamping,
    /// The pole of the bell's reflection filter, as
    /// [`ClarinetControls::reflection`](crate::ClarinetControls::reflection): the low frequencies
    /// go back down the bore and the high ones are radiated. A pole of 0 radiates nothing. The
    /// pole is that of the sample rate: an oversampled loop takes the one with the same corner.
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
/// frame, sounds in tune: against the pull of lips of damping `d` and of a bell of pole `a`, whose
/// part is taken `bell` times ([`bell_weight`]).
fn pull(period: f64, n: f64, w: f64, a: f64, d: f64, bell: f64) -> f64 {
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
    lips + bell * dispersion
}

/// How many times over the bell's dispersion is made up in a loop at `factor` times the sample
/// rate, as measured on this model: the bell's pole there is the one with the same corner in Hz,
/// and draws a note further than its delays alone say.
fn bell_weight(factor: Option<OversamplingFactor>) -> f64 {
    match factor {
        None => 1.0,
        Some(OversamplingFactor::X2) => 1.3,
        Some(OversamplingFactor::X4) => 1.5,
        Some(_) => 1.7,
    }
}

/// The pole at `factor` times the sample rate with the corner `pole` has at the sample rate.
fn bell_pole(pole: f64, factor: Option<OversamplingFactor>) -> f64 {
    match factor {
        None => pole,
        Some(factor) => -<f64 as Real>::powf(-pole, 1.0 / factor.get() as f64),
    }
}

/// The gain on `1 - H`, what the bell radiates, at `factor` times the sample rate, for a bell of
/// pole `pole` at the sample rate. At low frequencies `1 - H` rises as `r / (1 - r)` per radian a
/// frame, `r = -pole`, and the two loops' poles and frames differ: this makes the rise per Hz the
/// same. It is at most 1, and 1 at the sample rate.
fn radiation(pole: f64, factor: Option<OversamplingFactor>) -> f64 {
    let (r, there) = (-pole, -bell_pole(pole, factor));
    match factor {
        Some(factor) if r > 0.0 => factor.get() as f64 * r * (1.0 - there) / ((1.0 - r) * there),
        _ => 1.0,
    }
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
/// to 466 Hz, with the default damping and a bell pole from -0.8 to 0, the note is within 3.5 cents
/// of the harmonic at mouth pressures from 0.2 to 4, at 44.1, 48 and 96 kHz, at the factor
/// [`new`](Self::new) takes and at a higher one. The pressure itself moves it under 3.5 cents, and
/// under 6 in an oversampled loop with a bell pole under -0.5. A bell darker than -0.8 is outside
/// that bound, as is a bore over 466 Hz. A looser lip pulls further than the bore makes up: within
/// 9 cents at a damping of 0.1 and 45 at 0.2, where the fundamental of a 55 Hz bore under a loud
/// blow is over 30 sharp.
///
/// The note is there half a second after the pressure starts for a bore from 116.5 Hz up (0.6 s in
/// an oversampled loop), and two seconds after for a lower one.
///
/// Lips set by `lip_for` for a bore up to 233 Hz sound harmonics up to the twelfth. Higher up the
/// neighbours are so close that they may sound the one below, as the fourteenth of a 116.5 Hz bore
/// does. Lips set a little above [`lip_for`](BrassControls::lip_for)'s lip the note sharp. Set below
/// it they barely flatten it, by under 5 cents at the default damping: an outward-striking valve
/// does not sound below the bore's resonance, which the bore's correction leaves just under the
/// note. Far off the note they lock to another harmonic.
///
/// # Oversampling
///
/// In a loop at the sample rate, lips of a damping of 0.02 have a gap high on the eighth harmonic,
/// where a period is under some 26 frames: at a pressure of 0.2 the note does not speak from
/// 1.86 kHz to 2 kHz at 48 kHz (from 1.7 kHz at 44.1 kHz), though at 96 kHz it does. So
/// [`new`](Self::new) runs the loop at the smallest factor whose period at the highest pitch `h`
/// of the range (at most `fs / 8`, the highest the model plays) is at least 26.1 frames:
///
/// | `h / fs`                | `h` at 48 kHz    | Factor |
/// |-------------------------|------------------|--------|
/// | up to 1/26.1            | up to 1839 Hz    | 1      |
/// | over 1/26.1, to 2/26.1  | to 3678 Hz       | 2      |
/// | over 2/26.1, to 1/8     | to 6000 Hz       | 4      |
///
/// With it the eighth harmonic of sharp lips speaks all the way up, within 6 cents (4 for a bore up
/// to 466 Hz). The factor 8 is there to ask for, through
/// [`with_oversampling`](Self::with_oversampling).
///
/// Above a factor of 1 the whole loop runs at `N fs`. The mouth pressure of a frame is read once
/// and is the same for its `N` steps, and their `N` outputs come down to one through the
/// half-bands of [`tutti_dsp_fir::Oversampling`], which delay the output by
/// [`latency`](Self::latency) frames. The bell keeps the corner in Hz that its pole has at the
/// sample rate, and the level it radiates, so the factor does not change the tone: the first twelve
/// partials of a low note are within 1 dB of theirs at a factor of 1. With a bell pole under
/// -0.5 the eighth harmonic of the highest bores needs a pressure of 0.5 to speak at a factor of 4.
/// The cost of a frame grows faster than `N`.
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
/// use tutti_dsp_waveguide::{Brass, BrassControls, HighestPitch, LowestPitch};
/// use tutti_units::{Hz, SampleRate};
///
/// let highest = HighestPitch::new(Hz::new(1_200.0)).unwrap();
/// let mut horn = Brass::<f32>::new(LowestPitch::DEFAULT, highest, SampleRate::HZ_48000);
/// horn.retarget(&BrassControls::DEFAULT);
/// let mut block = vec![0.5f32; 4_800];
/// horn.process(&mut block);
/// assert!(block.iter().all(|y| y.is_finite()) && block[4_000..].iter().any(|&y| y != 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct Brass<F: Float> {
    /// The rate the loop runs at: the sample rate times the factor.
    rate: SampleRate,
    lowest: LowestPitch,
    /// The highest pitch: that of the range, at most an eighth of the sample rate.
    highest: Hz,
    /// The way down from the loop's rate; `None` where the loop runs at the sample rate.
    decimator: Option<Decimator<F>>,
    bore: DelayLine<F>,
    interpolator: Interpolator<F>,
    reflect: FirstOrder<F>,
    reflect_state: FirstOrderState<F>,
    /// The DC blocker's pole and gain, its last input and its last output.
    pole: F,
    gain: F,
    /// The gain on the radiated wave that gives an oversampled loop's the level the bell's has at
    /// the sample rate: see [`radiation`].
    radiate: F,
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
    since: Since,
    /// The circle of the stored-energy figure.
    circle: Cell<Option<f64>>,
}

/// The shortest period of the highest note, in frames of the loop, that [`Brass::new`] takes: just
/// over the 25.9 under which lips of a damping of 0.02 have a gap.
const SHORTEST_PERIOD: f64 = 26.1;

/// The factor [`Brass::new`] takes for a range that ends at `highest` at `rate`: the smallest
/// whose loop holds [`SHORTEST_PERIOD`] frames a period there.
fn factor_for(highest: Hz, rate: SampleRate) -> Option<OversamplingFactor> {
    let period = rate.get() / highest.get();
    if period >= SHORTEST_PERIOD {
        None
    } else if 2.0 * period >= SHORTEST_PERIOD {
        Some(OversamplingFactor::X2)
    } else {
        Some(OversamplingFactor::X4)
    }
}

/// The highest pitch of a range ending at `highest` that the model plays at `rate`: `rate / 8`.
fn playable(highest: HighestPitch, rate: SampleRate) -> Hz {
    Hz::new(highest.get().get().min(rate.get() / 8.0))
}

impl<F: Float> Brass<F> {
    /// Creates a silent instrument at [`BrassControls::DEFAULT`] whose pitch goes from `lowest` to
    /// `highest` at `rate`, oversampled as far as that range asks (see
    /// [Oversampling](#oversampling)). Allocates the bore, a line of the loop of the lowest pitch,
    /// and the half-bands, so call it when setting up and not from a real-time audio callback.
    ///
    /// # Panics
    ///
    /// When `rate` times the factor is not a finite rate.
    #[must_use]
    pub fn new(lowest: LowestPitch, highest: HighestPitch, rate: SampleRate) -> Self {
        let factor = factor_for(playable(highest, rate), rate);
        Self::with_oversampling(lowest, highest, rate, factor)
    }

    /// As [`new`](Self::new), with the loop at `factor` times `rate` whatever the range asks for
    /// (`None` is the sample rate itself). A factor under the range's own leaves a gap on its
    /// highest notes.
    ///
    /// # Panics
    ///
    /// When `rate` times `factor` is not a finite rate.
    #[must_use]
    pub fn with_oversampling(
        lowest: LowestPitch,
        highest: HighestPitch,
        rate: SampleRate,
        factor: Option<OversamplingFactor>,
    ) -> Self {
        let highest = playable(highest, rate);
        let times = factor.map_or(1, OversamplingFactor::get);
        let rate = SampleRate::new(rate.get() * times as f64)
            .expect("a sample rate times at most 8 is a sample rate");
        let longest = lowest.longest_period(rate).get();
        // `longest` is at most `MAX_CAPACITY`, so the cast cannot wrap; a period is at least 8.
        // The blocker's lead and the pull the line makes up are each under a twentieth of a period, so
        // a tenth more holds the line.
        let capacity = <f64 as Real>::ceil(longest.max(8.0) * 1.1) as usize + 2;
        let mut brass = Self {
            rate,
            lowest,
            highest,
            decimator: factor.map(Decimator::new),
            bore: DelayLine::new(Samples::new(capacity)),
            interpolator: Interpolator::SILENT,
            reflect: FirstOrder::IDENTITY,
            reflect_state: FirstOrderState::default(),
            pole: F::ZERO,
            gain: F::ZERO,
            radiate: F::ONE,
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
            since: Since::default(),
            circle: Cell::new(None),
        };
        brass.retarget(&BrassControls::DEFAULT);
        brass
    }

    /// The factor the loop runs at over the sample rate; `None` for 1.
    #[must_use]
    pub fn oversampling(&self) -> Option<OversamplingFactor> {
        self.decimator.as_ref().map(Decimator::factor)
    }

    /// How late the output is, in frames of the sample rate: the delay of the half-bands, the same
    /// at every pitch, and zero at a factor of 1.
    #[must_use]
    pub fn latency(&self) -> Latency {
        self.decimator
            .as_ref()
            .map_or(Latency::ZERO, Decimator::latency)
    }

    /// Takes `controls` at once; the bore's contents and the lips' motion are kept, so a slide that
    /// moves the pitch by more than a fraction of a semitone at once is not click-free.
    pub fn retarget(&mut self, controls: &BrassControls) {
        let factor = self.oversampling();
        let a = bell_pole(controls.reflection.get(), factor);
        let frequency = controls.frequency.get();
        let frequency = if frequency.is_finite() && frequency > self.highest.get() {
            self.highest
        } else {
            controls.frequency
        };
        let period = period(frequency, self.lowest, self.rate, 2);
        let w = TAU / period;
        let pole = <f64 as Real>::exp(-w / BLOCKER_UNDER);
        let top = self.highest.get();
        let lip = controls.lip.get();
        let lowest = self.rate.get() / self.lowest.longest_period(self.rate).get();
        let lip = if lip.is_finite() && lip > 0.0 {
            lip.clamp(lowest.min(top), top)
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
            + pull(
                period,
                n,
                wn,
                a,
                controls.damping.get(),
                bell_weight(factor),
            );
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
        self.radiate = F::from_design(radiation(controls.reflection.get(), factor));
        self.gain = F::from_design(0.5 * (1.0 + pole));
        let q = Q::clamped(1.0 / controls.damping.get());
        self.lips = Svf::lowpass_clamped(Hz::new(lip), q, self.rate).into();
        let bound = ClosedBore {
            whole,
            weight,
            reflect: -a,
            block: pole,
        };
        let at_rest = self.is_at_rest();
        self.since.design(at_rest, bound != self.bound);
        self.bound = bound;
        self.tail.set(None);
        self.circle.set(None);
    }

    /// Returns [`Tail::Unknown`] while the instrument is blown (the last frame's mouth pressure was
    /// not 0), and otherwise how long the bore rings, until nothing it can still output is above
    /// `floor` of the largest mouth pressure it took, for the controls last taken. The result may
    /// be longer than the true ring-out but never shorter.
    ///
    /// The frames count from the first of no pressure, at the sample rate. Above a factor of 1 the
    /// figure is the loop's, to a floor lower by the most the half-bands can gain, plus the
    /// [`latency`](Self::latency) again for the second half of their response. As every [`Tail`],
    /// it does not count the latency itself. The bound takes the lips as giving back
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
    /// use tutti_dsp_waveguide::{Brass, HighestPitch, LowestPitch};
    /// use tutti_units::{Db, Hz, SampleRate, Tail};
    ///
    /// let highest = HighestPitch::new(Hz::new(1_200.0)).unwrap();
    /// let mut horn = Brass::<f32>::new(LowestPitch::DEFAULT, highest, SampleRate::HZ_48000);
    /// horn.tick(0.5);
    /// assert_eq!(horn.tail(Db::new(-60.0)), Tail::Unknown);
    /// horn.tick(0.0);
    /// assert!(matches!(horn.tail(Db::new(-60.0)), Tail::Finite(_)));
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
        let floor_of_loop = self.decimator.as_ref().map_or(floor, |d| floor - d.gain());
        let tail = self.bound.tail(floor_of_loop);
        let tail = self.decimator.as_ref().map_or(tail, |d| d.tail(tail));
        self.tail.set(Some((floor, tail)));
        tail
    }

    /// Returns how long the sound the instrument holds now rings while it is not blown, until
    /// nothing it can still output is above `level`, an absolute linear amplitude of the output (1.0 is
    /// the output value 1, whatever was put in).
    /// [`tail`](Self::tail) is the longest ring after any blow; this is the one of the bore as it
    /// is, [`Tail::None`] once it can no longer reach `level`. Never shorter than the true
    /// ring-out. [`Tail::Unknown`] while blown.
    ///
    /// With no mouth pressure the lips' flow is `lambda` of the pressure across them for some
    /// `lambda` from 0 to 1, whatever the lips do, so the mouthpiece gives back `1 - 2 lambda` of
    /// the wave: a gain that changes and is never above 1. The rest of the loop is linear, and the
    /// figure takes the frames in the bore, the interpolator and the two filters, with the weighted
    /// energy of the `stored` module's proof. Above a factor of 1 it adds the frames the
    /// half-bands hold. It reads every stored frame once, a period, so ask it once a block.
    ///
    /// `level` is not the `floor` of [`tail`](Self::tail), which is in decibels under the peak of
    /// the input: their types keep the two apart.
    #[must_use]
    pub fn tail_now(&self, level: Amplitude) -> Tail {
        if self.blowing {
            return Tail::Unknown;
        }
        let level_of_loop = self
            .decimator
            .as_ref()
            .map_or(level, |d| d.level_of_loop(level));
        let tail = self.stored().tail(level_of_loop);
        self.decimator
            .as_ref()
            .map_or(tail, |d| d.drained_tail(tail, level_of_loop))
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
        // The blocker `y = g (x - x') + c y'`, whose state is `c y' - g x'`.
        let (g, c): (f64, f64) = (self.gain.into(), self.pole.into());
        let section = Section {
            a: c,
            b: g * (c - 1.0),
            d: g,
        };
        let state = c * Into::<f64>::into(self.blocked) - g * Into::<f64>::into(self.last);
        chain.push(Stage::One(section, state));
        chain.push(Stage::Gain(BORE_GAIN));
        // The output is `(1 - d) x - v` for the reflection filter, `x` the interpolated wave.
        let radiate: f64 = self.radiate.into();
        let through = (1.0 - Into::<f64>::into(self.reflect.b0)) * radiate;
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
        chain.read(2, Read::State { stage: reflect }, radiate);
        let chains = [chain];
        let s = self.circle.get().unwrap_or_else(|| {
            let s = stored::circle(&chains, 0.0);
            self.circle.set(Some(s));
            s
        });
        stored::bound(&chains, s, 0.0, 1.0)
    }

    /// Whether every state the next frame reads is exactly 0: the bore, the interpolator, the bell
    /// filter, the DC blocker, the lips' motion and the half-bands. No pressure then gives exactly 0 out for ever at
    /// the controls the instrument has, and [`advance`](Self::advance) is the same as running it,
    /// bit for bit. Under flush-to-zero (the renderer's) a ring comes to rest.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.decimator.as_ref().is_none_or(Decimator::is_at_rest)
            && self.bore.is_at_rest()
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
        self.since.forget();
        if let Some(decimator) = &mut self.decimator {
            decimator.reset();
        }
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
        self.since.input(pressure.into());
        if !self.blowing && pressure != F::ZERO {
            self.since.excite();
        }
        self.blowing = pressure != F::ZERO;
        let Some(factor) = self.oversampling() else {
            return self.step(pressure);
        };
        // The frames of the loop in this one: the factor is at most 8.
        let mut high = [F::ZERO; OversamplingFactor::X8.get()];
        for y in &mut high[..factor.get()] {
            *y = self.step(pressure);
        }
        let mut frames = high.into_iter();
        match &mut self.decimator {
            Some(decimator) => decimator.tick(|| frames.next().unwrap_or(F::ZERO)),
            None => high[0],
        }
    }

    /// One frame of the loop.
    #[inline]
    fn step(&mut self, pressure: F) -> F {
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
        (arriving - reflected) * self.radiate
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

#[cfg(test)]
mod acoustic_tests;
