use core::cell::Cell;

use tutti_buffers::Float;
use tutti_dsp_delay_line::loop_gain;
use tutti_dsp_fir::OversamplingFactor;
use tutti_units::{
    Amplitude, Cents, Db, Hz, Latency, Normalized, Real, SampleRate, Seconds, Tail, Unit,
};

use crate::decimator::Decimator;
use crate::hammer::{Hammer, HammerControls, StrikeSpeed, StringImpedance};
use crate::loop_bound::{LoopBound, joined_tail};
use crate::piano_decay::StringDecay;
use crate::stiffness::Inharmonicity;
use crate::stored::{self, Chain, Stored};
use crate::string_loss::{DecayPoint, StringLoss};
use crate::tuning::{HighestPitch, LowestPitch};
use crate::waveguide_string::{WaveguideControls, WaveguideString};

/// Where the hammer strikes, a fraction of the string's sounding length from the nut: from 1/16 to
/// 1/2. A strike at `1 / n` leaves out every `n`th partial.
///
/// ```
/// use tutti_dsp_waveguide::StrikePosition;
///
/// assert_eq!(StrikePosition::new(0.125).map(StrikePosition::get), Some(0.125));
/// assert_eq!(StrikePosition::new(0.6), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0625, max = 0.5, neutral = 0.12))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct StrikePosition(f64);

/// How much the strings of a note move their bridge, `kappa = N Z / (R + N Z)` for `N` strings of
/// impedance `Z` on a bridge of resistance `R`: from 0, a rigid bridge, to 0.1.
///
/// Each trip, what the strings do together keeps `1 - 2 kappa` of itself at the bridge and what
/// they do against each other keeps all: the prompt sound and the aftersound of G. Weinreich,
/// "The coupling of piano strings", JASA 62, 1977.
///
/// Strings that ring for times of their own ([`StringDecay::Piano`] and
/// [`StringDecay::Times`]) count the bridge in those times: their loss filters are designed for
/// what the bridge leaves of each trip, so what the strings do together decays by the times and what
/// they do against each other more slowly. The bridge takes at most half of a trip's loss at the
/// fundamental (in dB), and `kappa` is limited to that at the note's pitch: some `1.7 / (f T60)`,
/// which is `6e-4` for a middle C of 10 s. Strings that lose nothing of their own
/// ([`StringDecay::Unbounded`]) take `kappa` as it is. The default is 0, a rigid bridge: what a
/// resistance takes is the same at every frequency, and measured pianos are nearest with none
/// of it.
///
/// ```
/// use tutti_dsp_waveguide::BridgeCoupling;
///
/// assert_eq!(BridgeCoupling::new(0.005).map(BridgeCoupling::get), Some(0.005));
/// assert_eq!(BridgeCoupling::new(0.5), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 0.1, neutral = 0.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct BridgeCoupling(f64);

#[cfg(feature = "param")]
impl tutti_param::ParamValue for StrikePosition {
    type Encoding = tutti_param::ByUnit;
}

#[cfg(feature = "param")]
impl tutti_param::ParamValue for BridgeCoupling {
    type Encoding = tutti_param::ByUnit;
}

/// How many strings a note has, side by side under one hammer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StringCount {
    /// One, as a piano's low bass.
    One,
    /// Two.
    Two,
    /// Three, as most of a piano's notes.
    #[default]
    Three,
}

impl StringCount {
    /// The number of strings.
    #[must_use]
    pub const fn get(self) -> usize {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Three => 3,
        }
    }
}

/// A factor of 2 in dB.
const TWICE_DB: f64 = 6.020_6;

/// The most of a trip's loss the bridge takes at the fundamental.
const BRIDGE_SHARE: f64 = 0.5;

/// The most strings of a note.
const MOST: usize = 3;

/// The most a string is detuned, in cents.
const MOST_DETUNE: f64 = 50.0;

/// The controls of a [`StruckString`]'s strings. The hammer's are given at each
/// [strike](StruckString::strike).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StruckControls {
    /// The pitch of the note, limited as a [`WaveguideString`]'s is, to the range the strings were
    /// built for and to at most `fs / 8` (`fs` is the sample rate).
    pub frequency: Hz,
    /// The stiffness of each string.
    pub inharmonicity: Inharmonicity,
    /// How far each string is from the pitch, in cents, limited to 50 either way (one that is not
    /// a number is 0). A note of fewer than three strings takes the first ones.
    pub detune: [Cents; 3],
    /// The wave impedance of one string, limited so that all the note's together are at most
    /// [`StringImpedance::MAX`].
    pub impedance: StringImpedance,
    /// How long the strings ring.
    pub decay: StringDecay,
    /// Where the hammer strikes.
    pub strike: StrikePosition,
    /// How much the strings move their bridge.
    pub coupling: BridgeCoupling,
}

impl StruckControls {
    /// A middle C: 261.63 Hz, `B = 3.8e-4`, strings a cent apart, `Z = 2.06`, a piano's decay
    /// times at its pitch ([`StringDecay::Piano`]), struck at 0.12 of the length, on a rigid
    /// bridge.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(261.63),
        inharmonicity: Inharmonicity::new(3.8e-4).unwrap(),
        detune: [Cents::new(-0.5), Cents::new(0.5), Cents::new(0.0)],
        impedance: StringImpedance::NEUTRAL,
        decay: StringDecay::Piano,
        strike: StrikePosition::NEUTRAL,
        coupling: BridgeCoupling::NEUTRAL,
    };
}

impl Default for StruckControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The fewest frames of the loop in a period of the highest pitch: three on the short side of a
/// strike at 1/16.
const SHORTEST_PERIOD: f64 = 48.0;

/// The factor [`StruckString::new`] takes for a range that ends at `highest` at `rate`: the
/// smallest whose loop holds [`SHORTEST_PERIOD`] frames a period there, or 8.
fn factor_for(highest: Hz, rate: SampleRate) -> Option<OversamplingFactor> {
    let period = rate.get() / highest.get();
    if period >= SHORTEST_PERIOD {
        None
    } else if 2.0 * period >= SHORTEST_PERIOD {
        Some(OversamplingFactor::X2)
    } else if 4.0 * period >= SHORTEST_PERIOD {
        Some(OversamplingFactor::X4)
    } else {
        Some(OversamplingFactor::X8)
    }
}

/// One note of a piano over the float `F`: one to three stiff strings side by side, struck by one
/// felt [`Hammer`], on one bridge. Its output is the force on the bridge in newtons, which is what
/// drives a soundboard; a soundboard is the caller's (a convolution or a resonator).
///
/// # The model
///
/// Each string is a [`WaveguideString`] with its stiffness and a one-pole loss filter designed to
/// the note's [`decay`](StruckControls::decay) times ([`StringLoss::Fitted`]), tuned on
/// each side of the strike so that the hammer is at exactly
/// [`strike`](StruckControls::strike) of its sounding length.
///
/// **The hammer** meets the mean of the strings' motion at the strike, through `N` strings'
/// impedance, and each string takes a like share of its force. That is the motion of each string
/// while they move together, as they do through a strike; where they do not (a second strike on a
/// ringing note) the hammer leaves their differences as they are, and its work on the strings is
/// still exactly what their waves gain. After it has left with no force for a round
/// trip of the longest string, every reflection has come back and found it going away, and it is
/// caught, as the back check of a piano's action catches it; a string's returning wave before
/// then can bring it back, as low notes do.
///
/// **The bridge** is a resistance all the strings stand on (Smith, *PASP*, "Coupled Strings";
/// Weinreich 1977). The wave `v_i` that reaches it on string `i` goes back as
/// `-v_i + 2 kappa mean(v)`, and the force on the bridge is `2 Z (1 - kappa) sum v_i`. What the
/// strings do against each other comes back whole and what they do together as `-(1 - 2 kappa)`
/// of itself, so the junction never adds energy.
///
/// **The energy.** A string's energy is `Z` times the squares of the waves on its rails, a frame of
/// the loop each, and what its filters store: the all-passes of the tuning and of the stiffness are
/// lossless and the loss is a passive low-pass. With the junction and [`Hammer`]'s argument, the
/// energy of hammer and strings never grows but by a strike's `m v0^2 / 2`, whatever the
/// stiffness, the pitch, the coupling and the blow, up to the rounding of `F`. This is of the
/// loop's frames, before the half-bands of an oversampled note, and holds while the string controls
/// stay put.
///
/// Strings mistuned a little beat. On a bridge that moves they start together, move it and decay
/// fast, and drift into moving against each other, which decays slowly: a decay in two stages,
/// as far as the bridge's share of the loss goes ([`BridgeCoupling`]). The beats take from the
/// level of the unison: a note read over a few seconds can fall faster than its strings' own
/// times.
///
/// # Oversampling
///
/// The solve needs none. A strike near the nut does: the side of the string it cuts off holds at
/// least three frames. So [`new`](Self::new) takes the smallest of 1, 2, 4 and 8 that gives the
/// highest pitch of the range 48 frames a period (at 48 kHz: 1 to 1 kHz, 2 to 2 kHz, 4 to 4 kHz,
/// 8 above), and the output is [`latency`](Self::latency) frames late above 1. Where a side is
/// still too short, the strike moves out to where it is not. The dispersion all-pass fits the
/// first eight partials ([`Inharmonicity`]); at the top of the keyboard they are some 20 cents
/// off, and the partials above the eighth are not fitted, which is heard in the low bass.
///
/// A NaN cannot come from a control; [`process`](Self::process) resets the note after a block that
/// wrote one. Only [`new`](Self::new) allocates.
///
/// # Examples
///
/// ```
/// use tutti_dsp_waveguide::{
///     HammerControls, HighestPitch, LowestPitch, StrikeSpeed, StringCount, StruckControls,
///     StruckString,
/// };
/// use tutti_units::{Hz, SampleRate};
///
/// let highest = HighestPitch::new(Hz::new(500.0)).unwrap();
/// let mut note = StruckString::<f32>::new(
///     LowestPitch::DEFAULT,
///     highest,
///     StringCount::Three,
///     SampleRate::HZ_48000,
/// );
/// note.retarget(&StruckControls::DEFAULT);
/// note.strike(&HammerControls::DEFAULT, StrikeSpeed::new(2.0).unwrap());
/// let mut block = vec![0.0f32; 4_800];
/// note.process(&mut block);
/// assert!(block.iter().all(|y| y.is_finite()) && block.iter().any(|&y| y.abs() > 0.1));
/// ```
#[derive(Clone, Debug)]
pub struct StruckString<F: Float> {
    /// The highest pitch: that of the range, at most an eighth of the sample rate.
    highest: Hz,
    strings: [Option<WaveguideString<F>>; MOST],
    count: StringCount,
    hammer: Hammer,
    controls: StruckControls,
    /// The coupling, twice, and the force on the bridge per wave that reaches it.
    reflect: F,
    push: F,
    /// The impedance the hammer meets, all the strings'.
    load: StringImpedance,
    /// One string's share of the hammer's force, as the excitation of a force of 1 N.
    share: f64,
    /// The frames the hammer has pushed with nothing, and the longest round trip.
    idle: usize,
    round_trip: usize,
    decimator: Option<Decimator<F>>,
    /// The floor and the answer of the last [`tail`](Self::tail), for the strings as they are.
    tail: Cell<Option<(Db, Tail)>>,
    /// The circle of the stored-energy figure.
    circle: Cell<Option<f64>>,
}

impl<F: Float> StruckString<F> {
    /// A silent note at [`StruckControls::DEFAULT`] of `count` strings whose pitch goes from
    /// `lowest` to `highest` at `rate`, oversampled as far as that range asks (see
    /// [Oversampling](#oversampling)). Allocates the strings' rails and the half-bands, so call it
    /// when setting up and not from a real-time audio callback.
    ///
    /// # Panics
    ///
    /// When `rate` times the factor is not a finite rate.
    #[must_use]
    pub fn new(
        lowest: LowestPitch,
        highest: HighestPitch,
        count: StringCount,
        rate: SampleRate,
    ) -> Self {
        let factor = factor_for(playable(highest, rate), rate);
        Self::with_oversampling(lowest, highest, count, rate, factor)
    }

    /// As [`new`](Self::new), with the loop at `factor` times `rate` whatever the range asks for
    /// (`None` is the sample rate itself).
    ///
    /// # Panics
    ///
    /// When `rate` times `factor` is not a finite rate.
    #[must_use]
    pub fn with_oversampling(
        lowest: LowestPitch,
        highest: HighestPitch,
        count: StringCount,
        rate: SampleRate,
        factor: Option<OversamplingFactor>,
    ) -> Self {
        let times = factor.map_or(1, OversamplingFactor::get);
        let loop_rate = SampleRate::new(rate.get() * times as f64)
            .expect("a sample rate times at most 8 is a sample rate");
        // The detuned strings go below the lowest pitch of the note.
        let under = Hz::new(lowest.get().get() * detune_ratio(Cents::new(-MOST_DETUNE)));
        let lowest = LowestPitch::new(under).unwrap_or(lowest);
        let mut note = Self {
            highest: playable(highest, rate),
            strings: core::array::from_fn(|i| {
                (i < count.get()).then(|| WaveguideString::struck(lowest, loop_rate))
            }),
            count,
            hammer: Hammer::new(loop_rate),
            controls: StruckControls::DEFAULT,
            reflect: F::ZERO,
            push: F::ZERO,
            load: StringImpedance::NEUTRAL,
            share: 0.0,
            idle: 0,
            round_trip: 0,
            decimator: factor.map(Decimator::new),
            tail: Cell::new(None),
            circle: Cell::new(None),
        };
        note.retarget(&StruckControls::DEFAULT);
        note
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

    /// The controls of string `i` as its [`WaveguideString`] takes them.
    fn string_controls(&self, controls: &StruckControls, i: usize) -> WaveguideControls {
        let note = self.note(controls);
        let cents = controls.detune[i].get();
        let cents = if cents.is_nan() {
            0.0
        } else {
            cents.clamp(-MOST_DETUNE, MOST_DETUNE)
        };
        // The times are the note's, not each detuned string's.
        let (decay, loss) = match Self::times(controls, note) {
            Some((fundamental, high)) => (Some(fundamental), StringLoss::Fitted { high }),
            None => (None, StringLoss::OnePole { high_decay: None }),
        };
        WaveguideControls {
            frequency: Hz::new(note * detune_ratio(Cents::new(cents))),
            decay,
            excitation: Normalized::new(controls.strike.get()).unwrap_or(Normalized::MIN),
            pickup: Normalized::MIN,
            inharmonicity: controls.inharmonicity,
            loss,
        }
    }

    /// The pitch the note plays at `controls`: theirs, at most the range's top.
    fn note(&self, controls: &StruckControls) -> f64 {
        let f = controls.frequency.get();
        if f.is_finite() && f > self.highest.get() {
            self.highest.get()
        } else {
            f
        }
    }

    /// The T60 at the fundamental and the point above it, `None` for strings with no loss.
    fn times(controls: &StruckControls, note: f64) -> Option<(Seconds, DecayPoint)> {
        let decay = match controls.decay {
            StringDecay::Piano => StringDecay::piano_at(Hz::new(note)),
            other => other,
        };
        match decay {
            StringDecay::Times { fundamental, high } => Some((fundamental, high)),
            // `piano_at` returns times.
            StringDecay::Piano | StringDecay::Unbounded => None,
        }
    }

    /// The `kappa` the strings' bridge has at `controls`: theirs, at most what leaves the strings
    /// their share of the loss of a trip at the fundamental.
    fn bridge(&self, controls: &StruckControls) -> f64 {
        let kappa = controls.coupling.get();
        let note = self.note(controls);
        let Some((fundamental, _)) = Self::times(controls, note) else {
            return kappa;
        };
        let trip = loop_gain(Seconds::new(1.0 / note), Some(fundamental)).get();
        if note > 0.0 {
            kappa.min(0.5 * (1.0 - <f64 as Real>::powf(trip, BRIDGE_SHARE)))
        } else {
            kappa
        }
    }

    /// Takes `controls` at once; the strings' waves are kept. A change of the pitch or of the
    /// stiffness while the note rings changes the length of the rails, which is not click-free
    /// and may add energy: a piano's note does neither.
    pub fn retarget(&mut self, controls: &StruckControls) {
        self.controls = *controls;
        let mut longest = 0.0f64;
        let kappa = self.bridge(controls);
        for i in 0..self.count.get() {
            let c = self.string_controls(controls, i);
            if let Some(string) = &mut self.strings[i] {
                string.set_bridge(1.0 - 2.0 * kappa);
                string.retarget(&c);
                longest = longest.max(string.period_of(&c));
            }
        }
        // `longest` is at most a line's capacity, so the cast cannot wrap.
        self.round_trip = <f64 as Real>::ceil(longest.max(8.0)) as usize;
        let strings = self.count.get() as f64;
        // The hammer meets `n` impedances, which are one [`StringImpedance`] too.
        let z = controls
            .impedance
            .get()
            .min(StringImpedance::MAX.get() / strings);
        self.reflect = F::from_design(2.0 * kappa / strings);
        self.push = F::from_design(2.0 * z * (1.0 - kappa));
        self.load = StringImpedance::new(strings * z).unwrap_or(controls.impedance);
        self.share = 1.0 / (strings * z);
        self.tail.set(None);
        self.circle.set(None);
    }

    /// Throws a hammer of `hammer` at `speed` at the strings, from the next frame, whether they
    /// ring or not. See [`Hammer::strike`].
    pub fn strike(&mut self, hammer: &HammerControls, speed: StrikeSpeed) {
        self.hammer.strike(hammer, speed);
        self.idle = 0;
    }

    /// One frame of the loop: the waves meet at the bridge, then the hammer meets the strings.
    #[inline]
    fn frame(&mut self) -> F {
        let mut waves = [F::ZERO; MOST];
        let mut sum = F::ZERO;
        for (string, wave) in self.strings.iter_mut().flatten().zip(&mut waves) {
            *wave = string.bridge_wave();
            sum += *wave;
        }
        let back = self.reflect * sum;
        for (string, wave) in self.strings.iter_mut().flatten().zip(&waves) {
            string.advance_rails(back - *wave);
        }
        if !self.hammer.is_free() {
            self.hammer_frame();
        }
        self.push * sum
    }

    /// The hammer's part of a frame: it takes the mean of the strings' motion at the strike and
    /// each string takes a like share of its force.
    fn hammer_frame(&mut self) {
        let arriving = self
            .strings
            .iter()
            .flatten()
            .fold(F::ZERO, |a, s| a + s.at_excitation());
        let mean = Into::<f64>::into(arriving) / self.count.get() as f64;
        let force = self.hammer.tick(mean, self.load);
        let x = F::from_design(force * self.share);
        for string in self.strings.iter_mut().flatten() {
            string.inject(x);
        }
        self.idle = if force > 0.0 { 0 } else { self.idle + 1 };
        if self.idle >= self.round_trip && self.hammer.is_leaving() {
            self.hammer.catch();
        }
    }

    /// Processes one frame: the force on the bridge, in N, [`latency`](Self::latency) frames late.
    #[inline]
    pub fn tick(&mut self) -> F {
        // The decimator is taken out while its steps borrow the note.
        match self.decimator.take() {
            None => self.frame(),
            Some(mut decimator) => {
                let out = decimator.tick(|| self.frame());
                self.decimator = Some(decimator);
                out
            }
        }
    }

    /// Overwrites `block` with the note, and resets it if a NaN or an infinity reached its rails:
    /// the block that wrote it is passed on, and the next one starts from silence.
    pub fn process(&mut self, block: &mut [F]) {
        for y in &mut *block {
            *y = self.tick();
        }
        if !self.is_finite() {
            self.reset();
        }
    }

    /// Whether the strings' rails hold only finite frames.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.strings
            .iter()
            .flatten()
            .all(WaveguideString::is_finite)
    }

    /// Whether no hammer is on its way and every state the next frame reads is exactly 0: the
    /// note then gives exactly 0 out until it is struck. As a
    /// [`WaveguideString`](WaveguideString::is_at_rest), under flush-to-zero a ring comes to rest.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.hammer.is_free()
            && self
                .strings
                .iter()
                .flatten()
                .all(WaveguideString::is_at_rest)
            && self.decimator.as_ref().is_none_or(Decimator::is_at_rest)
    }

    /// Silences the strings and takes the hammer away. The controls are kept.
    pub fn reset(&mut self) {
        self.strings
            .iter_mut()
            .flatten()
            .for_each(WaveguideString::reset);
        self.hammer.catch();
        self.idle = 0;
        if let Some(decimator) = &mut self.decimator {
            decimator.reset();
        }
    }

    /// The tail of the strings' own ring to `floor`, in frames of the loop.
    fn ring(&self, controls: &StruckControls, floor: Db) -> Tail {
        let mut bounds = [LoopBound::SILENT; MOST];
        let count = self.count.get();
        let keeps = 1.0 - 2.0 * self.bridge(controls);
        for (i, (bound, string)) in bounds
            .iter_mut()
            .zip(self.strings.iter().flatten())
            .enumerate()
        {
            *bound = string.bound_beside(&self.string_controls(controls, i), keeps);
        }
        joined_tail(&bounds[..count], floor)
    }

    /// The tail to `floor` of a note with no hammer on it, at `controls`, in frames of the sample
    /// rate.
    fn free_tail(&self, controls: &StruckControls, floor: Db) -> Tail {
        // The bridge's force is at most twice what the lemma's output is, per unit of the hammer's
        // force: the sum of `n` strings' waves times `2 (1 - kappa) / n`, over a junction of 2-norm
        // 1.
        let floor = floor - Db::new(TWICE_DB);
        let floor_of_loop = self.decimator.as_ref().map_or(floor, |d| floor - d.gain());
        let tail = self.ring(controls, floor_of_loop);
        self.decimator.as_ref().map_or(tail, |d| d.tail(tail))
    }

    /// Returns how long the note rings after its hammer has gone, until nothing it can still output
    /// is above `floor` of the hammer's largest force, for the controls last taken. The result may
    /// be longer than the true ring-out but never shorter.
    ///
    /// While a hammer is on its way or on the strings the answer is [`Tail::Unknown`]: its force
    /// is not linear. The figure can be some five times the ring of a high note, whose loop is short
    /// against the dispersion all-passes. A note of [`StringDecay::Unbounded`] is
    /// [`Tail::Unbounded`], and so it is whatever
    /// its bridge takes, since what the strings do against each other does not move the bridge.
    /// Above a factor of 1 the figure counts the half-bands as a
    /// [`BowedString`](crate::BowedString::tail)'s does.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if !self.hammer.is_free() {
            return Tail::Unknown;
        }
        if let Some((at, tail)) = self.tail.get()
            && at == floor
        {
            return tail;
        }
        let tail = self.free_tail(&self.controls, floor);
        self.tail.set(Some((floor, tail)));
        tail
    }

    /// Returns how long the sound the note holds now rings once no hammer is on it, until nothing
    /// it can still output is above `level`, a force (an amplitude of 1.0 is 1 N), whatever blows
    /// made it. [`tail`](Self::tail) is the longest ring after any blow of a largest force of 1;
    /// this is the one of the strings as they are, [`Tail::None`] once they can no longer reach
    /// `level`. Never shorter than the true ring-out. [`Tail::Unknown`] while a hammer is on its
    /// way or on the strings.
    ///
    /// The bridge never adds energy, and it takes the same weight from each string, so the sum of
    /// the strings' weighted energies (the `stored` module's proof) falls at the rate of the one
    /// that falls slowest. It reads every frame on the rails once, some two periods a string, so
    /// ask it once a block.
    ///
    /// The strings' output is a force in newtons, so `level` is one too: an
    /// [`Amplitude`] of 1.0 is 1 N. It is not the `floor` of
    /// [`tail`](Self::tail), a level in decibels under the largest force of a blow; their types
    /// keep the two apart.
    #[must_use]
    pub fn tail_now(&self, level: Amplitude) -> Tail {
        if !self.hammer.is_free() {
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

    /// What the strings hold, for [`tail_now`](Self::tail_now).
    pub(crate) fn stored(&self) -> Stored {
        let mut chains: [Chain<'_, F>; MOST] = core::array::from_fn(|_| Chain::new());
        for (chain, string) in chains.iter_mut().zip(self.strings.iter().flatten()) {
            *chain = string.bridge_chain();
        }
        let chains = &chains[..self.count.get()];
        let s = self.circle.get().unwrap_or_else(|| {
            let s = stored::circle(chains, 0.0);
            self.circle.set(Some(s));
            s
        });
        stored::bound(chains, s, 0.0, self.push.into())
    }

    /// Returns what [`tail`](Self::tail) would return after [`retarget`](Self::retarget) with
    /// `controls` once the hammer has gone, without changing the note.
    #[must_use]
    pub fn tail_at(&self, controls: &StruckControls, floor: Db) -> Tail {
        self.free_tail(controls, floor)
    }
}

/// The ratio of a frequency `cents` away.
fn detune_ratio(cents: Cents) -> f64 {
    <f64 as Real>::powf(2.0, cents.get() / 1_200.0)
}

/// The highest pitch of a range ending at `highest` that the model plays at `rate`: `rate / 8`.
fn playable(highest: HighestPitch, rate: SampleRate) -> Hz {
    Hz::new(highest.get().get().min(rate.get() / 8.0))
}

#[cfg(test)]
mod piano_tests;
#[cfg(test)]
mod tests;
