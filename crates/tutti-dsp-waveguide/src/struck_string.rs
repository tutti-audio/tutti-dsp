use core::cell::Cell;

use crate::since::Since;
use tutti_buffers::Float;
use tutti_dsp_fir::OversamplingFactor;
use tutti_units::{
    Amplitude, Cents, Db, Hz, Latency, Normalized, Real, SampleRate, Seconds, Tail, Unit,
};

use crate::decimator::Decimator;
use crate::hammer::{Hammer, HammerControls, StrikeSpeed, StringImpedance};
use crate::loop_bound::{LoopBound, joined_tail};
use crate::piano_decay::{self, StringDecay};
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

/// The real part of a bridge's vertical point admittance where the strings of a note stand on it, in s/kg
/// (m/s of the bridge per newton): from 0, a rigid bridge, to 1, above the peaks of the stringed
/// instruments J. Woodhouse measured, a banjo's the highest. A grand's is about 0.001 ("A
/// necessary condition for double-decay envelopes in stringed instruments", JASA 150, 2021,
/// Fig. 1).
///
/// ```
/// use tutti_dsp_waveguide::BridgeAdmittance;
/// use tutti_units::Hz;
///
/// assert_eq!(BridgeAdmittance::new(1.5), None);
/// let c4 = BridgeAdmittance::piano_at(Hz::new(261.63)).get();
/// assert!(c4 > 9e-4 && c4 < 1.1e-3);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 1.0, neutral = 0.0))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct BridgeAdmittance(f64);

impl BridgeAdmittance {
    /// The admittance of a piano's bridge under the note at `frequency`: what
    /// [`Bridge::Piano`] takes there. It is read off the two stages of the fundamental's decay of a
    /// Steinway's C2, C4 and C6 (see [`StringDecay`]): a string of impedance `Z` on the bridge
    /// loses `2 f0 Z Y` nepers a second (Woodhouse, eq. 1), and `n` strings that move together `n`
    /// times that. A frequency that is not finite and above zero reads as C2's.
    #[must_use]
    pub fn piano_at(frequency: Hz) -> Self {
        Self::new(piano_decay::admittance(frequency.get()))
            // The measured keys' are some 1e-4 to 1e-3 and the line between them stays there.
            .unwrap_or(Self::NEUTRAL)
    }
}

/// What the strings of a [`StruckString`] stand on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Bridge {
    /// A piano's bridge at the note's pitch: [`BridgeAdmittance::piano_at`] it.
    #[default]
    Piano,
    /// A bridge of this admittance at every pitch.
    Admittance(BridgeAdmittance),
}

#[cfg(feature = "param")]
impl tutti_param::ParamValue for StrikePosition {
    type Encoding = tutti_param::ByUnit;
}

#[cfg(feature = "param")]
impl tutti_param::ParamValue for BridgeAdmittance {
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

/// How much of the hammer's motion is across the vertical, per unit along it: the tangent of the
/// angle its blow makes with the vertical. A struck string's vertical motion is the stronger,
/// "probably by at least a factor of 10" (Weinreich, *Scientific American* 240, 1979); this takes
/// the most that leaves.
const TILT: f64 = 0.1;

/// The cosine and the sine of the blow's angle from the vertical, whose tangent is [`TILT`].
const UPRIGHT: f64 = 0.995_037_190_209_989_1;
const ACROSS: f64 = TILT * UPRIGHT;

/// What the floor of the loops is under that of the note, in dB: `20 log10(2 (cos + sin))` of the
/// blow's angle, the most the force on the bridge is of the loops' output per unit of the hammer's
/// force.
const BRIDGE_DB: f64 = 6.806;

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
    /// How long the strings ring of themselves.
    pub decay: StringDecay,
    /// Where the hammer strikes.
    pub strike: StrikePosition,
    /// The bridge the strings stand on.
    pub bridge: Bridge,
}

impl StruckControls {
    /// A middle C: 261.63 Hz, `B = 3.8e-4`, strings a cent apart, `Z = 2.06`, a piano's decay
    /// times at its pitch ([`StringDecay::Piano`]), struck at 0.12 of the length, on a piano's
    /// bridge ([`Bridge::Piano`]).
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(261.63),
        inharmonicity: Inharmonicity::new(3.8e-4).unwrap(),
        detune: [Cents::new(-0.5), Cents::new(0.5), Cents::new(0.0)],
        impedance: StringImpedance::NEUTRAL,
        decay: StringDecay::Piano,
        strike: StrikePosition::NEUTRAL,
        bridge: Bridge::Piano,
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

/// One note of a piano over the float `F`: one to three stiff strings side by side, each in its two
/// polarizations, struck by one felt [`Hammer`], on one bridge. Its output is the force on the
/// bridge in newtons, which is what drives a soundboard; a soundboard is the caller's (a convolution or a resonator).
///
/// # The model
///
/// Each string is a [`WaveguideString`] with its stiffness and a one-pole loss filter designed to
/// the note's [`decay`](StruckControls::decay) times ([`StringLoss::Fitted`]), tuned on
/// each side of the strike so that the hammer is at exactly
/// [`strike`](StruckControls::strike) of its sounding length.
///
/// **The two polarizations.** A string vibrates in two planes, vertical (into the soundboard) and
/// horizontal, and the bridge gives much more easily in the first, so the vertical motion, which
/// the hammer mostly excites, dies fast and the horizontal one slowly (G. Weinreich, "The coupled
/// motions of piano strings", *Scientific American* 240, 1979; J. O. Smith, *Physical Audio
/// Signal Processing*, "Asymmetry of Horizontal/Vertical Terminations"). So each string is two
/// waveguides of one tuning, stiffness and loss. In Smith's two-by-two reflectance of the bridge
/// ("Coupled Horizontal and Vertical Waves"):
///
/// - The **vertical** waves meet the bridge's admittance, below.
/// - The **horizontal** waves meet a rigid end. Weinreich's one string falls some 8.6 dB/s
///   vertically and 1.9 dB/s horizontally (a reading of his graphs of its displacement), and the
///   latter is the rate a note's strings lose of themselves here
///   ([`StringDecay`], 2.05 dB/s at C4), so no part of it is left for the bridge.
/// - The **coupling between the two** is none: no figure of it was found. A string's horizontal
///   motion is then the hammer's doing alone.
///
/// **The hammer** strikes a tenth off the vertical: vertical motion is at least ten times the
/// horizontal (Weinreich, as above). It meets the mean of the strings' motion along its blow,
/// through `N` strings' impedance, and each string takes a like share of its force, split between
/// its two planes as the blow is. That is the motion of each string
/// while they move together, as they do through a strike; where they do not (a second strike on a
/// ringing note) the hammer leaves their differences as they are, and its work on the strings is
/// still exactly what their waves gain. After it has left with no force for a round
/// trip of the longest string, every reflection has come back and found it going away, and it is
/// caught, as the back check of a piano's action catches it; a string's returning wave before
/// then can bring it back, as low notes do.
///
/// **The bridge** is, vertically, one admittance `Y` all the strings stand on (J. O. Smith, *Physical Audio
/// Signal Processing*, "Two Ideal Strings Coupled at an Impedance", whose junction for `N` strings
/// of impedance `Z` this is), taken as its real part, the same at every partial:
/// `kappa = N Z Y / (1 + N Z Y)`. The wave `v_i` that reaches it on string `i` goes back as
/// `-v_i + 2 kappa mean(v)`, and the force on the bridge is `2 Z (1 - kappa) sum v_i`. What the
/// strings do against each other comes back whole and what they do together as `-(1 - 2 kappa)`
/// of itself, so the junction never adds energy. The force on the bridge is that of both planes,
/// the horizontal `2 Z sum h_i` of the waves `h_i` at the rigid end, each with a weight of 1: how
/// a soundboard radiates one against the other differs from place to place (Weinreich).
///
/// **The energy.** A string's energy is `Z` times the squares of the waves on the rails of both its
/// planes, a frame of the loop each, and what its filters store: the all-passes of the tuning and of the stiffness are
/// lossless and the loss is a passive low-pass. With the junction and [`Hammer`]'s argument, the
/// energy of hammer and strings never grows but by a strike's `m v0^2 / 2`, whatever the
/// stiffness, the pitch, the coupling and the blow, up to the rounding of `F`. This is of the
/// loop's frames, before the half-bands of an oversampled note, and holds while the string controls
/// stay put.
///
/// Struck together, the strings move the bridge and die fast, the *prompt sound*; mistuned a
/// little, they drift into moving against each other, which hardly moves it and dies by their own
/// times, the *aftersound*, as the horizontal motion does (Weinreich). A bridge's reactance, which would pull the frequencies of
/// the strings together or apart, is not modelled.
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
    /// The vertical polarization of each string, and the horizontal.
    strings: [Option<WaveguideString<F>>; MOST],
    horizontal: [Option<WaveguideString<F>>; MOST],
    count: StringCount,
    hammer: Hammer,
    controls: StruckControls,
    /// The coupling, twice, and the force on the bridge per vertical and per horizontal wave that
    /// reaches it.
    reflect: F,
    push: F,
    push_across: F,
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
    since: Since,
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
            horizontal: core::array::from_fn(|i| {
                (i < count.get()).then(|| WaveguideString::struck(lowest, loop_rate))
            }),
            count,
            hammer: Hammer::new(loop_rate),
            controls: StruckControls::DEFAULT,
            reflect: F::ZERO,
            push: F::ZERO,
            push_across: F::ZERO,
            load: StringImpedance::NEUTRAL,
            share: 0.0,
            idle: 0,
            round_trip: 0,
            decimator: factor.map(Decimator::new),
            tail: Cell::new(None),
            since: Since::default(),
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

    /// The wave impedance of one string, so that all the note's together are one
    /// [`StringImpedance`] too.
    fn impedance(&self, controls: &StruckControls) -> f64 {
        let strings = self.count.get() as f64;
        controls
            .impedance
            .get()
            .min(StringImpedance::MAX.get() / strings)
    }

    /// The `kappa` of the strings' junction at `controls`.
    fn kappa(&self, controls: &StruckControls) -> f64 {
        let admittance = match controls.bridge {
            Bridge::Piano => BridgeAdmittance::piano_at(Hz::new(self.note(controls))),
            Bridge::Admittance(admittance) => admittance,
        };
        let load = self.count.get() as f64 * self.impedance(controls) * admittance.get();
        load / (1.0 + load)
    }

    /// Takes `controls` at once; the strings' waves are kept. A change of the pitch or of the
    /// stiffness while the note rings changes the length of the rails, which is not click-free
    /// and may add energy: a piano's note does neither.
    pub fn retarget(&mut self, controls: &StruckControls) {
        let at_rest = self.is_at_rest();
        self.since.design(at_rest, *controls != self.controls);
        self.controls = *controls;
        let mut longest = 0.0f64;
        let kappa = self.kappa(controls);
        for i in 0..self.count.get() {
            let c = self.string_controls(controls, i);
            for string in [&mut self.strings[i], &mut self.horizontal[i]]
                .into_iter()
                .flatten()
            {
                string.retarget(&c);
                longest = longest.max(string.period_of(&c));
            }
        }
        // `longest` is at most a line's capacity, so the cast cannot wrap.
        self.round_trip = <f64 as Real>::ceil(longest.max(8.0)) as usize;
        let strings = self.count.get() as f64;
        let z = self.impedance(controls);
        self.reflect = F::from_design(2.0 * kappa / strings);
        self.push = F::from_design(2.0 * z * (1.0 - kappa));
        self.push_across = F::from_design(2.0 * z);
        self.load = StringImpedance::new(strings * z).unwrap_or(controls.impedance);
        self.share = 1.0 / (strings * z);
        self.tail.set(None);
        self.circle.set(None);
    }

    /// Throws a hammer of `hammer` at `speed` at the strings, from the next frame, whether they
    /// ring or not. See [`Hammer::strike`].
    pub fn strike(&mut self, hammer: &HammerControls, speed: StrikeSpeed) {
        self.hammer.strike(hammer, speed);
        self.since.excite();
        self.idle = 0;
    }

    /// The strings' waveguides, both planes of each.
    fn planes(&self) -> impl Iterator<Item = &WaveguideString<F>> {
        self.strings.iter().chain(&self.horizontal).flatten()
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
        // The bridge is rigid across.
        let mut across = F::ZERO;
        for string in self.horizontal.iter_mut().flatten() {
            let wave = string.bridge_wave();
            string.advance_rails(-wave);
            across += wave;
        }
        if !self.hammer.is_free() {
            self.hammer_frame();
        }
        self.push * sum + self.push_across * across
    }

    /// The hammer's part of a frame: it takes the mean of the strings' motion at the strike along
    /// its blow, and each string takes a like share of its force, split between its planes.
    fn hammer_frame(&mut self) {
        let at = |strings: &[Option<WaveguideString<F>>; MOST]| {
            let sum = strings
                .iter()
                .flatten()
                .fold(F::ZERO, |a, s| a + s.at_excitation());
            Into::<f64>::into(sum)
        };
        let along = UPRIGHT * at(&self.strings) + ACROSS * at(&self.horizontal);
        let force = self.hammer.tick(along / self.count.get() as f64, self.load);
        self.since.input(force);
        let x = force * self.share;
        for (strings, part) in [(&mut self.strings, UPRIGHT), (&mut self.horizontal, ACROSS)] {
            let x = F::from_design(part * x);
            for string in strings.iter_mut().flatten() {
                string.inject(x);
            }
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
        self.planes().all(WaveguideString::is_finite)
    }

    /// Whether no hammer is on its way and every state the next frame reads is exactly 0: the
    /// note then gives exactly 0 out until it is struck. As a
    /// [`WaveguideString`](WaveguideString::is_at_rest), under flush-to-zero a ring comes to rest.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.hammer.is_free()
            && self.planes().all(WaveguideString::is_at_rest)
            && self.decimator.as_ref().is_none_or(Decimator::is_at_rest)
    }

    /// Silences the strings and takes the hammer away. The controls are kept.
    pub fn reset(&mut self) {
        self.since.forget();
        self.strings
            .iter_mut()
            .chain(&mut self.horizontal)
            .flatten()
            .for_each(WaveguideString::reset);
        self.hammer.catch();
        self.idle = 0;
        if let Some(decimator) = &mut self.decimator {
            decimator.reset();
        }
    }

    /// The tail of the strings' own ring to `floor`, in frames of the loop. The bridge is left
    /// out: what the strings do against each other does not move it. A string's two planes have
    /// one loop, so the bound of the vertical ones is the horizontal ones' too.
    fn ring(&self, controls: &StruckControls, floor: Db) -> Tail {
        let mut bounds = [LoopBound::SILENT; MOST];
        let count = self.count.get();
        for (i, (bound, string)) in bounds
            .iter_mut()
            .zip(self.strings.iter().flatten())
            .enumerate()
        {
            *bound = string.bound_at(&self.string_controls(controls, i));
        }
        joined_tail(&bounds[..count], floor)
    }

    /// The tail to `floor` of a note with no hammer on it, at `controls`, in frames of the sample
    /// rate.
    fn free_tail(&self, controls: &StruckControls, floor: Db) -> Tail {
        // Per unit of the hammer's force, the bridge's force is at most `2 (cos + sin)` of the
        // blow's angle times the lemma's output: each plane's is the sum of `n` strings' waves
        // times at most `2 / n`, over a junction of 2-norm 1, and takes its part of the blow.
        let floor = floor - Db::new(BRIDGE_DB);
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
    ///
    /// Strings struck before the controls last changed, under a longer decay or a lower loss, can
    /// ring past that figure. After such a change, and until the note is silent at a later one or is
    /// [reset](Self::reset), the figure is the longer of the controls' and of
    /// [`tail_now`](Self::tail_now)'s at the largest force the hammer has given, both at half the
    /// floor. That figure reads every stored
    /// frame at the first ask after a change, about 2 µs, which for controls changed every block is
    /// a cost each block; it is then kept, and does not shorten as the note rings out.
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if !self.hammer.is_free() {
            return Tail::Unknown;
        }
        self.since.tail(
            floor,
            |floor| self.design_tail(floor),
            |level| self.tail_now(level),
        )
    }

    /// The figure of the controls in force to `floor`, kept for the next ask.
    fn design_tail(&self, floor: Db) -> Tail {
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
    /// the strings' weighted energies, both planes (the `stored` module's proof), falls at the
    /// rate of the one that falls slowest. It reads every frame on the rails once, some four
    /// periods a string, so ask it once a block.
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
        let mut chains: [Chain<'_, F>; 2 * MOST] = core::array::from_fn(|_| Chain::new());
        for (chain, string) in chains.iter_mut().zip(self.planes()) {
            *chain = string.bridge_chain();
        }
        let chains = &chains[..2 * self.count.get()];
        // The horizontal loops are the vertical ones, so their circle is too.
        let s = self.circle.get().unwrap_or_else(|| {
            let s = stored::circle(&chains[..self.count.get()], 0.0);
            self.circle.set(Some(s));
            s
        });
        // `push_across` is the larger of the two weights, so it bounds both.
        stored::bound(chains, s, 0.0, self.push_across.into())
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
