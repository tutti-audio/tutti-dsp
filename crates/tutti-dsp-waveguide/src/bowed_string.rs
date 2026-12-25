use crate::since::Since;
use tutti_buffers::Float;
use tutti_dsp_fir::OversamplingFactor;
use tutti_dsp_section::{FirstOrder, FirstOrderState, negligible};
use tutti_units::{
    Amplitude, Db, Hz, Latency, Normalized, Real, SampleRate, Samples, Seconds, Tail, Unit,
};

use crate::bowed_loss::BowedLoss;
use crate::decimator::Decimator;
use crate::stiffness::Inharmonicity;
use crate::stored::Stored;
use crate::stretch::DecayStretch;
use crate::string_loss::StringLoss;
use crate::tuning::{BowedTuning, HighestPitch, LowestPitch};
use crate::waveguide_string::{WaveguideControls, WaveguideString};

/// The differential velocity at which a bow stuck to the string breaks away, at full bow force, in
/// the units of the bow velocity signal: finite, from 0 to 1000.
///
/// A bow of force `f` breaks away at `f` times this: more force holds the string longer (PASP,
/// "The Bow-String Scattering Junction", Fig. 9.53: "increasing the bow force increases" the
/// capture velocity).
///
/// ```
/// use tutti_dsp_waveguide::CaptureVelocity;
///
/// assert_eq!(CaptureVelocity::new(0.2).map(CaptureVelocity::get), Some(0.2));
/// assert_eq!(CaptureVelocity::new(-0.1), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Unit)]
#[unit(range(min = 0.0, max = 1000.0, neutral = 0.5))]
#[cfg_attr(feature = "serde", unit(Serde))]
pub struct CaptureVelocity(f64);

/// The bow table `rho(v)` of a bowed string: the reflection coefficient the bow gives a traveling
/// wave, as a function of the differential velocity `v` of the bow over the string.
///
/// PASP ("The Bow-String Scattering Junction") gives the junction exactly: with `v = vb - (in_l +
/// in_r)` the bow velocity less the two waves arriving at the bow, each wave leaves as the wave
/// that arrived from the other side plus `rho(v) v`, where `rho = r / (1 + r)` and `r = 0.25
/// Rb / Rs` is the friction coefficient `Rb` of the bow over the string's wave impedance `Rs`. The
/// page gives the shape of the friction coefficient only in words ("constant for `|v| <= vc`",
/// then "falls quickly" toward zero) and the table of its Fig. 9.54 as a figure with no formula, so
/// the closed form here is this crate's:
///
/// ```text
/// rho(v) = s                    for |v| <= vc
/// rho(v) = s (vc / |v|)^2       for |v| >  vc
/// ```
///
/// `s` is the static reflection (the table's flat centre: the bow stuck to the string) and `vc`
/// the capture velocity (its corner). The outer branches fall faster than `1 / |v|`, so the force
/// `rho(v) v` (and with it the friction the string feels) decreases with the slip beyond `vc`, which
/// is what the bow needs to feed a string energy. The table lies in `[0, 1]` and is even in `v`.
/// The injected `rho(v) v` is at most `s vc` in size, whatever the bow velocity.
///
/// # Examples
///
/// ```
/// use tutti_dsp_waveguide::{BowTable, CaptureVelocity};
/// use tutti_units::Normalized;
///
/// let table = BowTable::new(Normalized::new(0.5).unwrap(), CaptureVelocity::new(0.1).unwrap());
/// assert_eq!(table.reflection(0.05f64), 0.5);
/// assert_eq!(table.reflection(-0.2f64), 0.125);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BowTable {
    reflection: Normalized,
    capture: CaptureVelocity,
}

impl BowTable {
    /// The table with the static reflection `reflection` and the corner `capture`.
    #[must_use]
    pub const fn new(reflection: Normalized, capture: CaptureVelocity) -> Self {
        Self {
            reflection,
            capture,
        }
    }

    /// Returns the reflection coefficient at the differential velocity `v`.
    #[inline]
    #[must_use]
    pub fn reflection<F: Real>(&self, v: F) -> F {
        let s = F::from_design(self.reflection.get());
        let vc = F::from_design(self.capture.get());
        let slip = v.abs();
        if slip <= vc {
            s
        } else {
            let ratio = vc / slip;
            s * ratio * ratio
        }
    }
}

/// The controls of a [`BowedString`], taken once per block: the pitch, the decay of the string's
/// own losses, where the bow sits and the capture velocity at full bow force.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BowedControls {
    /// The pitch, limited to the range the string was built for and to at most `fs / 8` (`fs` is
    /// the sample rate); one that is not finite and above zero is taken as the lowest.
    pub frequency: Hz,
    /// The T60 decay time of what the string loses without the bow at every frequency alike, as
    /// [`WaveguideControls::decay`]: `None` for no such loss. [`loss`](Self::loss) takes the upper
    /// partials beside it.
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "serde::Deserialize::deserialize")
    )]
    pub decay: Option<Seconds>,
    /// Where the bow touches the string, a fraction of its length from the nut (0) to the bridge
    /// (1), rounded to a whole frame of the rails and clamped inside them.
    pub bow: Normalized,
    /// What the string loses of its upper partials.
    pub loss: BowedLoss,
    /// The capture velocity at full bow force.
    pub capture: CaptureVelocity,
}

impl BowedControls {
    /// The bow force the figures of this type's docs are taken at, and a player's to start from:
    /// the force of [`BowedString::tick`] and [`process`](BowedString::process) is no control, so
    /// it is no field of [`DEFAULT`](Self::DEFAULT). See [Bow force](BowedString#bow-force).
    pub const DEFAULT_FORCE: Normalized = Normalized::new(0.9).unwrap();

    /// A cello's string at 220 Hz with a T60 of 1 s, bowed a tenth of its length from the bridge
    /// (at 0.9 from the nut), with a capture velocity of 0.5 at full force.
    pub const DEFAULT: Self = Self {
        frequency: Hz::new(220.0),
        decay: Some(Seconds::new(1.0)),
        bow: Normalized::new(0.9).unwrap(),
        loss: BowedLoss::CELLO,
        capture: CaptureVelocity::new(0.5).unwrap(),
    };
}

impl Default for BowedControls {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// What the bow of the last frame did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bow {
    /// No force: the bow is off the string.
    Lifted,
    /// A force and a velocity of 0.
    Still,
    /// A force and a velocity.
    Moving,
}

/// A bowed string over the float `F`: a [`WaveguideString`] whose excitation position is a bow
/// with a nonlinear friction junction, the scattering junction of Julius O. Smith, *Physical Audio
/// Signal Processing*, "Bowed Strings" ("The Bow-String Scattering Junction").
///
/// The two rails of the string are the delay lines either side of the bow: the wave travelling
/// from the nut to the bridge and the one travelling back each pass the bow point once, so the
/// nut side of the string is the first `b` frames of both rails and the bridge side the rest. The
/// waves are velocity waves, and the ends reflect with an inversion, as the waveguide string does.
/// Each frame the bow reads the two waves that reach it and sets the string's velocity there
/// to bring it toward the bow's: the outgoing wave on each side is the wave arrived from the other
/// side plus `rho(v) v`, `v` the bow velocity less the string's, and [`BowTable`] holds `rho`.
///
/// Per frame the caller gives the bow velocity (the signal) and the bow force; the force sets the
/// static reflection of the table and, with the [`capture`](BowedControls::capture) velocity, its
/// corner, so with no force the bow does not touch the string and adds nothing to it. The
/// table lies in `[0, 1]`, so the junction is passive (its scattering matrix has the eigenvalues
/// `1 - 2 rho` and `-1`), the ends and their kernels only lose energy, and the bow is the string's one source: it adds
/// at most `s vc` to each wave per frame, so a bounded bow velocity gives a bounded string.
///
/// With the bow near the bridge, the force high enough and the capture velocity a few times the bow
/// velocity, the string takes Helmholtz motion: it sticks to the bow for the fraction `1 - beta` of
/// the period (`beta` the bow's distance from the bridge as a fraction of the string) and slips for
/// the rest.
///
/// # The output
///
/// The output is the force of the string on the bridge over twice the string's impedance: the wave
/// that arrives at the bridge, after that end's loss. It is what drives a violin's or a cello's
/// body. In Helmholtz motion it is near a sawtooth whose harmonics fall as `1 / n`, of a height
/// `v / beta` from peak to peak (`v` the bow velocity, `beta` the bow's distance from the bridge
/// as a fraction of the string; J. Woodhouse, *Euphonics*, 9.1 and 9.3.1); at the default force
/// this string reaches 0.6 to 0.96 of that height at `v` 0.2.
///
/// The string has no body: the output is bright and thin by itself. An instrument's body goes
/// after it, a resonator that the output drives.
///
/// The force has a static part (the bow drags the string aside), here 0.04 to 0.13 at the
/// default stroke. An audio output takes none, so a one-pole DC blocker at 5 Hz takes it out: it
/// takes 0.26 dB at 20 Hz and 0.02 dB at a cello's lowest note.
///
/// # Losses
///
/// The string loses two ways. [`decay`](BowedControls::decay) is a T60 at every frequency alike,
/// taken at the two ends. [`loss`](BowedControls::loss), a [`BowedLoss`], takes the upper
/// partials, by a time stated at one frequency that goes as `1 / f^2` at the others: a partial's
/// T60 is `1 / (1 / decay + 1 / t(f))`. Both are in seconds and hertz, so a string sounds alike at
/// any pitch, sample rate and factor. Each end has a kernel whose weights are not negative and sum
/// to 1, centred on the end, so it moves no pitch; on a side of the string too short for its share
/// (a high note bowed near an end) the kernel is as wide as the side lets it be.
///
/// # Bow force
///
/// The force is 0 to 1 of the table's, no force in newtons.
/// [`BowedControls::DEFAULT_FORCE`], 0.9, is where a bow a tenth of the string from the bridge
/// takes Helmholtz motion at velocities of 0.1 and 0.2 on every note from 65 Hz to 1.3 kHz. The
/// note is there, one slip a period, about 2 s after a stroke of 0.2 begins at 65 Hz, 0.6 s at
/// 98 Hz, 0.2 s at 196 Hz and 0.02 s at 1.3 kHz.
///
/// The table is a friction that falls with the slip from a finite reflection, not one that sticks,
/// and it does not follow a bowed string's limits (*Euphonics*, 9.3):
///
/// - Its least force goes near `beta^-0.9` and not Schelleng's `beta^-2`.
/// - It has no greatest force: the force ends at 1.
/// - A slow or a light stroke gives no note: at the default force a velocity of 0.05 gives none,
///   and at a force of 0.6 or less a velocity of 0.1 gives none.
/// - A fast bow asks more force than it has on the low notes: at a velocity of 0.4 the notes from
///   65 to 200 Hz slip several times a period or sound raucous.
///
/// # Pitch
///
/// The loop runs at `N` times the sample rate `fs`, `N` 1, 2, 4 or 8, chosen when the string is
/// built (see [Oversampling](#oversampling)). The loop is `fs / f0` frames of the loop's rate at
/// the fundamental, the delay of every part of it counted ([`BowedTuning`]). The corner of the
/// string's wave is sharp and the bow goes from sticking to slipping on a whole frame, so a period
/// of few frames locks near a whole number of them. No tuning of the loop takes that away. The
/// largest errors of a loop by its period, at 48 kHz, bowed with a force of 0.9, a capture velocity
/// of 0.5 and a velocity of 0.2, at 0.9 from the nut:
///
/// | Period (frames of the loop) | Largest error (cents) |
/// |-----------------------------|-----------------------|
/// | 48 and longer               | 2.8                   |
/// | 24 to 48                    | 8                     |
/// | 16 to 24                    | 18                    |
/// | 12 to 16                    | 31                    |
/// | 8 to 12                     | 54                    |
///
/// # Oversampling
///
/// [`new`](Self::new) takes the smallest factor whose loop still has 48 frames a period at the
/// highest pitch `h` of the range (at most `fs / 8`, the highest the model plays), or 8.
///
/// | `h / fs`        | `h` at 48 kHz | Factor | Largest error to `h` (cents) |
/// |-----------------|---------------|--------|------------------------------|
/// | up to 1/48      | up to 1 kHz   | 1      | 2.8                          |
/// | to 1/24         | to 2 kHz      | 2      | 2.1                          |
/// | to 1/12         | to 4 kHz      | 4      | 1.5                          |
/// | over 1/12       | to 6 kHz      | 8      | 1.2                          |
///
/// The errors are of pitches from 20 Hz at 48 kHz, hundreds in each row spread evenly by ratio,
/// bowed as in [Pitch](#pitch); most are within 1 cent.
///
/// Above a factor of 1 the whole loop (the rails, the end filters, the tuning and the bow's
/// junction) runs at `N fs`. The bow velocity and force of a frame are read once and are the same
/// for its `N` steps of the loop, and the bridge's `N` frames come down to one through the
/// half-bands of [`tutti_dsp_fir::Oversampling`], which delay the output by
/// [`latency`](Self::latency) frames. [`tuning`](Self::tuning) and
/// [`bow_position`](Self::bow_position) count frames of the loop, at `N fs`.
///
/// # Cost
///
/// A frame costs more than in proportion to `N`, and more for a faster loss and a lower note: each
/// end's kernel sums its frames one by one, as many as the loss's spread over that note's period
/// asks. Nanoseconds a frame at 48 kHz in `f32`, bowed with the default force, on one core of a
/// desktop x86-64 (100 ns a frame is 0.5 % of the core):
///
/// | Note, range     | `N` | [`CELLO`](BowedLoss::CELLO) | [`VIOLIN`](BowedLoss::VIOLIN) | Fastest loss |
/// |-----------------|-----|-------|--------|--------------|
/// | G3, to 1 kHz    | 1   | 14    | 15     | 20           |
/// | A4, to 3.5 kHz  | 4   | 130   | 160    | 200          |
/// | A4, to 5 kHz    | 8   | 260   | 380    | 620          |
/// | 20 Hz, to 1 kHz | 1   | 18    | 26     | 39           |
/// | 20 Hz, to 3.5 kHz | 4 | 190   | 330    | 520          |
/// | 20 Hz, to 5 kHz | 8   | 580   | 1030   | 1840         |
///
/// The last row is the widest kernels there are at this rate.
///
/// A NaN or an infinity in the bow velocity enters the rails and is carried round the string until
/// [`process`](Self::process) resets it after the block that wrote it; a caller of
/// [`tick`](Self::tick) asks [`is_finite`](Self::is_finite) at the end of its block. Only
/// [`new`](Self::new) allocates.
///
/// # Examples
///
/// A string at 110 Hz bowed at a steady velocity sounds at 110 Hz:
///
/// ```
/// use tutti_dsp_waveguide::{BowedControls, BowedString, HighestPitch, LowestPitch};
/// use tutti_units::{Hz, Normalized, SampleRate};
///
/// let highest = HighestPitch::new(Hz::new(1_000.0)).unwrap();
/// let mut string = BowedString::<f32>::new(LowestPitch::DEFAULT, highest, SampleRate::HZ_48000);
/// assert_eq!(string.oversampling(), None);
/// string.retarget(&BowedControls { frequency: Hz::new(110.0), ..BowedControls::DEFAULT });
/// let mut block = vec![0.2f32; 4_800];
/// string.process(&mut block, Normalized::new(0.9).unwrap());
/// assert!(block.iter().all(|y| y.is_finite()) && block[4_000..].iter().any(|&y| y != 0.0));
/// ```
#[derive(Clone, Debug)]
pub struct BowedString<F: Float> {
    string: WaveguideString<F>,
    capture: CaptureVelocity,
    /// What the bow of the last frame did.
    bow: Bow,
    /// The highest pitch: that of the range, at most `fs / 8`.
    highest: Hz,
    /// The way down from the loop's rate; `None` where the loop runs at the sample rate.
    decimator: Option<Decimator<F>>,
    /// The DC blocker on the output, at the sample rate, its state, and its pole.
    blocker: FirstOrder<F>,
    blocked: FirstOrderState<F>,
    pole: f64,
}

/// The corner of the DC blocker on the output, Hz: a quarter of the default lowest pitch, where it
/// takes 0.26 dB, and a thirteenth of a cello's.
const DC_CORNER: Hz = Hz::new(5.0);

/// 20 log10(4) dB.
const QUARTER: Db = Db::new(12.041_199_826_559_248);

/// The average's weight that leaves a wave as it is.
const NO_FILTER: DecayStretch = DecayStretch::new(0.0).unwrap();

/// The shortest period, in frames of the loop, that [`BowedString::new`] asks for at the top of a
/// range: the corner of the string's wave is sharp, so the pitch of a shorter loop locks to whole
/// frames.
const SHORTEST_PERIOD: f64 = 48.0;

/// The factor [`BowedString::new`] takes for a range that ends at `highest` at `rate`: the smallest
/// whose loop has [`SHORTEST_PERIOD`] frames a period there, or 8, which has them for the
/// highest pitch the model plays.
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

/// The highest pitch of a range ending at `highest` that the model plays at `rate`: `rate / 8`.
fn playable(highest: HighestPitch, rate: SampleRate) -> Hz {
    Hz::new(highest.get().get().min(rate.get() / 8.0))
}

impl<F: Float> BowedString<F> {
    /// Creates a silent string at [`BowedControls::DEFAULT`] whose pitch goes from `lowest` to
    /// `highest` at `rate`, oversampled as far as that range asks (see
    /// [Oversampling](#oversampling)). Allocates the rails, as [`WaveguideString::new`] does, and
    /// the half-bands, so call it when setting up and not from a real-time audio callback.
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
    /// (`None` is the sample rate itself). A factor under the range's own leaves its highest notes
    /// further from their pitch.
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
        let times = factor.map_or(1, OversamplingFactor::get);
        let loop_rate = SampleRate::new(rate.get() * times as f64)
            .expect("a sample rate times at most 8 is a sample rate");
        let mut bowed = Self {
            string: WaveguideString::bowed(lowest, loop_rate),
            capture: BowedControls::DEFAULT.capture,
            bow: Bow::Lifted,
            highest: playable(highest, rate),
            decimator: factor.map(Decimator::new),
            blocker: FirstOrder::dc_blocker_clamped(DC_CORNER, rate),
            blocked: FirstOrderState::default(),
            pole: <f64 as Real>::exp(-DC_CORNER.to_radians_per_frame(rate).get()),
        };
        bowed.retarget(&BowedControls::DEFAULT);
        bowed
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

    /// The frames of the loop in `frames` of the sample rate.
    fn loop_frames(&self, frames: Samples) -> Samples {
        let times = self.oversampling().map_or(1, OversamplingFactor::get);
        Samples::new(frames.get().saturating_mul(times))
    }

    fn waveguide(&self, controls: &BowedControls) -> WaveguideControls {
        let f = controls.frequency.get();
        let frequency = if f.is_finite() && f > self.highest.get() {
            self.highest
        } else {
            controls.frequency
        };
        WaveguideControls {
            frequency,
            decay: controls.decay,
            excitation: controls.bow,
            pickup: controls.bow,
            inharmonicity: Inharmonicity::NONE,
            // A bowed string's ends have no filter of their own: its loss is in its kernels,
            // set beside these controls.
            loss: StringLoss::Average(NO_FILTER),
        }
    }

    /// Takes `controls` at once; the waves are kept. See [`WaveguideString::retarget`].
    pub fn retarget(&mut self, controls: &BowedControls) {
        self.capture = controls.capture;
        self.string.set_bow_loss(controls.loss.d());
        let controls = self.waveguide(controls);
        self.string.retarget(&controls);
    }

    /// Takes `controls` with the pitch reaching its target after `frames`. See
    /// [`WaveguideString::retarget_in`].
    pub fn retarget_in(&mut self, controls: &BowedControls, frames: Samples) {
        self.capture = controls.capture;
        self.string.set_bow_loss(controls.loss.d());
        let controls = self.waveguide(controls);
        let frames = self.loop_frames(frames);
        self.string.retarget_in(&controls, frames);
    }

    /// Returns the loop's split at the controls last taken: see [`BowedTuning`].
    #[must_use]
    pub fn tuning(&self) -> BowedTuning {
        self.string.bowed_tuning()
    }

    /// Returns where the bow touches the string, in whole frames of a rail from the nut, at the
    /// controls last taken.
    #[must_use]
    pub fn bow_position(&self) -> Samples {
        self.string.taps().excitation
    }

    /// Moves the string on by `frames` frames without running them, as
    /// [`WaveguideString::advance`] does: a glide on its way is where `frames` frames of a bow that
    /// is not moving would leave it, and a bow that was moving is [still](Self::tail) after them.
    pub fn advance(&mut self, frames: Samples) {
        if frames.get() > 0 && self.bow == Bow::Moving {
            self.bow = Bow::Still;
        }
        let frames = self.loop_frames(frames);
        self.string.advance(frames);
    }

    /// Whether every state the next frame reads is exactly 0, as for
    /// [`WaveguideString::is_at_rest`]: a bow with no velocity (or no force) then injects nothing, and
    /// the string gives exactly 0 out for ever at the controls it has. The bow is not state, it is the
    /// caller's signal.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.string.is_at_rest()
            && self.decimator.as_ref().is_none_or(Decimator::is_at_rest)
            && self.blocked == FirstOrderState::default()
    }

    /// Silences the string and takes the bow off it. The tuning, the decay and the positions are
    /// kept.
    pub fn reset(&mut self) {
        self.string.reset();
        if let Some(decimator) = &mut self.decimator {
            decimator.reset();
        }
        self.blocked = FirstOrderState::default();
        self.bow = Bow::Lifted;
    }

    /// Returns whether the rails hold only finite frames; asked at the end of a block, a `false` is
    /// answered by [`reset`](Self::reset).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.string.is_finite() && self.blocked.get().is_finite()
    }

    /// Processes one frame: `velocity` is the bow's velocity and `force` its force on the string.
    /// Returns the force of the string on the bridge over twice the string's impedance, without its
    /// static part, [`latency`](Self::latency) frames late (see [The output](#the-output)).
    #[inline]
    pub fn tick(&mut self, velocity: F, force: Normalized) -> F {
        let bridge = self.bridge_force(velocity, force);
        let out = self.blocker.tick(&mut self.blocked, bridge);
        // With nothing coming in the state only dies away: one that is negligible is 0.
        if bridge == F::ZERO && self.blocked.get().abs() < negligible::<F>() {
            self.blocked = FirstOrderState::default();
        }
        out
    }

    /// One frame of the force on the bridge at the sample rate, its static part with it.
    #[inline]
    pub(crate) fn bridge_force(&mut self, velocity: F, force: Normalized) -> F {
        let was = self.bow;
        self.bow = if force.get() <= 0.0 {
            Bow::Lifted
        } else if velocity == F::ZERO {
            Bow::Still
        } else {
            Bow::Moving
        };
        // A bow on the string is not an input the loop's figure covers, so a figure kept from the
        // string as it was is dropped where the bow comes, goes or starts or stops moving.
        if self.bow != was {
            self.string.excite();
        }
        let table = BowTable::new(
            force,
            CaptureVelocity::new(self.capture.get() * force.get()).unwrap_or(self.capture),
        );
        let string = &mut self.string;
        let mut step =
            || string.tick_to_bridge(|arriving| Self::injection(&table, velocity, arriving));
        match &mut self.decimator {
            None => step(),
            Some(decimator) => decimator.tick(step),
        }
    }

    /// The excitation of the junction: the bow injects `rho(v) v` into each of the two waves, `v` the
    /// bow velocity less the string's `arriving`, and the string splits what it is given in half.
    #[inline]
    fn injection(table: &BowTable, velocity: F, arriving: F) -> F {
        let slip = velocity - arriving;
        F::lit(2.0) * table.reflection(slip) * slip
    }

    /// Runs the bow velocities in `block` through the string in place at the bow force `force`, and
    /// resets the string if a NaN or an infinity reached its rails: the block that wrote it is
    /// passed on, and the next one starts from silence.
    pub fn process(&mut self, block: &mut [F], force: Normalized) {
        for v in &mut *block {
            *v = self.tick(*v, force);
        }
        if !self.is_finite() {
            self.reset();
        }
    }

    /// Returns how long the string rings once the bow stops driving it, until nothing it can still
    /// output is above `floor` of the largest excitation the bow injected, for the controls last
    /// taken. The result may be longer than the true ring-out but never shorter. It depends on the
    /// last frame's bow:
    ///
    /// - **Moving** (a force above 0 and a velocity not 0): [`Tail::Unknown`], since what the string
    ///   does next depends on the bow to come.
    /// - **Still** (a force above 0 and a velocity of 0): how long the string rings while the
    ///   velocity stays 0, at any force, which may change from frame to frame.
    /// - **Lifted** (no force; also a new or [`reset`](Self::reset) string): how long the free
    ///   string rings.
    ///
    /// The figure counts the `decay` alone and nothing of the [`loss`](BowedControls::loss): the
    /// kernels of a loss, the interpolator and a bow that does not move each give a wave no larger
    /// than the largest it got, so a string's largest wave falls by an end's gain in each stretch
    /// of frames in which every wave meets an end. So a `decay` of `None` is
    /// [`Tail::Unbounded`], though the loss does ring such a string down. With the bow stuck to the
    /// string the longer side rings by itself, up to twice as long as the free string.
    ///
    /// The excitation is `2 rho(v) v`, at most `2 s vc` in size (`s` the force and `vc` the capture
    /// velocity at that force), whatever the bow velocity.
    ///
    /// Above a factor of 1 the figure is the loop's, to a floor lower by the most the half-bands
    /// can gain, in frames of the sample rate, plus the [`latency`](Self::latency) again for the
    /// second half of their response. As every [`Tail`], it does not count the latency itself.
    ///
    /// A string left by a longer decay can ring past the figure of the loop in force. After such a
    /// change, and until the string is silent at a later one or is [reset](Self::reset), a bow
    /// still or lifted gives the longer of the loop's figure and of [`tail_now`](Self::tail_now)'s,
    /// both at half the floor.
    ///
    /// On a glide the answer is [`Tail::Unknown`], as for [`WaveguideString::tail`].
    #[must_use]
    pub fn tail(&self, floor: Db) -> Tail {
        if self.bow == Bow::Moving || self.string.is_gliding() {
            return Tail::Unknown;
        }
        let changed = self.string.since().changed();
        let floor_of_figure = if changed { Since::half(floor) } else { floor };
        // The string is brought under a quarter of the floor, which leaves the blocker's state
        // half of it to fall into.
        let quarter = floor_of_figure - QUARTER;
        let floor_of_loop = self
            .decimator
            .as_ref()
            .map_or(quarter, |d| quarter - d.gain());
        let design = self.design_tail(floor_of_loop);
        let design = self.decimator.as_ref().map_or(design, |d| d.tail(design));
        // The blocker's state is no larger than the largest output the string had.
        let design = match self.largest_of_input() {
            Some(largest) => {
                let level = floor_of_figure.to_amplitude().get();
                self.past_blocker(design, 4.0 * largest, level)
            }
            None => Tail::Unbounded,
        };
        if changed {
            let level = self.string.since().level(floor_of_figure);
            design.max(self.tail_now(level))
        } else {
            design
        }
    }

    /// The largest output of the string before the blocker, for an excitation of peak 1; `None`
    /// where the string loses nothing.
    fn largest_of_input(&self) -> Option<f64> {
        let (_, _, end) = self.fall();
        // A wave is at most `end` times the largest before it plus half an excitation of 1.
        let gain = self
            .decimator
            .as_ref()
            .map_or(1.0, |d| d.gain().to_amplitude().get());
        (end < 1.0).then(|| gain * 0.5 / (1.0 - end))
    }

    /// The tail of the output from that of what goes into the blocker, `into`, to a quarter of
    /// `level`, where `sum` bounds twice the blocker's state and the input's peak before it.
    fn past_blocker(&self, into: Tail, sum: f64, level: f64) -> Tail {
        let frames = match into {
            Tail::None => 0,
            Tail::Finite(frames) => frames.get(),
            other => return other,
        };
        if level <= 0.0 || self.pole <= 0.0 {
            return Tail::Unbounded;
        }
        let fall = (<f64 as Real>::ln(sum / level) / -<f64 as Real>::ln(self.pole)).max(0.0);
        Tail::Finite(Samples::new(
            frames.saturating_add(<f64 as Real>::ceil(fall) as usize),
        ))
    }

    /// The frames of the loop past which the output is under `floor` of the largest excitation.
    fn design_tail(&self, floor: Db) -> Tail {
        let (window, factor, end) = self.fall();
        let largest = if end < 1.0 {
            0.5 / (1.0 - end)
        } else {
            return Tail::Unbounded;
        };
        self.ring_down(largest, window, factor)
            .tail(floor.to_amplitude())
    }

    /// The frames in which every wave meets an end, under the bow as it is; what the largest wave
    /// keeps over that many; and the gain of one end.
    fn fall(&self) -> (usize, f64, f64) {
        let (rail, bow, reach) = self.string.lengths();
        let rho = self.string.loop_gain().get();
        let end = <f64 as Real>::sqrt(rho);
        if self.bow == Bow::Lifted {
            // Nut and bridge in turn: both ends in a round trip.
            (2 * (rail + reach) + 3, rho, end)
        } else {
            // A bow may send each side's waves back to its own end.
            let sides = 2 * bow.max(rail - bow);
            (rail.max(sides) + reach + 3, end, end)
        }
    }

    /// The bound of a string whose largest wave is `largest` and falls by `factor` in each `window`
    /// frames: after `n` frames at most `largest factor^floor(n / window)`.
    fn ring_down(&self, largest: f64, window: usize, factor: f64) -> Stored {
        let (most, circle) = if factor >= 1.0 {
            (largest, 1.0)
        } else if factor <= 0.0 {
            (largest, f64::MAX)
        } else {
            // `factor^floor(n / window) <= factor^(n / window - 1)`.
            let circle = <f64 as Real>::exp(-<f64 as Real>::ln(factor) / window as f64);
            (largest / factor, circle)
        };
        Stored {
            most,
            circle,
            ever: largest,
        }
    }

    /// Returns how long the sound the string holds now rings while the bow gives it nothing, until
    /// nothing it can still output is above `level`, an absolute linear amplitude of the output (1.0 is
    /// the output value 1, whatever was put in), as
    /// [`WaveguideString::tail_now`](crate::WaveguideString::tail_now). Never shorter than the true
    /// ring-out, and as [`tail`](Self::tail) it counts the `decay` alone. [`Tail::Unknown`] while
    /// the bow moves or a glide is on its way.
    ///
    /// Above a factor of 1 the figure adds the frames the half-bands hold. It reads every stored
    /// frame once, so ask it once a block.
    ///
    /// `level` is not the `floor` of [`tail`](Self::tail), which is in decibels under the peak of
    /// the input: their types keep the two apart.
    #[must_use]
    pub fn tail_now(&self, level: Amplitude) -> Tail {
        if self.bow == Bow::Moving || self.string.is_gliding() {
            return Tail::Unknown;
        }
        let level = level.get();
        let (gain, under) = self
            .decimator
            .as_ref()
            .map_or((1.0, 0.0), |d| (d.gain().to_amplitude().get(), d.peak()));
        let largest = gain * self.string.largest_wave().max(under);
        let state: f64 = self.blocked.get().into();
        let most = state.abs().max(largest);
        // Silence is under any level, 0 too.
        if most == 0.0 || 2.0 * most <= level {
            return Tail::None;
        }
        let quarter = Amplitude::clamped(0.25 * level);
        let into = match &self.decimator {
            None => self.stored().tail(quarter),
            Some(d) => {
                let of_loop = d.level_of_loop(quarter);
                d.drained_tail(self.stored().tail(of_loop), of_loop)
            }
        };
        self.past_blocker(into, 4.0 * most, level)
    }

    /// What the string holds, for [`tail_now`](Self::tail_now), under the bow as it is.
    pub(crate) fn stored(&self) -> Stored {
        let (window, factor, _) = self.fall();
        self.ring_down(self.string.largest_wave(), window, factor)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod acoustic_tests;
